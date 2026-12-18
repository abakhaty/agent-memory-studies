"""Recalculate scores from numeric outputs. No network, model, or private logs."""
import argparse
import csv
import hashlib
import json
import statistics as st
from pathlib import Path

import tasks
import verify
from analyze import ARMS, PRIMARY, group, outcome, write_csv

SCORES = Path(__file__).resolve().parent / "scores"
SEEDS = (139, 251, 397, 521)
DIGESTS = {
    "choices-139.csv": "2648a2521afa95ea259ce5efb20c921fc0a1a6b44dc7e5b9aa93cccfda4b72bf",
    "choices-251.csv": "148445c367e53c00f6f4256a47770ab8e3f7fb184728e1d404ece96cc8246e6d",
    "choices-397.csv": "2109a2e38d99cd37135a4eb50a516f3cd951a5729a56ba2bc5db1292e35fab65",
    "choices-521.csv": "8008383ad95499e3c6a3fcb67a4d53da97dc6ab2c779aa09297d903db6ed7961",
    "interventions.csv": "acc5043a1201e3b4eb01f28a1e18217cde2a0d47ce139380d51bd9a6fea58852",
    "practice_counts.csv": "b0a5bb6dcf1ae563b3227b9ff784e6fb07e8234c6c280bcae69c12460926e733",
    "practice_tests.csv": "155ed9e2f4bfaab0c63c4451178e9da93d0787dd5d0f0cf48c0a810ba096b040",
    "runtime.csv": "6ed4dac1316aaf0d042b43f7441dc275e4d5cd5e0f09c944e5513af59b1341b8",
}


def read(name):
    data = (SCORES / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Score checksum mismatch for {name}")
    return [{k: int(v) if v.isdigit() else float(v) for k, v in row.items()}
            for row in csv.DictReader(data.decode("ascii").splitlines())]


def score(seed, i, q, output, arm, tokens=0, note=None):
    # Each digit is a one-based action index in the test case's eight-item alphabet.
    digits = str(output)
    assert len(digits) == len(q["actions"]) and set(digits) <= set("12345678")
    chosen = "".join(q["vocab"][int(d)-1] for d in digits)
    target = verify.expected(q["actions"], q["rule"])
    assert target == q["result"]
    prefix = verify.check(q["actions"], q["rule"], chosen)
    return dict(seed=seed, arm=arm, split=q["split"], pair=q["pair"],
                block=q["pair"]//2, goal=q["goal"], rule=q["rule"], context=q["context"],
                actions="".join(q["actions"]), target="".join(target), case=i,
                correct=int(prefix == len(target)), prefix=prefix, chosen=chosen,
                tokens=tokens, note=note)


def summaries(rows, fields):
    return [dict(**dict(zip(fields, key)), **outcome(g))
            for key, g in group(rows, fields).items()]


def contrasts(primary):
    result = []
    for seed in (*SEEDS, "all"):
        sub = [r for r in primary if seed == "all" or seed == r["seed"]]
        pairs = group(sub, ("arm", "seed", "pair"))
        for a, b in (("sleep", "base"), ("sleep", "files"), ("hybrid", "files"),
                     ("sleep", "shuffled"), ("varied", "sleep"),
                     ("hybrid_matched", "files_matched")):
            deltas = [int(all(r["correct"] for r in rows))
                      - int(all(r["correct"] for r in pairs[b, s, i]))
                      for (arm, s, i), rows in pairs.items() if arm == a]
            result.append(dict(seed=seed, a=a, b=b, pairs=len(deltas), wins=deltas.count(1),
                               losses=deltas.count(-1), delta_pp=round(100*st.mean(deltas), 2)))
    return result


def score_study(root):
    records, matched, cues, feedback, retention = [], [], [], [], []
    interventions = group(read("interventions.csv"), ("seed",))
    post = group(read("practice_tests.csv"), ("seed",))
    counts = {(r["seed"], r["prior"], r["practice"]): r for r in read("practice_counts.csv")}
    for seed in SEEDS:
        cases_dir = root / str(seed)
        cases_dir.mkdir(parents=True)
        history = tasks.history(seed, "fixed")
        cases = tasks.tests(seed, history)
        (cases_dir / "cases.json").write_text(json.dumps(cases))
        choices = read(f"choices-{seed}.csv")
        assert len(choices) == len(cases) == 336
        indices = [tasks.retrieval(q["prompt"], history, seed)[1] for q in cases]
        baseline = {}
        for arm in ARMS:
            rows = []
            for i, (q, row) in enumerate(zip(cases, choices)):
                assert row["case"] == i and row[arm+"_tokens"] > 0
                note = indices[i] if arm in ("files", "hybrid") else None
                rows.append(score(seed, i, q, row[arm], arm, row[arm+"_tokens"], note))
            records.extend(rows)
            baseline[arm] = rows
            predictions = [{"chosen": r["chosen"]} for r in rows]
            (cases_dir / (arm+".json")).write_text(json.dumps(dict(results=predictions)))

        # The intervention tests changed only the query or example, preserving the target.
        for item in interventions[seed,]:
            i = item["case"]
            assert cases[i]["split"] == PRIMARY
            for arm in ("base", "sleep"):
                for mode in ("familiar_cue", "familiar_heading"):
                    r = score(seed, i, cases[i], item[arm+"_"+mode], arm)
                    cues.append(dict(r, mode=mode))
            for arm in ("files_matched", "hybrid_matched"):
                matched.append(score(seed, i, cases[i], item[arm], arm))
        for arm in ("base", "sleep"):
            for r in baseline[arm]:
                if r["split"] in ("new_ids", PRIMARY):
                    mode = "familiar_both" if r["split"] == "new_ids" else "new_both"
                    cues.append(dict(r, mode=mode))

        # Score held-out sequences after practice. Counts of training attempts are
        # published only at batch level, so individual retries cannot be audited.
        def after(column, split):
            results = [score(seed, item["case"], cases[item["case"]], item[column], column)
                       for item in post[seed,] if cases[item["case"]]["split"] == split]
            assert len(results) == len({r["case"] for r in results}) == 48
            return results

        for prior, (cond, arm) in enumerate((("cold", "base"), ("warm", "sleep"))):
            for n in (0, 8, 24, 48):
                batch = counts.pop((seed, prior, n)) if n else {}
                for split in ("new_rule", "new_list"):
                    vals = (after(f"{cond}_{n}", split) if n else
                            [r for r in baseline[arm] if r["split"] == split])
                    stats = batch if split == "new_rule" else {}
                    hits = [sum(r["correct"] for r in vals if r["goal"] == g) for g in (0, 1)]
                    feedback.append(dict(seed=seed, condition=cond, practice_per_rule=n,
                        split=split, correct=sum(hits), n=len(vals), first_try=stats.get("first_try", ""),
                        guesses=stats.get("guesses", ""), valid_steps=stats.get("valid_steps", ""),
                        first_goal=hits[0], second_goal=hits[1]))
        for split in ("new_rule", "new_list"):
            vals = after("rehearsal", split)
            retention.append(dict(seed=seed, condition="rehearsal", split=split, n=len(vals),
                                  correct=sum(r["correct"] for r in vals)))
    assert not counts
    retention.extend({k: r[k] for k in ("seed", "condition", "split", "n", "correct")}
                     for r in feedback if r["practice_per_rule"] == 48)
    primary = [r for r in records if r["split"] == PRIMARY]
    out = root / "tables"
    out.mkdir()
    tables = dict(decisions=records, overall=summaries(records, ["arm", "split"]),
                  by_seed=summaries(records, ["seed", "arm", "split"]),
                  by_domain=summaries(primary, ["arm", "context"]),
                  primary_contrasts=contrasts(primary + matched), feedback=feedback,
                  runtime=read("runtime.csv"), matched=summaries(matched, ["arm"]),
                  matched_by_seed=summaries(matched, ["seed", "arm"]),
                  cues=summaries(cues, ["arm", "mode"]),
                  cues_by_seed=summaries(cues, ["seed", "arm", "mode"]), retention=retention)
    for name, rows in tables.items():
        write_csv(out / (name+".csv"), rows)
    print(f"Verified procedure-lab ({len(records)} main decisions across {len(SEEDS)} runs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without optimization for the verification checks.")
    score_study(args.out)
