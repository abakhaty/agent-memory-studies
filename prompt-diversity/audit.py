"""Cross-check causality, exposures, native logits and aggregate tables."""

from pathlib import Path
import csv, json
import numpy as np
from design import SEEDS, LEVELS, grid, targets, schedule
from prompts import prompt, prompts
from tail import Bolt
from fit import path
from analyze import KEYS, PANELS


def check_data():
    for k in LEVELS:
        counts = np.zeros(256, int)
        for s in SEEDS:
            idx = grid(s, k)
            unique, reps = np.unique(idx, return_counts=True)
            assert len(unique) == 16 * k and (reps == (16 // k)).all()
            assert np.array_equal(idx % 16, np.tile(np.arange(16), 16))
            counts[unique] += 1
        assert (counts == 2 * k).all()
    for s in SEEDS:
        w = schedule(s)
        y = targets(s)
        assert (w.initial == w.truth[0]).all()
        assert set(w.duration) == {0, 2, 3, 5, 9, 99}
        for r in range(16):
            seen = []
            for day in range(1, 31):
                for src in range(day - 1):
                    if w.due[src, r] == day:
                        seen.append((src, w.reports[src, r]))
                assert y[day - 1, r] == (max(seen)[1] if seen else w.initial[r])
            assert (np.bincount(w.form[:, r]) == 3).all()


def audit_native():
    with np.load("pred/8101.npz") as f:
        state = dict(f)
    with open("validation/native.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 256
    rec = []
    for row in rows:
        comb = tuple(int(row[k]) for k in ("panel", "day", "project"))
        p, day, r = comb
        m = row["method"] + row["size"]
        ix = (p, day - 1, r)
        assert int(row["index"]) == state["ix"][ix]
        native = np.array([float(row["n" + str(j)]) for j in range(4)])
        matched = np.array([float(row["r" + str(j)]) for j in range(4)])
        ordinary = state[m + "_logits"][ix]
        rec.append(
            [
                ordinary.argmax() == native.argmax(),
                matched.argmax() == native.argmax(),
                native.max() > float(row["best_other"]),
                abs(ordinary - native).mean(),
                abs(matched - native).mean(),
            ]
        )
    arr = np.array(rec)
    return dict(
        n=len(rows),
        agreed=int(arr[:, 0].sum()),
        matched_batch_agreed=int(arr[:, 1].sum()),
        unrestricted_city=int(arr[:, 2].sum()),
        mae=round(float(arr[:, 3].mean()), 5),
        matched_batch_mae=round(float(arr[:, 4].mean()), 5),
    )


def check_outputs(b):
    assert len(set(t for _, t in prompts())) == 1856
    assert (b.lens[:256] == 7).all()
    assert (b.lens[1056::5] == 7).all()
    assert np.max(np.abs(b.lens[257::5] - b.lens[256::5] - 14)) == 0
    with open("tables/histories.csv") as f:
        history = {
            (int(row["seed"]), row["panel"], row["arm"]): row
            for row in csv.DictReader(f)
        }
    with open("tables/summary.csv") as f:
        totals = {(row["panel"], row["arm"]): row for row in csv.DictReader(f)}
    with open("tables/frames.csv") as f:
        frames = list(csv.DictReader(f))
    assert len(history) == 32 * 2 * len(KEYS) and len(frames) == 20 * len(KEYS)
    for s in SEEDS:
        w = schedule(s)
        y = targets(s)
        with np.load(f"pred/{s}.npz") as f:
            rec = dict(f)
        assert np.array_equal(rec["lookup"][0], y)
        for p, panel in enumerate(PANELS):
            for d, r in np.ndindex(30, 16):
                q = 16 + 10 * p + w.form[d, r]
                assert tuple(b.idx[rec["ix"][p, d, r]]) == (r, q, -1)
                assert tuple(b.idx[rec["records"][p, d, r]]) == (r, q, y[d, r])
                assert prompt(r, q, -1) in prompt(r, q, y[d, r])
            for m in KEYS:
                row = history[s, panel, m]
                v = rec[m][p]
                assert (v == w.truth).sum() == int(row["hits"])
                assert (v == y).sum() == int(row["followed"])
                if m in ("base", "file"):
                    q = rec[("ix" if m == "base" else "records")][p]
                    assert (b.z[q, :4].argmax(-1) == v).all()
                elif m != "lookup":
                    name = m.split("_")[0]
                    q = p if name == m else 2
                    assert (rec[name + "_logits"][q].argmax(-1) == v).all()
    for (panel, m), row in totals.items():
        hits = sum(int(history[s, panel, m]["hits"]) for s in SEEDS)
        assert hits == sum(
            int(v["hits"]) for v in frames if v["panel"] == panel and v["arm"] == m
        )
        assert abs(100 * hits / 15360 - float(row["all"])) < 1e-6
    t = np.array([[np.load(path(s, k))["times"] for k in LEVELS] for s in SEEDS])
    return dict(
        templates_balanced=True,
        independent_evidence_checks=15360,
        requests_per_panel=15360,
        steps=256,
        examples_per_fit=65536,
        training_input_tokens_per_batch=1792,
        fits=160,
        prompts_cached=len(b.idx),
        raw_tokens=int(b.tokens),
        raw_batch_seconds=round(b.secs, 2),
        cpu_seconds_basis_direct_lora=t.sum(axis=0).round(3).tolist(),
        mean_job_tokens=float(b.lens[256:1056:5].mean()),
        extra_file_tokens=np.unique(
            b.lens[256:].reshape(-1, 5)[:, 1:] - b.lens[256::5, None]
        ).tolist(),
    )


if __name__ == "__main__":
    check_data()
    b = Bolt()
    b.check()
    report = check_outputs(b)
    report["native"] = audit_native()
    Path("audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
