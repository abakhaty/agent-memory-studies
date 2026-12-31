"""Aggregate after fitting. Bootstrap complete paired histories, never individual jobs."""

from pathlib import Path
import csv, json
import numpy as np
from design import SEEDS, LEVELS, schedule, targets, templates
from prompts import TEST

KEYS = ["lookup", "base", "file"] + [
    a + str(k) + end
    for a in ["lora", "direct"]
    for k in LEVELS
    for end in ("", "_rewrite")
]
INDEX = np.random.default_rng(47631).integers(32, size=(10000, 32))
PANELS = ("jobs", "short")
OUT = Path("tables")


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def ci(values):
    a = np.asarray(values)
    x = a[INDEX].mean(1)
    return [round(float(v), 6) for v in (np.mean(a), *np.percentile(x, [2.5, 97.5]))]


def masks(w):
    d = np.arange(1, 31)[:, None]
    active = (d >= w.start) & (d < w.start + w.duration)
    return {
        "all": np.ones((30, 16), bool),
        "day1": (d == 1) & (w.duration >= 0),
        "day30": (d == 30) & (w.duration >= 0),
        "stable_later": (w.duration == 0) & (d > 1),
        "lasting": (w.duration == 99) & active,
        "temporary": (w.duration > 0) & (w.duration < 99) & active,
        "restored": (w.duration > 0)
        & (w.duration < 99)
        & (d >= w.start + w.duration)
        & (d < w.start + w.duration + 3),
    }


def main():
    OUT.mkdir(exist_ok=True)
    worlds = [schedule(s) for s in SEEDS]
    truth = np.stack([w.truth for w in worlds])
    selected = np.stack([targets(s) for s in SEEDS])
    forms = np.stack([w.form for w in worlds])
    valid = {k: np.stack([masks(w)[k] for w in worlds]) for k in masks(worlds[0])}
    counts = {k: int(v.sum()) for k, v in valid.items()}
    assert counts["all"] == 15360 and counts["day1"] == 512
    allpred = []
    for seed in SEEDS:
        with np.load(f"pred/{seed}.npz") as f:
            allpred.append({k: f[k] for k in KEYS})
    results, totals, frames, history, changes = [], [], [], [], []
    for p, panel in enumerate(PANELS):
        scores = {}
        for name in KEYS:
            answers = np.stack([d[name][p] for d in allpred])
            assert answers.shape == truth.shape
            correct = answers == truth
            faithful = answers == selected
            scores[name] = {}
            row = {"panel": panel, "arm": name}
            for metric, mask in valid.items():
                assert mask.any(axis=(1, 2)).all()
                for measure, hits in [("accuracy", correct), ("fidelity", faithful)]:
                    matched = (hits & mask).sum((1, 2))
                    per = 100 * matched / mask.sum((1, 2))
                    scores[name][metric, measure] = per
                    mean, low, high = ci(per)
                    results.append(
                        dict(
                            panel=panel,
                            arm=name,
                            slice=metric,
                            measure=measure,
                            mean=mean,
                            lo=low,
                            hi=high,
                            hits=int(matched.sum()),
                            n=counts[metric],
                        )
                    )
                    if measure == "accuracy":
                        row[metric] = mean
            row["fidelity"] = ci(scores[name]["all", "fidelity"])[0]
            totals.append(row)
            for j, s in enumerate(SEEDS):
                history.append(
                    dict(
                        seed=s,
                        panel=panel,
                        arm=name,
                        hits=int(correct[j].sum()),
                        followed=int(faithful[j].sum()),
                        n=480,
                    )
                )
            for t in range(10):
                mask = forms == t
                assert np.all(mask.sum((1, 2)) == 48)
                f = TEST[t][0] if p == 0 else "short" + str(t + 1)
                frames.append(
                    dict(
                        panel=panel,
                        arm=name,
                        frame=f,
                        hits=int(correct[mask].sum()),
                        n=int(mask.sum()),
                        accuracy=round(100 * correct[mask].mean(), 6),
                        fidelity=round(100 * faithful[mask].mean(), 6),
                    )
                )
        pairs = [("file", "lookup"), ("file", "base")]
        for a in ["lora", "direct"]:
            pairs.extend(
                [
                    (a + "16", a + "1"),
                    (a + "16_rewrite", a + "16"),
                    (a + "16_rewrite", "file"),
                    (a + "1_rewrite", "file"),
                ]
            )
            for k in LEVELS:
                pairs.append(("file", a + str(k)))
                if k > 1:
                    pairs.append((a + str(k), a + str(k // 2)))
        for a, b in pairs:
            for (sl, measure), v in scores[a].items():
                diff = v - scores[b][sl, measure]
                mean, low, high = ci(diff)
                changes.append(
                    dict(
                        panel=panel,
                        a=a,
                        b=b,
                        slice=sl,
                        measure=measure,
                        mean=mean,
                        lo=low,
                        hi=high,
                        wins=int((diff > 0).sum()),
                        ties=int((diff == 0).sum()),
                    )
                )
        for a in ("lora", "direct"):
            file = scores["file"]["all", "accuracy"]
            start = scores[a + "1"]["all", "accuracy"]
            end = scores[a + "16"]["all", "accuracy"]
            fraction = 100 * (end - start).mean() / (file - start).mean()
            print(
                panel,
                a,
                "points gained",
                ci(end - start),
                "file lead",
                ci(file - end),
                "fraction (%)",
                round(fraction, 2),
            )
        print(
            panel,
            "file",
            ci(scores["file"]["all", "accuracy"]),
            "lookup",
            ci(scores["lookup"]["all", "accuracy"]),
        )
    save("summary", totals)
    save("estimates", results)
    save("paired", changes)
    save("frames", frames)
    save("histories", history)
    save(
        "assignments",
        [
            dict(
                seed=s,
                **{f"template{i}": j + 1 for i, j in enumerate(templates(s, 16), 1)},
            )
            for s in SEEDS
        ],
    )


if __name__ == "__main__":
    main()
