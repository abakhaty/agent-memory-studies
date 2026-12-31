"""Verify released aggregate data without model weights or network access."""

import csv
from pathlib import Path
import numpy as np
from design import SEEDS, LEVELS, schedule, targets, templates
from analyze import ci, KEYS, PANELS


def read(name):
    with Path("tables", name + ".csv").open() as f:
        return list(csv.DictReader(f))


def check():
    for k in LEVELS:
        assert (np.bincount(np.hstack([templates(s, k) for s in SEEDS])) == k * 2).all()
    rows = read("histories")
    assert len(rows) == len(PANELS) * len(KEYS) * 32
    h = {(int(r["seed"]), r["panel"], r["arm"]): r for r in rows}
    cols = {}
    for p in PANELS:
        for m in KEYS:
            for met, f in (("accuracy", "hits"), ("fidelity", "followed")):
                vals = [h[s, p, m] for s in SEEDS]
                assert all(0 <= int(row[f]) <= 480 == int(row["n"]) for row in vals)
                cols[p, m, met] = np.array([int(row[f]) for row in vals]) * 100 / 480
        for s in SEEDS:
            assert (
                int(h[s, p, "lookup"]["hits"])
                == (targets(s) == schedule(s).truth).sum()
            )
    by_frame = read("frames")
    for p in PANELS:
        for m in KEYS:
            rows = [r for r in by_frame if r["panel"] == p and r["arm"] == m]
            assert len(rows) == len({r["frame"] for r in rows}) == 10
            assert all(int(r["n"]) == 1536 for r in rows)
            assert sum(int(r["hits"]) for r in rows) == sum(
                int(h[s, p, m]["hits"]) for s in SEEDS
            )
    for row in read("summary"):
        base = cols[row["panel"], row["arm"], "accuracy"]
        assert abs(float(row["all"]) - base.mean()) < 1e-6
    for row in read("paired"):
        if row["slice"] != "all":
            continue
        p, a, b, met = (row[x] for x in ("panel", "a", "b", "measure"))
        expected = ci(cols[p, a, met] - cols[p, b, met])
        assert np.allclose(
            [float(row[k]) for k in ("mean", "lo", "hi")], expected, rtol=0, atol=1.1e-6
        )
    print("Assignment, lookup, frame totals and paired overall contrasts verified.")


if __name__ == "__main__":
    check()
