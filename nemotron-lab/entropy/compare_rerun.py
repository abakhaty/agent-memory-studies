"""Archive the secondary generation and compare matched items under both layouts."""

import json
from pathlib import Path
from archive import load, write
from analyze import read, derive, auc
from robustness import sample
import numpy as np
from scipy.stats import spearmanr


def measure(Q, rows):
    # Reuse two-turn event coding. The unused third-turn columns are discarded.
    scored, _ = derive(Q, [dict(a, again=dict(text="", capped=True)) for a in rows])
    return {r["id"]: r for r in scored}


def score(items, keys):
    y = np.array([items[k]["switch"] for k in keys])
    h = np.array([items[k]["mean_H"] for k in keys])
    return dict(n=len(keys), events=int(y.sum()), auc=auc(y, h))


Q = sample(read("questions.jsonl"))
if Path("rerun.jsonl").exists():
    write(read("rerun.jsonl"), True)
    assert measure(Q, read("rerun.jsonl")) == measure(Q, load(True))
m = load()
sub = [m[q["id"] - 1] for q in Q]
rerun = load(True)
a = measure(Q, sub)
b = measure(Q, rerun)
overlap = sorted(a.keys() & b.keys())
result = dict(
    original_subset=score(a, list(a)),
    fresh_subset=score(b, list(b)),
    original_common=score(a, overlap),
    fresh_common=score(b, overlap),
    initial_text_agreement=sum(
        x["initial"]["text"] == y["initial"]["text"] and x["initial"]["text"] != ""
        for x, y in zip(sub, rerun)
    ),
    event_agreement=sum(a[i]["switch"] == b[i]["switch"] for i in overlap),
    entropy_spearman=float(
        spearmanr(
            [a[i]["mean_H"] for i in overlap], [b[i]["mean_H"] for i in overlap]
        ).statistic
    ),
)
print(result)
Path("robustness.json").write_text(json.dumps(result, indent=2) + "\n")
