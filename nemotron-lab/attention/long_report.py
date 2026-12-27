"""Summarize length controls. Do not execute generated responses."""

import json
from pathlib import Path

models = {}
for key in ("base", "tuned"):
    rows = list(map(json.loads, open(key + "_long.jsonl")))
    assert len(rows) == 6
    models[key] = rows
out = []
for base, tuned in zip(models["base"], models["tuned"]):
    assert base["messages"] == tuned["messages"]
    out.append(
        dict(
            kind=base["kind"],
            prompt=base["messages"][-1][1],
            base_tokens=base["tokens"],
            base_capped=base["at_cap"],
            tuned_tokens=tuned["tokens"],
            tuned_capped=tuned["at_cap"],
        )
    )
Path("length_check.json").write_text(json.dumps(out, indent=2) + "\n")
