import ast
import json
import re
from decimal import Decimal
from pathlib import Path

from calculator import calculate, flexible


def evaluate(r):
    if r["at_cap"]:
        return False, False
    a = r["answer"].strip()
    k = r["kind"]
    ref = r["target"]
    if k == "calc":
        value = calculate(a)
        return value is not None, value == r["value"]
    if k == "direct":
        valid = bool(re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", a))
        return valid, valid and Decimal(a) == r["value"]
    if k == "revision":
        try:
            x = json.loads(a)
        except ValueError:
            return False, False
        return True, x == json.loads(ref)
    if k == "code":
        try:
            return True, ast.dump(ast.parse(a)) == ast.dump(ast.parse(ref))
        except SyntaxError:
            return False, False
    if k == "sql":

        def fmt(s):
            return re.sub(r"\s+", " ", s.strip().rstrip(";").lower())

        return None, fmt(a) == fmt(ref)
    return None, None


def load(name):
    rows = list(map(json.loads, open(name + ".jsonl")))
    assert len(rows) == 160
    return rows


base = load("base")
tuned = load("tuned")
assert all(
    {k: v for k, v in a.items() if k not in ("answer", "tokens", "at_cap")}
    == {k: v for k, v in b.items() if k not in ("answer", "tokens", "at_cap")}
    for a, b in zip(base, tuned)
)
out = {}
for k in ["direct", "calc", "revision", "code", "sql", "analysis"]:
    groups = [[r for r in rows if r["kind"] == k] for rows in [base, tuned]]
    stats = out[k] = dict(n=len(groups[0]))
    paired = []
    for key, group in zip(["base", "tuned"], groups):
        valid, hits = zip(*map(evaluate, group))
        stats[key] = dict(
            valid=sum(valid) if k not in ["analysis", "sql"] else None,
            matched=sum(hits) if k != "analysis" else None,
            capped=sum(r["at_cap"] for r in group),
            tokens=sum(r["tokens"] for r in group),
        )
        if k in ("revision", "code", "sql"):

            def unfence(r):
                m = re.fullmatch(
                    r"```(?:python|json|sql)?\s*(.*?)\s*```",
                    r["answer"].strip(),
                    re.S | re.I,
                )
                return dict(r, answer=m[1]) if m else r

            stats[key]["after_unfencing"] = sum(evaluate(unfence(r))[1] for r in group)
        paired.append(hits)
    if k != "analysis":
        stats["wins"] = sum(b and not a for a, b in zip(*paired))
        stats["losses"] = sum(a and not b for a, b in zip(*paired))
    print(k, stats)
# Added after seeing bare expressions in the base outputs. No re-generation.
flex = out["flexible"] = dict(n=64)
hits = []
for key, rows in zip(["base", "tuned"], [base, tuned]):
    g = [r for r in rows if r["kind"] == "calc"]
    direct = [r for r in rows if r["kind"] == "direct"]
    assert len(g) == len(direct) == 64
    assert all(r["value"] == p["value"] for r, p in zip(g, direct))
    values = [None if r["at_cap"] else flexible(r["answer"]) for r in g]
    ok = [v == r["value"] for v, r in zip(values, g)]
    hits.append(ok)
    flex[key] = dict(
        valid=sum(v is not None for v in values),
        matched=sum(ok),
        correct_literals=sum(
            good and bool(re.fullmatch(r"[0-9]+", r["answer"].strip()))
            for good, r in zip(ok, g)
        ),
    )
flex["wins"] = sum(b and not a for a, b in zip(*hits))
flex["losses"] = sum(a and not b for a, b in zip(*hits))
print("flexible", flex)
Path("scores.json").write_text(json.dumps(out, indent=2) + "\n")

# Each arithmetic family has eight distinct test cases.
import random

from data import number

starts = [number(i, random.Random(1), True)[0].split()[0] for i in range(8)]
assert len(set(starts)) == 8
families = {}
for i, name in enumerate(
    ["capacity", "balance", "runs", "split", "margin", "tests", "fees", "signups"]
):
    indexes = [
        j
        for j, r in enumerate(g)
        if (
            "roommates share" in r["messages"][0][1]
            if i == 3
            else r["messages"][0][1].split()[0] == starts[i]
        )
    ]
    assert len(indexes) == 8
    families[name] = {
        mode: sum(row[j] for j in indexes) for mode, row in zip(("base", "tuned"), hits)
    }
Path("families.json").write_text(json.dumps(families, indent=2) + "\n")
