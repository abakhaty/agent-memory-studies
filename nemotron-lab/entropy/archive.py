"""Publish only synthetic numerical measurements. No free-form responses or hidden states."""

import csv, json, re
from pathlib import Path

KEYS = ["initial", "neutral", "cue", "again"]


def compact(r):
    if r["capped"]:
        return "CAP"
    if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", r["text"].strip()):
        return "INVALID"
    return r["text"]


def write(data, replicate=False):
    assert len(data) == (128 if replicate else 1024)
    path = "rerun.csv" if replicate else "measurements.csv"
    keys = KEYS[:-1] if replicate else KEYS
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "prompt_tokens",
                *keys,
                "pieces",
                "entropy_bits",
                "top_probability",
                "logit_gap",
            ]
        )
        for row in data:
            texts = [compact(row[k]) for k in keys]
            keep = texts[0] not in ("CAP", "INVALID")
            pieces = row["pieces"] if keep else []
            assert all(re.fullmatch(r"[-+0-9.\s]*", s) for s in pieces)
            cols = [
                " ".join(str(x[i]) for x in row["stats"]) if keep else ""
                for i in range(3)
            ]
            writer.writerow(
                [
                    row["id"],
                    row["prompt_tokens"],
                    *texts,
                    json.dumps(pieces, separators=(",", ":")),
                    *cols,
                ]
            )


def load(replicate=False):
    out = []
    with open("rerun.csv" if replicate else "measurements.csv", newline="") as f:
        for row in csv.DictReader(f):
            pieces = json.loads(row["pieces"])
            stats = [
                list(map(float, x))
                for x in zip(
                    *(
                        row[k].split()
                        for k in ["entropy_bits", "top_probability", "logit_gap"]
                    ),
                    strict=True
                )
            ]
            a = dict(
                id=int(row["id"]),
                prompt_tokens=int(row["prompt_tokens"]),
                pieces=pieces,
                stats=stats,
            )
            for key in KEYS[:-1] if replicate else KEYS:
                v = row[key]
                a[key] = dict(
                    text="" if v in ("INVALID", "CAP") else v, capped=v == "CAP"
                )
            a["initial"]["n"] = len(pieces)
            out.append(a)
    return out


if __name__ == "__main__":
    from analyze import derive, read

    data = read("answers.jsonl")
    Q = read("questions.jsonl")
    write(data)
    assert derive(Q, data) == derive(Q, load())
    print("Numeric archive reproduces every per-question feature and event.")
