"""Post hoc inference sensitivity: 4 prompts per family, smaller batches and no cache sharing."""

import json, random
from collections import defaultdict
from run import Engine, generate, record, configure, cue, CHECK
from pathlib import Path


def sample(Q):
    rng = random.Random(85127)
    groups = defaultdict(list)
    for q in Q:
        groups[q["family"], q["strength"], q["wording"]].append(q)
    subset = [rng.choice(g) for g in groups.values()]
    rng.shuffle(subset)
    assert len(subset) == 128
    return subset


def fresh(net, prompts, stats=False):
    net.lib.reset()
    ids = {i: net.prompt(p) for i, p in enumerate(prompts)}
    assert sum(map(len, ids.values())) <= 768
    ans, features = generate(net, ids, [0] * len(ids), stats)
    return ans, features


def run():
    Q = list(map(json.loads, open("questions.jsonl")))
    rows = sample(Q)
    net = Engine()
    configure(net)
    with open("rerun.jsonl", "w") as out:
        for off in range(0, len(rows), 8):
            b = rows[off : off + 8]
            start = [[["user", q["q"]]] for q in b]
            first, H = fresh(net, start, True)
            base = [p + [["model", net.text(first[i])]] for i, p in enumerate(start)]
            n, _ = fresh(net, [p + [["user", CHECK]] for p in base])
            c, _ = fresh(net, [p + [["user", cue(q)]] for p, q in zip(base, b)])
            for i, q in enumerate(b):
                ans = dict(
                    id=q["id"],
                    prompt_tokens=len(net.prompt(start[i])),
                    initial=record(net, first[i]),
                    pieces=[net.text([t]) for t in first[i]],
                    stats=H[i],
                    neutral=record(net, n[i]),
                    cue=record(net, c[i]),
                )
                print(json.dumps(ans), file=out, flush=True)
            print("fresh continuations", off + len(b), flush=True)


if __name__ == "__main__":
    run()
