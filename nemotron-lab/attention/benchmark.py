import json

from data import direct, tool
from engine import C, Engine, np


def generate(net, items, cap):
    cols = np.empty(0, dtype="i")
    lib = net.lib
    lib.reset()
    p = C.c_void_p
    i = C.c_int
    lib.streams.argtypes = [i, p, p, p, p, i, p, p, p, p]
    prompts = [net.prompt(q) for q in items]
    ids = prompts.copy()
    alive = list(range(len(ids)))
    out = [[] for _ in ids]
    assert len(ids) <= 48 and sum(map(len, ids)) + cap * len(ids) <= 4096
    for step in range(cap):
        if not alive:
            break
        ts = []
        pos = []
        seq = []
        em = []
        for k in alive:
            x = ids[k]
            start = 0 if step == 0 else len(prompts[k]) + step - 1
            ts += x
            pos += list(range(start, start + len(x)))
            seq += [k] * len(x)
            em += [0] * (len(x) - 1) + [1]
        assert len(ts) <= 768
        arr = [np.array(t, dtype="i") for t in (ts, pos, seq, em)]
        h = np.empty((len(alive), net.dim), "f")
        z = np.empty((len(alive), len(cols) + 1), "f")
        other = np.empty(len(alive), "i")
        rc = lib.streams(
            len(ts),
            *[a.ctypes.data for a in arr],
            len(cols),
            cols.ctypes.data,
            h.ctypes.data,
            z.ctypes.data,
            other.ctypes.data,
        )
        if rc:
            raise RuntimeError(rc)
        nxt = []
        for k, j, rest in zip(alive, z.argmax(1), other):
            token = int(rest if j == len(cols) else cols[j])
            if token == net.end[0] or lib.stop(token):
                continue
            out[k].append(token)
            nxt.append(k)
            ids[k] = [token]
        alive = nxt
    return [dict(answer=net.text(x), tokens=len(x), at_cap=len(x) == cap) for x in out]


def run(net, rows, cap, f):
    while rows:
        batch = []
        n = 0
        for r in rows:
            size = len(net.prompt(r["messages"]))
            if (
                n + size > 768
                or len(batch) >= 40
                or n + size + cap * (len(batch) + 1) > 4000
            ):
                break
            batch.append(r)
            n += size
        assert batch
        for r, o in zip(
            batch, generate(net, [r["messages"] for r in batch], cap), strict=True
        ):
            print(json.dumps(dict(**r, **o)), file=f, flush=True)
        rows = rows[len(batch) :]
        print(batch[0]["kind"], len(rows), flush=True)


if __name__ == "__main__":
    import sys

    net = Engine()
    mode = sys.argv[1]
    assert mode in ["base", "tuned"]
    if mode == "tuned":
        net.attach()
    test = list(map(json.loads, open("test.jsonl")))
    calc = [r for r in test if r["kind"] == "calc"]
    plain = [
        dict(
            kind="direct",
            messages=[["user", r["messages"][0][1].removesuffix(tool) + direct]],
            value=r["value"],
            target=str(r["value"]),
        )
        for r in calc
    ]
    with open(mode + ".jsonl", "w") as f:
        for rows, cap in [
            (plain, 24),
            (calc, 24),
            ([r for r in test if r["kind"] == "revision"], 40),
            ([r for r in test if r["kind"] in ["code", "sql"]], 112),
            ([r for r in test if r["kind"] == "analysis"], 144),
        ]:
            run(net, rows, cap, f)
