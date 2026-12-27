import os

os.environ["CAPTURE"] = "1"
import json
import time
from pathlib import Path

from engine import C, Engine, np


def capture(net, rows):
    L = net.lib
    p = C.c_void_p
    i = C.c_int
    L.streams.argtypes = [i, p, p, p, p, i, p, p, p, p]
    L.copy_features.argtypes = [i, i, p]
    net.lib.reset()
    ids = []
    pos = []
    seq = []
    emit = []
    ys = []
    lens = []
    for j, (x, r) in enumerate(rows):
        t = x + r[:-1]
        ids.extend(t)
        pos.extend(range(len(t)))
        seq.extend([j] * len(t))
        emit.extend([0] * (len(x) - 1) + [1] * len(r))
        ys.extend(r)
        lens.append(len(r))
    n = len(ys)
    assert len(ids) <= 768 and len(rows) <= 48
    arr = [np.array(t, dtype="i") for t in (ids, pos, seq, emit)]
    h = np.empty((n, 1536), "f")
    z = np.empty((n, 1), "f")
    other = np.empty(n, "i")
    rc = L.streams(
        len(ids),
        *[a.ctypes.data for a in arr],
        0,
        None,
        h.ctypes.data,
        z.ctypes.data,
        other.ctypes.data,
    )
    if rc:
        raise RuntimeError(rc)
    result = dict(h=h, top=other, y=np.array(ys), lengths=np.array(lens))
    for k, (name, dim) in enumerate([("res", 1536), ("x", 4096), ("pe", 256)]):
        a = np.empty((n, dim), "f")
        if L.copy_features(k, a.size, a.ctypes.data):
            raise ValueError((name, a.shape))
        result[name] = a
    return result


if __name__ == "__main__":
    net = Engine()
    t0 = time.time()
    for split in ["train", "valid"]:
        dest = Path("activations") / split
        dest.mkdir(exist_ok=True, parents=True)
        rows = [
            (net.prompt(r["messages"]), net.enc(r["target"]) + net.end)
            for r in map(json.loads, open(split + ".jsonl"))
        ]
        i = 0
        while i < len(rows):
            j = i
            n = 0
            while (
                j < len(rows) and j < i + 48 and n + sum(map(len, rows[j])) - 1 <= 768
            ):
                n += sum(map(len, rows[j])) - 1
                j += 1
            assert j > i
            f = dest / f"{i:05d}.npz"
            if not f.exists():
                data = capture(net, rows[i:j])
                assert np.isfinite(data["x"]).all()
                np.savez("activations/current.npz", **data)
                Path("activations/current.npz").replace(f)
            i = j
            print(split, i, int(time.time() - t0), flush=True)
