"""Run unmodified Bolt on every prompt and retain the sufficient tensors for last-block interventions."""

import os, sys

os.environ["CAPTURE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import time
from engine import Engine, C, np
from prompts import CITIES, prompts

sys.path.insert(0, "llama.cpp-b13705/gguf-py")
from gguf import GGUFReader, quants


def weights(cols):
    r = GGUFReader("bolt.gguf")
    w = {}
    for t in r.tensors:
        if t.name.startswith("blk.34.") or t.name in (
            "output_norm.weight",
            "token_embd.weight",
        ):
            key = t.name.replace("blk.34.", "").split(".")[0]
            print(t.name, t.shape, t.tensor_type, flush=True)
            if key == "ffn_down":
                w["size"] = int(t.shape[0])
            if key in (
                "post_ffw_norm",
                "inp_gate",
                "proj",
                "post_norm",
                "layer_output_scale",
                "output_norm",
                "token_embd",
            ):
                x = t.data[cols] if key == "token_embd" else t.data
                w[key] = quants.dequantize(x, t.tensor_type).copy()
    return w


def batch(net, rows, cols, size, copy=True):
    L = net.lib
    p, i = C.c_void_p, C.c_int
    L.streams.argtypes = [i, p, p, p, p, i, p, p, p, p]
    L.copy_features.argtypes = [i, i, p]
    L.reset()
    ids = []
    pos = []
    seq = []
    emit = []
    for j, s in enumerate(rows):
        ids.extend(s)
        pos.extend(range(len(s)))
        seq.extend([j] * len(s))
        emit.extend([0] * (len(s) - 1) + [1])
    n = len(rows)
    assert len(ids) <= 768 and n <= 48
    arr = [np.array(s, dtype="i") for s in (ids, pos, seq, emit)]
    h = np.empty((n, 1536), "f")
    z = np.empty((n, len(cols) + 1), "f")
    other = np.empty(n, "i")
    rc = L.streams(
        len(ids),
        *[a.ctypes.data for a in arr],
        len(cols),
        cols.ctypes.data,
        h.ctypes.data,
        z.ctypes.data,
        other.ctypes.data,
    )
    assert rc == 0, rc
    res = dict(h=h, z=z, other=other)
    if copy:
        for k, (key, dim) in enumerate(
            [("res", 1536), ("key", size), ("base", 1536), ("pe", 256)]
        ):
            a = np.empty((n, dim), "f")
            rc = L.copy_features(k, a.size, a.ctypes.data)
            assert rc == 0, (k, key, rc, a.shape)
            assert np.isfinite(a).all()
            res[key] = a
    return res


def inputs(net):
    toks = [net.enc(" " + city) for city in CITIES]
    print(CITIES, toks, net.V, net.dim, flush=True)
    assert all(len(t) == 1 for t in toks) and net.dim == 1536
    cols = np.array(toks, dtype="i").ravel()
    prompts_list = list(prompts())
    keys = [k for k, q in prompts_list]
    texts = [q for k, q in prompts_list]
    rows = [[net.lib.bos()] + net.enc(s) for s in texts]
    assert len(set(map(tuple, rows))) == len(rows)
    assert set(map(len, rows[:256])) == {7}
    assert set(map(len, rows[1056::5])) == {7}
    return cols, keys, texts, rows


if __name__ == "__main__":
    start = time.perf_counter()
    net = Engine()
    cols, keys, texts, rows = inputs(net)
    w = weights(cols)
    np.savez("tail.npz", cols=cols, **w)
    print("ready", len(rows), sum(map(len, rows)), w["size"], flush=True)
    out = Path("cache")
    out.mkdir(exist_ok=True)
    i = 0
    idx = 0
    total = 0
    timing = []
    while i < len(rows):
        j = i
        nt = 0
        while (
            j < min(i + 48, 1056 if i < 1056 else len(rows))
            and nt + len(rows[j]) <= 768
        ):
            nt += len(rows[j])
            j += 1
        p = out / f"{i:04d}.npz"
        if not p.exists():
            t = time.perf_counter()
            d = batch(net, rows[i:j], cols, w["size"])
            secs = time.perf_counter() - t
            np.savez(
                out / "part.npz",
                **d,
                idx=np.array(keys[i:j]),
                secs=secs,
                nt=nt,
                lens=list(map(len, rows[i:j])),
            )
            (out / "part.npz").replace(p)
            total += nt
            print(
                i,
                j,
                nt,
                round(secs, 3),
                round(total / (time.perf_counter() - start), 1),
                flush=True,
            )
        i = j
        idx += 1
        if "--smoke" in sys.argv:
            break
    print("done", idx, round(time.perf_counter() - start, 2))
