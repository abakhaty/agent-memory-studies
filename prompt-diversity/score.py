"""Score both panels and a familiar-question rewrite, only after training."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from pathlib import Path
from multiprocessing import get_context
from fit import path, basis, Bolt
from design import SEEDS, LEVELS, grid, schedule, targets


def attach_cache(b):
    b.anchor = b.z[:, :4] - np.concatenate(
        [b.forward(ix) for ix in np.array_split(np.arange(len(b.z)), 25)]
    )
    return b


def queries(b, seed):
    w = schedule(seed)
    y = targets(seed)
    x = 16 + np.stack((w.form, w.form + 10))
    ix = np.empty(x.shape, dtype=int)
    records = np.empty_like(ix)
    for panel, d, r in np.ndindex(ix.shape):
        t = x[panel, d, r]
        ix[panel, d, r] = b.lookup[r, t, -1]
        records[panel, d, r] = b.lookup[r, t, y[d, r]]
    return ix, records


def params(state, name, day):
    if name == "lora":
        return state["a"][day], state["b"][day]
    return state["direct"][day], state["V"]


def edited(b, seed, level, ix, state):
    tr = grid(seed, level)
    F, _ = basis(b, tr)
    # The rewrite uses only a parsed project name and the first training form.
    # It carries no city token. The same rewritten input serves both panels.
    use = np.concatenate((ix, np.broadcast_to(tr[:16], (1, 30, 16))))
    ids, inv = np.unique(use, return_inverse=True)
    P = (b.key[ids] @ F)[inv.ravel()].reshape((*use.shape, 256))
    results = {}
    for name in ("lora", "direct"):
        z = np.empty((*use.shape, 4), "f")
        for d in range(30):
            A, B = params(state, name, d)
            q = use[:, d].ravel()
            delta = (P[:, d].reshape(-1, 256) @ A) @ B
            z[:, d] = (b.anchor[q] + b.forward(q, delta)).reshape(3, 16, 4)
        assert np.isfinite(z).all()
        results[name] = z
    return results


def predict(b, seed):
    y = targets(seed)
    ix, records = queries(b, seed)
    out = {
        "file": b.z[records, :4].argmax(-1),
        "base": b.z[ix, :4].argmax(-1),
        "lookup": np.broadcast_to(y, ix.shape),
        "ix": ix,
        "records": records,
    }
    for level in LEVELS:
        with np.load(path(seed, level)) as f:
            result = edited(b, seed, level, ix, dict(f))
        for key, z in result.items():
            out[f"{key}{level}"] = z[:2].argmax(-1)
            out[f"{key}{level}_rewrite"] = np.broadcast_to(z[2].argmax(-1), ix.shape)
            out[f"{key}{level}_logits"] = z
    return out


def run(seed):
    result = predict(bank, seed)
    # "file" is an arm name and also a reserved argument of np.savez.
    from zipfile import ZipFile

    with ZipFile(f"pred/{seed}.npz", "w") as archive:
        for key, values in result.items():
            with archive.open(key + ".npy", "w") as handle:
                np.save(handle, values, allow_pickle=False)
    return seed


if __name__ == "__main__":
    Path("pred").mkdir(exist_ok=True)
    bank = attach_cache(Bolt())
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 3))) as pool:
        for k in pool.imap_unordered(run, SEEDS):
            print("scored", k, flush=True)
