"""Check the fit and rescore all edited arms using unique keys and a separate solve."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from design import SEEDS, LEVELS, templates
from fit import path, training_bank, train
from score import Bolt, attach_cache


def repeat_fit():
    b = training_bank()
    worst = 0.0
    for k in LEVELS:
        fitted = train(b, SEEDS[0], k)
        with np.load(path(SEEDS[0], k)) as f:
            for name in ("a", "b", "direct", "V"):
                error = float(np.max(np.abs(f[name] - fitted[name])))
                worst = max(error, worst)
                assert np.allclose(f[name], fitted[name], atol=1e-5, rtol=1e-4)
        print("repeat", k, worst, flush=True)
    Path("refit.json").write_text(
        json.dumps({"history": SEEDS[0], "grids": len(LEVELS), "max_abs": worst}) + "\n"
    )


def again(s):
    with np.load(f"pred/{s}.npz") as f:
        predictions = dict(f)
    total = changed = 0
    treatment = np.zeros((2, 5, 3), int)
    for ki, k in enumerate(LEVELS):
        select = np.concatenate(
            [np.arange(t * 16, t * 16 + 16) for t in templates(s, k)]
        )
        # QR right inverse on unique keys. Collapse all replicas then predict.
        q, r = np.linalg.qr(b.key[select].astype("d").T, mode="reduced")
        keep = predictions["ix"]
        use = np.concatenate((keep, np.broadcast_to(select[:16], (1, 30, 16))))
        ids, inv = np.unique(use, return_inverse=True)
        P = np.linalg.solve(r, (b.key[ids] @ q).T).T.astype("f")
        P = P[inv.ravel()].reshape(3, 30, 16, k * 16)
        with np.load(path(s, k)) as f:
            saved = dict(f)
        for ai, name in enumerate(("lora", "direct")):
            left = saved["a" if ai == 0 else "direct"]
            left = left.reshape(30, 16 // k, k * 16, -1).mean(1)
            right = (
                saved["b"] if ai == 0 else np.broadcast_to(saved["V"], (30, 3, 1536))
            )
            change = (P.transpose(1, 0, 2, 3).reshape(30, 48, k * 16) @ left) @ right
            ix = use.transpose(1, 0, 2).reshape(-1)
            step = change.reshape(len(ix), -1)
            logits = b.anchor[ix] + np.vstack(
                [
                    b.forward(ix[t : t + 120], step[t : t + 120])
                    for t in range(0, len(ix), 120)
                ]
            )
            alt = logits.argmax(-1).reshape(30, 3, 16).transpose(1, 0, 2)
            expected = predictions[f"{name}{k}_logits"].argmax(-1)
            treatment[ai, ki] = (alt != expected).sum(axis=(1, 2))
            changed += int((alt != expected).sum())
            total += alt.size
    return total, changed, treatment


if __name__ == "__main__":
    if "--fit" in sys.argv:
        repeat_fit()
    else:
        b = attach_cache(Bolt())
        with get_context("fork").Pool(int(os.environ.get("WORKERS", 3))) as pool:
            results = pool.map(again, SEEDS)
        total = sum(a[0] for a in results)
        diffs = sum(a[1] for a in results)
        out = dict(
            n=total,
            disagreements=diffs,
            by_method_size_panel=sum(a[2] for a in results).tolist(),
        )
        print(out)
        assert total == 460800 and diffs / total < 0.001
        Path("rescore.json").write_text(json.dumps(out, indent=2) + "\n")
