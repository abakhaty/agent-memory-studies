"""Equal-size low-rank updates. Train only on the 256 short training strings."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import time
import numpy as np
from multiprocessing import get_context
from design import SEEDS, LEVELS, grid, targets
from tail import Bolt


def basis(b, ix):
    # D averages across replicas. KK' is zero on the replica-contrast subspace.
    # Adding c(I-D) makes a full-size solve well-defined without shrinking a
    # supported direction. For all grids K @ F == D up to roundoff.
    K = b.key[ix].astype("d")
    matches = ix[:, None] == ix[None, :]
    D = matches / matches.sum(1, keepdims=True)
    G = K @ K.T
    F = np.linalg.solve(G + np.mean(np.diag(G)) * (np.eye(len(ix)) - D), K).T
    F = F.astype("f")
    assert np.max(np.abs(K @ F - D)) < 2e-5
    return F, D.astype("f")


def response(b, ix):
    U = np.linalg.qr(np.eye(4)[:, :3] - 0.25)[0].astype("f")
    V = np.linalg.qr((b.token_embd * b.output_norm * b.post_ffw_norm).T @ U)[0].T.copy()
    R = np.stack(
        [(b.forward(ix, v * 0.5) - b.forward(ix, -v * 0.5)) @ U for v in V], axis=1
    )
    rhs = 6 * U[None, :, :] - (b.z[ix, :4] @ U)[:, None, :]
    return (rhs @ np.linalg.pinv(R, rcond=0.001)).astype("f"), V


def train(b, seed, size):
    ix = grid(seed, size)
    assert np.max(ix) < 256 and len(ix) == 256 and (b.lens[ix] == 7).all()
    y = targets(seed)
    assert y.shape == (30, 16)
    t0 = time.process_time()
    F, D = basis(b, ix)
    t1 = time.process_time()
    table, V = response(b, ix)
    direct = table[np.arange(256)[None, :], np.tile(y, (1, 16))]
    t2 = time.process_time()
    rng = np.random.default_rng(seed + 50000)
    # Identical starting coefficients across slots for the same project.
    T = np.tile(rng.normal(0, 0.18, (16, 8)).astype("f"), (16, 1))
    B = np.zeros((8, 1536), "f")
    ah, bh = [], []
    for night, labels in enumerate(y):
        Y = 0.99 * np.eye(4, dtype="f")[np.tile(labels, 16)] + 0.0025
        m, v = ([np.zeros_like(a) for a in (T, B)] for _ in range(2))
        for step in range(1, (24 if night == 0 else 8) + 1):
            A = D @ T
            delta = A @ B
            _, g = b.forward(ix, delta, Y)
            g += 0.008 * delta / len(ix)
            grads = (D.T @ (g @ B.T), A.T @ g)
            for j, (w, d, rate) in enumerate(zip((T, B), grads, (0.055, 0.0025))):
                m[j] = 0.9 * m[j] + 0.1 * d
                v[j] = 0.999 * v[j] + 0.001 * d * d
                w -= (
                    rate
                    / (1 - 0.9**step)
                    * m[j]
                    / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                )
        ah.append(T.copy())
        bh.append(B.copy())
    assert np.isfinite(ah).all() and np.isfinite(bh).all() and np.isfinite(direct).all()
    return dict(
        a=np.stack(ah),
        b=np.stack(bh),
        direct=direct,
        V=V,
        times=np.array([t1 - t0, t2 - t1, time.process_time() - t2]),
    )


def training_bank():
    b = Bolt(256)
    b.tr = np.arange(256)
    b.anchor = b.z[:, :4] - b.forward(np.arange(len(b.z)))
    return b


def path(seed, size):
    return Path("fits") / f"{seed}-{size:02}.npz"


def fit(key):
    seed, size = key
    data = train(bank, seed, size)
    name = path(seed, size)
    part = name.with_suffix(".new.npz")
    np.savez(part, **data)
    part.replace(name)
    return seed, size, data["times"].round(3)


if __name__ == "__main__":
    Path("fits").mkdir(exist_ok=True)
    t = time.monotonic()
    bank = training_bank()
    jobs = [(s, k) for s in SEEDS for k in (1, 16, 4, 2, 8) if not path(s, k).exists()]
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 3))) as pool:
        for row in pool.imap_unordered(fit, jobs):
            print(*row, round(time.monotonic() - t, 1), flush=True)
