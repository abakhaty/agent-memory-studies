"""Re-evaluate Bolt block 34 after adding K @ A @ B to its FFN down projection."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from pathlib import Path
from prompts import prompts


def norm(x, scale):
    r = 1 / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6)
    return (x * r) * scale, r


def normback(g, x, r, scale):
    g = g * scale
    return (g - x * ((x * g).mean(axis=1, keepdims=True) * r * r)) * r


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def probs(x):
    a = np.exp(x - x.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


class Bolt:
    def __init__(self, n=None):
        for k, v in np.load("tail.npz").items():
            setattr(self, k, v)
        fs = sorted(Path("cache").glob("[0-9]*.npz"))
        rows = []
        for f in fs:
            with np.load(f) as f0:
                rows.append(dict(f0))
            if n and sum(len(z["idx"]) for z in rows) >= n:
                break
        self.secs = sum(float(x["secs"]) for x in rows)
        self.tokens = sum(int(x["nt"]) for x in rows)
        for k in ["idx", "res", "base", "pe", "key", "h", "z", "lens", "other"]:
            setattr(self, k, np.concatenate([x[k] for x in rows]))
        self.lookup = {tuple(k): i for i, k in enumerate(self.idx)}
        ss = list(prompts())
        assert [tuple(r) for r in self.idx] == [x[0] for x in ss[: len(self.idx)]]
        assert n or len(self.lookup) == len(ss)
        self.tr = np.arange(256)

    def forward(self, ix, delta=None, Y=None, hidden=False):
        # Native pre-norm output of blk.34.ffn_down, plus a float adapter.
        base = self.base[ix] if delta is None else self.base[ix] + delta
        a, r0 = norm(base, self.post_ffw_norm)
        m = self.res[ix] + a
        q = m @ self.inp_gate.T
        t = np.tanh(0.7978845608 * q * (1 + 0.044715 * q * q))
        gate = 0.5 * q * (1 + t)
        y = (gate * self.pe[ix]) @ self.proj.T
        p, r1 = norm(y, self.post_norm)
        f = (m + p) * self.layer_output_scale
        h, r2 = norm(f, self.output_norm)
        z = 30 * np.tanh((h @ self.token_embd.T) / 30)
        if hidden:
            return z, h
        if Y is None:
            return z
        P = probs(z + self.anchor[ix] if hasattr(self, "anchor") else z)
        g = ((P - Y) * (1 - (z / 30) ** 2) / len(ix)) @ self.token_embd
        g = normback(g, f, r2, self.output_norm) * self.layer_output_scale
        gy = normback(g, y, r1, self.post_norm)
        gg = (gy @ self.proj) * self.pe[ix]
        gq = gg * (
            0.5 * (1 + t)
            + 0.5 * q * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * q * q)
        )
        return z, normback(g + gq @ self.inp_gate, base, r0, self.post_ffw_norm)

    def check(self):
        ix = np.arange(len(self.idx))
        z, h = self.forward(ix, hidden=True)
        cos = (h * self.h).sum(1) / (
            np.linalg.norm(h, axis=1) * np.linalg.norm(self.h, axis=1)
        )
        print(
            len(ix),
            self.tokens,
            self.secs,
            "native vs float tail, cos",
            cos.mean(),
            cos.min(),
            "logit MAE",
            abs(z - self.z[:, :4]).mean(),
            "restricted match",
            np.mean(z.argmax(1) == self.z[:, :4].argmax(1)),
        )
        ix = self.tr[:8]
        Y = np.eye(4, dtype=float)[np.arange(8) % 4]
        rng = np.random.default_rng(134)
        t = rng.normal(0, 0.02, (8, 1536))
        z, g = self.forward(ix, t, Y)
        v = rng.normal(size=t.shape)
        e = 1e-5

        def obj(d):
            return -np.sum(Y * np.log(probs(self.forward(ix, d)))) / 8

        fd = (obj(t + v * e) - obj(t - v * e)) / (2 * e)
        print("directional derivative", fd, "analytic", (v * g).sum())
        assert (
            np.allclose(fd, (v * g).sum(), rtol=1e-5, atol=1e-6) and cos.mean() > 0.999
        )


if __name__ == "__main__":
    b = Bolt(256)
    b.check()
    print(b.z[:4, :4])
    print(b.forward(b.tr[:4]))
