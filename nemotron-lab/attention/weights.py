from pathlib import Path

import numpy as np
from gguf import GGUFReader, quants

p = Path("frozen")
p.mkdir(exist_ok=True)
r = GGUFReader("bolt.gguf")
for t in r.tensors:
    if t.name in ("output_norm.weight", "token_embd.weight") or t.name.startswith(
        "blk.34."
    ):
        name = t.name.replace("blk.34.", "").split(".")[0]
        if name in (
            "attn_k",
            "attn_q",
            "attn_v",
            "attn_q_norm",
            "attn_k_norm",
            "attn_norm",
        ):
            continue
        print(name, t.shape, flush=True)
        dest = np.lib.format.open_memmap(
            p / (name + ".npy"),
            mode="w+",
            dtype="f",
            shape=tuple(map(int, t.shape[::-1])),
        )
        for i in range(0, len(dest), 1024):
            dest[i : i + 1024] = quants.dequantize(t.data[i : i + 1024], t.tensor_type)
        del dest
