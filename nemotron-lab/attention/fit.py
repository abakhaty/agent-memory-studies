import json
import math
import sys
import time
from pathlib import Path

import gguf
import numpy as np
import torch as t
import torch.nn.functional as F

t.manual_seed(142)
t.set_num_threads(6)
w = {
    p.stem: t.from_numpy(np.load(p))
    for p in Path("frozen").glob("*.npy")
    if p.stem != "token_embd"
}
rank = 16
A = t.nn.Parameter(t.empty(rank, 4096))
t.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
B = t.nn.Parameter(t.zeros(1536, rank))


def norm(x, name):
    return x * t.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w[name]


def gelu(x):
    return F.gelu(x, approximate="tanh")


def hidden(x, res, pe):
    u = F.linear(x, w["attn_output"]) + F.linear(F.linear(x, A), B)
    att = res + norm(u, "post_attention_norm")
    f = norm(att, "ffn_norm")
    mid = att + norm(
        F.linear(
            gelu(F.linear(f, w["ffn_gate"])) * F.linear(f, w["ffn_up"]), w["ffn_down"]
        ),
        "post_ffw_norm",
    )
    late = mid + norm(
        F.linear(gelu(F.linear(mid, w["inp_gate"])) * pe, w["proj"]), "post_norm"
    )
    return norm(late * w["layer_output_scale"], "output_norm")


def export():
    g = gguf.GGUFWriter("adapter.gguf", "gemma4")
    g.add_type(gguf.GGUFType.ADAPTER)
    g.add_string("adapter.type", "lora")
    g.add_float32("adapter.lora.alpha", float(rank))
    for name, p in [("a", A), ("b", B)]:
        g.add_tensor(
            "blk.34.attn_output.weight.lora_" + name, p.detach().numpy().copy()
        )
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()


def read(split):
    files = sorted((Path("activations") / split).glob("*.npz"))
    return {
        key: t.from_numpy(np.concatenate([np.load(f)[key] for f in files]))
        for key in ["x", "res", "pe", "y", "top", "h", "lengths"]
    }


def predict(d, idx):
    return hidden(*(d[k][idx] for k in ["x", "res", "pe"]))


d = read("train")
with t.no_grad():
    sim = F.cosine_similarity(predict(d, slice(0, 512)), d["h"][:512]).mean().item()
    print("cosine", sim, flush=True)
    assert sim > 0.99
if "--check" in sys.argv:
    sys.exit()
v = read("valid")
assert len(d["lengths"]) == 480 and len(v["lengths"]) == 56
table = np.load("frozen/token_embd.npy", mmap_mode="r")
vocab = t.unique(
    t.cat(
        [
            d["y"],
            d["top"].long(),
            v["y"],
            v["top"].long(),
            t.randint(len(table), (2048,)),
        ]
    )
)
head = t.from_numpy(table[vocab.numpy()])
for s in [v, d]:
    s["label"] = t.searchsorted(vocab, s["y"])
opt = t.optim.AdamW([A, B], lr=0.0007)


def epoch(s, train):
    n = len(s["y"])
    total = hits = 0
    for idx in (t.randperm(n) if train else t.arange(n)).split(256):
        logits = 30 * t.tanh(F.linear(predict(s, idx), head) / 30)
        loss = F.cross_entropy(logits, s["label"][idx])
        if train:
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_([A, B], 1.0)
            opt.step()
        total += loss.item() * len(idx)
        hits += (logits.argmax(1) == s["label"][idx]).sum().item()
    return {"loss": total / n, "accuracy": hits / n}


stats = dict(
    train_tokens=len(d["y"]),
    validation_tokens=len(v["y"]),
    vocabulary=len(vocab),
    cosine=sim,
    epochs=[],
)
best = float("inf")
start = time.time()
for e in range(4):
    tr = epoch(d, True) if e else None
    with t.no_grad():
        val = epoch(v, False)
    stats["epochs"].append(dict(epoch=e, training=tr, validation=val))
    print(stats["epochs"][-1], int(time.time() - start), flush=True)
    if e and val["loss"] < best:
        best = val["loss"]
        stats["chosen"] = e
        export()
    Path("fit.json").write_text(json.dumps(stats, indent=2) + "\n")
