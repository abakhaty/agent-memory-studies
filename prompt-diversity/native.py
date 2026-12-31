"""Confirm stored replays with full-model GGUF adapters, at both diversity extremes."""

import copy, csv
from extract import Engine, C, inputs, batch, Path, time, np
import gguf
from fit import path, training_bank, basis
from score import params, attach_cache
from design import SEEDS, grid, schedule


def export(file, F, A, B):
    left = np.ascontiguousarray((F @ A).T)
    right = np.ascontiguousarray(B.T)
    if len(left) < 8:
        left = np.pad(left, ((0, 8 - len(left)), (0, 0)))
        right = np.pad(right, ((0, 0), (0, 8 - right.shape[1])))
    g = gguf.GGUFWriter(str(file), "gemma4")
    g.add_type(gguf.GGUFType.ADAPTER)
    g.add_string("adapter.type", "lora")
    g.add_float32("adapter.lora.alpha", 8.0)
    for label, weight in (("a", left), ("b", right)):
        g.add_tensor("blk.34.ffn_down.weight.lora_" + label, weight)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()


def validate():
    seed = SEEDS[0]
    w = schedule(seed)
    net = Engine()
    lib = net.lib
    lib.use_file.argtypes = [C.c_char_p]
    cols, keys, _, rows = inputs(net)
    lookup = {k: i for i, k in enumerate(keys)}
    b = training_bank()
    out = Path("validation")
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    records = []
    for day in (1, 30):
        d = day - 1
        ids = [
            lookup[r, 16 + 10 * p + w.form[d, r], -1]
            for p in range(2)
            for r in range(16)
        ]
        inputs_day = [rows[i] for i in ids]
        assert lib.use_file(b"") == 0
        # Recapture the same batch to isolate batch-composition effects.
        rb = copy.copy(b)
        for name, val in batch(net, inputs_day, cols, b.key.shape[1]).items():
            setattr(rb, name, val)
        attach_cache(rb)
        for size in (1, 16):
            F, _ = basis(b, grid(seed, size))
            with np.load(path(seed, size)) as f:
                state = dict(f)
            for name in ("lora", "direct"):
                A, B = params(state, name, d)
                destination = out / f"{name}-{size}-{day}.gguf"
                export(destination, F, A, B)
                assert lib.use_file(str(destination).encode()) == 0
                native = batch(net, inputs_day, cols, 0, False)["z"]
                replay = rb.anchor + rb.forward(
                    np.arange(len(ids)), ((rb.key @ F) @ A) @ B
                )
                for j, idx in enumerate(ids):
                    records.append(
                        [day, name, size, j // 16, j % 16, idx, *native[j], *replay[j]]
                    )
                print(
                    day,
                    name,
                    size,
                    int(np.sum(native[:, :4].argmax(1) == replay.argmax(1))),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    with open("validation/native.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "day",
                "method",
                "size",
                "panel",
                "project",
                "index",
                "n0",
                "n1",
                "n2",
                "n3",
                "best_other",
                "r0",
                "r1",
                "r2",
                "r3",
            ]
        )
        wr.writerows(records)


if __name__ == "__main__":
    validate()
