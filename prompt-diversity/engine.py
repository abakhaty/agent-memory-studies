import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import atexit
import ctypes as C

import numpy as np


class Engine:
    def __init__(self):
        self.lib = L = C.CDLL("./bolt.so")
        p = C.c_void_p
        i = C.c_int
        L.decode.argtypes = [p, i, i, i, p, p]
        L.tok.argtypes = [C.c_char_p, i, p, i, i]
        self.dim = L.setup(b"bolt.gguf", int(os.environ.get("THREADS", 6)), 4096)
        if self.dim < 1:
            raise RuntimeError("could not load Bolt")
        self.V = L.vocab()
        atexit.register(L.finish)
        self.end = self.enc("<turn|>", True)
        assert len(self.end) == 1

    def enc(self, s, special=False):
        raw = s.encode()
        ids = np.empty(len(raw) + 16, dtype="i")
        n = self.lib.tok(raw, len(raw), ids.ctypes.data, len(ids), int(special))
        if n < 0:
            raise ValueError("tokenization failed")
        return ids[:n].tolist()

    def text(self, ids):
        result = []
        buf = C.create_string_buffer(4096)
        for j in ids:
            n = self.lib.piece(int(j), buf, len(buf))
            if n < 0:
                raise ValueError("piece overflow")
            result.append(buf.raw[:n])
        return b"".join(result).decode(errors="replace")

    def prompt(self, messages):
        out = [self.lib.bos()]
        for role, s in messages:
            if role not in ("user", "system", "model"):
                raise ValueError(role)
            out += (
                self.enc("<|turn>" + role + "\n", True)
                + self.enc(s.strip())
                + self.enc("<turn|>\n", True)
            )
        return out + self.enc("<|turn>model\n", True)

    def decode(self, ids, pos, start):
        x = np.asarray(ids, dtype="i")
        h = np.empty((len(x) - start, self.dim), dtype="f")
        z = np.empty((len(h), self.V), dtype="f")
        rc = self.lib.decode(
            x.ctypes.data, len(x), pos, start, h.ctypes.data, z.ctypes.data
        )
        if rc:
            raise RuntimeError(f"decode failed {rc}")
        return h, z

    def gen(self, msgs, limit=256):
        ids = self.prompt(msgs)
        if len(ids) + limit > 4096:
            raise ValueError(
                "Context too long. Shorten the prompt or reset the conversation."
            )
        self.lib.reset()
        pos = 0
        while len(ids) > 128:
            self.decode(ids[:128], pos, 127)
            ids = ids[128:]
            pos += 128
        for _ in range(limit):
            h, z = self.decode(ids, pos, len(ids) - 1)
            j = int(z[0].argmax())
            if self.lib.stop(j) or j == self.end[0]:
                return
            yield j
            pos += len(ids)
            ids = [j]

    def attach(self, scale=1.0):
        self.lib.attach.argtypes = [C.c_char_p, C.c_float]
        if self.lib.attach(b"adapter.gguf", scale):
            raise RuntimeError("LoRA load failed")
