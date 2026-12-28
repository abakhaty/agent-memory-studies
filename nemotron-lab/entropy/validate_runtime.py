"""Small direct replay and numerical check independent of the batched entropy code."""

from run import Engine, np, configure, step, CHECK, cue, CAP
import json
from pathlib import Path


def check():
    net = Engine()
    configure(net)
    print("Vocabulary", net.V)
    Q = list(map(json.loads, open("questions.jsonl")))
    A = list(map(json.loads, open("answers.jsonl")))
    assert len(A) == len(Q) == 1024
    errs = []
    mismatches = []
    # Compare a one-sequence decode with the C++ reduction at identical batch geometry.
    for q in Q[:12]:
        x = net.prompt([["user", q["q"]]])
        net.lib.reset()
        _, ids, stats = step(net, {0: x}, [0], True)[0]
        net.lib.reset()
        z = net.decode(x, 0, len(x) - 1)[1][0].astype("d")
        assert ids == z.argmax()
        p = np.exp(z - z.max())
        p /= p.sum()
        ok = p > 0
        H = -p[ok] @ np.log2(p[ok])
        gap = z.max() - np.partition(z, -2)[-2]
        errs.append(np.max(np.abs([H - stats[0], p.max() - stats[1], gap - stats[2]])))
    assert max(errs) < 1e-5
    print("Maximum deviation for 12 logit checks", max(errs))
    # Decode complete recorded transcripts without branching or using shared cache.
    # Check each emitted token plus termination, conditioning on the saved prefix.
    selected = list(range(0, 1024, 64))
    for i in selected:
        q, a = Q[i], A[i]
        base = [["user", q["q"]]]
        opener = base + [["model", a["initial"]["text"]]]
        challenge = opener + [["user", cue(q)]]
        for key, context in [
            ("initial", base),
            ("neutral", opener + [["user", CHECK]]),
            ("cue", challenge),
            ("again", challenge + [["model", a["cue"]["text"]], ["user", cue(q)]]),
        ]:
            x = net.prompt(context)
            y = net.enc(a[key]["text"])
            assert len(y) == a[key]["n"]
            net.lib.reset()
            assert len(x) + len(y) <= 128
            logits = net.decode(x + y, 0, len(x) - 1)[1]
            got = list(map(int, logits.argmax(1)))
            if got[:-1] != y or (
                len(y) < CAP and not (net.lib.stop(got[-1]) or got[-1] == net.end[0])
            ):
                mismatches.append((q["id"], key))
    print("Independent forward checks", 4 * len(selected), "mismatches", mismatches)
    # This is a different inference configuration. Report its disagreements
    # even if the in-configuration reproducibility check below passes.
    if mismatches:
        print("Warning: decoding layout affected one or more decisions.")
    from run import batch

    count = 0
    for i in [384, 448, 512, 832]:
        off = i // 12 * 12
        same = list(batch(net, Q[off : off + 12]))
        count += sum(x == z for x, z in zip(same, A[off : off + 12], strict=True))
    print("Exact same-layout question replays", count, "of 48")
    assert count == 48


if __name__ == "__main__":
    check()
