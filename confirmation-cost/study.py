"""Run python3 study.py > results.csv with CPython 3.12. No dependencies."""
import csv
import sys
from itertools import product

POLICIES = ("keep", "latest", "confirm_both", "confirm_entry")


def predict(feedback):
    previous = committed = override = 0
    for bit in feedback:
        yield 0, previous, committed, override
        if bit == previous:
            committed = bit
        override = previous & bit
        previous = bit


def evaluate(n, starts, duration, tenths):
    # Starts are zero-based. Average equally over all specified starts.
    total = [[0] * 4 for _ in POLICIES]
    mass = 0
    for start in starts:
        stop = n if duration == "ongoing" else start + duration
        assert 0 <= start <= stop <= n
        truth = tuple(int(start <= t < stop) for t in range(n))
        for noise in product((0, 1), repeat=n):
            k = sum(noise)
            weight = tenths**k * (10 - tenths)**(n - k)
            mass += weight
            if not weight:
                continue
            signals = tuple(y ^ e for y, e in zip(truth, noise))
            switched = [False] * len(POLICIES)
            for t, choices in enumerate(predict(signals)):
                phase = 0 if t < start else 1 if t < stop else 2
                for i, a in enumerate(choices):
                    switched[i] |= bool(a)
                    if a != truth[t]:
                        total[i][phase] += weight
            for i, seen in enumerate(switched):
                total[i][3] += weight * seen
    assert mass == len(starts) * 10**n
    return [(*[x / mass for x in row[:3]], sum(row[:3]) / mass, row[3] / mass)
            for row in total]


def checks():
    # The first action after a shared prefix cannot depend on the next signal.
    for prefix in product((0, 1), repeat=5):
        assert list(predict(prefix + (0,))) == list(predict(prefix + (1,)))
    # Fixed onset, ten steps, independent control from the initial pilot.
    for d, expected in [(0, (0, .9, .153013841)), (1, (1, 2.5, 1.457225449)),
                        (3, (3, 2.5, 4.113185449)), (8, (8, 1.7, 2.286887271))]:
        assert tuple(r[3] for r in evaluate(10, [2], d, 1)[:3]) == expected
    assert [r[3] for r in evaluate(12, [2, 3, 4], 3, 0)] == [3, 2, 4, 3]


if __name__ == "__main__":
    checks()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["noise", "duration", "policy", "before", "during", "after",
                  "errors", "p_ever_predict_one"])
    for p in (0, 1, 2):
        for d in (0, 1, 2, 3, 5, "ongoing"):
            rows = evaluate(12, [2, 3, 4], d, p)
            for policy, row in zip(POLICIES, rows):
                out.writerow([p / 10, d, policy, *row])
