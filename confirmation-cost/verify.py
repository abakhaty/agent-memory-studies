"""Independent probability recursion for results.csv, without path enumeration."""
import csv
from collections import defaultdict

def score(policy, start, length, p):
    states = {("", 0, False): 1.0}
    losses = [0., 0., 0.]
    for t in range(1, 13):
        phase = 0 if t < start else 1 if t < start + length else 2
        truth = int(phase == 1)
        new = defaultdict(float)
        for (history, action, seen), mass in states.items():
            if action != truth:
                losses[phase] += mass
            for signal in [0, 1]:
                tail = (history + str(signal))[-2:]
                future = {"keep": 0, "latest": signal, "confirm_entry": int(tail == "11"),
                          "confirm_both": {"00": 0, "11": 1}.get(tail, action)}[policy]
                new[tail, future, seen or bool(action)] += mass * (1-p if signal == truth else p)
        states = new
    return losses + [sum(losses), sum(v for k,v in states.items() if k[2])]

with open("results.csv", newline="") as f:
    rows = list(csv.reader(f))[1:]
assert len(rows) == len({tuple(row[:3]) for row in rows}) == 72
for rate, duration, policy, *values in rows:
    length = 12 if duration == "ongoing" else int(duration)
    runs = [score(policy, start, length, float(rate)) for start in (3,4,5)]
    for column, reported in zip(zip(*runs), values, strict=True):
        assert abs(sum(column)/3 - float(reported)) < 1e-12
print("Verified 72 rows.")
