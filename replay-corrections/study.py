"""Offline contextual bandit with a change to the reward rule. Standard library only."""
import random
from statistics import mean, stdev
from math import sqrt

N = 512
ARMS = ("frozen", "fresh", "all", "skip_changed", "skip_random", "rescore")


def history(seed, balanced):
    rng = random.Random(seed)
    # 0 = forward, 1 = reverse. Eight queues switch.
    old = [0] * 16 + [1] * 16
    rng.shuffle(old)
    changed = set(rng.sample([i for i in range(32) if old[i] == 0], 8))
    if balanced:
        changed = {i for a in (0, 1)
                   for i in rng.sample([k for k in range(32) if old[k] == a], 4)}
    current = [1 - a if i in changed else a for i, a in enumerate(old)]

    def log(ids, repeats, key):
        rows = []
        for i in ids:
            for _ in range(repeats):
                a = rng.randrange(2)
                rows.append((i, a, int(a == key[i])))
        rng.shuffle(rows)
        return rows

    archive = log(range(32), 16, old)
    fresh = log(sorted(changed), 8, current)
    # Sample four old outcomes per queue without replacement.
    replay = [row for i in range(32) for row in
              rng.sample([r for r in archive if r[0] == i], 4)]
    drop = set(rng.sample(range(32), 8))
    events = [(True, r) for r in fresh] + [(False, r) for r in replay]
    rng.shuffle(events)
    return archive, events, current, changed, drop


def update(weights, row, share):
    local, bias = weights
    i, a, reward = row
    error = reward - (local[i][a] + bias[a])
    local[i][a] += 0.25 * error
    bias[a] += share * error


def trial(seed, share, balanced):
    archive, events, current, changed, drop = history(seed, balanced)
    start = ([[0., 0.] for _ in current], [0., 0.])
    for row in archive:
        update(start, row, share)
    scores = {}
    for arm in ARMS:
        local, bias = weights = ([v[:] for v in start[0]], start[1][:])
        count = 0
        for new, row in events:
            if arm == "frozen":
                break
            i, a, r = row
            if not new:
                if arm == "fresh" or (arm == "skip_changed" and i in changed):
                    continue
                if arm == "skip_random" and i in drop:
                    continue
                if arm == "rescore":
                    row = (i, a, int(a == current[i]))
            update(weights, row, share)
            count += 1
        assert count == dict(zip(ARMS, [0, 64, 192, 160, 160, 192]))[arm]
        def hit(i):
            diff = local[i][1] + bias[1] - local[i][0] - bias[0]
            return 0.5 if diff == 0 else float((diff > 0) == current[i])
        scores[arm] = [100 * mean(hit(i) for i in group) for group in
                       (set(range(32)) - changed, changed, range(32))]
    if share == 0:
        assert scores["fresh"][0] == scores["frozen"][0]
        assert scores["skip_changed"][1] == scores["fresh"][1]
    return scores


def main():
    print("reversals,shared_step,comparison,group,mean,low95,high95")
    for balanced, share in ((False, 0.125), (False, 0.0), (True, 0.125)):
        label = "balanced" if balanced else "one_way"
        runs = [trial(seed, share, balanced) for seed in range(N)]
        for pair in (*ARMS, "all-fresh", "skip_changed-skip_random",
                     "rescore-all", "skip_changed-fresh"):
            left, _, right = pair.partition("-")
            for j, group in enumerate(("stable", "changed", "overall")):
                xs = [r[left][j] - (r[right][j] if right else 0) for r in runs]
                m, h = mean(xs), 1.96 * stdev(xs) / sqrt(N)
                print(f"{label},{share},{pair},{group},{m:.4f},{m-h:.4f},{m+h:.4f}")


if __name__ == "__main__":
    main()
