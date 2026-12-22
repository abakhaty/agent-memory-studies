# When replay preserves an obsolete procedure

[Research note](https://research.bakhatysolutions.com/blog/replay-corrections) · 22 December 2026

Offline contextual bandit with synthetic logs. From this directory, run on a CPU with CPython 3.12 (tested on 3.12.16, standard library only).

```sh
python3 study.py > rerun.csv
diff -u results.csv rerun.csv
```

The script has no network or file access beyond stdout. Run with assertions enabled to check update budgets and the local-only invariants. The CSV contains only aggregates. No earlier study, model, or dataset is needed.

## Protocol

Each history uses random.Random(seed) for seeds 0 through 511. Randomly assign 16 queues to each of two existing routines. Every historical row logs one uniformly random action and a deterministic binary reward for matching the routine. Train once on 16 rows per queue in shuffled order. Reverse eight rules and generate eight fresh rows per changed queue. Interleave those 64 rows with four sampled historical rows per queue (without replacement). Each condition starts at identical pretrained weights and keeps the same order for all retained rows.

Predict reward as a queue-action weight plus a shared action bias, both initially zero. Add 0.25 times the reward prediction error to the chosen local weight and shared_step times the same error to the chosen bias. Evaluate the final greedy policy on all known queues under the current rule, with half credit for exact ties. No new queues or sequence generation. The policy selects routines, it never learns their contents.

| Arm | Updates after change | Historical rows |
|---|---:|---|
| frozen | 0 | none, no fresh rows either |
| fresh | 64 | none |
| all | 192 | 128 with original rewards |
| skip_changed | 160 | omit all eight changed queues |
| skip_random | 160 | omit eight random queues without regard to changes |
| rescore | 192 | same rows as all, using current rewards |

The main case switches eight forward queues to reverse with shared_step = 0.125. The local-only control sets shared_step = 0 throughout. An exploratory sensitivity check added after inspecting the main run switches four queues in each direction. Comparisons are paired within each setting. The changed set and random streams can differ between settings.

## Reading results.csv

Means are percentages for individual arms and percentage points for left-minus-right contrasts. Overall weights each queue equally (75% stable, 25% changed). The nominal 95% Monte Carlo intervals are mean ± 1.96 sample standard errors over independent simulated histories, using within-seed differences for contrasts. These are untruncated normal approximations, so limits near boundaries may exceed 100 or collapse for constant samples. They describe simulation precision only. Comparisons are exploratory, with no multiplicity correction.

Both targeted filtering and rescoring assume privileged information. Noisy change detection, delayed credit, multi-step execution and generalization are outside this experiment.

OpenAI Codex designed and ran the simulation, wrote the code and prepared the accompanying text with direction from Ahmed Bakhaty.
