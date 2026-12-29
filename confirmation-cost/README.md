# How quickly should an agent undo a correction?

Synthetic binary decisions, December 29, 2026. Run from this directory on a CPU with CPython 3.12.16, standard library only.

```sh
python3 study.py > fresh.csv
cmp fresh.csv results.csv
python3 verify.py
```

The first program runs regression checks against a ten-step pilot, then exhaustively scores 12 decisions. No fitting, downloads, sampling or seeds. The second independently checks all 72 rows of the published CSV by propagating state probabilities (absolute tolerance 1e-12).

Each stream starts at 0. The first potentially different job is equally likely to be job 3, 4 or 5. The new rule 1 lasts the specified number of jobs, or through job 12 for ongoing. Duration zero stays at 0. Each prediction precedes one fresh observation of the correct action, independently flipped with probability noise. All four policies see the same feedback. The evaluator alone knows the timing, noise rate and underlying rules.

- keep always chooses 0.
- latest copies the previous signal, initially 0.
- confirm_both switches after two consecutive signals for the other action, in either direction.
- confirm_entry chooses 1 only if both preceding signals were 1.

Before, during and after count expected mistakes in disjoint phases. For stable streams the nominal start merely splits stable time into before and after. Errors is the sum over 12 jobs. The last column is the probability of choosing 1 at least once, including before onset. It is a false-switch probability only on stable streams. Weights for each noise path are integers until division for output. The feedback after job 12 has no effect.

These are conditional expectations for a specified toy process. No model training or reinforcement learning occurs. The test distinguishes the frequency of entering a wrong state from the cost of staying there. It cannot estimate duration frequencies in use or identify a permanent change from a finite prefix.

Independent research by Ahmed Bakhaty. OpenAI Codex implemented the experiment and verification and drafted these notes under Ahmed’s direction.
