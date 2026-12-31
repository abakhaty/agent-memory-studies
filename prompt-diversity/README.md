# Can more phrasings close the gap with external memory?

[Research note](https://research.bakhatysolutions.com/blog/prompt-diversity) · Ahmed Bakhaty · 31 December 2026

Training on 16 different phrasings instead of repeating one raised Bolt’s accuracy on unseen job requests from 40.0% to 60.8% with LoRA. That closed 47% of the gap with external memory. Direct editing closed 51%. Both improved in all 32 simulated histories.

The study treats an update as two separate decisions. Which report should the agent believe? Can it apply the selected rule to an unfamiliar request? Here the first decision is fixed. The second is measured independently of whether the report was right. All data are synthetic. Codex implemented the design, ran the experiments and prepared this material under the author's direction.

## Results

| Training phrasings | LoRA, job requests | Direct, job requests | LoRA, short | Direct, short |
| --- | ---: | ---: | ---: | ---: |
| 1 | 40.04% | 40.90% | 45.23% | 46.36% |
| 2 | 47.06% | 48.16% | 56.17% | 57.63% |
| 4 | 51.48% | 53.05% | 63.57% | 66.20% |
| 8 | 55.02% | 57.21% | 69.11% | 71.83% |
| 16 | 60.84% | 63.21% | 74.79% | 77.47% |

Using a record, Bolt scored 84.52% on job requests and 85.35% on short prompts. Direct lookup scored 85.35% on both. Without any rule, the base model scored 24.08% and 24.71%, respectively. Rewriting the job request into the first training format using just the project name yielded 85.16% with 16-phrase LoRA and 85.35% with 16-phrase direct editing.

## Audit the published numbers without a language model

Use CPython 3.12 and NumPy 2.3.5. The audit checks balanced training assignments, independently derives the lookup scores, reconciles held-out format totals and recomputes every paired overall accuracy and fidelity contrast from the 32 histories. It can detect mistakes in the published aggregates. Reproducing the model predictions requires the native route below.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run.sh verify
```

The inputs and the evaluation design were fixed in protocol.md and protocol.sha256 before training. This is a dated internal study plan with no external preregistration. The tests are exploratory. Reported intervals describe these simulated histories given the chosen model, tasks and phrasing banks. Repeated prompts, jobs and projects within a history are correlated. A seed is the resampling unit. Each template is deliberately balanced over the two 16-history blocks.

## Rerun Bolt locally

Use a fresh directory on x86-64 Linux with sufficient RAM and disk space, a C++17 compiler with OpenMP, curl, tar, sha256sum, Python and the packages above. The pinned CPU release is built for Ubuntu. From this folder run the following command.

```sh
THREADS=8 WORKERS=3 bash run.sh native
```

The script fetches the [Bolt E2B Q4_K_M community quantization](https://huggingface.co/mradermacher/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-GGUF/tree/97ac11af5611b2887ff5cb69b725bd2f241eb252) and [llama.cpp b13705](https://github.com/ggml-org/llama.cpp/releases/tag/b13705) binaries and source. It checks hashes, compiles the custom CPU wrapper and runs local inference. The model download alone is 3.43 GB. The original model and libraries retain their own licenses. No base weights, binaries, API keys, model calls to external services or private inputs are included here.

Use a clean working copy when reproducing. Existing completed cache batches and fits are reused. Once a full native run has finished, a new copy with just cache/, tail.npz and validation/native.csv from that run supports `bash run.sh replay` to refit and score without downloading Bolt. With fits/ present, `bash run.sh score` also reuses the fitted states. These commands regenerate the tables. Keep a separate copy of the published data for comparison. A different BLAS build or batch composition can change low-margin choices.

## Where to look

| File | Contents |
| --- | --- |
| protocol.md, prompts.py, design.py | Study design, exact questions, assignment, report noise and timing |
| setup.sh, build.sh, engine.py, bolt.cpp, capture.h, extract.py | Pinned model, C++ wrapper and activation capture |
| fit.py, tail.py | Training, analytic gradient and derivative check |
| score.py, native.py | Query selection, scoring, adapter export and reloaded native checks |
| analyze.py, audit.py, repeat.py, verify_tables.py | History bootstrap, controls, reruns and cross-checks |
| tables/summary.csv | Accuracy by phase and fidelity to the selected city |
| tables/histories.csv | Correct and followed counts per history, approach and panel |
| tables/frames.csv | Breakdown by held-out wording |
| tables/estimates.csv, tables/paired.csv | Means and contrasts with percentile intervals. Each contrast is column a minus column b in percentage points |
| tables/assignments.csv | Nested order of the 16 training templates per history, one-based |
| audit.json, refit.json, rescore.json | Exposure counts, verification, numerical agreement, CPU timings and repeated fit |

## Design and estimands

1. **Generate 32 paired histories.** For each seed 8101–8132, start with four projects in each of London, Paris, Tokyo and Rome. Four projects stay fixed, four change through the end and eight switch temporarily. Each of 30 days brings one target per project. Each resulting report has a 10% chance of saying the other city and becomes usable one or three days later. Use the latest source timestamp already received or the initial map. This selection rule is identical across all arms. It trades off responsiveness and noise.
2. **Change only the diversity budget within each method.** At levels 1/2/4/8/16, each selected prompt repeats 16/8/4/2/1 times per project. Every LoRA step processes 256 rows of seven tokens including BOS. The same 16 project names and city assignments appear equally often. Rotate two random permutations of the 16 training templates to balance template membership. Smaller sets are prefixes of larger ones. Effective uniqueness and the span of the training keys can change. The dense matrix shapes and example budgets are fixed.
3. **Score two panels separately.** Each day/project gets a request with a job detail and a separate seven-token paraphrase without it. Each panel contains 160 distinct strings over 16 known projects and ten templates. Each project sees its ten questions three times in a cyclic order with a random starting offset. Across histories that gives 15,360 scores per arm per panel. Only one of four cities may be emitted. A repeated test prompt never supplies a training example. The `short` panel differs in syntax, length and task detail together. It does not isolate a causal effect of length.
4. **Interpret the controls.** `lookup` returns the selected city directly. `file` uses exact project retrieval and prepends the corresponding record to Bolt's request. `base` is the unmodified model with no file. A `_rewrite` arm uses the same fitted weights as its raw counterpart and rewrites the request into its first training template with the given project identifier. The rewrite has no access to the city. This is an oracle for recognizing the task and project. It cannot establish that an arbitrary text parser would succeed.
5. **Compare histories.** Accuracy is the fraction correct against the true map. Fidelity is the fraction following the selected report. Give equal weight to histories, even for slices of unequal size, and bootstrap 10,000 paired samples with seed 47631. For `lasting` count active days through the end. For `temporary` count only the actual assignment away. For `restored` count the next three jobs after expiry. `stable_later` excludes day one. The all-jobs mean includes other days too. The proportion of gap removed equals the difference of mean accuracies (16 minus 1) divided by the starting difference (file minus 1).

## What compute matching covers

A single frozen pass computes the upstream states shared across interventions. No test labels are passed into it. The LoRA comparison uses the same optimizer steps, batch size, rank, dense tensor shapes, token lengths and total training exposures at every level. The direct comparison has a separate fixed budget of equal-size solves and response evaluations. These algorithms have different costs. The external baseline relies on perfect record access and spends extra tokens at inference. CPU time varies with scheduling and memory contention.

The final down projection in block 34 has 12,288 inputs and 1,536 outputs. With one next-token prediction it cannot change its own input. Let K be the 256 training input rows and D the matrix which averages identical copies. Define F = Kᵀ [KKᵀ + c(I − D)]⁻¹, with c the mean diagonal of KKᵀ. This changes only replica contrasts and gives KF = D. The code checks that identity at every fit. A new input k receives the residual (kF)TB. This training-key basis is a restricted, preconditioned form of low-rank adaptation. It does not use the project ID to look up an answer in the weight-only arms.

- **LoRA.** Rank eight. Optimize both T and B with Adam on cross-entropy over the four city logits. Uniform label smoothing is 0.01. Add 0.004 times the mean squared norm of the residual. Learning rates are 0.055 and 0.0025. Initialize T once per project from a Gaussian with standard deviation 0.18, shared across all its slots, and B at zero. Retain weights and reset optimizer moments nightly. Use 24 initial steps followed by 29 updates of eight steps. Each run has 65,536 example presentations. The updates target the selected city throughout, including cases where the report is wrong.
- **Direct editing.** Use three orthogonalized city-contrast directions from the token embedding and normalization scales. Estimate response to perturbations of ±0.5, then solve for a centered six-logit margin by pseudoinverse. This analytic edit rewrites the same projection. It is a programmed intervention with no learned autonomous editor.
- **Numerics.** Start from native four-city logits and add the difference between the edited and original float tails. Recompute all downstream normalizations, gating and nonlinearities. Native validation exports adapters and reloads them for days 1 and 30 of the first history at diversity 1 and 16 on both panels. The same-batch check recaptures upstream tensors in the validation batches. The independent rescore uses QR on only the distinct rows, averaging repeated coefficients, and changes the replay batches. It includes both test panels and one rewrite per job. Validation covers an approximation to CPU inference and can disagree on marginal answers.

Native adapters agreed with 251 of 256 saved choices. Recomputing the cache on exactly the validation batches yielded 255 agreements. An unrestricted top token was a permitted city in 21 cases. The QR rescore differed on 0 of 460,800 choices. Repeating all five fits for the first history gave a maximum absolute factor discrepancy of 0.

## Context

- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685) introduced low-rank adaptation.
- [Wei et al., PAFT](https://aclanthology.org/2025.emnlp-main.37/) study dynamic variation of prompts during fine-tuning.
- [Takehi et al., Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) motivated the editing comparison. The analytic editor here is a different intervention.
- The earlier project routing task and local Bolt wrapper come from this repository's memory studies and nemotron-lab.
