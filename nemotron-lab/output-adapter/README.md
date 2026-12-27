# Can 10,000 synthetic examples teach a small assistant to give better answers?

A rank-32 residual adapter adjusts 129 output logits of a frozen NVIDIA Nemotron 3.5 Bolt E2B Q4_K_M model. The adapter learns from 10,000 generated examples across 50 templates. We selected regularization on 200 validation examples and reserved 500 examples with alternate wording for testing. Each template contributes ten test cases. This tests transfer within familiar procedures. It cannot establish broad assistant quality.

| Measure | Base | Adapted | Paired wins / losses |
|---|---:|---:|---:|
| All reference tokens greedy including end of turn | 176/500 | 194/500 | 21 / 3 |
| Generated answer, normalized | 229/400 | 232/400 | 12 / 9 |
| Generated answer, allowing equivalent units and labels | 267/400 | 263/400 | 5 / 9 |

The first measure checks the top token at each reference prefix. The last two use free generation on the 40 closed-answer families. The more permissive rubric is a secondary analysis. It accepts common variations such as an explicit unit after a number. Both models generated 1,199 tokens on those 400 prompts, with no truncations. A paired bootstrap over task families gives a 95% interval of −2.25 to +0.25 percentage points for the content change. I would keep the base model. A gain in matching reference strings did not translate to more correct answers.

## Reproduce on Linux x86-64

Use a clean directory, Python 3.12 with venv, curl, tar, and g++ with OpenMP. The installer verifies hashes for the public [quantized checkpoint](url) and llama.cpp b13705. Plan for several GB of downloads and intermediate files. No hosted inference is used.

```sh
bash setup.sh
source .venv/bin/activate
python generate.py
bash pipeline.sh
python engine.py 'What is selection bias?'
```

The generator creates all splits locally from synthetic values. The pipeline caches intermediate states and resumes output files, so use a fresh checkout for changed experiments. Compare new reports in this directory against [the recorded summaries](results/). CPU builds and floating point differences can affect greedy decoding. The adapter file personal.npz stays local. Base weights are subject to their own [license](OpenMDW-LICENSE).
