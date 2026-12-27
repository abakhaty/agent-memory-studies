# A last-layer LoRA for Nemotron Bolt

Can a small local assistant turn a question into arithmetic that a deterministic calculator can solve? This follow-up tests a different training intervention and a different dataset from the [10K output adapter](../output-adapter/). The two studies cannot isolate the effect of adapter location.

## Design

* NVIDIA Nemotron 3.5 Bolt E2B, [Q4_K_M conversion](https://huggingface.co/mradermacher/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-GGUF), llama.cpp b13705 on CPU. The installer pins and checks the GGUF and runtime archives. The [model license](OpenMDW-LICENSE) accompanies the scripts.
* 480 synthetic training prompts include 240 calculator requests, 80 direct answers and 40 each for Python, SQL, revised instructions across turns, and causal interpretation. There are 56 validation prompts and 96 test scenarios with changed wording. Each arithmetic scenario runs twice, giving 160 generations per model. [Split hashes](splits.sha256) make changes visible. Parameters and examples are synthetic, with repeated structures within each family.
* Capture the final attention input to the output projection, residual stream and per-layer embedding in a frozen forward pass. Train rank 16, alpha 16 at blk.34.attn_output.weight. The two matrices have 90,112 parameters. Gradients pass through the remaining dequantized block including its feed-forward network. The first 512 base hidden vectors have mean cosine similarity 0.99948 to the native runtime. Quantized inference and float training still differ.
* Optimize answer tokens including the end marker. The training softmax uses 2,207 token IDs drawn from training and validation reference tokens, frozen top predictions and 2,048 random draws. Validation therefore informs vocabulary construction and epoch choice. The test set is excluded. AdamW at 0.0007, 256 token positions per step, gradient clipping at 1, three epochs. Epoch 3 had lowest validation loss. See [training diagnostics](results/fit.json). These restricted losses are unsuitable for comparing across studies.
* For testing, reload the native GGUF adapter and generate greedily over the full vocabulary. Both models receive identical prompts, batching and caps within each condition. Only calculator prompts include the call syntax. The arithmetic interpreter accepts bounded nonnegative integer literals, binary addition, subtraction, multiplication, division and parentheses. It uses exact fractions and never runs model-written code. A valid expression may still solve the wrong problem.

## Reproduction

Use a fresh directory on x86-64 Linux with Python 3.12, venv, curl, tar, sha256sum and g++ with OpenMP. Allow space for the 3.4 GB base model, weights, caches, packages and llama.cpp. Run from this directory.

```sh
bash reproduce.sh
```

After training, compare the default base and optional adapter locally.

```sh
source .venv/bin/activate
python chat.py --calc 'I need 14 boxes of 8 cards plus 3 spare cards. How many cards?'
python chat.py --lora --calc 'I need 14 boxes of 8 cards plus 3 spare cards. How many cards?'
python chat.py --lora
```

Use /reset or /quit in interactive mode. No tool is called unless calculator mode is selected. The arithmetic result depends on the model selecting a correct expression. Inspect that expression before relying on a result. Neural outputs can vary across CPU builds. Check verify.py for attachment, detachment and batching tests. Scores are written to scores.json. Model files and generated transcripts are excluded from version control.

## Scoring and limitations

Arithmetic uses numeric equality on a complete answer or the exact evaluated value of a complete CALC call. Responses hitting the cap fail. For the same 64 arithmetic inputs, the direct and calculator prompts differ only in their final instruction. Correct calculator answers can include integer literals. A correct final value alone does not prove the expression encoded every step.

After observing bare arithmetic in the base outputs, I added a sensitivity check. The optional --flex flag accepts an unwrapped arithmetic expression or integer as well as a wrapped call. It does not change prompts or trigger another generation. A second sensitivity check removes a single surrounding Markdown code fence on structured outputs. Both checks are exploratory.

The other tasks test parsed JSON equality after a correction, Python syntax-tree identity and SQL string identity after case, whitespace and trailing semicolon normalization. Equivalent programs may fail. No generated code is executed. The caps are 24 tokens for arithmetic, 40 for JSON, 112 for programs and 144 for explanations. Longer explanations get length diagnostics only. Three JSON targets, seven SQL targets and one explanation target repeat earlier answers despite changed prompts. These are narrow checks of formatting and transfer. The experiment cannot establish general coding skill or the quality of open-ended reasoning.

## Observations

The [paired scores](results/scores.json) show 15 more correct strict calls. Under flexible parsing the adapter fixed 9 responses and lost 11. Each model got 11 correct through bare integer literals. The [family counts](results/families.json) show how much the result depends on the question. Capacity questions rose from 3/8 to 7/8, while profit margins fell from 4/8 to 0/8.

On the eight revised instructions, the adapter got 7 JSON objects accepted directly versus zero for the base. Stripping a Markdown fence brought both to 8/8. That is useful if an application needs machine-readable output and does little to establish better memory. All Python, SQL and explanation generations hit their original caps. The original program scores are consequently uninformative about programming skill.

### Length check

After seeing the truncations, I reran the first two test prompts per long-response category in their original order within each category, now allowing 600 tokens each. This small diagnostic cannot estimate a population effect. See [per-question lengths](results/length_check.json).

Both models finished the four programming answers at the higher cap. On both Python prompts, both returned entire rows where the reference expected field values. On both SQL prompts their first queries used AVG where the task asked for a total. The SQL wording could have been clearer about the table name. All four causal explanations rejected a causal conclusion from self-selection but still reached 600 tokens. No general improvement in coding or explanation quality is established.
