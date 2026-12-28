# Did a small Nemotron adapter improve the answer, or just its format?

[Can token entropy predict when a model will take bad advice?](entropy/) This follow-up tests 1,024 arithmetic questions with paired neutral and misleading follow-ups. It includes the token measurements, analysis and replication code.

I tried two ways of adapting NVIDIA Nemotron 3.5 Bolt E2B on CPU. The strongest reason to keep the base model came from a control that took only a few lines of Python.

In the [first study](output-adapter/), a small update to output logits increased exact reference matches from 176 to 194 on 500 synthetic prompts. When I allowed equivalent units and labels on 400 closed questions, the base model answered 267 correctly and the adapter answered 263. That gave me a reason to try changing an internal attention layer and letting Python do the arithmetic.

## What the calculator revealed

In the [second study](attention/), I trained a rank-16 LoRA on the last attention output projection. I used 480 new examples, including multi-turn revisions, program generation and longer explanations. I then asked 64 new arithmetic questions twice per model. One prompt requested a number. The other requested a calculator call.

| Correct results on the same 64 questions | Base | LoRA |
|---|---:|---:|
| Direct number | 18 | 18 |
| Strict calculator protocol | 0 | 15 |
| Also accept bare expressions and integers | 31 | 29 |

The base model never produced a valid wrapped call. LoRA produced 31 valid calls, but only 15 evaluated to the correct answer. I added the last row after seeing the base model often emit usable arithmetic without the wrapper. Both models got the same parser, and I reused their original generations.

For example, a question asked for profit on 68 shirts sold at 13 each and costing 4 each. The base model wrote `13 * 68 - 4 * 68`, which gives 612. The adapter nested multiple calculator calls and failed to provide a usable expression. A rigid interface would have discarded both responses.

**Recommendation** — Keep the frozen model as the default. If a local arithmetic assistant is useful, start with a bounded expression parser and display its input for review. Even the highest observed count here is below half of the questions. Treat these results as a small diagnostic, with only eight problem families and an exploratory parsing rule. They provide no evidence for unattended deployment or a general replacement for a hosted assistant.

[Training and scoring details](attention/README.md) · [Paired counts](attention/results/scores.json) · [Arithmetic by family under flexible parsing](attention/results/families.json)

Both studies use synthetic examples and local inference. No personal chat logs, intermediate hidden states or adapter weights are included. The two training sets and evaluation protocols differ, so these are separate studies rather than a controlled comparison of the two adapter types.

## Beyond arithmetic

The adapter returned valid, correct JSON directly on 7 of 8 revised instructions, versus 0 of 8 for the base. Removing surrounding Markdown fences brought both to 8 of 8. The [longer-response check](attention/README.md#length-check) also found coding errors in both models after increasing the token budget.
