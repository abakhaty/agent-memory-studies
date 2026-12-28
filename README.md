# What survives a night of training?

**Two CPU experiments on memory and procedural learning in small language models**  
[Ahmed Bakhaty](https://github.com/abakhaty) · December 2026 · [Research portfolio](https://ahmed-bakhaty-research.abakhaty.chatgpt.site) · [Contributions](AUTHORS.md)

If an agent turns its daily notes into weight updates, can it still follow a correction? If it practices a procedure, can it recognize when to use that procedure in an unfamiliar task?

I tested these questions on SmolLM2-135M-Instruct using low-rank adapters (LoRA). Both studies ran on a CPU with synthetic experience and accelerated day/night cycles. They test constrained decisions. The model never ran live software jobs.

| Study | Explore | Reproduce |
|---|---|---|
| Memory and corrections | [Interactive report](https://ahmed-bakhaty-research.abakhaty.chatgpt.site/reports/memory) · [Essay](https://ahmed-bakhaty-research.abakhaty.chatgpt.site/blog/memory) | [Methods and code](sleep-lab/) · [Results](sleep-lab/tables/summary.md) |
| Procedural transfer | [Interactive report](https://ahmed-bakhaty-research.abakhaty.chatgpt.site/reports/procedures) · [Essay](https://ahmed-bakhaty-research.abakhaty.chatgpt.site/blog/procedures) | [Protocol](procedure-lab/PROTOCOL.md) · [Code](procedure-lab/) · [Results](procedure-lab/tables/overall.csv) |

## Reproduce the tables without a model

Run the following commands with Git and Python 3.12. The verifier uses only the standard library and works offline after cloning.

```bash
git clone --depth 1 https://github.com/abakhaty/agent-memory-studies.git
cd agent-memory-studies
python3 verify_results.py --out recovered
```

Use a new output directory or omit `--out recovered` for a temporary run. The verifier checks [memory decisions](sleep-lab/scores/) and [procedure decisions](procedure-lab/scores/) against regenerated answer keys and recomputes all eight published tables. It also regenerates the procedure report and checks the static memory report against its archived checksum. Both studies publish numeric results. A full rerun is needed to inspect the raw training logs or individual practice attempts.

For full CPU training, follow the [memory](sleep-lab/README.md) or [procedure](procedure-lab/README.md) setup. Each downloads and checks a pinned revision of the [base model](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct). Trained weights are excluded.

## When a policy changes

Each fictional repository assigned its continuous integration jobs to one of four cities. After seven nightly updates, the model routed **75 of 84** new jobs correctly from its weights. The original model scored 20 of 84 without files and 84 of 84 when given the exact current note.

The interesting failure came between updates. When a policy changed, the previous adapter chose the old city **11 times in 36 decisions** even with the corrected note in view. The original model with the same file made zero stale choices. After the update the hybrid made zero as well. This follow-up was exploratory. Eight of those eleven errors came from one of three training histories.

[Daily results](sleep-lab/tables/daily.csv) · [Offline report](sleep-lab/report.html)

## When a task changes

Each four-action list came with two separate requests, one forward and one in reverse. A model that always copies the input gets half of the requests right but fails every pair.

The adapted model completed both directions on **95 of 96** new lists with familiar commands. Changing the setting, commands and action labels reduced that score to **7 of 96**. In an exploratory test, restoring familiar commands while keeping the new settings and labels brought it back to **60 of 96**.

### Why the metric changes the conclusion

The primary test used unfamiliar tasks and action labels. Every model faced the same requests.

| Method | Both directions correct | Individual requests correct |
|---|---:|---:|
| Original | 0/96 | 88/192 |
| Retrieved examples | 0/96 | 96/192 |
| Nightly updates | 7/96 | 70/192 |
| Updates and retrieval | 8/96 | 84/192 |
| Shuffled training control | 3/96 | 80/192 |

Retrieval found no matching terms and returned the first demonstration pair every time. That model copied every input. The trained model sometimes responded correctly to both instructions, yet completed fewer individual jobs. The experiment leaves the performance of a stronger retriever open.

Only four independent training histories contributed to each score. The model knew the sequence length and chose among eight actions at each step. The results provide limited evidence for transfer beyond the practiced commands.

[Per-run results](procedure-lab/tables/by_seed.csv) · [Paired comparisons](procedure-lab/tables/primary_contrasts.csv) · [Command changes](procedure-lab/tables/cues.csv) · [Offline report](procedure-lab/report.html)

## Learning a new rule while retaining an old one

In a simulator, the model could retry individual actions after receiving feedback. After 48 practice examples per new rule, the previously trained model solved 175 of 192 held-out requests. A fresh model solved 176.

In a separate exploratory check, replacing one quarter of the new practice with old examples raised performance on earlier skills from 34 to 160 of 192. New-skill performance moved from 175 to 173 of 192.

[Feedback trials](procedure-lab/tables/feedback.csv) · [Retention results](procedure-lab/tables/retention.csv)

## Background and provenance

[Self-Adapting Language Models](https://arxiv.org/abs/2506.10943) and [Language Models Need Sleep](https://arxiv.org/abs/2606.03979) explore ways of turning experience into lasting changes in a model. These pilots use supervised low-rank adapters with explicitly constructed examples.

The studies first appeared on the [agent-memory-studies branch of multi-agent-eval](https://github.com/abakhaty/multi-agent-eval/tree/a0c6e83e3e21ffe1d9146f40c86df136b913a184/agent-memory). This repository preserves those measurements and separates the replication code from the [Hunch or Proof project](https://github.com/abakhaty/multi-agent-eval).

## Related work on Nemotron Bolt

[Did a small adapter improve the answer, or just its format?](nemotron-lab/) Two CPU studies compare a 10,000-example output adapter and a separate attention LoRA experiment against their respective frozen baselines. The second study includes a calculator, multi-turn corrections and code generation.

[Can token entropy predict when a model will take bad advice?](nemotron-lab/entropy/) This follow-up tests 1,024 arithmetic questions with paired neutral and misleading follow-ups. It includes the token measurements, analysis and replication code.

[Research workflow and AI assistance](AUTHORS.md) · [MIT license](LICENSE)
