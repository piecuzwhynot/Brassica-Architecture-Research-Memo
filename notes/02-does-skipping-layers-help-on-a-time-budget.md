# Does skipping layers help when training time is limited?

**Published** · 18 December 2026 · Cauliflower

Skipping entire Transformer blocks made each training step faster. At equal token counts, validation loss rose in all four pairs. Under a short time limit, the model processed more tokens and validation loss fell in all six pairs.

## Same number of training tokens

Each run made 160 updates on 163,840 next-token targets. The table reports training time for the last 152 updates plus mask preparation. Loss is full-depth validation negative log-likelihood (NLL) in nats per token. Lower is better.

| Parameters | Seed | Blocks skipped | Full depth, s | Layer drop, s | Full NLL | Drop NLL |
|---|---:|---:|---:|---:|---:|---:|
| 94M | 1337 | 13.44% | 12.88 | 11.21 | 5.10666 | 5.15335 |
| 94M | 7 | 14.11% | 13.30 | 11.05 | 5.20713 | 5.24620 |
| 236M | 1337 | 13.72% | 21.38 | 17.92 | 5.20942 | 5.30147 |
| 236M | 7 | 14.50% | 21.01 | 18.73 | 5.43996 | 5.45217 |

## Same training time

Each pair shared a training stream. The faster run continued further along that stream. The timer started after eight full-depth updates and stopped after the first complete update at or beyond the budget. The throughput gain uses actual elapsed time, including mask generation and GPU synchronization.

| Parameters | Seed | Full depth, s | Layer drop, s | Timed steps, full → drop | Throughput gain | Full NLL | Drop NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 94M | 1337 | 12.028 | 12.053 | 128 → 154 | 20.1% | 5.13766 | 5.10596 |
| 94M | 7 | 12.000 | 12.066 | 131 → 155 | 17.7% | 5.21555 | 5.19357 |
| 236M | 1337 | 20.067 | 20.024 | 126 → 149 | 18.5% | 5.28897 | 5.28572 |
| 236M | 7 | 20.059 | 20.086 | 125 → 148 | 18.2% | 5.40377 | 5.36642 |
| 236M | 2025 | 20.028 | 20.067 | 125 → 146 | 16.6% | 5.33290 | 5.28268 |
| 236M | 2026 | 20.027 | 20.147 | 125 → 151 | 20.1% | 5.34802 | 5.25382 |

The two additional seeds reused the 236M training stream from seed 1337. They varied initialization and layer masks. All evaluations at a given scale reused the same 16,384 validation targets.

## What changed

We drew one decision per block for the whole minibatch. After the initial eight updates, block index *i* out of *L* blocks had skip probability `0.6 × i / (L − 1) × (1 − progress)`, counting from zero. Progress tracked updates or elapsed time, depending on the trial. Kept blocks scaled each residual contribution by the inverse survival probability. Skipped blocks incurred no forward call or optimizer update. We checked per-block update counts.

Both models used one RTX 5060, PyTorch 2.11, BF16 autocast, FP32 parameters and fused AdamW. Each update used 1,024 targets, with four sequences of 256 tokens at 94M or two of 512 at 236M. Timings exclude sample preparation and evaluation.

The two protocols used different training windows and learning-rate schedules. In the timed trial, the faster model also received more updates. The results support an early throughput trade-off. They leave long-run quality and cost to a common final score open.

## Related work

This is an independent measurement of established ideas from [Fan, Grave and Joulin, 2019](https://arxiv.org/abs/1909.11556) and [Elhoushi et al., 2026](https://arxiv.org/abs/2609.05275).

The project owner asked for comparisons at both fixed data volume and fixed training time.

---

[Related question · Can shuffling or mixing data save training time?](13-can-shuffling-or-mixing-data-save-training-time.md)

[All 13 questions](README.md) · [Project overview](../README.md)
