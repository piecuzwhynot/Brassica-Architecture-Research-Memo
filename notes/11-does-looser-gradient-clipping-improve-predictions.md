# Does looser gradient clipping improve predictions?

**Published** · 20 December 2026 · Cauliflower

Raising the clipping limit from 1.0 to 2.0 reduced the share of steps that exceeded it from **99.91% to 2.15%**. Training time barely moved. Almost all the improvement in final predictions came from one of two comparisons.

## What the limit controls

Before AdamW updates the weights, we measure the combined length of the gradients across all parameters. If that length exceeds the limit, we scale the gradients down together. The optimizer still updates the weights at every step. A lower clipping frequency therefore tells us little about how many seconds we saved.

## Six runs with three limits

We trained a 20.63M-parameter model on one RTX 5060 using fused AdamW, BF16 computation and FP32 weights. Every run used 12,288 updates of eight sequences each, totaling 25,067,520 next-token predictions. Within each set of three runs, we kept the starting weights, training examples and order fixed. We ran the limits in ascending order for pair 1 and descending order for pair 2.

| Limit | Steps above limit across both runs | Mean training seconds | Pair 1 final loss | Pair 2 final loss |
|---|---:|---:|---:|---:|
| 1.0 | 24,554 of 24,576 | 259.09 | 3.35431 | 3.17683 |
| 1.5 | 11,958 of 24,576 | 259.65 | 3.35113 | 3.15092 |
| 2.0 | 528 of 24,576 | 259.36 | 3.35374 | 3.14910 |

Both pairs used the same 65,280 held-out prediction targets at the end. Lower loss in nats per prediction is better. Training time includes warm-up and graph capture, excluding data preparation and evaluation.

## The same limit helped one pair more

At a limit of 1.5, pair 2 improved on all 16 sections of the final sample. Pair 1 improved on eight. On a separate progress sample, 1.5 beat 1.0 at all 65 checks for pair 2 and only four for pair 1. These checks follow the same runs. The pairs differed in both starting weights and training data, so we cannot isolate which explains the difference.

[Pascanu, Mikolov and Bengio](https://proceedings.mlr.press/v28/pascanu13.html) studied gradient norm clipping. The project owner asked whether better predictions justified the time spent. Astra designed and ran these comparisons.

---

[Clipping measurements (CSV)](../benchmarks/11-clipping.csv) · [Verify the numbers](../benchmarks/README.md)

[Related question · Does cutting the learning rate later help?](08-does-cutting-the-learning-rate-later-help.md)

[All 13 questions](README.md) · [Project overview](../README.md)
