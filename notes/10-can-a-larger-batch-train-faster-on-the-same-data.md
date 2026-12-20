# Can a larger batch train faster on the same data?

**Published** · 20 December 2026 · Cauliflower

Yes. Moving from four to eight sequences per update cut mean training time from **336.97 to 259.27 seconds** on one RTX 5060. Both runs with the larger batch also reached lower loss on held-out text. The trade-off was **44.35% higher peak GPU memory allocation**.

## Same examples, half as many updates

Each run processed 98,304 sequences with 255 prediction targets each. We kept the starting weights and example order identical within each pair and reversed the run order for the second pair. Each update processed its full batch in one pass, without gradient accumulation.

| Metric | 4 sequences | 8 sequences |
|---|---:|---:|
| Prediction targets | 25,067,520 | 25,067,520 |
| Optimizer updates | 24,576 | 12,288 |
| Mean training time (s) | 336.97 | 259.27 |
| Targets per second | 74,390 | 96,683 |
| Highest training allocation (MiB) | 659.78 | 952.37 |
| Final held-out loss, pair 1 | 3.32631 | 3.27021 |
| Final held-out loss, pair 2 | 3.14434 | 3.06782 |

For each batch size, we divided the total targets from both runs by their combined training time. The **29.97% throughput increase** and **23.06% time saving** describe the same change. Timing includes batch transfers, warm-up and CUDA Graph capture and recapture. It excludes data preparation and evaluation. Memory is the highest PyTorch allocation across the two runs at each size.

## Would eight always be better?

We trained a 20.63M-parameter model with BF16 autocast, FP32 weights and fused AdamW. We aligned learning-rate changes by examples processed and used the same peak rate. Doubling the batch also halved the number of optimizer updates, so several factors changed together.

Both pairs used the same 65,280 held-out targets. Loss measures next-token prediction in nats per target, with lower values indicating better predictions. Task performance and multi-GPU costs remain untested. For background on how useful batch sizes vary, see [McCandlish et al.](https://arxiv.org/abs/1812.06162).

The project owner suggested comparing memory, time and prediction quality together. Astra implemented and verified the paired runs.

---

[Batch measurements (CSV)](../benchmarks/10-batch-size.csv) · [Verify the numbers](../benchmarks/README.md)

[Related question · When do larger batches stop getting faster?](07-when-do-larger-batches-stop-getting-faster.md)

[All 13 questions](README.md) · [Project overview](../README.md)
