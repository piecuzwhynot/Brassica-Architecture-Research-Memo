# When do larger batches stop getting faster?

**Published** · 18 December 2026 · Cauliflower

[Timing data (CSV)](../benchmarks/batch-size.csv) · [How to verify the table](../benchmarks/README.md)

On a single RTX 5060, the 20.63M-parameter Cauliflower baseline averaged **97,750 tokens/s at 16 sequences per update**. Doubling the batch to 32 reduced mean throughput slightly to 96,601 tokens/s. Both seeds showed the same pattern.

## Results at equal token counts

Each cell with two numbers lists seed 1337 first and seed 7 second. Lower validation negative log-likelihood (NLL) is better.

| Sequences per update | Targets per update | Updates | Tokens/s | Validation NLL (nats per token) | Peak reserved memory (MiB) |
|---|---|---|---|---|---|
| 4 | 1,020 | 512 | 70,375 / 70,093 | 4.74760 / 5.00492 | 734 / 782 |
| 8 | 2,040 | 256 | 90,983 / 95,513 | 4.77586 / 5.02008 | 1,086 / 1,052 |
| 16 | 4,080 | 128 | 95,746 / 99,754 | 4.87566 / 5.10945 | 1,698 / 1,694 |
| 32 | 8,160 | 64 | 94,158 / 99,044 | 5.04539 / 5.27016 | 2,918 / 2,906 |

## Conditions

We trained all parameters with PyTorch 2.11.0+cu128, BF16 autocast, FP32 weights and fused AdamW. Each run consumed 2,048 sequences with 255 prediction targets each, totaling 522,240 targets. We preserved the same sample order within each seed and changed how many sequences went into each update.

The first 256 sequences warmed up the learning rate. We timed the remaining 456,960 targets across four synchronized intervals using [CUDA Graphs](https://docs.pytorch.org/docs/2.11/notes/cuda.html). Timing included device transfer and optimizer updates. It excluded data preparation, warm-up, graph capture and the final evaluation on 32,640 validation targets.

The memory column reports the maximum PyTorch reservation during timing, including allocator caches. The memory guard skipped batch 64 before execution. Its actual memory requirement remains unknown.

## Interpretation

At 32 sequences per update, the model received one eighth as many updates as it did at four. We kept the same peak learning rate across batch sizes. The lowest short-run loss occurred at four sequences per update for both seeds. A longer run with separate learning-rate tuning would be needed to establish which batch minimizes time to a target loss.

For background on how the useful batch size can change during training, see [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162).

The project owner asked how warm-up affects the speed shown during training.

---

[Related question · How much GPU memory does gradient accumulation save?](09-how-much-memory-does-gradient-accumulation-save.md)

[All 13 questions](README.md) · [Project overview](../README.md)
