# How much GPU memory does gradient accumulation save?

**Published** · 20 December 2026 · Cauliflower

Processing four sequences one at a time cut peak training memory by **20.52%**, from 659.73 to 524.36 MiB. Most of the saving came during startup. Once the model was running at steady speed, peak memory fell by just **2.45%** while throughput dropped **52.32%**.

## One update, three ways to compute it

Each update used four sequences with 255 next-token predictions apiece. We could process all four together, split them into two pairs, or process each sequence separately. With [gradient accumulation](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html#gradient-accumulation), we combined the gradients from the smaller passes, clipped the result once and made one AdamW update. All three configurations made 1,024 updates on 1,044,480 targets.

| Sequences per pass × passes per update | Training peak (MiB) | Steady peak (MiB) | Steady targets/s | Training time (s) |
|---|---:|---:|---:|---:|
| 4 × 1 | 659.73 | 423.31 | 79,825 | 14.47 |
| 2 × 2 | 599.94 | 416.99 | 55,701 | 21.71 |
| 1 × 4 | 524.36 | 412.94 | 38,061 | 33.46 |

Each value averages two runs. Within each comparison we matched starting weights and sequence order. We reversed the run order for the second comparison. The 20.63M-parameter model ran on one RTX 5060 with PyTorch 2.11, BF16 autocast and FP32 weights.

Training time includes 24 warm-up updates and CUDA Graph capture. Steady measurements cover the remaining 1,000 updates. Both clocks exclude data preparation and validation. Memory figures measure peak allocations tracked by PyTorch.

## Which peak matters?

Validation still processed 16 sequences together. Including that phase lifted the one-at-a-time peak to 580.46 MiB, reducing the saving to **12.02%**. If memory is tight, measure startup, steady training and validation separately before choosing a split.

The two-pass configuration had slightly lower final validation loss in both runs. One short test on a shared validation sample cannot establish a lasting advantage. BF16 rounding can also change when a batch is split.

The project owner asked how startup affects reported throughput. Astra implemented and checked the comparisons.

---

[Memory and timing (CSV)](../benchmarks/09-accumulation.csv) · [Verify the numbers](../benchmarks/README.md)

[Related question · Can a larger batch train faster on the same data?](10-can-a-larger-batch-train-faster-on-the-same-data.md)

[All 13 questions](README.md) · [Project overview](../README.md)
