# Does fused AdamW speed up the whole training step?

**Published** · 18 December 2026 · Cauliflower

[Timing data (CSV)](../benchmarks/fused-adamw.csv) · [How to verify the table](../benchmarks/README.md)

PyTorch’s fused AdamW shortened the optimizer update in all four comparisons. At 236M parameters, a full training step took **20.7% and 23.4% less time**. At 94M, one run sped up and the other slowed down.

## Measurements

Each pair lists the default implementation first and the fused implementation second. The speed ratio divides default step time by fused step time. A value above 1 means faster training steps. Lower validation negative log-likelihood (NLL) is better.

| Parameters | Seed | Full step (ms) | Speed ratio | AdamW update (ms) | Validation NLL (nats per token) |
|---|---|---|---|---|---|
| 94M | 1337 | 97.58 → 100.16 | 0.974× | 22.99 → 8.03 | 5.54443 → 5.53976 |
| 94M | 7 | 82.48 → 76.46 | 1.079× | 22.28 → 7.91 | 5.65758 → 5.65282 |
| 236M | 1337 | 176.02 → 139.58 | 1.261× | 57.71 → 20.00 | 6.02357 → 5.90519 |
| 236M | 7 | 166.70 → 127.68 | 1.306× | 56.50 → 19.81 | 5.91535 → 5.93572 |

## How we measured

We ran Cauliflower on one NVIDIA GeForce RTX 5060 with PyTorch 2.11.0+cu128, BF16 autocast and FP32 parameters. Each update used 1,024 prediction targets, arranged as four sequences of 256 at 94M and two of 512 at 236M. Within each pair we kept initialization, batches and optimizer settings identical, toggling only `fused=True`. We verified the default `foreach` and fused dispatch paths. Seed 1337 ran the default first and seed 7 ran the fused version first.

After eight warm-up steps, we timed three sets of 12 full steps with GPU synchronization at each set boundary. The optimizer column uses a separate 16-step interval timed with CUDA events. Sampling and validation were outside the timed intervals. At step 60 we scored 16,384 validation targets from eight contiguous excerpts.

## What the comparison establishes

Full-step time includes the forward pass, backward pass and gradient clipping. At 94M those costs varied enough to offset the faster update in one run. The 236M validation difference also changed direction between seeds.

Within each pair the first forward losses matched, but the gradient norms already differed before the first update. With seed 1337, replaying identical sampled gradients gave a maximum first-update weight difference of about 7.45 × 10⁻⁹. Recomputing the gradients and using the same optimizer produced sampled differences up to 4.98 × 10⁻⁵. These short runs establish a timing result. They do not establish lower cost to reach a given quality.

We used the existing [PyTorch AdamW implementation](https://docs.pytorch.org/docs/2.11/generated/torch.optim.AdamW.html). See also [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).

The project owner asked whether faster updates reduce the time spent training.

---

[Related question · Can a larger batch train faster on the same data?](10-can-a-larger-batch-train-faster-on-the-same-data.md)

[All 13 questions](README.md) · [Project overview](../README.md)
