# Does adding a correction to shared weights help?

**Published** · 18 December 2026 · Cauliflower

Direct sharing gave the smallest parameter count and the highest throughput in all four comparisons. Adding a rank-16 residual to a shared matrix reduced throughput by **17.4–20.3% relative to direct sharing** and increased validation loss in all four timed comparisons.

## Three alternatives

We trained each model from scratch. The first two and last two blocks kept separate weights. We compared three ways to implement the feed-forward networks in the remaining blocks.

- **Dense** — each block has its own feed-forward weights.
- **Shared** — adjacent pairs of blocks use a common feed-forward network.
- **Residual** — each pair shares a base matrix and two low-rank factors for each of the three feed-forward projections. Each layer learns a static vector of 16 coefficients per projection.

The effective weight for layer *i* is

$$
W_i = W + A\,\mathrm{diag}(g_i)\,B.
$$

The implementation computes the correction with two extra small matrix multiplications and a feature-wise scaling operation. It never materializes the full adjusted weight. The **difference** between the two effective matrices has rank at most 16. The full matrices can have higher rank.

## Size and speed

All counts include shared parameters once. The memory column gives the maximum PyTorch allocation after eight warm-up updates, including the intermediate evaluation. The two seeds agreed to the precision shown.

| Baseline size | Variant | Trainable parameters | Peak MiB | tok/s, seed 1337 | tok/s, seed 7 |
|---|---|---:|---:|---:|---:|
| 20.63M | Dense | 20,627,328 | 632.6 | 14,983 | 14,948 |
| 20.63M | Shared | 16,203,648 | 568.4 | 15,149 | 15,105 |
| 20.63M | Residual | 16,443,552 | 589.3 | 12,519 | 12,421 |
| 94.00M | Dense | 93,997,824 | 1,977.7 | 11,822 | 11,834 |
| 94.00M | Shared | 70,404,864 | 1,660.9 | 12,239 | 12,147 |
| 94.00M | Residual | 71,044,224 | 1,698.3 | 9,759 | 9,679 |

## Prediction quality

Validation negative log-likelihood (NLL) is in nats per token. Lower is better. The last column compares the residual and shared variants after exactly 64 updates, including warm-up. Positive differences favor direct sharing.

| Size | Seed | Timed budget | Dense NLL | Shared NLL | Residual NLL | Residual minus shared at 64 updates |
|---|---:|---:|---:|---:|---:|---:|
| 20.63M | 1337 | 10 s | 5.28868 | 5.29769 | 5.35083 | +0.00131 |
| 20.63M | 7 | 10 s | 5.29075 | 5.30341 | 5.36186 | +0.00388 |
| 94.00M | 1337 | 14 s | 5.18555 | 5.14807 | 5.25233 | −0.02284 |
| 94.00M | 7 | 14 s | 5.23059 | 5.27533 | 5.32634 | +0.01146 |

## Scope and checks

Each trial used one RTX 5060 with PyTorch 2.11, BF16 autocast, FP32 parameters and fused AdamW. The three variants shared the input order within each seed. Each update predicted 1,020 targets from four sequences. Evaluation covered 16,320 fixed targets. Training time included synchronization after each update and excluded the intermediate evaluation. Each timed run completed the last update, finishing within 0.7% of its target.

The implicit calculation matched the explicit matrix in a CPU forward and gradient check. Setting the coefficients to zero reproduced direct sharing. The measured runs started with small nonzero coefficients. The two orders reversed the dense and residual trials, leaving the shared trial in the middle.

The additional matrix operations are a plausible source of overhead. These measurements cannot isolate kernel costs or predict eventual convergence. The result applies to this static implementation and these short budgets.

## Related work

[Lan et al., 2019](https://arxiv.org/abs/1909.11942) studied cross-layer sharing in ALBERT. [Wang and Li, 2023](https://arxiv.org/abs/2310.02489) studied shared weights with residual low-rank terms in ResidualTransformer. This note reports a separate Cauliflower comparison.

The project owner suggested testing how layers might reuse parameters.

---

[Related question · What happens if you remove one feed-forward layer?](06-what-if-you-remove-one-feed-forward-layer.md)

[All 13 questions](README.md) · [Project overview](../README.md)
