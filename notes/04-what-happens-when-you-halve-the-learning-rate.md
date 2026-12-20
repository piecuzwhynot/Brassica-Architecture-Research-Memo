# What happens when you halve the learning rate?

**Published** · 18 December 2026 · Cauliflower

In a 20.63M-parameter Cauliflower baseline, halving the learning rate improved validation loss in all four short comparisons. The improvement was larger when we changed the rate after 8,192 updates.

## Results after 1,024 additional updates

All parameters remained trainable. Each value is the mean negative log-likelihood across two disjoint validation samples of 32,640 targets each. Lower values are better.

| Starting step | Seed | Original rate | 75% of original | 50% of original |
|---|---|---|---|---|
| 1,024 | 1337 | 4.01847 | 4.00008 | 3.99213 |
| 1,024 | 7 | 4.11233 | 4.09159 | 4.08128 |
| 8,192 | 1337 | 3.57498 | 3.52289 | 3.47978 |
| 8,192 | 7 | 3.55140 | 3.50778 | 3.46914 |

Starting at step 1,024, the mean loss fell by 0.02869 nats per token when we halved the rate. Starting at step 8,192, it fell by 0.08873.

## Design and limits

We trained two baseline trajectories on one NVIDIA GeForce RTX 5060 using PyTorch 2.11.0+cu128, BF16 autocast, FP32 weights and fused AdamW. At each starting step, we copied the weights and optimizer state. Every continuation used the same next 1,024 batches for that seed, with four sequences of 255 targets per update. We held each rate constant throughout its continuation.

This was an exploratory comparison. The two starting points share a training history within each seed. We measured short-term validation loss at equal data exposure. The experiment does not establish the best long-run schedule or how much training time a lower rate might save.

For a broader study of learning-rate changes during language-model training, see [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392).

The project owner asked whether better predictions could justify a similar training cost.

---

[Related question · Does cutting the learning rate later help?](08-does-cutting-the-learning-rate-later-help.md)

[All 13 questions](README.md) · [Project overview](../README.md)
