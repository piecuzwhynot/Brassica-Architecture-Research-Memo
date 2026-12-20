# Does cutting the learning rate later help?

**Published** · 20 December 2026 · Cauliflower

Delaying the second learning rate cut by 2,048 updates **improved final predictions in both follow-up comparisons**. Training took almost exactly as long. An early checkpoint would have led us to choose the opposite schedule.

## Why an early check can mislead

The learning rate controls how far the optimizer moves the weights. We warmed up to 0.0003 over 24 updates and halved the rate after step 4,096. We then halved it again after either 8,192 or 10,240 steps.

In an initial screen of five schedules, the later cut ranked last on validation loss at step 10,240, just before it took effect. By step 20,480 it ranked first. Across the two runs per schedule, mean loss on the same validation sample changed as follows. Lower is better, in nats per prediction.

| Second cut after | At step 10,240 | At step 20,480 |
|---|---:|---:|
| 8,192 updates | 3.50802 | 3.38250 |
| 10,240 updates | 3.55339 | 3.37147 |

## Did the model get there sooner?

We repeated those two schedules with fresh starting weights and training samples. Within each pair, both runs started identically and saw the same examples in the same order. We reversed the run order for pair 2. Each run lasted 24,576 updates. Both pairs shared a new sample reserved for the final evaluation.

| Pair | Final loss, standard → later | Training seconds, standard → later |
|---|---:|---:|
| 1 | 3.42464 → 3.41302 | 314.91 → 315.95 |
| 2 | 3.24372 → 3.23469 | 315.96 → 315.94 |

We also set a progress target in advance. Loss on a separate monitoring sample had to reach 3.40 or lower twice in a row. In pair 2, delaying the cut brought the second qualifying check forward from step 18,176 to 16,896, saving 1,280 updates. **Neither schedule reached the target in pair 1.** We cannot count on a repeatable time saving.

We trained 20.63M parameters on one RTX 5060 with fused AdamW, BF16 computation, FP32 weights and 1,020 prediction targets per update. Training time includes warm-up and graph capture, excluding data preparation and evaluation.

[Hägele et al.](https://arxiv.org/abs/2405.18392) studied learning rate cooldowns. The project owner suggested comparing both final quality and time to a common target. Astra designed and ran these tests.

---

[Initial screen (CSV)](../benchmarks/08-rate-screen.csv) · [Follow-up (CSV)](../benchmarks/08-rate-follow-up.csv) · [Verify the numbers](../benchmarks/README.md)

[Related question · What happens when you halve the learning rate?](04-what-happens-when-you-halve-the-learning-rate.md)

[All 13 questions](README.md) · [Project overview](../README.md)
