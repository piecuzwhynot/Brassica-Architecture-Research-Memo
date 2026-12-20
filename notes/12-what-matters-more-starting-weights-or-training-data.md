# What mattered more, starting weights or training data?

**Published** · 20 December 2026 · Cauliflower

Two training runs gave very different scores. They had started from different random weights and seen different text. **When we swapped the training samples, the lower validation loss followed the text.** The model that scored better on validation actually had higher loss on its own training examples.

## Swap one thing at a time

We started with two runs from the [batch-size comparison](10-can-a-larger-batch-train-faster-on-the-same-data.md), then trained the two missing combinations. Each row below represents one run. Both pools came from the same training file. Changing the pool also changed the order of its examples.

| Starting weights | Training pool | Training loss over final 2,048 updates | Final validation loss |
|---|---|---:|---:|
| First | 1 | 2.98678 | 3.27021 |
| First | 2 | 3.08495 | 3.05819 |
| Second | 1 | 3.00477 | 3.28121 |
| Second | 2 | 3.09029 | 3.06782 |

Lower loss means better next-token predictions on the text being scored. Switching from pool 1 to pool 2 reduced validation loss by **0.21271** nats per prediction on average. Switching from the first set of starting weights to the second increased it by **0.01031**. With only two choices of each, those numbers describe this comparison alone.

## Why the average looked so different

We divided the same 65,280 validation targets into 16 equal sections in file order. We averaged the two runs for each pool.

| Validation sections | Pool 1 | Pool 2 |
|---|---:|---:|
| First 2 | 4.68332 | 3.11850 |
| Middle 12 | 3.14747 | 3.06290 |
| Last 2 | 2.63755 | 3.00814 |

The first two sections accounted for **91.96% of the net gap**. On the last two, pool 1 won. These sections mark file positions. We had no domain labels for them. A single average can hide which examples became easier to predict.

Each run trained 20.63M parameters on one RTX 5060 for 12,288 updates of eight sequences, or 25,067,520 prediction targets. The [next experiment](13-can-shuffling-or-mixing-data-save-training-time.md) held batch membership fixed to isolate order.

[Dodge et al.](https://arxiv.org/abs/2002.06305) studied initialization and data order in fine-tuning. This experiment trained from scratch. The project owner asked us to investigate unexpected differences between runs. Astra designed and checked the four comparisons.

---

[Four runs (CSV)](../benchmarks/12-starts-and-pools.csv) · [Validation sections (CSV)](../benchmarks/12-validation-sections.csv) · [Verify the numbers](../benchmarks/README.md)

[Related question · Can shuffling or mixing data save training time?](13-can-shuffling-or-mixing-data-save-training-time.md)

[All 13 questions](README.md) · [Project overview](../README.md)
