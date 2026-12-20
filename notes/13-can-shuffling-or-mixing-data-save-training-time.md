# Can shuffling or mixing data save training time?

**Published** · 20 December 2026 · Cauliflower

**The same reshuffle brought one pool to its reference loss sooner and the other there later.** Training speed stayed close to 94,000 predictions per second. The difference came from how many updates each run needed.

## Same batches, different order

We fixed the starting weights of a 20.63M-parameter model. We took the two pools from [the previous study](12-what-matters-more-starting-weights-or-training-data.md) and applied the same starting shuffle to both. This changed pool 2’s starting order from that study. We call this common arrangement “original” below. We then shuffled whole batches, keeping all eight examples in each batch together. Both pools used the same permutation. Each run processed 25,067,520 prediction targets on one RTX 5060.

We measured progress on a fixed sample every 128 updates from step 4,096 through 12,288. For each pool we used its original run’s final loss as a reference. Either run could reach it before the end.

| Pool | Reference loss | Original first hit | Reshuffled first hit | Time change |
|---|---:|---:|---:|---:|
| 1 | 3.44889 | 243.22 s | 260.55 s | 7.12% longer |
| 2 | 3.26963 | 263.38 s | 230.17 s | 12.61% shorter |

Requiring two consecutive hits reduced pool 2’s saving to **9.36%**. The reshuffled pool 1 run never met that stricter test. In a third order, we counted distinct tokens per sequence and summed those counts per batch. Within each block of 128 updates we alternated the lowest and highest remaining scores. Final held-out loss was higher than the random reshuffle’s in both pools.

## Would mixing the pools help?

We replaced half of each batch with examples from the other pool. Then we swapped the halves to test the complementary selection. Both mixes ran in both orders. This table uses a separate end-of-run sample of 65,280 targets. Lower loss is better.

| Order | Pool 1 | Pool 2 | First mix | Complementary mix |
|---|---:|---:|---:|---:|
| Original | 3.34137 | 3.15830 | 3.14092 | 3.17462 |
| Reshuffled | 3.33531 | 3.11979 | 3.13962 | 3.15364 |

In the original order, the mixes averaged 3.15777, very close to pool 2. They did worse on the first two sections and better on the last two. Those differences nearly canceled. After reshuffling, both mixes trailed pool 2.

## How the baseline changes the answer

For this comparison we returned to the progress sample. Each mix had to reach the final progress loss of a single pool **in the same order**. Each time below is the first recorded hit. We used unrounded losses for all comparisons.

| Reference run | Target | Reference time | First mix | Complementary mix |
|---|---:|---:|---:|---:|
| Pool 1, original | 3.44889 | 243.22 s | 108.14 s | 128.38 s |
| Pool 1, reshuffled | 3.44726 | 260.55 s | 111.39 s | 114.20 s |
| Pool 2, original | 3.26963 | 263.38 s | 262.73 s | Missed |
| Pool 2, reshuffled | 3.23415 | 266.09 s | Missed | Missed |

Against pool 1 the mixes took 47–57% less time. Only one of the four reached pool 2’s corresponding reference, at the same update count as pool 2. The single-pool runs came from the preceding session. The final sample had already been scored, so the mixing comparison is exploratory.

These are two samples from one file, with no domain labels. One starting point, two shuffles and one mixing ratio cannot establish a general training discount. Times include warm-up and graph capture and exclude offline preparation and evaluation.

For related work see [curriculum learning in pretraining](https://arxiv.org/abs/2601.21698) and [DoReMi](https://arxiv.org/abs/2305.10429). The project owner flagged data selection costs and asked us to compare time to a common loss. Astra designed and ran the mixture and ordering tests.

---

[All ten runs (CSV)](../benchmarks/13-order-and-mix.csv) · [Progress curves (CSV)](../benchmarks/13-progress.csv) · [Verify the numbers](../benchmarks/README.md)

[Related question · What mattered more, starting weights or training data?](12-what-matters-more-starting-weights-or-training-data.md)

[All 13 questions](README.md) · [Project overview](../README.md)
