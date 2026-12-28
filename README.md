# Brassica Architecture Research Memo

**Which changes help a small language model learn more in the same time?** We measure training speed, GPU memory and prediction quality. The training experiments use Cauliflower, the language model in [Brassica](https://github.com/piecuzwhynot/Brassica). Two separate tests examine a fixed Qwen2.5-0.5B checkpoint.

[Browse all 13 questions](notes/README.md) · [Check the measurements](benchmarks/README.md) · [Try the interval timer](benchmarks/intervals.py)

## What are these notes?

These 13 notes ask which changes help a small language model learn more in the same time, and what each change does to training speed, GPU memory and prediction quality. Eleven studies train Cauliflower and change the optimizer, layer skipping, shared feed-forward weights, batch size, gradient accumulation, learning rate, gradient clipping, starting weights, or the order and mixture of the training data. Two separate tests keep a Qwen2.5-0.5B checkpoint fixed and look at punctuation predictions and at removing one feed-forward network at a time. The [question index](notes/README.md) lists every note.

Two points run through the notes:

- A faster step is not by itself a lower cost to a given quality. As stated under "Read the numbers", time to a reference loss also depends on how many updates the run needs. A short timing result does not establish that cost.
- Results can depend on the budget and on the sample. Skipping layers raised loss at equal token counts and lowered it under a short time limit. Reshuffling the training data reached a reference loss sooner on one sample and later on another.

## How the comparisons were run

- **Matched conditions where a setting is under test.** Training comparisons keep the starting weights and the training examples fixed within a pair when the note says so, and change the setting under test. The two Qwen tests score the same fixed checkpoint on two samples.
- **Run order reversed where timing could be affected.** Several timed comparisons run the second pair in the opposite order, including the fused AdamW, shared-weight, batch-size, gradient-accumulation, learning-rate and clipping studies.
- **Equal data and equal time kept separate.** Where both were measured, results at equal token counts and results under a time limit are reported separately, because a faster run can process more tokens in the same time.
- **Results that went against a change are kept.** The notes report those outcomes as they came out, including the rank-16 correction losing to direct weight sharing, every feed-forward removal increasing loss, and a reshuffle that helped one training sample and hurt the other.

## Start with your constraint

| If you want to… | Read this experiment | Main result |
|---|---|---|
| Train on the same data in less time | [Can a larger batch train faster?](notes/10-can-a-larger-batch-train-faster-on-the-same-data.md) | Moving from 4 to 8 sequences saved 23.06% of training time and raised peak memory allocation by 44.35%. |
| Fit a batch into less memory | [How much does gradient accumulation save?](notes/09-how-much-memory-does-gradient-accumulation-save.md) | The biggest saving came during startup. Steady training used only 2.45% less memory. |
| Decide when to reduce the learning rate | [Does a later cut help?](notes/08-does-cutting-the-learning-rate-later-help.md) | The schedule that looked worst midway through the first test finished first. |
| Check whether a speedup holds up | [Can shuffling or mixing data save time?](notes/13-can-shuffling-or-mixing-data-save-training-time.md) | Shuffling reached the reference loss sooner on one sample and later on another. |
| Understand a model’s mistakes | [Is the token after punctuation harder to predict?](notes/05-is-the-token-after-punctuation-harder-to-predict.md) | Qwen’s accuracy depended on which side of a punctuation mark we measured. |

## New on 20 December 2026

Six new reports cover [learning-rate timing](notes/08-does-cutting-the-learning-rate-later-help.md), [gradient accumulation](notes/09-how-much-memory-does-gradient-accumulation-save.md), [batch size](notes/10-can-a-larger-batch-train-faster-on-the-same-data.md), [gradient clipping](notes/11-does-looser-gradient-clipping-improve-predictions.md), [initial weights and data](notes/12-what-matters-more-starting-weights-or-training-data.md), and [data order and mixtures](notes/13-can-shuffling-or-mixing-data-save-training-time.md).

The [question index](notes/README.md) also links to the earlier optimizer, layer skipping, weight sharing and prediction tests. If you bookmarked an earlier filename, the [original seven notes](https://github.com/piecuzwhynot/Brassica-Architecture-Research-Memo/tree/de20fddf729e90c0a3e37267559d3fbf9b811995/notes) remain available.

## Read the numbers

**Lower loss means better predictions on the sample being scored.** We report next-token negative log-likelihood in nats. Results on different samples can move in opposite directions. A lower score alone does not establish better task performance.

**Measure speed and learning separately.** Throughput counts prediction targets per second. Time to a reference loss also depends on how many updates the run needs. We report misses and timing boundaries so readers can see which comparisons held up.

These are small-scale tests of existing ideas. The project owner contributed research questions and evaluation criteria. Astra, the project’s AI research assistant, helped design, run and check experiments. Each note credits relevant prior work. The [public measurements and Python tools](benchmarks/README.md) support arithmetic checks without a GPU. Model weights, training text and full training programs are outside this release.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
