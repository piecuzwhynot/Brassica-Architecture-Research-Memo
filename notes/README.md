# Which experiment answers your question?

All 13 notes report measurements on a single RTX 5060. Start with the question closest to your own experiment. [How to check the numbers](../benchmarks/README.md) · [Project overview](../README.md)

## Training speed and memory

| No. | Question | What we saw |
|---|---|---|
| 01 | [Does fused AdamW speed up the whole training step?](01-does-fused-adamw-speed-up-the-whole-step.md) | At 236M parameters both runs sped up. At 94M only one did. |
| 02 | [Does skipping layers help when training time is limited?](02-does-skipping-layers-help-on-a-time-budget.md) | Loss fell under a time limit and rose when both runs saw the same number of tokens. |
| 03 | [Does adding a correction to shared weights help?](03-do-shared-weights-need-a-correction.md) | The rank-16 correction slowed training and increased loss at equal time. |
| 07 | [When do larger batches stop getting faster?](07-when-do-larger-batches-stop-getting-faster.md) | Throughput peaked at 16 sequences per update among the four sizes tested. |
| 09 | [How much GPU memory does gradient accumulation save?](09-how-much-memory-does-gradient-accumulation-save.md) | Splitting a batch four ways saved 20.52% at peak but just 2.45% in steady training. |
| 10 | [Can a larger batch train faster on the same data?](10-can-a-larger-batch-train-faster-on-the-same-data.md) | Doubling the batch from 4 to 8 cut training time by 23.06% and raised peak allocation by 44.35%. |

## Learning rate and gradient clipping

| No. | Question | What we saw |
|---|---|---|
| 04 | [What happens when you halve the learning rate?](04-what-happens-when-you-halve-the-learning-rate.md) | Loss fell in all four short tests. The later change had a larger effect. |
| 08 | [Does cutting the learning rate later help?](08-does-cutting-the-learning-rate-later-help.md) | The schedule that ranked last at the early check finished first. |
| 11 | [Does looser gradient clipping improve predictions?](11-does-looser-gradient-clipping-improve-predictions.md) | Clipping fell from 99.91% to 2.15% of updates. Only one pair showed a clear gain in prediction quality. |

## Training data

| No. | Question | What we saw |
|---|---|---|
| 12 | [What mattered more, starting weights or training data?](12-what-matters-more-starting-weights-or-training-data.md) | Changing the data had a larger effect. Two sections of the validation sample explained most of the gap. |
| 13 | [Can shuffling or mixing data save training time?](13-can-shuffling-or-mixing-data-save-training-time.md) | Reshuffling saved 12.61% on one sample and cost 7.12% more on another. A 50/50 mix had no reliable advantage. |

## What a trained model predicts

| No. | Question | What we saw |
|---|---|---|
| 05 | [Is the token after punctuation harder to predict?](05-is-the-token-after-punctuation-harder-to-predict.md) | Qwen got 65.83% of punctuation tokens right and 43.61% of the tokens that followed. |
| 06 | [What happens if you remove one feed-forward layer?](06-what-if-you-remove-one-feed-forward-layer.md) | All 48 removals raised loss. One layer had the smallest effect on both samples. |

The Qwen tests use a fixed checkpoint. The other studies use Cauliflower. Compare losses only within a matched test. Each note gives the model size, data or time budget, and limits of the comparison.
