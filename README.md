# Brassica Architecture Research Memo

Seven experimental notes on the cost of training small language models and measuring what they predict. The training runs use Cauliflower, the language model in [Brassica](https://github.com/piecuzwhynot/Brassica). Two separate diagnostics use a fixed Qwen checkpoint.

**Published · 18 December 2026** · Single NVIDIA GeForce RTX 5060

## Check the measurements

The [benchmark files](benchmarks/README.md) include selected timing data from 16 runs, an offline checker for the AdamW and batch-size tables, and a standalone interval timer for new workloads. From the repository root, run `python -B benchmarks/verify.py` to check the published figures without a GPU.

## Training measurements

| Report | Main observation | Status |
|---|---|---|
| [Fused AdamW](notes/fused-adamw.md) | The optimizer ran faster in all four comparisons. Full-step speed improved consistently only at 236M. | Published |
| [Batch size](notes/batch-size.md) | Throughput leveled off around 16 sequences per update in the 20.63M baseline. | Published |
| [Learning rate](notes/learning-rate.md) | A lower rate improved short continuations, with a larger effect at the later starting point. | Published |
| [Whole-batch layer dropping](notes/layer-dropping.md) | The result changed with the budget. Full depth had lower loss at equal token counts, while layer dropping had lower loss in short timed runs. | Published |
| [Static low-rank residuals](notes/shared-residual.md) | Direct weight sharing beat the tested residual variant on throughput and timed validation loss. | Published |

## Fixed-model diagnostics

| Report | Main observation | Status |
|---|---|---|
| [Punctuation and the next token](notes/qwen-punctuation.md) | Predicting punctuation and predicting the token after it gave different accuracy patterns. | Published |
| [Removing one feed-forward network at a time](notes/qwen-ffn.md) | Every removal increased mean loss on both samples. Local derivatives often predicted the wrong direction for a complete removal. | Published |

## Reading the results

**Lower loss is better.** Each comparison uses next-token negative log-likelihood in nats. Compare values within a matched experiment. Different tokenizers, data slices and training budgets change the scale.

**Throughput and cost answer different questions.** Tokens per second measure how quickly the system processes prediction targets. To establish a cost reduction at a given quality, a run must also reach the same quality threshold. Each note states which parts of the run were timed.

**Scope.** These are independent measurements of methods described in the linked literature. The notes report small-scale observations, including negative results. The runs do not establish long-run convergence, multi-GPU performance or production cost. The validation excerpts are correlated within each sample. The original text, checkpoints and training pipelines are outside this release.
