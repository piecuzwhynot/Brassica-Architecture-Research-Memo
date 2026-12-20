# Is the token after punctuation harder to predict?

**Published** · 18 December 2026 · Qwen2.5-0.5B Base

On 32,768 next-token predictions, [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B) got **65.83%** right when the target was punctuation. Immediately after punctuation, its accuracy was **43.61%**. Moving the label by one position reversed the pattern.

## Results

| Which token defines the group? | Group | Targets | Top-1 accuracy | Mean NLL (nats) |
|---|---|---:|---:|---:|
| Next token, known only when scoring | Punctuation | 4,366 | 65.83% | 1.2940 |
| Next token, known only when scoring | Other | 28,402 | 48.72% | 2.5458 |
| Last token already read | Punctuation | 4,373 | 43.61% | 2.9384 |
| Last token already read | Other | 28,395 | 52.14% | 2.2929 |

Each pair of rows partitions the same predictions. Top-1 accuracy counts how often the most probable token matched the target. Lower negative log-likelihood (NLL) means the model assigned higher probability to the true next token.

## Method and limits

We drew two disjoint sets of 64 windows from one validation corpus, using sampling seeds 1337 and 7. We re-encoded the text with Qwen's tokenizer and scored 256 targets per window with the full model in BF16. We pooled by target count. The two samples showed the same direction of change. They used one fixed checkpoint under the [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE).

We decoded each token separately, trimmed whitespace and counted it as punctuation if the remaining string was nonempty and every character belonged to a Unicode punctuation category. This rule can miss punctuation split across multiple byte tokens. We did not stratify by language.

Only the last token already read is available when deciding how much computation to spend on the next prediction. Using the upcoming token's category would leak the answer. These averages do not establish that punctuation causes the difference or that the pattern holds in other corpora.

The project owner suggested testing a small, publicly available model as an independent check.

---

[Related question · What happens if you remove one feed-forward layer?](06-what-if-you-remove-one-feed-forward-layer.md)

[All 13 questions](README.md) · [Project overview](../README.md)
