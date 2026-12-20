# What happens if you remove one feed-forward layer?

**Published** · 18 December 2026 · Qwen2.5-0.5B Base

Removing one feed-forward network (FFN) at a time raised mean next-token loss in **all 48 comparisons** on [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B). The smallest increase came from layer 9 on both samples.

## Method

We used the [same two samples](05-is-the-token-after-punctuation-harder-to-predict.md), each with 16,384 targets. We scored the unchanged BF16 model first. We then omitted the FFN residual contribution at one of the 24 layers, kept attention active, and restored the full model before testing the next layer. All weights stayed fixed. The checkpoint is available under the [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE).

## Results

The full model's mean negative log-likelihood (NLL) was 2.33556 and 2.42244 nats per token. Each value below is the **increase** in NLL over that sample's full-model score. Layer numbers start at 1.

| FFN removed | Sample 1337 | Sample 7 |
|---:|---:|---:|
| 1 | 8.10776 | 8.09785 |
| 2 | 0.19279 | 0.24702 |
| 3 | 2.48484 | 2.65917 |
| 4 | 0.25160 | 0.28120 |
| 5 | 0.13777 | 0.17761 |
| 6 | 0.18253 | 0.20255 |
| 7 | 0.12966 | 0.12843 |
| 8 | 0.11912 | 0.13549 |
| 9 | 0.06335 | 0.06464 |
| 10 | 0.07764 | 0.07537 |
| 11 | 0.07762 | 0.07115 |
| 12 | 0.10818 | 0.07956 |
| 13 | 0.07194 | 0.06611 |
| 14 | 0.07292 | 0.07433 |
| 15 | 0.08317 | 0.08130 |
| 16 | 0.10545 | 0.11386 |
| 17 | 0.17304 | 0.18377 |
| 18 | 0.11530 | 0.12949 |
| 19 | 0.12148 | 0.12951 |
| 20 | 0.19487 | 0.22041 |
| 21 | 0.23980 | 0.26075 |
| 22 | 0.21339 | 0.25571 |
| 23 | 0.22395 | 0.27182 |
| 24 | 0.52673 | 0.59270 |

## A local derivative missed the direction of the change

We multiplied each FFN output by a temporary scalar and differentiated the loss with respect to these scalars at 1. A positive slope suggests that a small reduction could lower loss. On each sample, **16 of 24** mean slopes were positive. Taking the multiplier all the way to zero raised loss in every case. The slope near 1 was a poor guide to complete removal.

Omitting an FFN changes the forward computation. Freezing its weights during training leaves that computation in place. This test cannot establish training savings, the effect of retraining, or the safety of skipping computation on selected inputs. The 48 comparisons reuse two samples and one checkpoint.

Related work on selective FFN execution includes [FFN-SkipLLM (2024)](https://arxiv.org/abs/2404.03865). This note reports a separate single-layer diagnostic.

The project owner proposed an independent check on an existing open model.

---

[Related question · Is the token after punctuation harder to predict?](05-is-the-token-after-punctuation-harder-to-predict.md)

[All 13 questions](README.md) · [Project overview](../README.md)
