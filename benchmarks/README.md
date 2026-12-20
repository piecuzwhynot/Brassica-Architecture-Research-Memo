# Check the measurements

[All research questions](../notes/README.md) · [Project overview](../README.md)

These tools run offline with Python 3.9 or later and the standard library. They read selected measurements and recompute comparisons. They do not train a model or require a GPU.

## Six studies published on 20 December 2026

```sh
python -B benchmarks/check_studies.py
```

| Question | Data | What the rows mean |
|---|---|---|
| [08 · When to cut the learning rate](../notes/08-does-cutting-the-learning-rate-later-help.md) | [Screen](08-rate-screen.csv) · [Follow-up](08-rate-follow-up.csv) | The second cut retains a fraction of the previous rate. A blank time means the run missed the two-check target. Pair numbers restart for the follow-up. |
| [09 · How much memory accumulation saves](../notes/09-how-much-memory-does-gradient-accumulation-save.md) | [Timing and memory](09-accumulation.csv) | All updates use four sequences. Steady measurements exclude warm-up and graph capture. Training peaks include them. |
| [10 · Training on equal data](../notes/10-can-a-larger-batch-train-faster-on-the-same-data.md) | [Batch sizes](10-batch-size.csv) | Each pair shares starting weights and example order. Combine both times before dividing total targets by seconds. |
| [11 · How much to clip](../notes/11-does-looser-gradient-clipping-improve-predictions.md) | [Gradient clipping](11-clipping.csv) | Counts cover 12,288 updates per run. Wins compare each setting with 1.0 across 65 progress checks and 16 final sections. |
| [12 · Starting weights or data](../notes/12-what-matters-more-starting-weights-or-training-data.md) | [Four combinations](12-starts-and-pools.csv) · [Sections](12-validation-sections.csv) | Each section averages the two starts per training pool. The matching diagonal runs also appear in note 10. |
| [13 · Shuffling and mixing](../notes/13-can-shuffling-or-mixing-data-save-training-time.md) | [Run summaries](13-order-and-mix.csv) · [Progress](13-progress.csv) | Six single-pool runs and four mixes each have 65 progress scores. A separate final sample measures prediction quality. Only the mixes have scores for the extra sample. |

Times are seconds. Memory is PyTorch allocation in MiB. Loss is mean next-token negative log-likelihood in nats per prediction. Labels identify matched runs within a comparison. Training times include warm-up, transfers and graph capture where used. Data preparation and independent evaluation are separate.

Progress times show when a score was observed. The exact crossing can fall between checks. The checker compares recorded scores before display rounding. These tables omit text, per-example predictions, weights and system logs. They support verification of reported arithmetic. They cannot independently reproduce a training run.

## Recalculate the original AdamW and batch timing tables

From the repository root, run the following commands with Python 3.9 or later. Both work offline using the standard library. Neither command trains a model or requires a GPU.

```sh
python -B benchmarks/verify.py
python -B benchmarks/test_intervals.py
```

The first command checks the original two CSVs against the rounded values in the two reports as published on 18 December 2026. The second tests the generic timer using a simulated clock.

### [Fused AdamW](../notes/01-does-fused-adamw-speed-up-the-whole-step.md)

[Eight runs](fused-adamw.csv) cover two sizes, two seeds and two optimizer implementations. Each `step_ms` value is the mean milliseconds per full training step in one synchronized interval of 12 steps. Average the three intervals, then divide the default time by the fused time for the speed ratio. The 16 `update_ms` fields record individual optimizer updates in a separate CUDA event interval. Average those values separately.

For the 236M model, the full-step speed ratios round to 1.261× and 1.306×. At 94M one comparison slowed down. The CSV includes all four comparisons.

### [Batch size](../notes/07-when-do-larger-batches-stop-getting-faster.md)

[Eight baseline runs](batch-size.csv) cover four batch sizes and two seeds. Each run consumed 2,048 sequences of 255 prediction targets. The first 256 sequences warmed up the model. Divide the remaining 456,960 targets by the sum of the four `interval_s` values to get throughput for each run. Average the two seed rates for each batch size. The mean is 97,750 targets/s at batch size 16 and 96,601 at 32. Batch size 64 was skipped.

## Time a new workload

Run this example from the `benchmarks` directory. It measures a CPU operation on synthetic values. Its units are elements per second. Its results are unrelated to the Cauliflower measurements.

```python
from intervals import measure

values = tuple(range(4096))
result = measure(
    lambda: sum(values),
    warmup_steps=5,
    intervals=4,
    steps_per_interval=100,
    targets_per_step=len(values),
)
print(result.seconds)
print(result.mean_step_ms, result.targets_per_second)
```

To measure training, supply a callable that performs one update. Count the prediction targets actually scored in each step. Keep that count fixed within a run. For asynchronous GPU work, supply a synchronization callback that waits for the correct device, such as `synchronize=torch.cuda.synchronize` for a single current CUDA device. The timer waits at each interval boundary. It includes the final wait and any input transfer done by the callable. It measures total elapsed wall time for each interval. Individual optimizer events require separate instrumentation.

When comparing two configurations, match the initial state and input order, include the same warm-up exposure and alternate which configuration runs first. Keep validation separate from throughput timing. For a cost-to-quality comparison, account for validation and other overhead as well.

## Limits of the original two timing tables

The 184 timing values comprise 24 full-step interval means, 128 optimizer events and 32 batch intervals. The verification script checks the timing arithmetic and transcription of the recorded validation averages and peak memory readings. It cannot recover predictions or remeasure memory. The data exclude the separate first-update diagnostic, source text, model weights and full run logs.
