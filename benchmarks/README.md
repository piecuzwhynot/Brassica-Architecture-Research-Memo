# Checking two Cauliflower measurements

**Published · 18 December 2026** · Single NVIDIA GeForce RTX 5060

This directory contains selected measurements from 16 runs and two small Python tools. The [verification script](verify.py) recalculates the published timing tables. The [interval timer](intervals.py) is a new standalone example for measuring your own workload. The original training programs are outside this release.

## Recalculate the reported numbers

From the repository root, run the following commands with Python 3.9 or later. Both work offline using the standard library. Neither command trains a model or requires a GPU.

```sh
python -B benchmarks/verify.py
python -B benchmarks/test_intervals.py
```

The first command checks both CSVs against the rounded values in the two reports as published on 18 December 2026. The second tests the generic timer using a simulated clock.

### [Fused AdamW](../notes/fused-adamw.md)

[Eight runs](fused-adamw.csv) cover two sizes, two seeds and two optimizer implementations. Each `step_ms` value is the mean milliseconds per full training step in one synchronized interval of 12 steps. Average the three intervals, then divide the default time by the fused time for the speed ratio. The 16 `update_ms` fields record individual optimizer updates in a separate CUDA event interval. Average those values separately.

For the 236M model, the full-step speed ratios round to 1.261× and 1.306×. At 94M one comparison slowed down. The CSV includes all four comparisons.

### [Batch size](../notes/batch-size.md)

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

## Limits

The 184 timing values comprise 24 full-step interval means, 128 optimizer events and 32 batch intervals. The verification script checks the timing arithmetic and transcription of the recorded validation averages and peak memory readings. It cannot recover predictions or remeasure memory. The data exclude the separate first-update diagnostic, source text, model weights and full run logs.
