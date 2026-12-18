"""Measure repeated work in equal-sized intervals using only the standard library."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Callable, Optional, Tuple


@dataclass(frozen=True)
class Measurement:
    seconds: Tuple[float, ...]
    steps_per_interval: int
    targets_per_step: int

    @property
    def timed_steps(self) -> int:
        return len(self.seconds) * self.steps_per_interval

    @property
    def mean_step_ms(self) -> float:
        return 1000 * sum(self.seconds) / self.timed_steps

    @property
    def targets_per_second(self) -> float:
        return self.timed_steps * self.targets_per_step / sum(self.seconds)


def measure(
    step: Callable[[], object],
    *,
    warmup_steps: int,
    intervals: int,
    steps_per_interval: int,
    targets_per_step: int,
    synchronize: Optional[Callable[[], None]] = None,
) -> Measurement:
    """Time a fixed number of calls, including any data preparation done in step.

    For asynchronous work, pass a function that waits for all work on the
    measured device. It runs immediately before and at the end of each interval.
    The final wait is part of elapsed time. Warm-up calls advance the workload.
    """
    for name, value, minimum in (
        ("warmup_steps", warmup_steps, 0),
        ("intervals", intervals, 1),
        ("steps_per_interval", steps_per_interval, 1),
        ("targets_per_step", targets_per_step, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")

    for _ in range(warmup_steps):
        step()

    durations = []
    for _ in range(intervals):
        if synchronize is not None:
            synchronize()
        start = perf_counter()
        for _ in range(steps_per_interval):
            step()
        if synchronize is not None:
            synchronize()
        elapsed = perf_counter() - start
        if not isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("Invalid timer interval. Try more steps per interval.")
        durations.append(elapsed)
    return Measurement(tuple(durations), steps_per_interval, targets_per_step)
