"""Offline checks with a simulated clock. No training or device access."""
import unittest
from unittest.mock import patch

from intervals import measure


class TimingTests(unittest.TestCase):
    def test_warmup_synchronization_and_pooled_rate(self):
        events = []
        ticks = iter([20.0, 20.5, 21.0, 22.5])

        def clock():
            events.append("clock")
            return next(ticks)

        with patch("intervals.perf_counter", clock):
            result = measure(
                lambda: events.append("step"),
                warmup_steps=1, intervals=2, steps_per_interval=2, targets_per_step=50,
                synchronize=lambda: events.append("sync"),
            )
        interval = ["sync", "clock", "step", "step", "sync", "clock"]
        self.assertEqual(events, ["step"] + interval * 2)
        self.assertEqual(result.seconds, (0.5, 1.5))
        self.assertEqual(result.timed_steps, 4)
        self.assertEqual(result.mean_step_ms, 500)
        self.assertEqual(result.targets_per_second, 100)

    def test_invalid_settings_do_not_advance_work(self):
        settings = dict(warmup_steps=1, intervals=2, steps_per_interval=3, targets_per_step=4)
        for name, value in (("warmup_steps", -1), ("intervals", 0),
                            ("steps_per_interval", 1.5), ("targets_per_step", False)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                measure(lambda: self.fail("Unexpected step"), **{**settings, name: value})

    def test_no_clock_progress(self):
        with patch("intervals.perf_counter", return_value=1.0), self.assertRaises(RuntimeError):
            measure(lambda: None, warmup_steps=0, intervals=1, steps_per_interval=1,
                    targets_per_step=1)


if __name__ == "__main__":
    unittest.main()
