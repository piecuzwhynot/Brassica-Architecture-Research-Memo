"""Check reported aggregates against the accompanying selected measurements."""
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent

# Full step (ms), AdamW update (ms), validation NLL, in default then fused order.
ADAM = {
    ("94M", 1337): ((97.58, 22.99, 5.54443), (100.16, 8.03, 5.53976), 0.974),
    ("94M", 7): ((82.48, 22.28, 5.65758), (76.46, 7.91, 5.65282), 1.079),
    ("236M", 1337): ((176.02, 57.71, 6.02357), (139.58, 20.00, 5.90519), 1.261),
    ("236M", 7): ((166.70, 56.50, 5.91535), (127.68, 19.81, 5.93572), 1.306),
}

# Sequences per update, then targets/s, validation NLL and reserved MiB for each seed.
BATCH = {
    4: ((70375, 4.74760, 734), (70093, 5.00492, 782)),
    8: ((90983, 4.77586, 1086), (95513, 5.02008, 1052)),
    16: ((95746, 4.87566, 1698), (99754, 5.10945, 1694)),
    32: ((94158, 5.04539, 2918), (99044, 5.27016, 2906)),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def columns(prefix, count):
    return [f"{prefix}_{i}" for i in range(1, count + 1)]


def rows(name, fields):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == fields, f"Unexpected columns in {name}")
        for row in reader:
            check(None not in row and all(row.values()), f"Malformed row in {name}")
            yield row


def positive(text):
    value = float(text)
    check(math.isfinite(value) and value > 0, "Expected a positive finite value")
    return value


def adam():
    step = columns("step_ms", 3)
    update = columns("update_ms", 16)
    fields = ["model", "seed", "method", *step, *update, "validation_nll"]
    measured = {}
    for row in rows("fused-adamw.csv", fields):
        key = row["model"], int(row["seed"]), row["method"]
        check(key not in measured, f"Duplicate run {key}")
        measured[key] = (mean(positive(row[k]) for k in step),
                         mean(positive(row[k]) for k in update),
                         positive(row["validation_nll"]))
    methods = ("default", "fused")
    check(set(measured) == {(*k, m) for k in ADAM for m in methods}, "Unexpected AdamW runs")
    for key, (default, fused, ratio) in ADAM.items():
        for method, expected in zip(methods, (default, fused)):
            full, opt, nll = measured[(*key, method)]
            check((round(full, 2), round(opt, 2), round(nll, 5)) == expected,
                  f"AdamW mismatch for {key} {method}")
        speed = measured[(*key, "default")][0] / measured[(*key, "fused")][0]
        check(round(speed, 3) == ratio, f"Speed ratio mismatch for {key}")
        print(f"{key[0]} seed {key[1]}  {speed:.3f}x  step time change {(1/speed-1)*100:+.1f}%")


def batch():
    intervals = columns("interval_s", 4)
    fields = ["seed", "sequences_per_update", "updates", "timed_targets",
              *intervals, "peak_reserved_mib", "validation_nll"]
    rates = {}
    seeds = (1337, 7)
    for row in rows("batch-size.csv", fields):
        size, seed = int(row["sequences_per_update"]), int(row["seed"])
        key = size, seed
        check(size in BATCH and seed in seeds and key not in rates, f"Unexpected run {key}")
        check(size * int(row["updates"]) == 2048, f"Update count mismatch {key}")
        targets = int(row["timed_targets"])
        check(targets == (2048 - 256) * 255, f"Target count mismatch {key}")
        rates[key] = targets / sum(positive(row[k]) for k in intervals)
        observed = (round(rates[key]), round(positive(row["validation_nll"]), 5),
                    int(row["peak_reserved_mib"]))
        check(observed == BATCH[size][seeds.index(seed)], f"Batch mismatch for {key}")
    check(len(rates) == 8, "Missing batch runs")
    for size in BATCH:
        rate = mean(rates[size, seed] for seed in seeds)
        print(f"Batch {size:2}  {rate:,.0f} targets/s")


if __name__ == "__main__":
    adam()
    batch()
    print("PASS  8 AdamW runs, 4 speed ratios and 8 batch runs match both report tables.")
