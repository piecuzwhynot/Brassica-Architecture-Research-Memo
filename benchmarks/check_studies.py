"""Recompute comparisons in notes 08 through 13 with the Python standard library."""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent


def load(name, size):
    with (BASE / (name + ".csv")).open(encoding="ascii", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == size, name
    for row in rows:
        for key, value in row.items():
            if key not in ("data", "order") and value:
                row[key] = float(value)
                assert isfinite(row[key]), (name, key)
    return rows


def pick(rows, **conditions):
    result = [r for r in rows if all(r[k] == v for k, v in conditions.items())]
    assert result, conditions
    return result


def avg(rows, key):
    return mean(r[key] for r in rows)


def change(before, after):
    return 100 * (after / before - 1)


def rates():
    rows = load("08-rate-screen", 10)
    settings = {(r["second_cut_after"], r["fraction_kept"]) for r in rows}
    assert len(settings) == 5
    later = pick(rows, second_cut_after=10240)
    standard = pick(rows, second_cut_after=8192, fraction_kept=0.5)
    for key, rank, baseline, delayed in (("loss_at_10240", max, 3.50802, 3.55339),
                                         ("loss_at_20480", min, 3.38250, 3.37147)):
        means = [avg(pick(rows, second_cut_after=s, fraction_kept=f), key) for s, f in settings]
        assert round(avg(standard, key), 5) == baseline
        assert round(avg(later, key), 5) == delayed and avg(later, key) == rank(means)
    follow = load("08-rate-follow-up", 4)
    for pair, hits in ((1, ["", ""]), (2, [18176, 16896])):
        runs = sorted(pick(follow, pair=pair), key=lambda x: x["second_cut_after"])
        assert runs[1]["final_loss"] < runs[0]["final_loss"]
        assert [r["two_checks_at_3_40_step"] for r in runs] == hits
    print("08  Later cut ranked last at 10,240 and first at 20,480. One pair met the time target.")


def accumulation():
    rows = load("09-accumulation", 6)
    series = []
    for m in (4, 2, 1):
        pair = pick(rows, sequences_per_pass=m)
        assert len(pair) == 2 and all(m * r["passes"] == 4 for r in pair)
        rate = mean(r["steady_targets"] / r["steady_seconds"] for r in pair)
        series.append([avg(pair, k) for k in ("train_peak_mib", "steady_peak_mib", "with_eval_peak_mib")] + [rate])
    values = [round(change(a, b), 2) for a, b in zip(series[0], series[2])]
    assert values == [-20.52, -2.45, -12.02, -52.32], values
    print("09  Four passes vs one (%), training peak, steady peak, peak with validation, throughput", values)


def batches():
    rows = load("10-batch-size", 4)
    times, peaks, speeds = [], [], []
    for batch in (4, 8):
        group = pick(rows, sequences=batch)
        assert all(r["updates"] * batch * 255 == r["targets"] == 25067520 for r in group)
        times.append(avg(group, "train_seconds"))
        peaks.append(max(r["train_peak_mib"] for r in group))
        speeds.append(sum(r["targets"] for r in group) / sum(r["train_seconds"] for r in group))
    result = [round(change(*metric), 2) for metric in (times, peaks, speeds)]
    assert result == [-23.06, 44.35, 29.97], result
    print("10  Eight vs four (%), training time, memory, throughput", result)


def clipping():
    rows = load("11-clipping", 6)
    counts = []
    for limit in (1, 1.5, 2):
        group = pick(rows, limit=limit)
        count = sum(r["steps_above_limit"] for r in group)
        total = sum(r["steps"] for r in group)
        assert total == 24576
        counts.append(count)
        print(f"11  Limit {limit:g} exceeded on {100*count/total:.2f}% of steps, {avg(group, 'train_seconds'):.2f} s")
    assert counts == [24554, 11958, 528]


def starting_points():
    rows = load("12-starts-and-pools", 4)
    sections = load("12-validation-sections", 16)
    contrasts = [avg(pick(rows, **{key: 1}), "final_loss") - avg(pick(rows, **{key: 2}), "final_loss")
                 for key in ("pool", "start")]
    gap = [s["pool1_loss"] - s["pool2_loss"] for s in sections]
    assert abs(mean(gap) - contrasts[0]) < 0.000003
    share = 100 * sum(gap[:2]) / sum(gap)
    assert [round(x, 5) for x in contrasts] == [0.21271, -0.01031]
    assert round(share, 2) == 91.96
    print(f"12  Pool gap {contrasts[0]:.5f} nats, first two sections account for {share:.2f}%")


def crossing(curve, goal, consecutive):
    streak = 0
    for row in curve:
        streak = streak + 1 if row["progress_loss"] <= goal else 0
        if streak == consecutive:
            return row["train_seconds"]
    return None


def orders():
    rows = load("13-order-and-mix", 10)
    cps = load("13-progress", 650)
    runs = {}
    for r in rows:
        key = r["data"], r["order"]
        curve = pick(cps, data=key[0], order=key[1])
        assert [p["step"] for p in curve] == list(range(4096, 12289, 128))
        assert all(i["train_seconds"] < j["train_seconds"] for i, j in zip(curve, curve[1:]))
        assert curve[-1]["progress_loss"] == r["progress_loss"]
        assert curve[-1]["train_seconds"] == r["train_seconds"]
        assert key not in runs
        runs[key] = curve
    for pool, expected in (("pool1", [7.12, None]), ("pool2", [-12.61, -9.36])):
        a = runs[pool, "original"]
        b = runs[pool, "reshuffled"]
        goal = a[-1]["progress_loss"]
        for n, wanted in enumerate(expected, 1):
            first, second = crossing(a, goal, n), crossing(b, goal, n)
            actual = None if second is None else round(change(first, second), 2)
            assert actual == wanted
            print(f"13  {pool}, {n} qualifying checks, time change (%)", actual if actual is not None else "missed")
        for order in ("original", "reshuffled"):
            reference = runs[pool, order]
            times = [crossing(c, reference[-1]["progress_loss"], 1)
                     for c in (reference, runs["mix1", order], runs["mix2", order])]
            print("    Same-order first hits (seconds)", pool, order,
                  [round(s, 2) if s is not None else "missed" for s in times])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    for check in (rates, accumulation, batches, clipping, starting_points, orders):
        check()
    print("All six measurement checks passed.")
