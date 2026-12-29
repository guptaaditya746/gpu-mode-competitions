"""Cross-check every timed shape and join to an independent launch trace."""
import json
import statistics
from pathlib import Path

from gpu import same_gpu


def summarize(report, trace, pilot, passes=None):
    same_gpu([trace, report["config"]])
    for key in ("hardware", "torch"):
        if trace[key] != report["config"][key]:
            raise ValueError("unmatched environment")
    launches = {tuple(row["shape"]): row for row in trace["rows"]}
    timings = {tuple(row["shape"]): row for row in report["rows"]}
    if len(launches) != 48 or len(trace["rows"]) != 48 or len(report["rows"]) != 48 or launches.keys() != timings.keys():
        raise ValueError("expected 48 matched shapes")
    seen = {tuple(row["shape"]) for row in pilot["rows"]}
    fresh = [row for shape, row in timings.items() if shape not in seen]
    if len(fresh) != 47:
        raise ValueError("pilot overlap changed")
    groups = {}
    for shape, item in timings.items():
        launch = launches[shape]
        counts = tuple(len(launch[key]) for key in ("separate", "bias"))
        if min(counts) < 1:
            raise ValueError("missing trace")
        ratios = item["ratios"]
        if len(ratios) != 5 or min(ratios) <= 0 or statistics.median(ratios) != item["middle"]:
            raise ValueError("inconsistent timings")
        groups.setdefault(counts, []).append(item)
    lines = ["# Bias dispatch replication", "",
             "Ratio = separate addition time / bias call time. Above 1 favors the bias call.",
             "Each row uses the median of five passes. Launch counts come from a separate trace.",
             "", f'Of the {len(fresh)} new shapes, {sum(r["wins"] == 5 for r in fresh)} favored the bias call in all five passes. '
             f'Geometric mean on new shapes: {statistics.geometric_mean(r["middle"] for r in fresh):.3f}×.',
             "", "| Separate kernels | Bias kernels | Shapes | Five wins | Geometric mean |",
             "|---:|---:|---:|---:|---:|"]
    for (a,b), rows in sorted(groups.items()):
        wins = sum(r["wins"] == 5 for r in rows)
        mean = statistics.geometric_mean(r["middle"] for r in rows)
        lines.append(f"| {a} | {b} | {len(rows)} | {wins} | {mean:.3f}× |")
    lines.extend(["", "| M × K × N | Ratio | Pass range | Wins | Kernels (separate → bias) | Max absolute error |",
                  "|---|---:|---:|---:|---:|---:|"])
    for shape,row in sorted(timings.items(), key=lambda pair: pair[1]["middle"]):
        low, high = min(row["ratios"]), max(row["ratios"])
        a, b = [len(launches[shape][key]) for key in ("separate","bias")]
        dims = " × ".join(map(str,shape))
        lines.append(f'| {dims} | {row["middle"]:.3f}× | {low:.3f}–{high:.3f} | {row["wins"]}/5 | {a} → {b} | {row["worst"]:.5f} |')
    if passes is not None:
        if len(passes) != 5:
            raise ValueError("need five independent passes")
        lines.extend(["", "## Per-process timings", "",
                      "Each row summarizes 51 paired rounds. Intervals bootstrap the paired timing ratios within that process.",
                      "The ratio uses paired medians, so it can differ from the ratio of the two latency columns.",
                      "", "| Pass | M × K × N | Seed | Separate µs | Bias µs | Speedup | Paired interval |",
                      "|---:|---|---:|---:|---:|---:|---:|"])
        for index, sample in enumerate(passes):
            items = sample["items"]
            if sample["config"] != report["config"] or len(items) != len(timings):
                raise ValueError("pass configuration changed")
            if {tuple(item["shape"]) for item in items} != timings.keys():
                raise ValueError("missing shape")
            for item in items:
                shape = tuple(item["shape"])
                if item["speedup"] != timings[shape]["ratios"][index]:
                    raise ValueError("pass order mismatch")
                dims = " × ".join(map(str,shape))
                a,b = item["median_us"]
                lo,hi = item["interval"]
                lines.append(f'| {index+1} | {dims} | {item["seed"]} | {a:.3f} | {b:.3f} | {item["speedup"]:.3f}× | {lo:.3f}–{hi:.3f} |')
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = json.loads(Path("results/dispatch.json").read_text())
    events = json.loads(Path("results/launches.json").read_text())
    pilot = json.loads(Path("results/bias.json").read_text())
    passes = [json.loads(Path(f"runs/dispatch/pass-{i}.json").read_text()) for i in range(5)]
    Path("results/dispatch.md").write_text(summarize(data,events,pilot,passes))
