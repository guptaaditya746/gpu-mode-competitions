"""Cross-check every timed shape and join to an independent launch trace."""
import json
import statistics
from pathlib import Path


def summarize(report, trace, pilot):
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
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = json.loads(Path("results/dispatch.json").read_text())
    events = json.loads(Path("results/launches.json").read_text())
    pilot = json.loads(Path("results/bias.json").read_text())
    Path("results/dispatch.md").write_text(summarize(data,events,pilot))
