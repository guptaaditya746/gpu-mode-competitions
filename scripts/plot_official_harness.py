"""Chart of results/official_harness.json -> docs/figures/official_harness.png.

Left: did each submission pass the official checker (test mode, ranked leaderboard run,
leaderboard mode on every benchmark case)? Right: speed of our submission relative to
the baseline, per benchmark case (local, shared GPU).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1F2230", "#6B6F80", "#ECEDF1"
PASS, FAIL, NOTRUN = "#008a17", "#d03b3b", "#B8BCC8"
BLUE, LIGHT = "#257de0", "#9cc3ef"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 11})

data = json.loads((ROOT / "results" / "official_harness.json").read_text())
problems = list(data["problems"])


def status(value):
    return {True: ("pass", PASS), False: ("fail", FAIL)}.get(value, ("not run\n(over cap)", NOTRUN))


def every_case(row):
    cases = row["leaderboard_mode_every_case"]
    if not cases:
        return None, ""
    ok = sum(c["check"] == "pass" for c in cases)
    bad = sum(c["check"] == "fail" for c in cases)
    skipped = len(cases) - ok - bad
    text = f"{ok}/{len(cases)}\npass" + (f"\n{skipped} over cap" if skipped else "")
    return (False if bad else True if ok else None), text


columns = ["official\nexample\ntest", "official\nexample\nranked", "ours\ntest", "ours\nranked", "ours\nall cases\n(leaderb.)"]
fig = plt.figure(figsize=(13, 6.4), layout="constrained")
grid = fig.add_gridspec(1, 2, width_ratios=[0.95, 1])
ax = fig.add_subplot(grid[0])
for y, p in enumerate(problems):
    row = data["problems"][p]
    off, own = row["official_submission"] or {}, row["our_submission"] or {}
    cells = [status(off.get("test_pass")), status(off.get("ranked_leaderboard_pass")),
             status(own.get("test_pass")), status(own.get("ranked_leaderboard_pass"))]
    val, text = every_case(row)
    label, color = status(val)
    cells.append((text or label, color))
    if off.get("test_pass") is False:
        cells[1] = ("skipped\n(test failed)", NOTRUN)
    if not own:
        cells[2] = cells[3] = cells[4] = ("none", NOTRUN)
    for x, (label, color) in enumerate(cells):
        ax.add_patch(plt.Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, color=color, alpha=0.9 if color != NOTRUN else 0.5,
                                   lw=0))
        ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=7.5,
                color="white" if color in (PASS, FAIL) else INK, fontweight="bold" if color == FAIL else None)
ax.set_xlim(0, len(columns))
ax.set_ylim(len(problems), 0)
ax.set_xticks([i + 0.5 for i in range(len(columns))], columns, fontsize=8.5)
ax.xaxis.tick_top()
ax.set_yticks([i + 0.5 for i in range(len(problems))], problems)
ax.tick_params(length=0)
for side in ("left", "bottom"):
    ax.spines[side].set_visible(False)
ax.set_title("Did it pass the official checker?\n(ranked = last benchmark case, as the board ranks)", pad=48)

ax2 = fig.add_subplot(grid[1])
labels, y = [], 0
for p in problems:
    comp = data["problems"][p]["timing"]
    if not comp:
        continue
    base = "official example" if comp["baseline"] == "official" else "our plain-PyTorch baseline"
    for case in comp["cases"]:
        short = case["spec"].replace("seed: ", "s").split("; s")[0].replace("; ", ", ")
        labels.append(f"{p}  {short}")
        if "speedup" in case:
            for r in case["speedup_per_round"]:
                ax2.scatter(r, y, s=14, color=LIGHT, zorder=2)
            ax2.scatter(case["speedup"], y, s=46, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
        else:
            ax2.text(1.15, y, "not timed: over the memory cap", va="center", ha="left", fontsize=7.5,
                     color=MUTED)
        y += 1
    if comp["geomean_speedup"]:
        ax2.text(1.02, y - 1, f"geo-mean {comp['geomean_speedup']:.2f}x vs {base}", transform=ax2.get_yaxis_transform(),
                 va="center", fontsize=8, color=INK, clip_on=False)
    ax2.axhline(y - 0.5, color=GRID, lw=1)
ax2.axvline(1, color=MUTED, lw=1, ls="--")
ax2.set_xscale("log")
lo = min([0.5] + [r for p in problems if data["problems"][p]["timing"] for c in data["problems"][p]["timing"]["cases"]
                  for r in c.get("speedup_per_round", [])])
hi = max([2] + [r for p in problems if data["problems"][p]["timing"] for c in data["problems"][p]["timing"]["cases"]
                for r in c.get("speedup_per_round", [])])
ax2.set_xlim(lo / 1.3, hi * 1.3)
ax2.set_yticks(range(len(labels)), labels, fontsize=7.5)
ax2.set_ylim(len(labels) - 0.5, -0.5)
ax2.set_xlabel("speed-up of our submission (baseline time / our time, log scale; >1 = ours faster)")
ax2.grid(axis="x", color=GRID, which="both")
ax2.scatter([], [], s=46, color=BLUE, label="median of 3 rounds")
ax2.scatter([], [], s=14, color=LIGHT, label="each round")
ax2.legend(frameon=False, loc="lower right", fontsize=8)
ax2.set_title("Speed per benchmark case, timed side by side")
g = data["gpu"]
fig.text(0.0, -0.03, f"{data['label']}. {g['name']} ({g['memory_gib']} GiB), shared with other jobs. "
         f"torch {data['versions']['torch']}, triton {data['versions']['triton']}, reference-kernels "
         f"{data['reference_kernels']['commit'][:10]}. GPU memory cap 4-10 GB per process.\n"
         "The huge grayscale and histogram ratios come from a CPU-GPU wait inside the official example, made worse by "
         "other jobs on the shared GPU: they will not hold on the server.", fontsize=8, color=MUTED)
out = ROOT / "docs" / "figures" / "official_harness.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print("wrote", out.relative_to(ROOT))
