"""Chart of the bias pilot: median time per shape, separate add versus bias inside the call."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, GRAY, INK, MUTED = "#005E73", "#B44316", "#8A8FA3", "#1F2230", "#6B6F80"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12})

data = json.loads(Path("results/bias.json").read_text())
rows = sorted(data["rows"], key=lambda r: r["speedup"])
fig, ax = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
for y, r in enumerate(rows):
    slow, fast = r["median_us"]
    ax.plot([fast, slow], [y, y], color="#D5D8E0", lw=4, zorder=1, solid_capstyle="round")
    ax.scatter(slow, y, s=70, color=GRAY, zorder=2, label="linear, then + bias" if y == 0 else None)
    ax.scatter(fast, y, s=70, color=TEAL, zorder=3, label="linear with bias (one call)" if y == 0 else None)
    ax.text(slow + 2.5, y, f"{r['speedup']:.2f}x faster", va="center", fontsize=9, color=MUTED)
ax.set_yticks(range(len(rows)), ["{} x {} x {}".format(*r["shape"]) for r in rows])
ax.set_xlim(0, max(r["median_us"][0] for r in rows) * 1.22)
ax.set_xlabel("median time per call (microseconds, lower is better)")
ax.set_ylabel("matrix shape  M x K x N")
ax.grid(axis="x", color="#ECEDF1")
ax.legend(frameon=False, loc="center right")
ax.set_title("Adding the bias inside the call was faster on all six shapes")
fig.text(0.01, -0.04, f"Median of 51 paired timings of 100 calls each, order shuffled. BF16 on {data['device']}, "
         f"PyTorch {data['torch']}. A local test, not the competition harness.", fontsize=8, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/bias.png", dpi=200, bbox_inches="tight")
