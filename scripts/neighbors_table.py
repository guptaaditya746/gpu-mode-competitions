"""Render the post-replication alignment sweep, preserving the original grid."""
from pathlib import Path
import json
import statistics

def render(rows):
    by_shape = {tuple(r["shape"]):r for r in rows}
    pairs = [(768,255),(768,256),(769,255),(769,256)]
    batches = [255,511,512,513,768,1023,1024,1025]
    if len(rows) != 32 or set(by_shape) != {(m,k,n) for m in batches for k,n in pairs}:
        raise ValueError("incomplete panel")
    lines = ["# Nearby matrix sizes", "",
             "Exploratory follow-up selected after observing the main grid. Columns give K × N.",
             "Each cell shows the median ratio across three rounds in one new process. Below 1 favors a separate addition.",
             "", "| M | 768 × 255 | 768 × 256 | 769 × 255 | 769 × 256 |", "|---:|---:|---:|---:|---:|"]
    for m in batches:
        cells = [f"| {m}"]
        for k,n in pairs:
            row = by_shape[m,k,n]
            if len(row["ratios"]) != 3 or row["median"] != statistics.median(row["ratios"]):
                raise ValueError("round mismatch")
            speed = row["median"]
            cells.append(f"**{speed:.3f}×**" if speed < 1 else f"{speed:.3f}×")
        lines.append(" | ".join(cells)+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = json.loads(Path("results/neighbors.json").read_text())
    Path("results/neighbors.md").write_text(render(data["rows"]))
