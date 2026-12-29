"""Exploratory follow-up fixed after observing two losses in the main grid."""
import json
from pathlib import Path
import random
import statistics

from epilogue import compare
import torch


def panel():
    # Toggle one or both inner dimensions. Keep contiguous allocations throughout.
    return [(m,k,n) for m in (255, 511, 512, 513, 768, 1023, 1024, 1025)
            for k in (768,769) for n in (255,256)]


def run():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory >= 22*1024**3:
        raise RuntimeError("expected one slice")
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = {shape: [] for shape in panel()}
    for trial in range(3):
        shapes = panel()
        random.Random(7900 + trial).shuffle(shapes)
        for pos, shape in enumerate(shapes):
            rows[shape].append(compare(*shape, 8000 + 100*trial + pos))
        print("finished trial", trial, flush=True)
    table = []
    for shape, values in rows.items():
        ratios = [v["speedup"] for v in values]
        table.append(dict(shape=list(shape), ratios=ratios, median=statistics.median(ratios),
                          max_abs=max(max(v["max_abs"]) for v in values)))
    return dict(hardware=torch.cuda.get_device_name(), torch=str(torch.__version__), rows=table)


if __name__ == "__main__":
    Path("results/neighbors.json").write_text(json.dumps(run(), allow_nan=False, indent=2)+"\n")
