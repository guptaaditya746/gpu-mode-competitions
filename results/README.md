# Results

| File | What it holds |
|---|---|
| [bias.json](bias.json) | Bias pilot on one A100 MIG slice: six shapes, median times, speed-ups, intervals and errors. |
| [demo.json](demo.json) | Output of the tiny made-up CPU demo. CI checks it still matches. |

None of these is an official competition score. The main [README](../README.md) explains each result and its limits.

## Run record

Save one Markdown report per run with its date, commit, configuration, seed, data revision, split, evaluator, hardware, elapsed time, reference score, candidate score, uncertainty and conclusion. Keep raw outputs in `runs/`.

## Bias replication

[Per-shape table and 240 timing summaries](dispatch.md) · [Five-pass ratios](dispatch.json) · [CUDA kernel names and counts](launches.json) · [Exploratory sweep](neighbors.md) · [Three follow-up ratios per shape](neighbors.json). Reproduce with the [local protocol](../docs/dispatch.md).
