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

## Which GPU

Scripts run on exactly one GPU: an A100 MIG slice or a full A100 40 GB ([scripts/gpu.py](../scripts/gpu.py)). New result files record `gpu` (name and memory). A slice and a full card run at different speeds, so the summary scripts refuse to compare results from different GPUs. Older files only record the name, which already tells them apart (a slice name ends in `MIG 3g.20gb`).

## Official checker (PMPP v3)

[official_harness.json](official_harness.json) holds a local run of the official GPU MODE `eval.py` for the 8 PMPP v3 problems ([reference-kernels](https://github.com/gpu-mode/reference-kernels) at commit `568be80b99759805278a20121596e3d4fb6fd48b`), split into three parts:
- **Checks:** test, ranked benchmark and leaderboard runs, for the official example and for our submission.
- **Every case:** leaderboard mode on every benchmark case, for our submission.
- **Timing:** baseline and ours timed side by side, per case.

In `timing.cases`, the key `official` holds the **baseline** named in `timing.baseline`. That is our own plain-PyTorch baseline for conv2d and vectorsum, whose official examples fail the checker. Times are in µs (`median_mean_us`) or ns (per-round `mean`).

**Local, shared A100 40 GB, not a leaderboard number.** Chart: [official_harness.png](../docs/figures/official_harness.png).
