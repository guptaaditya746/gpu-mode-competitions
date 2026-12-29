# GPU MODE competitions

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Question.** Which GPU speed-ups still hold when you check the answer is correct and time it fairly?

**Answer so far.** One pilot so far. Asking PyTorch to add the bias inside the matrix multiply, `linear(x, w, b)`, instead of in a second step, `linear(x, w) + b`, was faster on all 6 shapes: **1.41x on average** (geometric mean), from 1.09x to 1.64x. It was also closer to the full-precision answer on every shape, probably because the result is rounded to BF16 once instead of twice.

![Median time per call for both ways of adding the bias](docs/figures/bias.png)

> **Read this first.** This is a local PyTorch timing on one A100 MIG slice (3g.20gb), not a GPU MODE submission. No competition harness or official checker ran. Six shapes is a pilot. A 48-shape repeat is written ([design](docs/dispatch.md), `scripts/dispatch.py`) but has not run yet.

## How the timing works

```mermaid
flowchart LR
    A["Random BF16 inputs<br/>for one shape"] --> B["Check both ways<br/>against an FP32 answer"]
    B --> C["Warm up:<br/>25 calls each"]
    C --> D["51 rounds: time 100 calls<br/>of each, order shuffled"]
    D --> E["Speed ratio per round"]
    E --> F["Median and a<br/>bootstrap 95% interval"]
```

Timing in pairs, with the order shuffled, means slow moments on the GPU hit both versions alike. The median ignores the odd slow round.

## Results

| Shape M x K x N | Separate add (µs) | One call (µs) | Speed-up [95% interval] | Max error, separate | Max error, one call |
|---|--:|--:|--:|--:|--:|
| 2048 x 512 x 2048 | 95.8 | 58.3 | **1.64x** [1.64, 1.64] | 0.0294 | 0.0156 |
| 4096 x 128 x 256 | 24.7 | 15.5 | **1.59x** [1.59, 1.60] | 0.0310 | 0.0156 |
| 32 x 768 x 3072 | 24.6 | 16.0 | **1.54x** [1.53, 1.54] | 0.0234 | 0.0156 |
| 1024 x 1024 x 1024 | 46.6 | 33.9 | **1.38x** [1.38, 1.38] | 0.0299 | 0.0156 |
| 128 x 1024 x 4096 | 26.6 | 20.2 | **1.32x** [1.32, 1.32] | 0.0234 | 0.0156 |
| 257 x 769 x 1025 | 59.1 | 54.4 | **1.09x** [1.09, 1.09] | 0.0234 | 0.0156 |

Intervals resample the 51 rounds within one process, so they show timing noise only, not variation between runs or machines. Errors are the largest absolute difference from the FP32 result. Both ways pass `torch.testing.assert_close` (rtol 0.02, atol 0.032). Device: NVIDIA A100-SXM4-40GB MIG 3g.20gb, PyTorch 2.4.0+cu124. [Raw numbers](results/bias.json) · [Script](scripts/epilogue.py)

## What this teaches

- **Extra passes cost time.** A separate `+ b` likely means a second kernel launch and another pass over the output. A profiler has not confirmed this yet. The ragged 257 x 769 x 1025 shape, whose sizes are not multiples of 8, gained least.
- **Time fairly.** Warm up, pair the runs, shuffle the order, report a median with an interval, and check correctness before speed.
- **Rounding adds up.** Two BF16 roundings lose more accuracy than one.

## Open work

- Run the 48-shape repeat with held-out shapes, and count kernel launches with a profiler.
- Pick an upstream problem and pass the official checker before any kernel tuning ([run plan](docs/PLAN.md)).

## Try it

```bash
python -m unittest discover -s tests -v   # standard library only
python scripts/demo.py                    # tiny made-up example, prints JSON
```

Redraw the new chart from the saved results (needs matplotlib): `python scripts/plot_bias.py`

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Experiment log](docs/experiment-log.md) · [Findings](docs/findings.md) · [Next steps](docs/next-steps.md) · [Learning notes](NOTES.md) · [Cluster guide](docs/slurm-guide.md)

[Project page](https://www.gpumode.com/competitions) · [Reference kernels](https://github.com/gpu-mode/reference-kernels) · [Sources](NOTICE.md)
