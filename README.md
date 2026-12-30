# GPU MODE competitions

**Interview prep:** [60-second pitch, questions, bugs to find and CV bullets](docs/interview.md)

**Official checker, run locally:** our own submissions pass the official GPU MODE `eval.py` (test mode, and leaderboard mode on every case that fit in memory) for 7 of 8 PMPP v3 problems ([findings](docs/findings.md#the-official-gpu-mode-checker-run-locally-pmpp-v3-to-try-idea-1), [results](results/official_harness.json)). Checker: [gpu-mode/reference-kernels @ 568be80b](https://github.com/gpu-mode/reference-kernels/tree/568be80b99759805278a20121596e3d4fb6fd48b/problems/pmpp_v3). We only run it; its licence forbids using it to train AI models, so none of its files are in this repo. Times are local, on a shared GPU, not leaderboard numbers. Nothing has been submitted.

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Question.** Which GPU speed-ups still hold when you check the answer is correct and time it fairly?

**Putting the bias inside the linear call was faster on 46 of 48 shapes across all five processes.** The geometric mean speedup was **1.476×**. Both exceptions had 769 input features and 255 outputs. For 1,024 rows, adding the bias separately took about **41.25 µs** versus **48.78 µs** inside the call, despite launching three kernels instead of one.

[Shape timings and profiler counts](results/dispatch.md) · [Study design](docs/dispatch.md) · [Kernel events](results/launches.json)

One shape also appeared in the six-shape pilot. On the other 47 shapes the bias call won every pass for 45, with a 1.479× geometric mean. Both implementations passed the FP32 reference checks over all 240 inputs.

## Where the bias call loses

Both slowdowns repeated in all three follow-up rounds. With 1,024 rows and 769 input features, moving from 255 to 256 outputs changed the ratio from 0.849× to 0.833×. At 768 inputs and 256 outputs the ratio rose to 1.617×. A one-column change can matter, and its direction depends on the other dimensions.

Across the [32 nearby shapes](results/neighbors.md), the separate addition had a lower median time in 18 cases. It won all three rounds at 17. This panel deliberately concentrates on the two losses, so use the original 48 shapes to estimate the main effect. Changing dimensions alters the amount of work. A padding strategy still needs end-to-end measurements including the cost of copying and cropping.

### Earlier six-shape pilot

![Median time per call for both ways of adding the bias](docs/figures/bias.png)

> **Read this first.** This is a local PyTorch timing on one A100 MIG slice (3g.20gb), not a GPU MODE submission. No competition harness or official checker ran. Results depend on PyTorch 2.4.0, CUDA 12.4, the MIG profile and these exact layouts.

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

- **Check kernel launches and latency together.** The bias call launched fewer kernels on 46 shapes. The two slowdowns both belonged to this group.
- **Time fairly.** Warm up, pair the runs, shuffle the order, report a median with an interval, and check correctness before speed.
- **Check numerical error.** Each implementation was compared directly to an FP32 reference. The largest absolute deviation was 0.05267 across both implementations.

## Official leaderboard submissions (30 Dec 2026)

All eight of our kernels were submitted to the GPU MODE PMPP v3 leaderboards on the **A100** runner. All passed every official check. Times are the server's ranked-case means, two leaderboard runs each ([results/leaderboard_submissions.json](results/leaderboard_submissions.json)):

| Problem | Official time (µs) |
|---|---|
| vectoradd_v3 | 950.6 / 949.8 |
| matmul_v3 | 645.8 / 636.6 |
| histogram_v3 | 93.2 / 92.3 |
| vectorsum_v3 | 141.7 / 141.4 |
| conv2d_v3 | 114,258 / 113,814 |
| grayscale_v3 | 2,440.2 / 2,432.3 |
| prefixsum_v3 | 1,832.5 / 1,833.2 |
| sort_v3 | 4,267.0 / 4,259.5 |

Our rank against other entries is not recorded here. Sort uses CUB's keys-only radix sort through `load_inline`; it was not timed locally (no CUDA compiler on this node), so there is no local comparison with `torch.sort`.

**Rerun on a free GPU (local, not leaderboard numbers):** with no other job on the A100, grayscale's ranked case took 3,118.5 µs for ours against 11,507.4 µs for the official example (geo-mean speed-up 4.12× over all 6 sizes). The 72× from the shared-GPU night was inflated, as suspected. Prefixsum: 2,295.3 against 3,257.6 µs on the ranked case, geo-mean 1.11× over 11 sizes ([results/ranked_free_gpu.json](results/ranked_free_gpu.json)).

## Open work

- Replicate the two slowdowns on another GPU profile and library version before adding a shape-specific rule.

## Try it

```bash
python -m unittest discover -s tests -v   # standard library only
python scripts/demo.py                    # tiny made-up example, prints JSON
```

Redraw the new chart from the saved results (needs matplotlib): `python scripts/plot_bias.py`

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Experiment log](docs/experiment-log.md) · [Findings](docs/findings.md) · [Next steps](docs/next-steps.md) · [Learning notes](NOTES.md) · [Cluster guide](docs/slurm-guide.md)

[Project page](https://www.gpumode.com/competitions) · [Reference kernels](https://github.com/gpu-mode/reference-kernels) · [Sources](NOTICE.md)
