# Findings

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

## Bias dispatch across five processes

The separate addition took 1.476 times as long as passing the bias directly, using the geometric mean of 48 per-shape ratios. The bias call won every pass at 46 shapes and lost every pass at two. The slowest ratio was 0.846× at 1024 × 769 × 255. At 512 × 769 × 255 the ratio was 0.973×. These two examples reject the proposed universal recommendation. All 240 input pairs passed the existing FP32 comparison (rtol 0.02 and atol 0.032). Peak absolute error was 0.05267. The relative term also contributes to the tolerance.

The independent CUDA trace recorded fewer kernels in 46 cases, including both losses. At 1024 × 769 × 255 the bias call used one kernel and the other path used three. A lower launch count alone cannot identify the faster implementation. Backend selection can change with shape. The trace alone cannot identify the cost of each backend decision.

[Timing ratios](../results/dispatch.json) · [Trace](../results/launches.json)

## Where the bias call loses

Both slowdowns repeated in all three follow-up rounds. With 1,024 rows and 769 input features, moving from 255 to 256 outputs changed the ratio from 0.849× to 0.833×. At 768 inputs and 256 outputs the ratio rose to 1.617×. A one-column change can matter, and its direction depends on the other dimensions.

Across the [32 nearby shapes](../results/neighbors.md), the separate addition had a lower median time in 18 cases. It won all three rounds at 17. This panel deliberately concentrates on the two losses, so use the original 48 shapes to estimate the main effect. Changing dimensions alters the amount of work. A padding strategy still needs end-to-end measurements including the cost of copying and cropping.

## The official GPU MODE checker, run locally (PMPP v3, To-try idea 1)

![Pass/fail per problem and speed per benchmark case](figures/official_harness.png)

**In one line:** our own submissions pass the official checker for 7 of the 8 PMPP v3 problems, in test mode and in leaderboard mode on every case that fit in memory. We wrote no sort submission.

All numbers are from [official_harness.json](../results/official_harness.json). **All times are local, on an A100 40 GB that other jobs were using at the same time. None of them is a leaderboard number.** Only the ratios, measured side by side in alternating runs, mean much.

### How the official check works

```mermaid
flowchart LR
    A["task.yml lists the files"] --> B["scratch folder: submission.py + task.py + utils.py + reference.py + eval.py"]
    B --> C["eval.py test: every test case, compare with reference"]
    C -->|"pass"| D["eval.py benchmark: last case only, one call per timing, L2 cache cleared, CUDA events"]
    D --> E["eval.py leaderboard: secret seed, new input every timing, every output checked"]
    E --> F["score = mean time of the LAST benchmark case"]
    C -->|"fail"| X["stop: no score"]
```

- `scripts/run_official.py` does these steps locally. It reads the files from a clone of [reference-kernels](https://github.com/gpu-mode/reference-kernels) at run time (commit `568be80b99759805278a20121596e3d4fb6fd48b`). It copies them only into a scratch folder outside this repo. Their licence forbids using them to train or improve AI models, so we only run them.
- KernelBot's default ranking rule is `last`. The score is the mean time of the **largest** (last) benchmark case, not an average over all cases. So the smaller cases do not count for rank.
- **Assumption:** we set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Without it the checker's deterministic mode makes even the official matmul example crash. We think the servers set it too, but we did not see where.

### What we found

| Problem | Official example passes? | Our submission | Ours: test / leaderboard mode, every case | Speed-up vs baseline (geo-mean, local) |
|---|---|---|---|---|
| vectoradd | yes | Triton add | 5/5 cases pass | 1.95× (1.30–1.66× on 4 cases, 6.06× on the largest) |
| grayscale | yes | Triton, one pass | 5/6 cases pass; largest needs more than 10 GB | 71.97× (inflated, see below) |
| matmul | yes | cuBLAS writing straight into C | 8/8 cases pass | 1.22× (1.09× on the ranked case) |
| conv2d | **no**: cuDNN uses TF32 by default | TF32 off + cuDNN autotune | 5/5 cases pass | 2.15× vs our TF32-off baseline (about 1× on 4 cases, 41× on 1) |
| histogram | yes | Triton, block-local histograms | 6/6 cases pass | 129.74× (inflated, see below) |
| prefixsum | yes | Triton reduce, scan, add | 10/11 cases pass; largest needs more than 10 GB | 1.09× (0.83× smallest, 1.41× largest timed) |
| sort | yes | none written | none | none |
| vectorsum | **no**: a float32 sum is not accurate enough | Triton, float64 accumulation | 6/6 cases pass | 3.35× vs our float64 PyTorch baseline |

- **Two official examples fail the checker on an A100.**
  - conv2d fails 5 of 5 tests. On an A100, PyTorch lets cuDNN use TF32, which keeps about 3 decimal digits. The checker's 1e-3 tolerance rejects that.
  - vectorsum fails 4 of 5 tests. Float32 atomic adds of values with an offset of up to ±100 drift past rtol 1e-5.
  - Lesson: "it ran" is not "it is correct". The hardware's default precision matters.
- **matmul:** the ranked case took 608.7 µs (ours, cuBLAS with `out=c`) against 663.2 µs (official example, `a @ b` then a copy into C). The gain is just the saved copy. Our own tiled Triton matmul also passed the checker, at 688.5 µs on the ranked case. That run was hours earlier, so it was not timed side by side with the cuBLAS one. It still looked slower, so we kept cuBLAS.
- **Huge ratios that will not hold on the server.** The official grayscale example takes about 4–13 ms at every size. The official histogram example (`torch.bincount`) takes about 6.4 ms at every size.
  - A time that does not grow with size points to a CPU–GPU wait, not to the arithmetic. Grayscale copies its weights from the CPU inside the timed call. bincount first reads the maximum value back to the CPU.
  - On a GPU shared with other jobs, each such wait queues behind their kernels. Our versions never wait, so ratios like 72× and 130× are mostly this queueing.
- **vectoradd, largest case:** the official example took 7161 µs against our 1183 µs. Rerun with no memory cap, it still took 5631 µs (benchmark mode). So the cap is not the cause. We did not find the cause. A guess is the 512 MB temporary that `A + B` allocates before the copy.
- **conv2d, largest case:** the baseline (TF32 off, cuDNN's default choice) took 8–12.6 s per call. Ours, where cuDNN tries algorithms first, took 0.11–0.47 s. Per-round ratios were 72.79×, 41.06× and 26.95×: a large gain, but noisy. On the other 4 cases the two are about equal (0.997×–1.073×).
- **prefixsum:** our 3-step Triton scan is slower than `torch.cumsum` up to 4 million values (0.83×–0.99×). It is faster from 8 million values up (1.19×–1.41×). We expected it to be slower everywhere, because it reads the input twice. The official example also pays for a copy into the output, which may explain the difference; we did not test that.

### Honest limits

- The ranked (largest) cases of grayscale (16384²) and prefixsum (268M values) need more than the 10 GB per-process cap we were allowed. So their ranked runs are **not done**.
- The GPU was shared during every run. One per-round ratio in prefixsum (0.77× against 1.28× and 1.29×) shows that noise.
- Board numbers were not compared, because local times on a shared card are not leaderboard times.

### Could be submitted (owner's decision; nothing was submitted)

These passed test mode, the ranked leaderboard run, and leaderboard mode on every case, locally:
- `submissions/vectoradd.py`
- `submissions/matmul.py`
- `submissions/histogram.py`
- `submissions/vectorsum.py`
- `submissions/conv2d.py`

Two more passed every case that fit, but their ranked case was never run here:
- `submissions/grayscale.py`
- `submissions/prefixsum.py`
