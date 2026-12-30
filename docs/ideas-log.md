# Ideas log (GPU MODE Competitions)

## To try

So far we timed two PyTorch calls on an A100 MIG slice. We have not run any competition task. The good news: GPU MODE has eight open practice boards ([PMPP v3](https://github.com/gpu-mode/reference-kernels/tree/main/problems/pmpp_v3), deadline 2100) that rank **A100** separately. So our A100 numbers can be compared with real entries. We do this first. Then we study harder kernels. Board numbers below were read on 2026-12-29 and will change. It is not stated whether their A100 is 40 GB or 80 GB (unsure).

### 1. Pass the official harness and put one A100 number on the board (size: large, GPU, 6-8 h)
**Why:** No official checker has run in this repo. The [A100 matmul_v3 board](https://www.gpumode.com/api/leaderboard/780) is a real target: best 604 µs, 15th place 760 µs. The task is FP16 `a @ b` written into a given output.
**Plan:**
1. Pin a commit of [reference-kernels](https://github.com/gpu-mode/reference-kernels). Read its licence first (it has a special AI-use clause). Clone it outside this repo.
2. Run `eval.py` for all eight v3 problems with a simple PyTorch solution. It needs the `POPCORN_FD` environment variable. Save correctness and time per case.
   - Sub-step: remove the "< 22 GiB" MIG guard in our scripts. It will stop a full 40 GB card.
   - Sub-step: record GPU name, clocks, torch and CUDA versions.
3. Find out how the score is built. The board's matmul number looks close to the time of the largest case only, not an average. The [kernelbot code](https://github.com/gpu-mode/kernelbot) has `last`, `mean` and `geom`, and the v3 task files do not say which. Unsure: check before tuning.
4. Improve `vectoradd` and `vectorsum` first (small kernels, fast loop). Try plain torch, `torch.compile`, Triton and [cuda.compute](https://www.gpumode.com/news/kernel-competition-cuda-compute).
5. Owner step: register `popcorn` with Discord or GitHub and submit with `--gpu A100` ([popcorn-cli](https://github.com/gpu-mode/popcorn-cli)). The agent must not do this alone.
**Decision:** Works if all eight references pass the checker and our local time for one problem is stable (3 separate processes, spread below 3%). A submitted score is "comparable" only if it is the server's number. Local numbers are reported as local.
**Chart:** For each problem, a strip plot (log scale) of all A100 board scores, with our local time as a marked line.
**Interview angle:** How to benchmark a GPU kernel: warm-up, sync, events, variance, and why local and server numbers differ.
**Sources:** [eval.py](https://github.com/gpu-mode/reference-kernels/blob/main/problems/pmpp_v3/eval.py), [matmul task](https://github.com/gpu-mode/reference-kernels/blob/main/problems/pmpp_v3/matmul_py/task.yml), [A100 board](https://www.gpumode.com/api/leaderboard/780), [popcorn-cli](https://github.com/gpu-mode/popcorn-cli)

### 2. Write a fast 2D convolution kernel (size: large, GPU, 8-10 h)
**Why:** On the [A100 conv2d_v3 board](https://www.gpumode.com/api/leaderboard/777) the best time is 809 µs and the middle entry is 3,931 µs (17 entries). The gap is big, so kernel design matters here. In matmul the gap is small.
**Plan:**
1. Task facts: FP32, no padding or stride, tolerance rtol=1e-3 and atol=1e-3, 5 benchmark cases with kernels 8 to 32 and up to 128 channels. Measure the reference.
2. Work out the roofline: FLOPs, bytes moved, and which limit each shape hits.
3. Build in steps and time each step: library call, then im2col + matmul, then an implicit-GEMM Triton kernel, then (if useful) FFT or CUDA C++ for large filters.
   - Sub-steps: tile size, pipeline depth, number of warps, memory layout, fp32 accumulation.
4. Pick the method per shape with a small dispatch table. Count the dispatch time.
**Decision:** All official tests pass, with fresh seeds too. Geometric mean of per-case speed-up over our step-1 reference is at least 1.5×, in all 3 processes. Also report the official-style score next to the board.
**Chart:** Heatmap: case on one axis, method on the other, colour = time relative to the best method.
**Interview angle:** Why convolution becomes matrix multiplication, and when a kernel is compute-bound or memory-bound.
**Sources:** [A100 board](https://www.gpumode.com/api/leaderboard/777), [conv2d_v3 files](https://github.com/gpu-mode/reference-kernels/tree/main/problems/pmpp_v3/conv2d_py), [Triton matmul tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

### 3. Parallel primitives: prefix sum, sort, histogram (size: large, GPU, 8 h)
**Why:** These are classic interview problems, and they are memory-bound. A100 boards: [prefixsum](https://www.gpumode.com/api/leaderboard/781) 1,231 µs best, [sort](https://www.gpumode.com/api/leaderboard/782) 1,085 µs best (middle 3,483), [histogram](https://www.gpumode.com/api/leaderboard/779) 15 µs best.
**Plan:**
1. Baseline with PyTorch, then with NVIDIA's CUB through `cuda.compute` or CuPy. [NVIDIA reports](https://www.gpumode.com/news/kernel-competition-cuda-compute) that CUB-based entries did very well.
2. Write one of them by hand (prefix sum is the best one to learn): naive, then block-wise, then single-pass.
   - Sub-steps: overflow and float error in long sums, atomic contention in histogram (vary the share of equal values), radix passes in sort.
3. Compare bytes per second with the card's memory bandwidth.
**Decision:** Exact match for histogram and sort, official tolerance for prefix sum. The library version must beat PyTorch on every case in 3 processes. Our hand-written scan counts as a success at 70% of CUB speed or better.
**Chart:** Throughput (GB/s) against input size, one line per method, with the memory bandwidth line.
**Interview angle:** Scan, radix sort, work vs depth, atomics and contention.
**Sources:** [cuda.compute post](https://www.gpumode.com/news/kernel-competition-cuda-compute), [histogram task](https://github.com/gpu-mode/reference-kernels/blob/main/problems/pmpp_v3/histogram_py/task.yml), boards above

### 4. Can the timer be trusted? Dispatch and correctness audit (size: medium, GPU, 5 h)
**Why:** We found the bias call was faster on 46 of 48 shapes, but slower at K=769, N=255. We do not know why, and we only tested one MIG slice and one torch version. The official timer measures one call at a time after clearing L2, which is very different from our 100-call loop.
**Plan:**
1. Rerun the frozen 48 shapes on the full A100, and on a newer torch version.
   - Sub-steps: capture the backend kernel names and tile shapes for the two losing cases; try pad-and-crop and count its cost; test a shape rule on new ragged shapes (this replaces the old "portable dispatch" and "fuse bias" ideas).
2. Time the same pair with the official method (single call, events, L2 cleared). See if the winner changes.
3. Fuzz our own kernels from ideas 1-3 with inputs outside the scored cases. An [independent audit](https://github.com/the-numerical-proving-ground/gpumode-kernel-audit-2026) reports that 18 of 20 top linear-algebra entries failed the checker on other legal inputs.
4. Read the [NVFP4 reward-hack story](https://www.gpumode.com/news/reward-hacking-nvfp4) and write down which checks stop it. Never use such tricks in a submission.
**Decision:** A rule is "portable" only if its sign matches on at least 90% of 48 new shapes on both torch versions. Report worst-case slowdown.
**Chart:** Scatter: speed ratio with our timer (x) against the official-style timer (y), one dot per shape.
**Interview angle:** Why microbenchmarks lie: caches, launch overhead, library dispatch, gaming the metric.
**Sources:** [eval.py](https://github.com/gpu-mode/reference-kernels/blob/main/problems/pmpp_v3/eval.py), [audit](https://github.com/the-numerical-proving-ground/gpumode-kernel-audit-2026), [reward hack](https://www.gpumode.com/news/reward-hacking-nvfp4)

### 5. Batched Cholesky: a 2026 research-style kernel on A100 (size: large, GPU, 10 h)
**Why:** GPU MODE's 2026 [linear algebra series](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research) asked for fast and correct factorizations. The [Cholesky board](https://www.gpumode.com/api/leaderboard/776) ran on B200 and its deadline (2026-07-30) has passed. The reference and checker are public, so we can run them on A100.
**Plan:**
1. Run the official checker on `torch.linalg.cholesky` for all cases that fit in 40 GB.
2. Write a blocked right-looking version: factor panel, triangular solve, trailing update with matmul.
   - Sub-steps: block size sweep; small-matrix batched kernel; low-precision trailing update with fp32 checks; hard inputs (diagonal, low-rank, row-scaled).
3. Compare per size group. Read the [winners' write-ups](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research-winners) after the first own version.
**Decision:** Every test case passes with 3 seeds. Geometric mean time beats `torch.linalg.cholesky` by at least 1.3× on the frozen benchmark list. If not, report which sizes win. These numbers are not comparable with B200 scores.
**Chart:** Speed-up against matrix size, one line per batch setting, with failed checks marked.
**Interview angle:** Blocked algorithms, turning work into matmul, and numerical stability.
**Sources:** [task](https://github.com/gpu-mode/reference-kernels/blob/main/problems/linalg/cholesky_py/task.yml), [announcement](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research), [panel QR write-up](https://gau-nernst.github.io/b200-qr/)

### 6. Tiled matmul and automatic tuning search (size: medium, GPU, 6 h)
**Why:** This keeps the old "tiled matrix multiplication" idea, which was never run. Beating cuBLAS is not likely. The value is learning tiling, and testing whether a search method finds good settings without overfitting.
**Plan:**
1. Write a Triton FP16 matmul from the tutorial. Add one change at a time: fp32 accumulation, program grouping, autotune.
2. Search tile sizes, warps and stages on development shapes only. Compare random search with a greedy (or agent-driven) search at the same number of trials.
   - Sub-steps: include rectangular shapes; fuse an activation into the output and compare with a separate kernel.
3. Test the chosen settings on held-out shapes.
**Decision:** The smarter search wins only if it gives a lower held-out geometric mean than random search in 3 of 3 search seeds. Report the gap to cuBLAS honestly.
**Chart:** Best time found against number of trials, one line per search method, with the cuBLAS time.
**Interview angle:** Tiled matmul, L2 reuse, and overfitting in autotuning.
**Sources:** [Triton tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

## Tried: worked

| Idea | Result | Evidence |
|---|---|---|
| Pass the bias into the linear call instead of adding it afterwards (a PyTorch-level version of idea 2, fusion) | Faster on 46 of 48 shapes in all 5 processes, geometric mean 1.476×; all 240 FP32 checks passed. Local timing on an A100 MIG slice, not an official checker | [dispatch.md](../results/dispatch.md) |
| Pass the official harness (idea 1), PMPP v3 | Our submissions pass test mode and leaderboard mode on every case that fit for 7 of 8 problems (no sort submission). Local speed-up geo-means on a shared A100: vectoradd 1.95×, matmul 1.22× (cuBLAS writing straight into C), vectorsum 3.35×, conv2d 2.15×, prefixsum 1.09×. Not leaderboard numbers; nothing submitted | [official_harness.json](../results/official_harness.json), [findings](findings.md) |

## Tried: did not work (and why)

| Idea | Result | Why |
|---|---|---|
| One universal rule: "fewer kernel launches is faster" (a step towards idea 3, dispatch policy) | Rejected. The bias call launched fewer kernels at 46 shapes but lost at 2 of them in every pass (0.846× and 0.973×) | The backend picks different kernels by shape; launch count does not predict time ([launches.json](../results/launches.json), [neighbors.md](../results/neighbors.md)) |
| Our own tiled Triton matmul (idea 1, matmul) | Passed the checker, but the ranked case took 688.5 µs against 608.7 µs for cuBLAS writing into C (two runs hours apart on the shared GPU, not side by side) | cuBLAS is better tuned; our simple kernel has no autotuning ([official_harness.json](../results/official_harness.json)) |
| Trust the official examples as a correct start (idea 1) | The conv2d and vectorsum examples fail test mode on an A100 | conv2d: cuDNN uses TF32 by default; vectorsum: float32 atomic sums drift past rtol 1e-5 |
| Our 3-step Triton scan for prefixsum | Slower than torch.cumsum up to 4M values (0.83×–0.99×), faster from 8M (1.19×–1.41×) | It reads the input twice. Why it wins on large inputs is untested (maybe the extra copy in the official example) |

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Verify the launch count with a profiler. Repeat across cold processes and hold back new shapes before adopting a dispatch threshold.

## Can fewer launches determine the dispatch rule?

Reject the universal rule. The bias path saved launches in 46 cases but lost on two of those, and won both equal-count cases. Keep both paths available when profiling a new workload.
