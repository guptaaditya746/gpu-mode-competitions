# Experiment Log

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Run `python scripts/epilogue.py` in the staged Torch 2.4.0 environment. The input, weight and bias remain resident. Compare both outputs against FP32 with TF32 disabled. Warm up 25 times, randomize order within each of 51 pairs, and average 100 calls per timing. Resample paired ratios 2,000 times per shape. The intervals describe within-process noise. PyTorch selects backend algorithms and fusion is unverified. Device identity and worst errors are in the result. The [GPU MODE kernels](https://github.com/gpu-mode/reference-kernels) require their own test cases and hardware.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training. The six-shape pilot finished. The 48-shape replication remained queued at that cutoff. Its script and protocol are available for the next allocation.

## Bias dispatch across five processes

The separate addition took 1.476 times as long as passing the bias directly, using the geometric mean of 48 per-shape ratios. The bias call won every pass at 46 shapes and lost every pass at two. The slowest ratio was 0.846× at 1024 × 769 × 255. At 512 × 769 × 255 the ratio was 0.973×. These two examples reject the proposed universal recommendation. All 240 input pairs passed the existing FP32 comparison (rtol 0.02 and atol 0.032). Peak absolute error was 0.05267. The relative term also contributes to the tolerance.

The independent CUDA trace recorded fewer kernels in 46 cases, including both losses. At 1024 × 769 × 255 the bias call used one kernel and the other path used three. A lower launch count alone cannot identify the faster implementation. Backend selection can change with shape. The trace alone cannot identify the cost of each backend decision.

Used five fresh processes on one A100 MIG 3g.20gb. Shapes were shuffled within each pass. Each process used 51 paired rounds with 100 calls per timing. The 48-shape panel shared one shape with the pilot. Excluding that overlap leaves 45 consistent wins among 47 and a geometric mean of 1.479×. The complete [timing table](../results/dispatch.md) includes all five pass ratios and timings. See [reproduction commands](dispatch.md).

## Adjacent sizes

Ran [the diagnostic panel](dispatch.md) after the profiler in a fresh process. The 96 paired tests passed their FP32 checks. Inspect the [full grid](../results/neighbors.md) and [rounds](../results/neighbors.json). Both original slowdowns recurred in three rounds. The other shapes illustrate how unevenly the dispatch decision changes as dimensions move by one.
