# Ideas log (GPU MODE Competitions)

## To try

Start with the [reference run](PLAN.md). Freeze the comparison before tuning and use paired measurements on held-out examples.

### 1. Tune tiled matrix multiplication

Implement a tiled kernel and vary block shapes and pipeline depth. Select on development shapes and test unseen rectangular and irregular dimensions.

**Decision.** Require all correctness checks and better geometric mean speedup than the reference across held-out shapes.

### 2. Fuse memory-bound operations

For a compatible problem, fuse bias and activation into the output stage. Compare with separate kernels at identical precision.

**Decision.** Measure memory traffic and latency. Keep fusion if output tolerances hold and end-to-end time falls.

### 3. Build a portable dispatch policy

Select kernels by shape, dtype and device features. Compare with a single tuned configuration on another GPU generation.

**Decision.** Require lower median runtime on unseen shapes after dispatch overhead and report worst-case slowdown.

## Tried: worked

No benchmark runs yet. Record the idea, score change, uncertainty and run link here.

## Tried: did not work (and why)

No failed experiments recorded. Include failures and inconclusive comparisons with the evidence and next decision.

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Verify the launch count with a profiler. Repeat across cold processes and hold back new shapes before adopting a dispatch threshold.

## Can fewer launches determine the dispatch rule?

Reject the universal rule. The bias path saved launches in 46 cases but lost on two of those, and won both equal-count cases. Keep both paths available when profiling a new workload.
