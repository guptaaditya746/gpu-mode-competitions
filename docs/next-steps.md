# Next steps

[Existing ideas](ideas-log.md) · [Run plan](PLAN.md)

Compare eager and fused bias plus activation on unseen matrix shapes with alternating timing order.

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Verify the launch count with a profiler. Repeat across cold processes and hold back new shapes before adopting a dispatch threshold.

## Resume point

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training. The six-shape pilot finished. The queued 48-shape replication did not start before the cutoff. Its script and protocol are available for the next allocation.
