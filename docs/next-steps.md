# Next steps

[Existing ideas](ideas-log.md) · [Run plan](PLAN.md)

Compare eager and fused bias plus activation on unseen matrix shapes with alternating timing order.

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

## After the five-process check

The full [replication](../results/dispatch.md) and [profiler counts](../results/launches.json) are complete. Keep both options available for ragged shapes. Evaluate a new GPU and library version on the same grid before attempting a portable rule. Keep the official checker work separate from these local PyTorch measurements.

Use the [nearby grid](../results/neighbors.md) as a diagnostic only. Padding costs and performance on a different device remain open questions.
