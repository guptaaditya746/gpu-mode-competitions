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
