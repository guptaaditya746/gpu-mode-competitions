# Tiled matrix multiplication — working manuscript

## Abstract

Blocking reuses input tiles. Tile shape also affects occupancy and memory access, so one square matrix gives limited evidence. We propose a paired study of tiled kernel against pinned reference kernel. The primary question is whether the change improves median execution time in microseconds on unseen groups.

## Methods

Use the same GPU and harness. Reserve irregular shapes. Reject any configuration failing the official output tolerance. The proposed search varies tile width over 32, 64, 128. We select the best mean development gain, resolving ties by the listed order. Each shape family contributes equally to the exploratory estimate.

Synchronise device events, discard warmup and compute paired medians at fixed precision. Report per-shape speedup separately.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| median execution time in microseconds | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Asynchronous dispatch can time only the launch. Record device events and synchronise before reading them. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[Triton matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Verify the launch count with a profiler. Repeat across cold processes and hold back new shapes before adopting a dispatch threshold.

## Bias dispatch across five processes

The separate addition took 1.476 times as long as passing the bias directly, using the geometric mean of 48 per-shape ratios. The bias call won every pass at 46 shapes and lost every pass at two. The slowest ratio was 0.846× at 1024 × 769 × 255. At 512 × 769 × 255 the ratio was 0.973×. These two examples reject the proposed universal recommendation. All 240 input pairs passed the existing FP32 comparison (rtol 0.02 and atol 0.032). Peak absolute error was 0.05267. The relative term also contributes to the tolerance.

The independent CUDA trace recorded fewer kernels in 46 cases, including both losses. At 1024 × 769 × 255 the bias call used one kernel and the other path used three. A lower launch count alone cannot identify the faster implementation. Backend selection can change with shape. The trace alone cannot identify the cost of each backend decision.

The [replication](../results/dispatch.md) evaluates eager PyTorch bias dispatch as a separate local experiment. All timings used one A100 MIG slice. Shape order, input seeds and process initialization varied together. Shapes are a fixed grid, so this estimate applies to that grid. The proposed tiled-kernel search above still needs its own evaluation.

## Where the bias call loses

Both slowdowns repeated in all three follow-up rounds. With 1,024 rows and 769 input features, moving from 255 to 256 outputs changed the ratio from 0.849× to 0.833×. At 768 inputs and 256 outputs the ratio rose to 1.617×. A one-column change can matter, and its direction depends on the other dimensions.

Across the [32 nearby shapes](../results/neighbors.md), the separate addition had a lower median time in 18 cases. It won all three rounds at 17. This panel deliberately concentrates on the two losses, so use the original 48 shapes to estimate the main effect. Changing dimensions alters the amount of work. A padding strategy still needs end-to-end measurements including the cost of copying and cropping.
