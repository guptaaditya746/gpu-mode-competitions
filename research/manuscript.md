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
