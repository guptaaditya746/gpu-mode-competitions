# First reproducible run

[Project page](https://www.gpumode.com/competitions) · [Technical reference](https://github.com/gpu-mode/reference-kernels)

## 1. Prepare inputs

Select an upstream problem and GPU. Pin its reference, allowed dependencies, dtype, shapes, tolerances and timing harness. Use the official checker before performance work.

## 2. Establish the reference

Measure reference and candidate on the same device with warmup and synchronisation. Record GPU, driver, runtime, clock policy and per-shape timings. Keep compilation time separate.

## 3. Test one change

Implement a tiled kernel and vary block shapes and pipeline depth. Select on development shapes and test unseen rectangular and irregular dimensions. Require all correctness checks and better geometric mean speedup than the reference across held-out shapes. Freeze the split and decision rule before inspecting final scores.

## 4. Report

Record the commit, upstream versions, seeds, hardware, runtime, paired measurements and failure cases in [results](../results/README.md). Link each completed experiment from the [ideas log](ideas-log.md).
