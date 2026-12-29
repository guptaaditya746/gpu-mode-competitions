# GPU MODE Competitions · learning notes

## Research question

Which kernel optimisations survive a fair correctness and timing comparison?

This is a workspace for multiple competitions. Matrix multiplication is the first local exercise. The CPU demo checks a candidate output against a reference and compares median timings using synthetic measurements.

## Follow one example

Read [the implementation](src/gpu_mode_competitions/baseline.py) alongside the [demo output](results/demo.json). The [tests](tests/test_baseline.py) exercise a known result and an invalid input.

```mermaid
flowchart LR
    A["Reference and candidate"] --> B["Correctness check"] --> C["Median speedup"]
```

## What could make the result misleading?

Asynchronous GPU calls can measure dispatch time alone. Use device events and synchronise before reading timings.

## Reproduction

Measure reference and candidate on the same device with warmup and synchronisation. Record GPU, driver, runtime, clock policy and per-shape timings. Keep compilation time separate.
