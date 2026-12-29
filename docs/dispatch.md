# Replication design

Freeze 48 rectangular linear layers in scripts/dispatch.py. Evaluate each with five different random inputs and randomized shape order. Include narrow, ragged and one-row matrices. Use exactly the paired BF16 CUDA event harness from the pilot. Compare dispatch with bias to linear followed by addition. Keep every failure visible. Count how often the bias call wins all five passes. Report the geometric mean across per-shape median speed ratios, slowest shape and peak absolute deviation from the FP32 reference. A universal recommendation requires correctness and five wins at every shape.

The local cost estimate includes launch gaps visible to CUDA events. Warm caches, the allocator, backend choices and the MIG profile can change results on another system. Scripts do not inspect other workloads. Run in a local stage with one visible slice using `python scripts/dispatch.py`. Keep runs/dispatch on private scratch. Clear a state directory only after verifying its aggregate transfer.

## Process replication and kernel check

Use an empty local runs/dispatch directory for a new study. Each invocation below starts a new Python process. Pass j reuses completed passes 1 through j−1 and uses the next fixed input seed and order. The fixed grid repeats one pilot shape (128 × 1024 × 4096). Report the 47 unseen shapes separately while retaining the entire grid. Compare after all five passes. Do not select shapes based on the timings.

```bash
for pass in 1 2 3 4 5
do
    python scripts/dispatch.py --passes "$pass" || exit 1
done
python scripts/launch_counts.py
python scripts/dispatch_table.py
```

Profile separately to avoid contaminating event timings. For each shape, capture one call per implementation after 25 warmups. Keep the CUDA kernel event names, excluding copies and memsets. A launch count describes the observed execution path on this stack. The trace uses different inputs from the benchmark. A shape with fewer launches can still lose on latency. Kernel names are indexed from zero in results/launches.json. Within-shape ranges in the table span five paired medians, with no independence assumption across the 48 shapes.
