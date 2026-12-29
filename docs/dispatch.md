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

## Follow-up selected after replication

The two losses shared K = 769 and N = 255. Before running the follow-up, fix the Cartesian product M in {255, 511, 512, 513, 768, 1023, 1024, 1025}, K in {768, 769}, N in {255, 256}. Compare all 32 without pruning. Three rounds use new random inputs with randomized shape order, in one additional process on the same slice. Report the median of the three paired ratios at every shape. At M = 512 and 1024, ask whether the earlier losses recur and whether changing K or N by one reverses them. Shapes change the operation itself. This is diagnostic evidence and requires a separate study for padding and cropping costs.

```bash
python scripts/neighbors.py
python scripts/neighbors_table.py
```

## Local verification

The five timed passes used the same staged environment. Each paired ratio compares the separate and bias calls within a round. A fixed input has 51 rounds, with 25 warmups per implementation. The bootstrap draws 2,000 within-process medians. All 230 wins had their interval above one and all ten losses had it below one. These intervals describe timing jitter. There is only one device, and a shared test grid. Honest generalization needs more hardware and fresh shapes.

The kernel traces use CUDA profiler events regardless of launch API. The two losing shapes used a different kernel mix, as seen in the event arrays. The [event dictionary](../results/launches.json) contains the actual backend names. The compiled operations can change on a different stack.
