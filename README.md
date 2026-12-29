# GPU MODE Competitions

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Which kernel optimisations survive a fair correctness and timing comparison?**

This is a workspace for multiple competitions. Matrix multiplication is the first local exercise. The CPU demo checks a candidate output against a reference and compares median timings using synthetic measurements.

**Status** · CPU demonstration with synthetic inputs. Official evaluation pending.

## Quick start

Use Python 3.11 or newer from the repository root. The demo and tests use the standard library.

```bash
python scripts/demo.py
python -m unittest discover -s tests -v
```

The demo prints JSON. The [saved example](results/demo.json) is reproducible without a GPU or a dataset download.

## First experiment

Select an upstream problem and GPU. Pin its reference, allowed dependencies, dtype, shapes, tolerances and timing harness. Use the official checker before performance work.

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Learning notes](NOTES.md) · [Results](results/README.md)

[Project page](https://www.gpumode.com/competitions) · [Technical reference](https://github.com/gpu-mode/reference-kernels)

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran. [Measurements](results/bias.json) · [Run instructions](docs/experiment-log.md) · [Cluster guide](docs/slurm-guide.md)
