# Experiment Log

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Run `python scripts/epilogue.py` in the staged Torch 2.4.0 environment. The input, weight and bias remain resident. Compare both outputs against FP32 with TF32 disabled. Warm up 25 times, randomize order within each of 51 pairs, and average 100 calls per timing. Resample paired ratios 2,000 times per shape. The intervals describe within-process noise. PyTorch selects backend algorithms and fusion is unverified. Device identity and worst errors are in the result. The [GPU MODE kernels](https://github.com/gpu-mode/reference-kernels) require their own test cases and hardware.
