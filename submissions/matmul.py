"""matmul_v3: C = A @ B in float16, written straight into the given C.

The official submission computes `a @ b` into a new tensor and then copies it into C.
We ask cuBLAS to write into C directly (`out=c`), which skips one full copy of C.
The checker needs cuBLAS-identical rounding (rtol=1e-5 on a float16 output), so we keep
cuBLAS for the arithmetic; see matmul_triton.py for our own kernel and why it fails.
"""
import torch
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    torch.matmul(a, b, out=c)
    return c
