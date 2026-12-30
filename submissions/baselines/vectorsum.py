"""Our plain-PyTorch baseline for vectorsum_v3 (the official example fails the checker).

Sum in float64, return float32: the simplest code that passes.
"""
import torch
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    return x.to(torch.float64).sum().to(torch.float32)
