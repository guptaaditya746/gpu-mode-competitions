"""vectorsum_v3: sum of all elements of a float32 vector, returned as a float32 scalar.

The checker compares with a float64 sum (rtol=1e-5, atol=1e-8). The inputs have a
random offset of up to +-100, so a plain float32 sum of 52 million values loses too
many digits: the official Triton example (float32 atomic adds) fails test mode.
Our own two-pass Triton kernel reads float32 but adds in float64:
  pass 1: each program sums BLOCK values -> one float64 partial sum per program;
  pass 2: one program sums the partial sums.
Reading the input is the cost (memory-bound); float64 adds are cheap next to it.
"""
import torch
import triton
import triton.language as tl
from task import input_t, output_t

BLOCK = 8192


@triton.jit
def _partial(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float64)
    tl.store(part_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def _final(part_ptr, out_ptr, m, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for start in range(0, m, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(part_ptr + offs, mask=offs < m, other=0.0)
    tl.store(out_ptr, tl.sum(acc, axis=0).to(tl.float32))


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    n = x.numel()
    m = triton.cdiv(n, BLOCK)
    part = torch.empty(m, device=x.device, dtype=torch.float64)
    _partial[(m,)](x, part, n, BLOCK=BLOCK, num_warps=8)
    _final[(1,)](part, out, m, BLOCK=1024, num_warps=4)
    return out[0]
