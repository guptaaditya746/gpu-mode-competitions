"""prefixsum_v3: inclusive prefix sum (scan) of a float32 vector.

Our own three-step Triton scan (the textbook "reduce, scan, add" plan):
  1. each program sums its BLOCK of values (float64)        -> one sum per block;
  2. a scan of the block sums (few values, torch.cumsum in float64) -> each block's offset;
  3. each program scans its own block (tl.cumsum) and adds its offset.
It reads the input twice and writes it once. torch.cumsum (CUB's single-pass scan)
reads once and writes once, so we expect to be slower: this is a learning version.
"""
import torch
import triton
import triton.language as tl
from task import input_t, output_t

BLOCK = 4096


@triton.jit
def _block_sums(x_ptr, s_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float64)
    tl.store(s_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def _scan_add(x_ptr, off_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    y = tl.cumsum(x, axis=0) + tl.load(off_ptr + pid)
    tl.store(y_ptr + offs, y.to(tl.float32), mask=mask)


def custom_kernel(data: input_t) -> output_t:
    x, y = data
    n = x.numel()
    m = triton.cdiv(n, BLOCK)
    sums = torch.empty(m, device=x.device, dtype=torch.float64)
    _block_sums[(m,)](x, sums, n, BLOCK=BLOCK, num_warps=8)
    offsets = torch.cumsum(sums, 0) - sums  # exclusive scan: what comes before each block
    _scan_add[(m,)](x, offsets, y, n, BLOCK=BLOCK, num_warps=8)
    return y
