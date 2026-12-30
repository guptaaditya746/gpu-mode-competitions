"""grayscale_v3: Y = 0.2989 R + 0.5870 G + 0.1140 B for an (H, W, 3) float32 image.

Our own Triton kernel. The reference multiplies the whole image by the weights (a full
temporary copy) and then sums the last axis: two passes over memory. Here each pixel
is read once and written once. The pixels are interleaved (R, G, B, R, G, B, ...), so
we read three strided values per pixel.
"""
import torch
import triton
import triton.language as tl
from task import input_t, output_t

BLOCK = 2048


@triton.jit
def _gray(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    r = tl.load(x_ptr + 3 * offs, mask=mask)
    g = tl.load(x_ptr + 3 * offs + 1, mask=mask)
    b = tl.load(x_ptr + 3 * offs + 2, mask=mask)
    tl.store(y_ptr + offs, r * 0.2989 + g * 0.5870 + b * 0.1140, mask=mask)


def custom_kernel(data: input_t) -> output_t:
    x, y = data
    n = y.numel()
    _gray[(triton.cdiv(n, BLOCK),)](x, y, n, BLOCK=BLOCK, num_warps=8)
    return y
