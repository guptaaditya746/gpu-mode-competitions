"""histogram_v3: exact counts of uint8 values in 256 bins, as an int64 CUDA tensor.

Our own Triton kernel. Each program builds a private histogram of BLOCK values in
registers (tl.histogram), then adds its 256 counts to the global int32 counts with
atomic adds: one atomic per bin per program instead of one per value, so the
"contention" setting (many equal values) barely matters. A last step converts the
int32 counts into the int64 output (sizes stay far below 2**31).
"""
import torch
import triton
import triton.language as tl
from task import input_t, output_t

BLOCK = 16384


@triton.jit
def _hist(x_ptr, cnt_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.int32)
    # masked-out lanes would all count as value 0; send them to bin 256 instead
    x = tl.where(mask, x, 256)
    h = tl.histogram(x, 512)
    bins = tl.arange(0, 512)
    tl.atomic_add(cnt_ptr + bins, h, mask=bins < 256)


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    n = x.numel()
    counts = torch.zeros(256, device=x.device, dtype=torch.int32)
    _hist[(triton.cdiv(n, BLOCK),)](x, counts, n, BLOCK=BLOCK, num_warps=8)
    out.copy_(counts)
    return out
