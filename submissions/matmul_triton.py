"""matmul_v3 attempt: our own tiled Triton FP16 matmul (fp32 accumulation), C = A @ B.

Kept as a record of an attempt. The checker compares against cuBLAS with rtol=1e-5,
atol=1e-8 on a float16 output, which in practice asks for the same rounding as
cuBLAS. A different summation order can flip the last float16 bit of some outputs.
"""
import torch
import triton
import triton.language as tl
from task import input_t, output_t


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    # group programs so neighbours reuse the same rows of A in L2
    width = GROUP * grid_n
    group = pid // width
    first_m = group * GROUP
    size_m = min(grid_m - first_m, GROUP)
    pid_m = first_m + (pid % width) % size_m
    pid_n = (pid % width) // size_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):  # shapes are multiples of 16; BK divides K below
        acc += tl.dot(tl.load(a), tl.load(b))
        a += BK * sak
        b += BK * sbk
    c = c_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c, acc.to(tl.float16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    M, K = a.shape
    N = b.shape[1]
    BM = 128 if M >= 128 else 64 if M >= 64 else 32
    BN = 128 if N >= 128 else 64
    BK = 32 if K % 32 == 0 else 16
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _mm[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
              c.stride(0), c.stride(1), BM=BM, BN=BN, BK=BK, GROUP=8, num_warps=4, num_stages=3)
    return c
