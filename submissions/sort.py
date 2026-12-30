"""sort_v3: sort a float32 CUDA vector in ascending order, written into the given output.

The plain PyTorch answer, torch.sort(data)[0], sorts (value, index) PAIRS: it also builds
and moves an int64 index for every element (8 extra bytes per 4-byte value), then copies
the sorted values into the output.

We only need the values. CUB's keys-only radix sort (cub::DeviceRadixSort::SortKeys)
sorts the float32 keys directly into the output tensor, so there is no index array and
no final copy. CUB handles float ordering itself (it flips the sign bits for us).
Radix sort keeps every value and every duplicate exactly, as the checker demands.

The small CUDA wrapper is compiled once per process with torch's load_inline. It runs on
PyTorch's default CUDA queue, the same one the checker times.
"""
import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

_CUDA = r"""
#include <torch/extension.h>
#include <cub/cub.cuh>

void sort_keys(torch::Tensor in, torch::Tensor out) {
    TORCH_CHECK(in.is_cuda() && in.scalar_type() == torch::kFloat32 && in.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous());
    const int64_t n = in.numel();
    if (n == 0) return;
    const float* src = in.data_ptr<float>();
    float* dst = out.data_ptr<float>();
    size_t temp_bytes = 0;
    // First call only asks how much scratch memory the sort needs.
    cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, src, dst, n);
    auto temp = torch::empty({(int64_t)temp_bytes}, in.options().dtype(torch::kUInt8));
    cub::DeviceRadixSort::SortKeys(temp.data_ptr(), temp_bytes, src, dst, n);
}
"""

_CPP = "void sort_keys(torch::Tensor in, torch::Tensor out);"

_ext = load_inline(
    name="sort_keys_cub",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["sort_keys"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    values, output = data
    _ext.sort_keys(values, output)
    return output
