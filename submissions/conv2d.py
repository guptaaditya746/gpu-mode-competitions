"""conv2d_v3: 2D convolution, float32, no padding, stride 1, written into the given output.

On an A100, PyTorch lets cuDNN use TF32 for float32 convolutions by default
(torch.backends.cudnn.allow_tf32 is True). TF32 keeps only 10 mantissa bits, and the
checker (rtol=1e-3, atol=1e-3) rejects that: the official example submission fails
test mode on an A100 for this reason. We switch TF32 off, so cuDNN computes in full
float32, and let cuDNN pick its fastest float32 algorithm for each shape.
"""
import torch
import torch.nn.functional as F
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    x, w, out = data
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    out.copy_(F.conv2d(x, w))
    return out
