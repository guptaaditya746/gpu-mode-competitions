"""Our plain-PyTorch baseline for conv2d_v3 (the official example fails the checker on an
A100 because cuDNN uses TF32 by default). Same call, TF32 off, default cuDNN choice."""
import torch
import torch.nn.functional as F
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    x, w, out = data
    torch.backends.cudnn.allow_tf32 = False
    out.copy_(F.conv2d(x, w))
    return out
