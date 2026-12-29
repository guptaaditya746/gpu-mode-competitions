"""Count actual CUDA kernels separately from the timed benchmark."""
from pathlib import Path
import json

import torch
from torch.nn.functional import linear
from torch.profiler import profile, ProfilerActivity

from dispatch import draw


def observe(fn):
    for _ in range(25):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        fn()
        torch.cuda.synchronize()
    kernels = [e.name for e in trace.events()
               if e.device_type == torch.autograd.DeviceType.CUDA
               and not e.name.startswith(("Memcpy", "Memset"))]
    if not kernels:
        raise RuntimeError("CUDA kernel events unavailable")
    return kernels


def collect():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory >= 22 * 1024**3:
        raise RuntimeError("expected one 20 GB slice")
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA tracing unavailable")
    torch.manual_seed(29)
    rows = []
    for m, k, n in draw():
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=x.dtype) / k**.5
        b = torch.randn(n, device="cuda", dtype=x.dtype)
        separate = observe(lambda: linear(x, w) + b)
        bias = observe(lambda: linear(x, w, b))
        rows.append(dict(shape=[m,k,n], separate=separate, bias=bias))
        print(m, k, n, len(separate), len(bias), flush=True)
    names = sorted({entry for row in rows for arm in ("bias", "separate") for entry in row[arm]})
    for row in rows:
        for arm in ("bias", "separate"):
            row[arm] = [names.index(name) for name in row[arm]]
    return dict(torch=str(torch.__version__), hardware=torch.cuda.get_device_name(),
                kernels=names, rows=rows)


if __name__ == "__main__":
    Path("results/launches.json").write_text(json.dumps(collect(), indent=2) + "\n")
