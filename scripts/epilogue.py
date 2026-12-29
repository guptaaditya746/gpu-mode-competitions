"""Paired local bias fusion latency. One CUDA device, no external inputs."""
import json
import random
import statistics
from pathlib import Path

import torch
from torch.nn.functional import linear


def time_call(fn, repeats):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / repeats


def compare(m, k, n, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=x.dtype) / k**.5
    b = torch.randn(n, device="cuda", dtype=x.dtype)
    fns = [lambda: linear(x, w) + b, lambda: linear(x, w, b)]
    ref = linear(x.float(), w.float(), b.float())
    errors = []
    for fn in fns:
        output = fn().float()
        torch.testing.assert_close(output, ref, rtol=.02, atol=.032)
        errors.append((output-ref).abs().max().item())
        for _ in range(25):
            fn()
    paired = []
    for _ in range(51):
        times = [0., 0.]
        order = [0,1]
        rng.shuffle(order)
        for i in order:
            times[i] = time_call(fns[i], 100)
        paired.append(times)
    ratio = [a/b for a,b in paired]
    draws = [statistics.median(rng.choices(ratio, k=len(ratio))) for _ in range(2000)]
    return dict(shape=[m,k,n], seed=seed, max_abs=errors,
                median_us=list(map(statistics.median, zip(*paired))),
                speedup=statistics.median(ratio), interval=[sorted(draws)[i] for i in (49,1949)])


if __name__ == "__main__":
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    shapes = [(32,768,3072), (128,1024,4096), (257,769,1025), (1024,1024,1024),
              (2048,512,2048), (4096,128,256)]
    out = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), rows=[])
    path = Path("results/bias.json")
    for seed, dims in enumerate(shapes):
        out["rows"].append(compare(*dims, seed))
        path.with_suffix(".tmp").write_text(json.dumps(out, indent=2)+"\n")
        path.with_suffix(".tmp").replace(path)
