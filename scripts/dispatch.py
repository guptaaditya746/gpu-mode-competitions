"""Blocked replication of the bias microbenchmark, conditional on the visible slice."""
from pathlib import Path
import argparse
import random
import statistics as stat
import json
from hashlib import sha256
import torch

from epilogue import compare


def draw():
    # Fixed independent shape set with ragged as well as aligned dimensions.
    return [(m,k,n) for m in (1,7,32,63,128,255,512,1024)
            for k,n in ((128,512),(512,128),(768,768),(1024,4096),(511,1025),(769,255))]


def replay(root, passes=5):
    root.mkdir(exist_ok=True,parents=True)
    identity=sha256(Path(__file__).read_bytes()+Path(__file__).with_name("epilogue.py").read_bytes()).hexdigest()
    device=torch.cuda.get_device_properties(0)
    if torch.cuda.device_count()!=1 or device.total_memory>=22*1024**3:
        raise ValueError("unexpected device")
    torch.backends.cuda.matmul.allow_tf32=False
    config=dict(hardware=device.name,torch=str(torch.__version__),identity=identity)
    runs=[]
    for seed in range(passes):
        path=root/f"pass-{seed}.json"
        shapes=draw()
        random.Random(seed).shuffle(shapes)
        items=[]
        if path.exists():
            prior=json.loads(path.read_text())
            if prior["config"]!=config:
                raise ValueError("resume mismatch")
            items=prior["items"]
        for pos,(m,k,n) in enumerate(shapes):
            if pos<len(items):
                assert [m,k,n]==items[pos]["shape"]
                continue
            row=compare(m,k,n,1000+seed*100+pos)
            items.append(row)
            path.with_suffix(".tmp").write_text(json.dumps(dict(config=config,items=items),allow_nan=False))
            path.with_suffix(".tmp").replace(path)
        runs.append({tuple(item['shape']):item for item in items})
        print("finished pass",seed,flush=True)
    if passes < 5:
        return
    table=[]
    for shape in draw():
        speeds=[sample[shape]['speedup'] for sample in runs]
        table.append(dict(shape=list(shape), ratios=speeds, middle=stat.median(speeds),
                          wins=sum(v>1 for v in speeds), worst=max(max(run[shape]["max_abs"]) for run in runs)))
    return dict(config=config, shape_count=len(table), wins=sum(v['wins']==5 for v in table),
                geomean=stat.geometric_mean(v['middle'] for v in table),
                worst=min(table,key=lambda v:v['middle']),rows=table)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, choices=range(1, 6), default=5,
                        help="Stop after this many complete passes. Reuse earlier passes.")
    options = parser.parse_args()
    report = replay(Path("runs/dispatch"), options.passes)
    if report is None:
        raise SystemExit(0)
    Path("results/dispatch.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
