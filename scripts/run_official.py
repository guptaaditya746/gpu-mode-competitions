"""Run the official GPU MODE checker (eval.py) on one submission, locally.

The official files live in a clone of https://github.com/gpu-mode/reference-kernels
OUTSIDE this repo. Their licence forbids using them to train or improve AI models,
so this script only RUNS them: it copies them, at run time, into a scratch folder
outside the repo and deletes the folder afterwards. Nothing from the clone is
stored in this repo.

How KernelBot runs a submission (read from eval.py and kernelbot's run_eval.py):
  1. Build a folder with the files listed in the problem's task.yml
     (submission.py, task.py, utils.py, reference.py, eval.py).
  2. Write the cases to a text file, one line per case: "size: 1024; seed: 31232".
  3. Run `python eval.py <mode> <cases file>` with POPCORN_FD = an open file
     descriptor. eval.py writes "key: value" lines to it.
  4. A ranked submission runs mode "test" (all test cases), then "benchmark", then
     "leaderboard" (with a secret POPCORN_SEED). With the default ranking rule
     ("last"), benchmark and leaderboard run only the LAST benchmark case, and the
     score is that case's mean time.

Usage (needs torch + a GPU; set REFERENCE_KERNELS to the clone):
  python scripts/run_official.py check vectoradd submissions/vectoradd.py
  python scripts/run_official.py check vectoradd official      # the official submission.py
"""

import argparse
import json
import math
import os
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROBLEMS = ["vectoradd", "grayscale", "matmul", "conv2d", "histogram", "prefixsum", "sort", "vectorsum"]

# Runs eval.main() under a per-process GPU memory cap. Written by us. Used only with
# --mem-cap-gb. Spawned workers import this file as their main module, so the cap
# line at the top also runs in every worker.
CAPPED_MAIN = """\
import sys, torch
torch.cuda.set_per_process_memory_fraction({fraction})
import eval as official_eval
if __name__ == "__main__":
    sys.exit(official_eval.main())
"""


def spec_line(case):
    """One case as KernelBot writes it: {"size": 8, "seed": 1} -> "size: 8; seed: 1"."""
    return "; ".join(f"{k}: {v}" for k, v in case.items())


def parse_popcorn(text):
    """Parse eval.py's "key: value" lines into a dict (values stay strings)."""
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition(": ")
        if sep:
            out[key.strip()] = value.strip()
    return out


def benchmark_results(log):
    """Turn a parsed benchmark/leaderboard log into a list of per-case dicts."""
    count = int(log.get("benchmark-count", 0))
    rows = []
    for i in range(count):
        row = {"spec": log.get(f"benchmark.{i}.spec")}
        if f"benchmark.{i}.mean" in log:
            for field in ("runs", "mean", "std", "err", "best", "worst"):
                row[field] = float(log[f"benchmark.{i}.{field}"])
            row["status"] = "pass"
        else:
            row["status"] = log.get(f"benchmark.{i}.status", "missing")
            row["error"] = log.get(f"benchmark.{i}.error", "")[:300]
        rows.append(row)
    return rows


def problem_dir(clone, problem):
    return Path(clone) / "problems" / "pmpp_v3" / f"{problem}_py"


def load_task(clone, problem):
    import yaml  # only needed when the clone is read

    return yaml.safe_load((problem_dir(clone, problem) / "task.yml").read_text())


def assemble(clone, problem, submission, scratch):
    """Copy the files task.yml lists into `scratch`; the submission goes in as submission.py."""
    pdir = problem_dir(clone, problem)
    task = load_task(clone, problem)
    if submission == "official":
        submission = pdir / "submission.py"
    for entry in task["files"]:
        target = Path(scratch) / entry["name"]
        source = Path(submission) if entry["source"] == "@SUBMISSION@" else pdir / entry["source"]
        shutil.copyfile(source, target)
    return task


def run_eval(scratch, mode, cases, seed=None, mem_cap_gb=None, timeout=600):
    """Run eval.py once, the way KernelBot does. Returns (exit code, parsed log, seconds)."""
    scratch = Path(scratch)
    (scratch / "cases.txt").write_text("".join(spec_line(c) + "\n" for c in cases))
    main = "eval.py"
    if mem_cap_gb:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        (scratch / "capped_main.py").write_text(CAPPED_MAIN.format(fraction=mem_cap_gb / total))
        main = "capped_main.py"
    env = dict(os.environ)
    env.pop("POPCORN_SEED", None)
    # The checkers turn on deterministic algorithms; cuBLAS then needs this setting or
    # matmul raises. KernelBot's runners must set it too (the official matmul would fail
    # otherwise), but we did not see where, so treat it as our assumption.
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if seed is not None:
        env["POPCORN_SEED"] = str(seed)
    with open(scratch / "popcorn.log", "w+") as log_file:
        env["POPCORN_FD"] = str(log_file.fileno())
        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, main, mode, "cases.txt"], cwd=scratch, env=env,
                pass_fds=(log_file.fileno(),), capture_output=True, text=True, timeout=timeout,
            )
            code, stderr = proc.returncode, proc.stderr
        except subprocess.TimeoutExpired:
            code, stderr = "timeout", ""
        seconds = time.time() - start
    log = parse_popcorn((scratch / "popcorn.log").read_text())
    if code not in (0, 112):  # 112 = eval.py's normal "check failed" exit
        log["problem"] = short_error(stderr) if stderr else str(code)
    return code, log, seconds


def short_error(stderr):
    """One short, path-free line about why eval.py crashed."""
    if "OutOfMemoryError" in stderr or "out of memory" in stderr:
        return "CUDA out of memory (under the per-process memory cap)"
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return re.sub(r"(/[^\s:]+)+", "<path>", lines[-1])[:200] if lines else "unknown"


def summary(code, log, sec, mode):
    out = {"exit": code, "check": log.get("check"), "seconds": round(sec, 1)}
    if mode == "test":
        out["count"] = int(log.get("test-count", 0))
        out["passed"] = sum(v == "pass" for k, v in log.items() if k.endswith(".status"))
        out["errors"] = {k: v[:300] for k, v in log.items() if k.endswith(".error")}
    else:
        out["cases"] = benchmark_results(log)
    if "problem" in log:
        out["crash"] = log["problem"]
    return out


def check(clone, problem, submission, mem_cap_gb=None, all_cases=False):
    """KernelBot's ranked sequence: test, then benchmark, then leaderboard (secret seed),
    on the last benchmark case. With all_cases, leaderboard mode (which re-checks every
    timed output with new inputs) also runs on every other benchmark case, one process each."""
    scratch = tempfile.mkdtemp(prefix=f"gpumode-{problem}-")
    try:
        task = assemble(clone, problem, submission, scratch)
        name = "official" if submission == "official" else "submissions/" + Path(submission).name
        out = {"problem": problem, "submission": name, "ranked_case": spec_line(task["benchmarks"][-1]),
               "mem_cap_gb": mem_cap_gb}
        out["test"] = summary(*run_eval(scratch, "test", task["tests"], mem_cap_gb=mem_cap_gb), "test")
        if out["test"]["check"] != "pass":
            return out
        last = task["benchmarks"][-1:]
        out["benchmark"] = summary(*run_eval(scratch, "benchmark", last, mem_cap_gb=mem_cap_gb), "benchmark")
        seed = secrets.randbelow(2**31)
        out["leaderboard"] = summary(*run_eval(scratch, "leaderboard", last, seed=seed, mem_cap_gb=mem_cap_gb),
                                     "leaderboard")
        if all_cases:
            out["leaderboard_each_case"] = []
            for case in task["benchmarks"]:
                seed = secrets.randbelow(2**31)
                res = summary(*run_eval(scratch, "leaderboard", [case], seed=seed, mem_cap_gb=mem_cap_gb),
                              "leaderboard")
                res["spec"] = spec_line(case)
                out["leaderboard_each_case"].append(res)
        return out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def compare(clone, problem, submission, rounds=3, mem_cap_gb=None, against="official"):
    """Time the official submission and ours on each benchmark case, alternating.

    Each timing is one `eval.py benchmark` process on one case (official timer: one call
    per timing, L2 cache cleared, CUDA events). Order flips every round (AB, BA, AB...).
    Local numbers on a shared GPU: compare the two only with each other.
    """
    dirs = {}
    try:
        for who, sub in (("official", against), ("ours", submission)):
            dirs[who] = tempfile.mkdtemp(prefix=f"gpumode-{problem}-{who}-")
            task = assemble(clone, problem, sub, dirs[who])
        cases = []
        for case in task["benchmarks"]:
            row = {"spec": spec_line(case), "official": [], "ours": [], "errors": []}
            for r in range(rounds):
                order = ("official", "ours") if r % 2 == 0 else ("ours", "official")
                for who in order:
                    code, log, sec = run_eval(dirs[who], "benchmark", [case], mem_cap_gb=mem_cap_gb)
                    res = benchmark_results(log)
                    if code == 0 and res and res[0]["status"] == "pass":
                        row[who].append({k: res[0][k] for k in ("mean", "std", "best", "runs")})
                    else:
                        row["errors"].append({"who": who, "round": r, "error": log.get("problem")
                                              or (res[0].get("error") if res else "no output")})
                if row["errors"]:
                    break  # a case that fails (e.g. over the memory cap) is not retried
            if row["official"] and row["ours"] and len(row["official"]) == len(row["ours"]) == rounds:
                ref = statistics.median(x["mean"] for x in row["official"])
                own = statistics.median(x["mean"] for x in row["ours"])
                row["median_mean_ns"] = {"official": ref, "ours": own}
                row["speedup"] = ref / own
                row["speedup_per_round"] = [a["mean"] / b["mean"] for a, b in zip(row["official"], row["ours"])]
            cases.append(row)
            print(json.dumps({k: row.get(k) for k in ("spec", "speedup", "errors")}), file=sys.stderr, flush=True)
        ok = [c["speedup"] for c in cases if "speedup" in c]
        geo = math.exp(sum(math.log(x) for x in ok) / len(ok)) if ok else None
        base = "official" if against == "official" else "submissions/baselines/" + Path(against).name
        return {"problem": problem, "submission": "submissions/" + Path(submission).name, "baseline": base,
                "rounds": rounds, "mem_cap_gb": mem_cap_gb,
                "cases": cases, "geomean_speedup": geo, "cases_timed": len(ok), "cases_total": len(cases)}
    finally:
        for d in dirs.values():
            shutil.rmtree(d, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["check", "compare"])
    parser.add_argument("problem", choices=PROBLEMS)
    parser.add_argument("submission", help="path to our submission, or 'official' (check only)")
    parser.add_argument("--all-cases", action="store_true",
                        help="check: also run leaderboard mode on every benchmark case")
    parser.add_argument("--against", default="official",
                        help="compare: baseline submission ('official' = the official submission.py)")
    parser.add_argument("--rounds", type=int, default=3, help="compare: alternating rounds")
    parser.add_argument("--mem-cap-gb", type=float, default=None, help="cap GPU memory per process")
    parser.add_argument("--out", help="write the JSON here as well as printing it")
    args = parser.parse_args()
    clone = os.environ.get("REFERENCE_KERNELS")
    if not clone:
        sys.exit("set REFERENCE_KERNELS to a clone of gpu-mode/reference-kernels")
    sub = args.submission if args.submission == "official" else str(Path(args.submission).resolve())
    if args.action == "check":
        result = check(clone, args.problem, sub, args.mem_cap_gb, args.all_cases)
    else:
        against = args.against if args.against == "official" else str(Path(args.against).resolve())
        result = compare(clone, args.problem, sub, args.rounds, args.mem_cap_gb, against)
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
