"""Collect the raw outputs of scripts/run_official.py into results/official_harness.json.

Usage (torch env with the one GPU visible, REFERENCE_KERNELS = the clone):
  python scripts/official_harness.py <raw folder> [--wall-minutes N]

The raw folder (outside the repo) holds check_official_<p>.json, check_ours_<p>.json,
lb_ours_<p>.json (leaderboard mode on every benchmark case) and compare_<p>.json.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu import one_gpu  # noqa: E402
from run_official import PROBLEMS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABEL = "local, shared A100 40 GB, not a leaderboard number"


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def passed(check, mode):
    part = (check or {}).get(mode)
    if part is None or part.get("check") is None:  # not run, or crashed (e.g. over the memory cap)
        return None
    return part["check"] == "pass"


def ranked_mean_us(check):
    part = (check or {}).get("leaderboard")
    if part and part.get("check") == "pass" and part["cases"]:
        return part["cases"][0]["mean"] / 1000
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("--wall-minutes", type=float, default=None)
    args = parser.parse_args()
    raw = Path(args.raw)
    import torch
    import triton

    clone = os.environ["REFERENCE_KERNELS"]
    commit = subprocess.run(["git", "-C", clone, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {
        "label": LABEL,
        "what": "GPU MODE PMPP v3 problems run through the official eval.py (test, benchmark, leaderboard "
                "modes) from reference-kernels, locally. Times are CUDA-event means in microseconds from "
                "eval.py. The GPU was shared with other jobs, so only ratios measured side by side mean much.",
        "gpu": one_gpu(),
        "versions": {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
                     "python": sys.version.split()[0]},
        "reference_kernels": {"repo": "https://github.com/gpu-mode/reference-kernels", "commit": commit,
                              "folder": "problems/pmpp_v3"},
        "settings": {
            "gpu_memory_cap_gb_per_process": "4, 5 or 10 GB depending on the run (stored per run as mem_cap_gb); "
                                             "the cap changes only which cases fit, not the arithmetic",
            "cap_how": "torch.cuda.set_per_process_memory_fraction in a 4-line wrapper that then calls eval.main()",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8 (needed by the deterministic checker for matmul; our assumption "
                                       "of what the servers set)",
            "ranking_rule": "kernelbot default ranking_by='last': benchmark and leaderboard modes run only the "
                            "last benchmark case; the score is its mean time",
            "leaderboard_seed": "random per run (secrets.randbelow), like the server's secret seed",
            "timing": "per benchmark case, one `eval.py benchmark` process per timing; official and ours "
                      "alternate (AB, BA, AB); speedup = median official mean / median our mean",
        },
        "wall_minutes": args.wall_minutes,
        "problems": {},
    }
    for p in PROBLEMS:
        official = load(raw / f"check_official_{p}.json")
        lb_all = load(raw / f"lb_ours_{p}.json")
        ours = lb_all or load(raw / f"check_ours_{p}.json")  # the all-cases run repeats the ranked sequence
        comp = load(raw / f"compare_{p}.json")
        row = {
            "official_submission": None if official is None else {
                "test_pass": passed(official, "test"), "test": official["test"],
                "ranked_leaderboard_pass": passed(official, "leaderboard"),
                "ranked_mean_us": ranked_mean_us(official), "ranked_case": official["ranked_case"],
                "leaderboard": official.get("leaderboard"), "mem_cap_gb": official.get("mem_cap_gb", 4)},
            "our_submission": None if ours is None else {
                "file": ours["submission"], "test_pass": passed(ours, "test"), "test": ours["test"],
                "ranked_leaderboard_pass": passed(ours, "leaderboard"),
                "ranked_mean_us": ranked_mean_us(ours), "ranked_case": ours["ranked_case"],
                "leaderboard": ours.get("leaderboard"), "mem_cap_gb": ours.get("mem_cap_gb", 4)},
            "leaderboard_mode_every_case": None if lb_all is None else [
                {"spec": c["spec"], "check": c.get("check"), "crash": c.get("crash"),
                 "mean_us": c["cases"][0]["mean"] / 1000 if c.get("check") == "pass" and c["cases"] else None}
                for c in lb_all.get("leaderboard_each_case", [])],
            "timing": comp,
        }
        if comp:
            for case in comp["cases"]:
                if "median_mean_ns" in case:
                    case["median_mean_us"] = {k: v / 1000 for k, v in case.pop("median_mean_ns").items()}
        out["problems"][p] = row
    extra = load(raw / "check_ours_matmul_triton.json")
    if extra:
        out["extra_attempts"] = {"matmul_triton": {
            "file": extra["submission"], "test_pass": passed(extra, "test"),
            "ranked_leaderboard_pass": passed(extra, "leaderboard"), "ranked_mean_us": ranked_mean_us(extra),
            "ranked_case": extra["ranked_case"], "mem_cap_gb": extra.get("mem_cap_gb", 4),
            "note": "our own tiled Triton matmul; checked but not timed side by side"}}
    nocap = load(raw / "check_official_vectoradd_nocap.json")
    if nocap:
        out.setdefault("extra_attempts", {})["vectoradd_official_without_cap"] = {
            "why": "the official vectoradd example was 5-7x slower than ours on the largest case; rerun with no "
                   "memory cap to see whether the cap caused it",
            "test_pass": passed(nocap, "test"), "ranked_leaderboard_pass": passed(nocap, "leaderboard"),
            "ranked_mean_us": ranked_mean_us(nocap),
            "benchmark_mean_us": nocap["benchmark"]["cases"][0]["mean"] / 1000 if passed(nocap, "benchmark") else None}
    path = ROOT / "results" / "official_harness.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
