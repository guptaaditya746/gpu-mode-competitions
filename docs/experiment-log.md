# Experiment Log

## Bias epilogue dispatch

The BF16 linear bias path had a geometric mean speedup of 1.412× over separate addition on six shapes. 6 paired median intervals lay above 1. The lowest ratio was 1.087× at [257, 769, 1025]. This local CUDA event test compares two PyTorch calls. No competition harness ran.

Run `python scripts/epilogue.py` in the staged Torch 2.4.0 environment. The input, weight and bias remain resident. Compare both outputs against FP32 with TF32 disabled. Warm up 25 times, randomize order within each of 51 pairs, and average 100 calls per timing. Resample paired ratios 2,000 times per shape. The intervals describe within-process noise. PyTorch selects backend algorithms and fusion is unverified. Device identity and worst errors are in the result. The [GPU MODE kernels](https://github.com/gpu-mode/reference-kernels) require their own test cases and hardware.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training. The six-shape pilot finished. The 48-shape replication remained queued at that cutoff. Its script and protocol are available for the next allocation.

## Bias dispatch across five processes

The separate addition took 1.476 times as long as passing the bias directly, using the geometric mean of 48 per-shape ratios. The bias call won every pass at 46 shapes and lost every pass at two. The slowest ratio was 0.846× at 1024 × 769 × 255. At 512 × 769 × 255 the ratio was 0.973×. These two examples reject the proposed universal recommendation. All 240 input pairs passed the existing FP32 comparison (rtol 0.02 and atol 0.032). Peak absolute error was 0.05267. The relative term also contributes to the tolerance.

The independent CUDA trace recorded fewer kernels in 46 cases, including both losses. At 1024 × 769 × 255 the bias call used one kernel and the other path used three. A lower launch count alone cannot identify the faster implementation. Backend selection can change with shape. The trace alone cannot identify the cost of each backend decision.

Used five fresh processes on one A100 MIG 3g.20gb. Shapes were shuffled within each pass. Each process used 51 paired rounds with 100 calls per timing. The 48-shape panel shared one shape with the pilot. Excluding that overlap leaves 45 consistent wins among 47 and a geometric mean of 1.479×. The complete [timing table](../results/dispatch.md) includes all five pass ratios and timings. See [reproduction commands](dispatch.md).

## Adjacent sizes

Ran [the diagnostic panel](dispatch.md) after the profiler in a fresh process. The 96 paired tests passed their FP32 checks. Inspect the [full grid](../results/neighbors.md) and [rounds](../results/neighbors.json). Both original slowdowns recurred in three rounds. The other shapes illustrate how unevenly the dispatch decision changes as dimensions move by one.

## Official harness (To-try idea 1): paused, 30 Dec 2026, 01:09

**State.** Work stopped on request to save usage. No results file has been written yet, so this note gives no numbers.
- Written: `scripts/run_official.py`. It builds a scratch folder outside the repo from task.yml and runs `eval.py` in test, benchmark and leaderboard modes, the way KernelBot does. It uses a 4 GB per-process memory cap and alternates the two submissions when timing.
- Also written: `scripts/official_harness.py` (builds `results/official_harness.json` from the raw runs) and `scripts/plot_official_harness.py`. The plot script has not been run yet.
- Written: our submissions `submissions/{vectoradd,grayscale,matmul,matmul_triton,conv2d,histogram,vectorsum,prefixsum}.py` and `submissions/baselines/{vectorsum,conv2d}.py`, plus `tests/test_run_official.py`.
- Raw outputs are outside the repo. Checks finished for the official examples (all 8) and for ours (all except prefixsum, which is not yet run). Timing comparisons finished for vectoradd and grayscale. The matmul comparison stopped after 3 of 8 cases.
- Seen so far, not yet in a results file:
  - The official conv2d and vectorsum examples fail test mode on this A100.
  - Our submissions pass test mode where they were run.
  - The largest (ranked) cases of vectoradd, grayscale, prefixsum and sort do not fit under the 4 GB cap.

**Next step.**
1. Rerun the matmul comparison, then histogram, then vectorsum and conv2d against our baselines.
2. Check prefixsum, then run leaderboard mode on every case for our submissions.
3. Run `official_harness.py` and the plot script.
4. Write findings and the ideas-log outcome.

## Official harness (To-try idea 1): resumed 30 Dec 2026, 04:14 to 05:25, done

**What ran.** `scripts/run_official.py` with torch 2.8.0+cu128 and triton 3.4.0, on a full A100 40 GB that other jobs were also using. reference-kernels was at commit `568be80b`. There were two sessions: 00:41–01:09 and 04:14–05:25, about 100 minutes in all.

Commands (`REFERENCE_KERNELS` points at the clone; the raw JSON goes to a folder outside the repo):

```bash
python scripts/run_official.py check <problem> official --mem-cap-gb 4              # official example
python scripts/run_official.py check <problem> submissions/<p>.py --all-cases --mem-cap-gb 5   # ours; 10 for vectoradd, grayscale, prefixsum
python scripts/run_official.py compare <problem> submissions/<p>.py --mem-cap-gb 5   # 10 for vectoradd, grayscale, prefixsum
python scripts/run_official.py compare vectorsum submissions/vectorsum.py --against submissions/baselines/vectorsum.py --mem-cap-gb 5
python scripts/official_harness.py <raw folder> && python scripts/plot_official_harness.py
```

**Memory caps.**
- Each eval.py process was capped at 4–10 GB, as the shared node allowed. The cap is stored per run as `mem_cap_gb`.
- The cap was 5 GB while the Parameter Golf run was training. After it ended, the cap was raised to 10 GB for the largest cases.
- Cases over the cap crash with an out-of-memory error. They are recorded as "not run", never as a fail.

**Timing method.** Each timing is one `eval.py benchmark` process on one case, so it uses the official timer. The baseline and ours alternate (AB, BA, AB) for 3 rounds. The speed-up is the median baseline mean divided by the median of our means.

**Failures and surprises.**
- matmul needs `CUBLAS_WORKSPACE_CONFIG` (our assumption about the servers).
- The official conv2d and vectorsum examples fail test mode.
- The ranked cases of grayscale and prefixsum do not fit in 10 GB.
- The first matmul comparison was stopped by the pause and rerun in full.
- The official vectoradd example was rerun without a cap to rule the cap out.

No sort submission was written. Results: [official_harness.json](../results/official_harness.json). Findings: [findings.md](findings.md).

## 30 Dec 2026, 06:05-06:16: ranked cases on a free GPU, then submissions

- grayscale and prefixsum, ours and official, all cases including the ranked one, 30 GB cap, GPU otherwise idle. All tests passed (ours and official). Numbers in `results/ranked_free_gpu.json`.
- Submitted grayscale_v3 and prefixsum_v3 to the A100 leaderboard (owner approved). Both passed; scores in `results/leaderboard_submissions.json`.
