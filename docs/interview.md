# Interview prep: GPU MODE competitions

How to use this page: answer each question out loud in under 90 seconds, then open the model answer. Interviewers ask "why?" next, so practise that too.

> **Read this first.** This is a **local PyTorch timing on one A100 MIG slice (3g.20gb)**, not a GPU MODE submission. No competition harness or official checker ran, so there is no leaderboard number. It compares two ways to add a bias in one linear layer: `linear(x, w) + b` ("separate add") and `linear(x, w, b)` ("bias call"). Results depend on PyTorch 2.4.0, CUDA 12.4, the MIG slice and these exact shapes.

[Back to the README](../README.md) · [Study design](dispatch.md) · [Findings](findings.md)

## Whole project in one picture

```mermaid
flowchart LR
    A["Inputs<br/>random BF16 matrices<br/>48 fixed shapes M x K x N"] --> B["Correctness first<br/>both ways vs an FP32 answer<br/>240 checks passed"]
    B --> C["Fair timing<br/>warm-up, paired rounds,<br/>shuffled order, median,<br/>5 fresh processes"]
    C --> D["Result<br/>bias call faster on 46 of 48<br/>geometric mean 1.476x"]
    D --> E["Failures<br/>2 shapes slower every pass:<br/>0.846x and 0.973x<br/>both K = 769, N = 255"]
    E --> F["Follow-up<br/>32 nearby shapes:<br/>separate add faster in 18"]
    F --> G["Lesson<br/>fewer kernels is not<br/>always faster; measure"]
```

## 60-second pitch

> I asked a simple GPU question: in a linear layer, is it faster to pass the bias into the matrix call, or to add it afterwards? Many people assume the single call always wins because it launches fewer kernels. I tested it fairly on one A100 MIG slice. First I checked both versions against an FP32 answer. Then I timed them in pairs, with warm-up, shuffled order and medians, in five fresh processes over 48 shapes fixed in advance. The bias call won on 46 of 48 shapes, with a geometric mean speed-up of 1.476×. But it lost every time on two shapes, down to 0.846×, even though it launched one kernel instead of three. A follow-up on 32 nearby shapes showed that changing one dimension by one can flip the winner. Limits: one slice, one PyTorch version, no official GPU MODE checker. The lesson: a rule of thumb is a hypothesis, so measure on your shapes.

(About 150 words. Practise it, then use your own words.)

## Likely interview questions

1. What exactly did you measure, and why is it not a GPU MODE score?
   > *your answer*

   <details><summary>Model answer</summary>

   I timed two PyTorch calls that compute the same thing: `linear(x, w) + b` and `linear(x, w, b)`, in BF16, on one A100 MIG slice. GPU MODE ranks custom kernels with its own harness and checker on its own hardware. I ran neither, so my numbers are a local microbenchmark. They teach how to measure, and they test one common rule of thumb. The next step in the plan is to pass the official checker on one real problem before tuning any kernel.

   </details>

2. How do you time GPU code correctly?
   > *your answer*

   <details><summary>Model answer</summary>

   GPU calls are asynchronous: Python returns before the GPU has finished. A plain wall-clock timer can measure only the launch. I use CUDA events recorded on the GPU and synchronise before reading the time. I warm up first (25 calls each), so one-time costs like memory allocation and kernel selection are not timed. Each timing covers 100 calls and divides by 100: a single call takes only about 16 µs, so a block gives a steadier number.

   </details>

3. Why time the two versions in pairs and shuffle the order?
   > *your answer*

   <details><summary>Model answer</summary>

   GPU speed drifts: clocks, temperature and other work change over seconds. If I timed all of version A, then all of version B, the drift would look like a difference between them. In each of 51 rounds I time both versions back to back and take their ratio, so slow moments hit both. Shuffling who goes first stops a fixed "first is slower" effect from always hurting the same version.

   </details>

4. Why report a median and a bootstrap interval, and what does that interval not tell you?
   > *your answer*

   <details><summary>Model answer</summary>

   The median ignores the odd slow round, which a mean would not. The bootstrap resamples the 51 round ratios 2,000 times to show how stable that median is. But the intervals are tiny, for example 1.64 to 1.64 for one pilot shape, because they only show timing noise inside one process. They say nothing about a new process, another GPU or another PyTorch version. That is why the main study repeated everything in 5 fresh processes, and still only claims results for this one slice.

   </details>

5. Why a geometric mean of the speed-ups, not an ordinary mean?
   > *your answer*

   <details><summary>Model answer</summary>

   Speed-ups are ratios. A 2× gain and a 2× loss should cancel out. The geometric mean of 2.0 and 0.5 is 1.0; the ordinary mean is 1.25, which wrongly says "faster". So 1.476× over 48 shapes is a fair summary of ratios. It still hides the losers, which is why I also report the win count, 46 of 48, and the two losing shapes by name.

   </details>

6. Why check correctness before speed, and how did you choose the tolerance?
   > *your answer*

   <details><summary>Model answer</summary>

   A fast answer that is wrong is worthless, and a "speed-up" can come from skipping work. I compared each version with the same layer computed in FP32, with TF32 switched off, using `assert_close` with rtol 0.02 and atol 0.032. That fits BF16, which keeps only two to three significant digits. All 240 input checks passed; the largest absolute error was 0.05267. In the pilot, the bias call's largest error was about 0.0156 on every shape, while the separate add reached 0.0234 to 0.0310. A likely reason: the separate add rounds to BF16 twice, after the matrix product and after the addition.

   </details>

7. Two shapes were slower with the bias call. Tell me about them.
   > *your answer*

   <details><summary>Model answer</summary>

   At 1024 × 769 × 255 the bias call was slower in all 5 passes, median ratio 0.846×; at 512 × 769 × 255 it was 0.973×, also 0 of 5 wins. Both have 769 input features and 255 outputs, odd sizes that do not fit the hardware's tile sizes neatly. The profiler shows a different set of kernels there: at 1024 × 769 × 255 the bias call used one kernel and the separate add three, yet the single kernel was slower. I do not know the exact cause; PyTorch's library picks the kernel by shape. What I can say: the rule "always pass the bias" is false on this setup.

   </details>

8. If the bias call launches fewer kernels, why can it be slower?
   > *your answer*

   <details><summary>Model answer</summary>

   Launch count is only one cost. The library picks a different matrix kernel for different shapes, and some kernels are simply slower for awkward sizes. In the trace, the bias call launched fewer kernels on 46 shapes, and both losing shapes were in that group. On the 2 shapes with equal counts it still won (1.377× and 1.332×). So the count does not predict the winner. For small shapes the times sit near a floor of about 16 µs, so removing a launch helps a lot there; for big shapes the matrix work itself dominates.

   </details>

9. You then tested 32 nearby shapes. What did you find, and why can't you use them to estimate the main effect?
   > *your answer*

   <details><summary>Model answer</summary>

   I varied the row count, K in 768 or 769, and N in 255 or 256 around the two losers. The separate add had the lower median in 18 of 32 shapes and won all 3 rounds in 17. One column can flip the result: at 1024 rows and 768 inputs, 255 outputs gave 0.752× but 256 outputs gave 1.617×. But I chose this panel after seeing the losses, on purpose around them. So it over-represents bad shapes. The fair estimate of the main effect stays the 48 shapes fixed in advance.

   </details>

10. One pilot shape was also in the main grid. Why does that matter?
    > *your answer*

    <details><summary>Model answer</summary>

    I had already seen the result for 128 × 1024 × 4096 in the pilot, so it is not fresh evidence. Reporting it separately is honest: on the other 47 shapes the bias call won every pass on 45, with a geometric mean of 1.479×. The answer barely changes, which is reassuring, but I only know that because I checked.

    </details>

11. Why fix the 48 shapes before running, and why include odd sizes like 511, 769 or 1025?
    > *your answer*

    <details><summary>Model answer</summary>

    If I pick shapes after seeing results, I can make any rule look good. A fixed grid stops that. Odd sizes matter because real layers are not always nicely sized, and GPU kernels behave differently when sizes do not divide the tile size. Both losses were at odd sizes, and the best speed-up was too: 1.914× at 7 × 511 × 1025.

    </details>

12. Why record the GPU model in every result file?
    > *your answer*

    <details><summary>Model answer</summary>

    A MIG slice has only part of the A100's compute units, so it runs at a different speed from the full card. All results so far come from the 3g.20gb slice. If later runs on a full A100 40 GB were mixed into the same table, a "speed-up" could just be a faster GPU. So each result file records the GPU, and slice and full-card timings are never mixed in one comparison.

    </details>

13. Is 1.476× a speed-up I would see in a real model?
    > *your answer*

    <details><summary>Model answer</summary>

    Not necessarily, and I did not measure it. This is one layer, timed alone, with inputs already on the GPU. In a full model the bias add is a small part of the time, and compilers like `torch.compile` may fuse it anyway. The honest claim is narrow: for these shapes on this slice and PyTorch version, the bias call was faster on 46 of 48 shapes. To claim more, I would time a whole model forward pass with both options.

    </details>

14. What would you do next, and what would change your mind?
    > *your answer*

    <details><summary>Model answer</summary>

    First, repeat the two slowdowns on another GPU profile and another PyTorch version. If they vanish, they were a quirk of this library version, not a rule. Second, test padding (for example 255 to 256 outputs) end to end, including the cost of copying and cropping. Third, pick one real GPU MODE problem and pass its official checker before any tuning. If the losses repeat on the full card too, I would keep both paths and choose by measured shape.

    </details>

## Bugs to find

These bugs were **planted for practice**. The real code in `scripts/` does not have them.

**Bug 1. The timer that stops too early.** (adapted from `scripts/epilogue.py`)

```python
import time

def time_call(fn, repeats):
    start = time.perf_counter()
    for _ in range(repeats):
        fn()                     # launches GPU work
    end = time.perf_counter()
    return 1e6 * (end - start) / repeats   # microseconds per call
```

Hint: when does `fn()` return?

<details><summary>Answer</summary>

GPU calls return as soon as the work is queued. Without a synchronise, the timer measures how fast Python can launch kernels, not how long the GPU works. The real code records CUDA events and calls `end.synchronize()` before reading `start.elapsed_time(end)`.

</details>

**Bug 2. The interval that forgets the pairs.** (adapted from `scripts/epilogue.py`)

```python
paired = []                       # one (separate, bias) pair per round
for _ in range(51):
    order = [0, 1]; rng.shuffle(order)
    times = [0., 0.]
    for i in order:
        times[i] = time_call(fns[i], 100)
    paired.append(times)
sep, bias = zip(*paired)
draws = [statistics.median(rng.choices(sep, k=51)) / statistics.median(rng.choices(bias, k=51))
         for _ in range(2000)]
```

Hint: the timing was paired. Is the resampling?

<details><summary>Answer</summary>

The two lists are resampled separately, so a slow round for one version is matched with a random round for the other. The shared drift no longer cancels, and the interval gets wider and less honest about the pairing. The real code first computes one ratio per round, `ratio = [a / b for a, b in paired]`, and resamples those ratios.

</details>

**Bug 3. The check that cannot fail.** (adapted from `scripts/epilogue.py`)

```python
x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
w = torch.randn(n, k, device="cuda", dtype=x.dtype) / k**.5
b = torch.randn(n, device="cuda", dtype=x.dtype)
fns = [lambda: linear(x, w) + b, lambda: linear(x, w, b)]
ref = linear(x, w, b)
for fn in fns:
    torch.testing.assert_close(fn(), ref, rtol=.02, atol=.032)
```

Hint: what is the reference computed with?

<details><summary>Answer</summary>

The reference is the bias call itself, in BF16. The bias call is compared with itself, so its error is always zero, and both versions are judged against a rounded answer. The real code computes the reference in FP32: `linear(x.float(), w.float(), b.float())`, and compares each version's output as float.

</details>

**Bug 4. The summary that favours speed-ups.** (adapted from `scripts/dispatch.py`)

```python
table = []
for shape in draw():
    speeds = [run[shape]["speedup"] for run in runs]     # one ratio per process
    table.append(dict(shape=shape, middle=stat.median(speeds),
                      wins=sum(v > 1 for v in speeds)))
summary = dict(shape_count=len(table),
               wins=sum(v["wins"] == 5 for v in table),
               mean_speedup=stat.mean(v["middle"] for v in table))
```

Hint: a 2× gain and a 2× loss.

<details><summary>Answer</summary>

An ordinary mean of ratios is biased upward: 2.0 and 0.5 average to 1.25, not 1.0. Losing shapes like 0.846× count for less than equal-sized gains. The real code uses `stat.geometric_mean`.

</details>

## CV bullet points

- Built a fair GPU timing harness (CUDA events, warm-up, paired rounds in shuffled order, medians, bootstrap intervals, FP32 correctness checks) and used it on one A100 MIG slice; a local PyTorch study, not a GPU MODE submission.
- Tested the rule "pass the bias into the linear call" on 48 shapes fixed in advance across 5 fresh processes: faster on 46 of 48 (geometric mean 1.476×), but slower in every pass on 2 shapes (0.846× and 0.973×); all 240 FP32 checks passed.
- Showed with a profiler trace that fewer kernel launches did not predict speed (both losing shapes launched fewer kernels), and found in 32 nearby shapes that a one-column change can flip the winner (0.752× vs 1.617×).

## Be ready for these follow-ups

- *"Is this result good?"* It is a careful answer to a small question on one slice. The bias call is the better default here, but it is not a universal rule: it lost on 2 of 48 shapes and on 18 of 32 nearby shapes. No official checker ran, so it says nothing about competition rank.
- *"What was your part?"* Say openly that you worked with an AI assistant. Then explain one decision: "I fixed the 48 shapes before running and kept the follow-up panel separate, because shapes chosen after seeing results would bias the main estimate."
- *"Why are your intervals so narrow?"* They resample rounds inside one process, so they show timing noise only. Repeating in 5 processes is the real check of stability.
- *"Why BF16?"* It is the usual training and inference type on A100s, and it makes the correctness check meaningful, because BF16 rounding is large enough to see.

## Where every number comes from

All files are in `results/`. "Setting" means a fixed choice in the code, not a measured result. "Derived" means computed from the listed values.

| Number | Meaning | Source |
|---|---|---|
| 3g.20gb, A100 | GPU used for all results | `dispatch.json -> config -> hardware` ("NVIDIA A100-SXM4-40GB MIG 3g.20gb") |
| 2.4.0, 12.4 | PyTorch and CUDA version | `dispatch.json -> config -> torch` ("2.4.0+cu124") |
| A100 40 GB (full card) | The other GPU kind that must not be mixed in | `results/README.md` "Which GPU"; no result on it yet |
| 48 | Shapes in the main grid | `dispatch.json -> shape_count` |
| 46 | Shapes where the bias call won all passes | `dispatch.json -> wins` |
| 5 | Fresh processes (passes) | `dispatch.json -> rows[*] -> ratios` (length) |
| 1.476× | Geometric mean of per-shape median ratios | `dispatch.json -> geomean` (1.47576) |
| 0.846×, 0 of 5 | Slowest shape 1024 × 769 × 255 | `dispatch.json -> worst -> middle` (0.84565), `-> wins` |
| 0.973×, 0 of 5 | 512 × 769 × 255 | `dispatch.json -> rows` entry with that shape `-> middle` (0.97309), `-> wins` |
| 1.914× | Best shape, 7 × 511 × 1025 | `dispatch.json -> rows` entry with that shape `-> middle` (1.91389) |
| 240 | FP32 checks passed in the main study | Derived: 48 shapes × 5 passes, each row in `dispatch.json` exists only after `assert_close` passed |
| 0.05267 | Largest absolute error over the 240 checks | `dispatch.json -> rows[*] -> worst` (maximum) |
| 47, 45, 1.479× | Shapes not in the pilot; of those, all-pass wins; their geometric mean | Derived from `dispatch.json -> rows`, leaving out 128 × 1024 × 4096 |
| 46 (fewer kernels) | Shapes where the bias call launched fewer kernels | `launches.json -> rows[*]`: length of `bias` < length of `separate` |
| 1 vs 3 kernels | 1024 × 769 × 255: bias vs separate | `launches.json -> rows` entry with that shape |
| 2 (equal count), 1.377×, 1.332× | Shapes with equal kernel counts (7 × 512 × 128, 7 × 769 × 255) and their ratios | `launches.json -> rows`; ratios from `dispatch.json -> rows -> middle` |
| 32 | Nearby shapes in the follow-up | `neighbors.json -> rows` (length) |
| 3 | Rounds per nearby shape | `neighbors.json -> rows[*] -> ratios` (length) |
| 18 | Nearby shapes with median ratio below 1 | Derived: count of `neighbors.json -> rows[*] -> median` < 1 |
| 17 | Nearby shapes where all 3 ratios were below 1 | Derived from `neighbors.json -> rows[*] -> ratios` |
| 0.752×, 1.617× | 1024 × 768 × 255 vs 1024 × 768 × 256 | `neighbors.json -> rows` entries `-> median` (0.75213, 1.61745) |
| 6 | Pilot shapes | `bias.json -> rows` (length) |
| 1.64 to 1.64 | Pilot interval, 2048 × 512 × 2048 | `bias.json -> rows[4] -> interval` (1.6433, 1.6440) |
| about 16 µs | Floor of the bias-call time on small shapes in the pilot | `bias.json -> rows[0] -> median_us[1]` (16.02), `rows[5] -> median_us[1]` (15.51) |
| about 0.0156 | Pilot largest error, bias call, every shape | `bias.json -> rows[*] -> max_abs[1]` (0.015615 to 0.015625) |
| 0.0234 to 0.0310 | Pilot largest error, separate add | `bias.json -> rows[*] -> max_abs[0]` (0.023386 to 0.031016) |
| 25 | Warm-up calls per version | Setting: `scripts/epilogue.py` |
| 51 | Paired rounds per timing | Setting: `scripts/epilogue.py` |
| 100 | Calls per timed block | Setting: `scripts/epilogue.py` |
| 2,000 | Bootstrap resamples | Setting: `scripts/epilogue.py` |
| 0.02, 0.032 | `assert_close` rtol and atol | Setting: `scripts/epilogue.py` |
| 2.0, 0.5, 1.25, 1.0 | Toy numbers explaining the geometric mean | Teaching example, not a result |
