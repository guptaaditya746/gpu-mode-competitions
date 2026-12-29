# Tiled matrix multiplication

**Does a tuned tile policy improve held-out kernel latency?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Blocking reuses input tiles. Tile shape also affects occupancy and memory access, so one square matrix gives limited evidence. [Read the reference](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

Start with [the existing project entry point](../scripts/demo.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | pinned reference kernel |
| Candidate | tiled kernel |
| Outcome | median execution time in microseconds (lower is better) |
| Independent unit | shape family |
| Development grid | tile width · 32, 64, 128 |

Use the same GPU and harness. Reserve irregular shapes. Reject any configuration failing the official output tolerance.

**Source fields.** device, shape, dtype, tile configuration, correctness, warmup and timing samples. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Synchronise device events, discard warmup and compute paired medians at fixed precision. Report per-shape speedup separately.

**What could produce a misleading win?** Asynchronous dispatch can time only the launch. Record device events and synchronise before reading them.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
