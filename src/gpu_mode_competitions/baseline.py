from math import isclose, isfinite
from statistics import median


def speedup(reference, output, baseline_us, candidate_us):
    if not reference or len(reference) != len(output):
        raise ValueError("Output shape mismatch")
    for expected, actual in zip(reference, output):
        if not isfinite(actual) or not isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("Incorrect result")
    if not baseline_us or not candidate_us:
        raise ValueError("No timings")
    if any(t <= 0 or not isfinite(t) for t in [*baseline_us, *candidate_us]):
        raise ValueError("Invalid timing")
    return median(baseline_us) / median(candidate_us)


def demo():
    return {"speedup": speedup([11, 17], [11, 17], [9, 10, 11], [4, 5, 6])}
