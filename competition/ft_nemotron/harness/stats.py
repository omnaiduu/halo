"""Contract-level bootstrap: confidence intervals and paired comparisons.

Fields inside one contract are correlated, so the resampling unit is the contract
(clustered resampling; Miller 2024, arXiv:2411.00640; Tekin 2026, arXiv:2609.13274).
Paired comparisons reuse the same resampled contracts for both systems.
"""
import math
import random

B_DEFAULT = 2000
SEED_DEFAULT = 20261104


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return math.nan
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def bootstrap_ci(units, statistic, b=B_DEFAULT, seed=SEED_DEFAULT):
    """95% percentile CI of statistic(list_of_units) over contract resamples."""
    rng = random.Random(seed)
    n = len(units)
    vals = []
    for _ in range(b):
        v = statistic([units[rng.randrange(n)] for _ in range(n)])
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    return _percentile(vals, 0.025), _percentile(vals, 0.975)


def paired_bootstrap(units_a, units_b, statistic, b=B_DEFAULT, seed=SEED_DEFAULT):
    """Difference statistic(A) - statistic(B) on identical contract resamples.

    Returns (point difference, 95% CI low, high, two-sided bootstrap p-value)."""
    if len(units_a) != len(units_b):
        raise ValueError("paired comparison needs the same contracts in the same order")
    rng = random.Random(seed)
    n = len(units_a)
    diffs = []
    for _ in range(b):
        idx = [rng.randrange(n) for _ in range(n)]
        d = statistic([units_a[i] for i in idx]) - statistic([units_b[i] for i in idx])
        if not math.isnan(d):
            diffs.append(d)
    diffs.sort()
    point = statistic(units_a) - statistic(units_b)
    if not diffs:
        return point, math.nan, math.nan, math.nan
    p = 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / len(diffs)
    return point, _percentile(diffs, 0.025), _percentile(diffs, 0.975), min(1.0, p)


def holm(pvalues):
    """Holm step-down adjusted p-values, same order as input."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
