"""Fixed-sequence Learn-then-Test (Angelopoulos et al., 2021) for binary losses.

For each candidate policy the null hypothesis is H0: R(policy) > eps, where R is the
expected 0/1 loss. With k losses in n i.i.d. calibration questions, an exact valid p-value is
the binomial lower tail P[Binomial(n, eps) <= k].

Fixed-sequence testing: hypotheses are tested in an order fixed BEFORE seeing the calibration
data (here: an order computed on the train split). Testing stops at the first non-rejection.
This controls the family-wise error rate at delta, so every rejected (certified) policy satisfies
R <= eps simultaneously with probability >= 1 - delta, and picking the cheapest certified one
keeps the guarantee. No monotonicity assumption is needed.

Pure Python on purpose: no SciPy, runs anywhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def binom_cdf(k: int, n: int, p: float) -> float:
    """P[Binomial(n, p) <= k], computed in log space for stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        for i in range(k + 1)
    ]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def binom_pvalue(losses: int, n: int, eps: float) -> float:
    """Valid p-value for H0: risk > eps given `losses` failures out of n."""
    return binom_cdf(losses, n, eps)


def max_certifiable_losses(n: int, eps: float, delta: float) -> int:
    """Largest observed loss count that still certifies risk <= eps (-1 if none). Useful for planning n."""
    k = -1
    while k + 1 <= n and binom_pvalue(k + 1, n, eps) <= delta:
        k += 1
    return k


@dataclass
class LTTResult:
    certified: list[int]          # indices (into the candidate list) that were certified
    pvalues: list[float]          # p-values in testing order (stops at first failure)
    chosen: int | None            # cheapest certified candidate, or None (fall back to full budget)


def fixed_sequence_ltt(
    order: Sequence[int],
    losses: Sequence[Sequence[int]],
    costs: Sequence[float],
    eps: float,
    delta: float,
) -> LTTResult:
    """Run fixed-sequence testing.

    order   -- candidate indices, most conservative first; must be fixed without calibration data
    losses  -- losses[c] = list of 0/1 calibration losses for candidate c
    costs   -- costs[c] = average calibration cost of candidate c (used only to pick among certified)
    """
    certified: list[int] = []
    pvalues: list[float] = []
    for c in order:
        n = len(losses[c])
        k = int(sum(losses[c]))
        p = binom_pvalue(k, n, eps)
        pvalues.append(p)
        if p <= delta:
            certified.append(c)
        else:
            break
    chosen = min(certified, key=lambda c: costs[c]) if certified else None
    return LTTResult(certified=certified, pvalues=pvalues, chosen=chosen)


if __name__ == "__main__":
    # Planning table: how many observed losses can each calibration size tolerate?
    for eps in (0.01, 0.02, 0.05):
        row = [f"n={n}: k<={max_certifiable_losses(n, eps, 0.1)}" for n in (500, 1000, 2000, 4000)]
        print(f"eps={eps:.2f}, delta=0.10 | " + " | ".join(row))
