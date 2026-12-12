"""
Statistical significance for model comparison (BERT vs RoBERTa etc.).

* paired_bootstrap : resample test windows, CI of the metric difference (Koehn 2004)
* mcnemar          : are the two models' per-window anomaly decisions differently accurate?
* seeds_ttest      : paired t-test over random seeds (same seed -> same data order)
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score


def macro_f1(Y, P) -> float:
    return float(f1_score(Y, P, average="macro", zero_division=0))


def binary_f1(y, p) -> float:
    return float(f1_score(y, p, zero_division=0))


def paired_bootstrap(y, pred_a, pred_b, metric: Callable = macro_f1, n: int = 1000, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    N = len(y)
    base = metric(y, pred_a) - metric(y, pred_b)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        diffs[i] = metric(y[idx], pred_a[idx]) - metric(y[idx], pred_b[idx])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(base), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_value": float(min(1.0, p))}


def mcnemar(y, pred_a, pred_b) -> Dict:
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int((a_ok & ~b_ok).sum())        # A right, B wrong
    c = int((~a_ok & b_ok).sum())        # A wrong, B right
    if b + c == 0:
        return {"a_only_correct": b, "b_only_correct": c, "p_value": 1.0}
    if b + c < 25:
        p = stats.binomtest(b, b + c, 0.5).pvalue
    else:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p = 1 - stats.chi2.cdf(chi2, 1)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": float(p)}


def seeds_ttest(a: Sequence[float], b: Sequence[float]) -> Dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(a) != len(b):
        return {"n": len(a), "mean_diff": float(np.mean(a) - np.mean(b)) if len(a) and len(b) else float("nan"),
                "p_value": float("nan")}
    t = stats.ttest_rel(a, b)
    return {"n": len(a), "mean_diff": float((a - b).mean()), "t": float(t.statistic), "p_value": float(t.pvalue)}
