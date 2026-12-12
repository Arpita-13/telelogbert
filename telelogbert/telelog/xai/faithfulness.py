"""
Faithfulness and plausibility of line attributions.

Faithfulness (ERASER, DeYoung et al. 2020), computed on lines:
  comprehensiveness = p(full) - p(window without top-k lines)   higher = better
  sufficiency       = p(full) - p(only the top-k lines)         lower  = better
  averaged over k in xai.faithfulness_k  (AOPC-style)

Plausibility (vs. ground truth): rank of the best-ranked annotated anomalous line -> Top-1 / Top-3 / MRR.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def faithfulness(pred, lines: List[str], k: int, scores: np.ndarray, ks: Sequence[int]) -> dict:
    order = np.argsort(-scores, kind="stable")
    windows = [lines]
    for kk in ks:
        top = set(order[:kk].tolist())
        windows.append([l for i, l in enumerate(lines) if i not in top])
        windows.append([l for i, l in enumerate(lines) if i in top])
    p = pred.class_prob(windows, k)
    full = float(p[0])
    comp = [full - float(p[1 + 2 * i]) for i in range(len(ks))]
    suff = [full - float(p[2 + 2 * i]) for i in range(len(ks))]
    return {"p_full": full, "comprehensiveness": float(np.mean(comp)), "sufficiency": float(np.mean(suff))}


def rank_of(scores: np.ndarray, idx) -> int:
    """Rank (1 = top) of the best-ranked ground-truth line; idx may be one index or a list of indices."""
    order = np.argsort(-scores, kind="stable")
    targets = [idx] if np.isscalar(idx) else list(idx)
    return int(min(np.where(order == t)[0][0] for t in targets)) + 1
