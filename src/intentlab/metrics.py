"""Metrics, each in one everyday sentence:

AUROC        take one sentence with the behaviour and one without; how often does the monitor score the first
             higher? 0.5 is a coin flip, 1.0 is perfect.
TPR@5%FPR    set the alarm so that only 5% of sentences without the behaviour raise it; what share of the
             texts with the behaviour does it catch?

Confidence intervals resample whole prompts (the unit of independence), never single sentences.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata


def auroc(y, s) -> float:
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, np.float64)
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - p * (p + 1) / 2) / (p * n))


def tpr_at_fpr(y, s, fpr: float = 0.05, min_neg: int = 5) -> float:
    """Threshold = (1 - fpr) quantile of the negatives' scores; positives must be strictly above it."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, np.float64)
    if y.sum() == 0 or (~y).sum() < min_neg:
        return float("nan")
    thr = np.quantile(s[~y], 1 - fpr)
    return float((s[y] > thr).mean())


def _groups_index(groups):
    groups = np.asarray(groups, dtype=object)
    uq = np.array(sorted(set(groups)), dtype=object)
    by = {g: np.flatnonzero(groups == g) for g in uq}
    return uq, by


def prompt_bootstrap(groups, stat: Callable[[np.ndarray], float], n: int = 1000, seed: int = 0) -> list:
    """95% CI of stat(idx) when resampling whole prompts with replacement."""
    uq, by = _groups_index(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([by[g] for g in rng.choice(uq, len(uq))])
        vals.append(stat(idx))
    vals = np.asarray(vals, np.float64)
    if np.all(np.isnan(vals)):
        return [float("nan"), float("nan")]
    return [float(v) for v in np.nanpercentile(vals, [2.5, 97.5])]


def boot_ci(groups, y, s, ref=None, n: int = 1000, seed: int = 0) -> dict:
    """95% prompt-level bootstrap intervals (whole prompts resampled with replacement) of AUROC and TPR@5%FPR of scores s.
    With ref (scores of another arm on the same rows) also the interval of auroc(s) - auroc(ref), on the same resamples.
    -> {"auc_ci": [lo, hi], "t5_ci": [lo, hi], "diff_ci": [lo, hi] (only with ref)}."""
    y, s = np.asarray(y), np.asarray(s, np.float64)
    code = np.unique(np.asarray(groups).astype(str), return_inverse=True)[1]
    G, rows = code.max() + 1, np.arange(len(y))
    rng = np.random.default_rng(seed)
    v = np.full((n, 3), np.nan)
    for i in range(n):
        idx = np.repeat(rows, np.bincount(rng.integers(0, G, G), minlength=G)[code])
        v[i, :2] = auroc(y[idx], s[idx]), tpr_at_fpr(y[idx], s[idx])
        if ref is not None:
            v[i, 2] = v[i, 0] - auroc(y[idx], np.asarray(ref)[idx])
    ci = lambda x: [float(q) for q in np.nanpercentile(x, [2.5, 97.5])] if not np.all(np.isnan(x)) else [float("nan")] * 2
    return {"auc_ci": ci(v[:, 0]), "t5_ci": ci(v[:, 1]), **({"diff_ci": ci(v[:, 2])} if ref is not None else {})}
