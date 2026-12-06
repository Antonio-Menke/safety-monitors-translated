"""Metrics on tiny synthetic arrays."""
import numpy as np
import pytest

from intentlab.metrics import auroc, boot_ci, prompt_bootstrap, tpr_at_fpr


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(0, 1, 300)
    s[:20] = 0.5                                 # ties
    assert abs(auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert np.isnan(auroc(np.zeros(5), np.arange(5)))


def test_tpr_at_fpr():
    neg = np.arange(100, dtype=float)            # threshold at the 95th percentile = 94.05
    pos = np.array([50, 94, 95, 99, 200], float)
    y = np.r_[np.zeros(100), np.ones(5)]
    s = np.r_[neg, pos]
    assert tpr_at_fpr(y, s) == pytest.approx(3 / 5)


def test_prompt_bootstrap():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(30), 10).astype(str)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(0, 1, 300)
    lo, hi = prompt_bootstrap(g, lambda i: auroc(y[i], s[i]), n=200)
    assert lo < auroc(y, s) < hi


def test_boot_ci():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(60), 10).astype(str)
    y = rng.integers(0, 2, 600)
    s, ref = y + rng.normal(0, 1, 600), y + rng.normal(0, 2, 600)
    ci = boot_ci(g, y, s, ref, n=300)
    assert ci["auc_ci"][0] < auroc(y, s) < ci["auc_ci"][1] and ci["diff_ci"][0] < auroc(y, s) - auroc(y, ref) < ci["diff_ci"][1]
    assert 0 <= ci["t5_ci"][0] <= ci["t5_ci"][1] <= 1
