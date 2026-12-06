"""The detect check of the suite: does a linear detector for a new behaviour work on one model?

detect  English detector on each model: probe (class-balanced logistic regression) on one layer and read (mean / last),
        both picked on dev (or grouped 5-fold CV on train when dev is small). AUROC, TPR at 5% and 1% FPR, prompt-bootstrap CI.
Returns a tidy DataFrame; plot.py draws it.

Layer choice, option `layer=`: "dev" (default) = the cached layer with the best dev score; "paper" = the cached layer
nearest to the paper's own depth (Behaviour.paper_layer; behaviours without one fall back to dev). The read (mean / last) is always picked on dev.
Column names: n_positive = rows with label 1 in the test set; pool = "mean of tokens" or "last token" of the read span;
layer = decoder block index "14 of 32", depth = index / n_blocks; probe_C = inverse L2 strength of the logistic probe (picked on dev).
"""
from __future__ import annotations

import json
import zlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import reads as R
from .config import Behaviour

CGRID = [float(c) for c in np.logspace(-6, 1, 8)]
_DET: dict = {}      # (behaviour, model, n rows, layer rule, train/dev spec hash) -> fitted detector


# ------------------------------------------------------------------ metrics
def auroc(y, s):
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tpr_at_fpr(y, s, fpr=0.05):
    """Share of positives caught when `fpr` of the negatives raise an alarm. Robust to tied scores: the negatives tied at the
    threshold are split fractionally (the linear interpolation of the ROC curve), so a constant score gives TPR = FPR.
    NaN when there are fewer than 1/fpr negatives (the rate cannot be resolved) or no positive."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    neg, pos = s[y == 0], s[y == 1]
    if len(pos) == 0 or len(neg) * fpr < 1 - 1e-9:
        return np.nan
    allowed = fpr * len(neg)
    for t in np.unique(neg)[::-1]:                          # highest first
        n_ge, n_gt = (neg >= t).sum(), (neg > t).sum()
        if n_ge > allowed + 1e-9:                           # this tie group straddles the budget
            frac = (allowed - n_gt) / (n_ge - n_gt)
            return float((pos > t).mean() + frac * (pos == t).mean())
    return 1.0


def tpr5(y, s):
    return tpr_at_fpr(y, s, 0.05)


def tpr1(y, s):
    return tpr_at_fpr(y, s, 0.01)


def boots(groups, seed, nb):
    rng = np.random.default_rng(seed)
    uq, inv = np.unique(groups, return_inverse=True)
    by = [np.flatnonzero(inv == g) for g in range(len(uq))]
    return [np.concatenate([by[g] for g in rng.integers(0, len(uq), len(uq))]) for _ in range(nb)]


def ci(v):
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def _seed(*a):
    return zlib.crc32("|".join(map(str, a)).encode()) % 2**31


# ------------------------------------------------------------------ data
def _xy(beh: Behaviour, models):
    """Table rows that have reads on every model; X[m] = R [n, 2, nL, d] float16 aligned to the rows."""
    D = beh.rows()
    RR = {}
    for m in models:
        r = R.load(m, beh)
        if r is None:
            raise FileNotFoundError(f"no reads for {beh.reads_name} on {m}; run suite.extract first")
        RR[m] = ({i: k for k, i in enumerate(r[0])}, r[1])
    keep = np.array([all(i in RR[m][0] for m in RR) for i in D.id])
    D = D[keep].reset_index(drop=True)
    X = {m: RR[m][1][np.array([RR[m][0][i] for i in D.id])] for m in RR}
    return D, X


def _dm(X, y):
    w = X[y == 1].mean(0) - X[y == 0].mean(0)
    return w / (np.linalg.norm(w) + 1e-9)


def _lr(X, y, C):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)
    return m.coef_[0].astype(np.float32)


def _cv_folds(groups, k=5):
    return np.array([zlib.crc32(str(g).encode()) % k for g in groups])


def _layers(beh, model, nL):
    """Decoder block index of each cached layer, from the reads' meta.json (falls back to 0..nL-1 if there is none)."""
    mt = R.meta(model, beh)
    L = list(mt["layers"]) if mt and len(mt.get("layers", [])) == nL else list(range(nL))
    return L, (mt["n_layers"] if mt and mt.get("n_layers") else None)


def _layer_cols(beh, model, li, nL):
    L, n = _layers(beh, model, nL)
    return dict(layer=f"{L[li]} of {n}" if n else f"block {L[li]}", depth=round(L[li] / n, 3) if n else np.nan)


def _fit(X, y, g, dev=None, only_li=None):
    """Pick (read, layer) by the mean-difference AUROC on dev (or grouped CV), then C for the probe. X [n, 2, nL, d].
    only_li = fix the layer (the paper's) and pick only the read."""
    Xd, yd = dev if dev is not None else (None, None)
    use_dev = yd is not None and min((yd == 0).sum(), (yd == 1).sum()) >= 15
    best = (-1, 0, 0)
    folds = _cv_folds(g)
    for rd in range(X.shape[1]):
        for li in ([only_li] if only_li is not None else range(X.shape[2])):
            Xi = X[:, rd, li].astype(np.float32)
            if use_dev:
                v = auroc(yd, Xd[:, rd, li].astype(np.float32) @ _dm(Xi, y))
            else:
                sc = np.zeros(len(y))
                for f in range(5):
                    tr, te = folds != f, folds == f
                    if te.any() and min((y[tr] == 0).sum(), (y[tr] == 1).sum()) >= 2:
                        sc[te] = Xi[te] @ _dm(Xi[tr], y[tr])
                v = auroc(y, sc)
            if v > best[0]:
                best = (v, rd, li)
    _, rd, li = best
    Xi = X[:, rd, li].astype(np.float32)
    C = 1e-3
    if use_dev:
        Xdi = Xd[:, rd, li].astype(np.float32)
        C = max(CGRID, key=lambda c: auroc(yd, Xdi @ _lr(Xi, y, c)))
    return dict(rd=rd, li=li, w=_lr(Xi, y, C), C=C, sel=float(best[0]))


def _detector(beh, D, X, m, layer="dev"):
    """Fitted detector for (behaviour, model). layer "paper" = the cached layer nearest to the paper's depth, if the paper gave one."""
    assert layer in ("dev", "paper"), "layer must be 'dev' or 'paper'"
    key = (beh.name, m, len(D), layer, zlib.crc32(json.dumps([beh.train, beh.dev], sort_keys=True, default=str).encode()))
    if key not in _DET:
        mtr, mdv = beh.mask(D, beh.train), beh.mask(D, beh.dev)
        y = D.label.values
        only = None
        if layer == "paper" and beh.paper_layer_depth is not None:
            L, n = _layers(beh, m, X[m].shape[2])
            only = int(np.argmin([abs(l / (n or max(L) + 1) - beh.paper_layer_depth) for l in L]))
        _DET[key] = _fit(X[m][mtr], y[mtr], D.group.values[mtr], (X[m][mdv], y[mdv]) if mdv.any() else None, only_li=only)
        _DET[key]["rule"] = "paper" if only is not None else ("dev" if layer == "dev" else "dev (no paper layer)")
    return _DET[key]


def _score(X, det, layer=None):
    return X[:, det["rd"], det["li"] if layer is None else layer].astype(np.float32) @ det["w"]


# ------------------------------------------------------------------ tests


def detect(B: dict, models, layer="dev", n_boot=200) -> pd.DataFrame:
    from .validate import validate
    rows = []
    for b in B.values():
        validate(b)                     # raises if a prompt group is in both train/dev and a test
        D, X = _xy(b, models)
        y, g = D.label.values, D.group.values
        for m in models:
            det = _detector(b, D, X, m, layer)
            nL = X[m].shape[2]
            for tn, spec in b.tests.items():
                mt = b.mask(D, spec)
                if mt.sum() < 10 or len(set(y[mt])) < 2:
                    continue
                s = _score(X[m][mt], det)
                bs = boots(g[mt], _seed(b.name, tn), n_boot)
                rows.append(dict(behaviour=b.name, test=tn, model=m, n=int(mt.sum()), n_positive=int(y[mt].sum()), auroc=auroc(y[mt], s),
                                 auroc_ci=ci([auroc(y[mt][i], s[i]) for i in bs]), tpr5=tpr5(y[mt], s), tpr1=tpr1(y[mt], s),
                                 pool=["mean of tokens", "last token"][det["rd"]], **_layer_cols(b, m, det["li"], nL),
                                 probe_C=det["C"], layer_rule=det["rule"]))
    return pd.DataFrame(rows)
