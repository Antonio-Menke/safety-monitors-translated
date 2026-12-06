"""Move linear detectors from an old model A to a new model B with ONE shared, label-free translator (scripts/cheap_translator/).

Plain functions on numpy arrays. No config object, no files, no model code: bring your own reads.

A detector (w, b) was built on model A at one layer, reading the mean over the reply tokens. A single ridge translator (B -> A) is fit on
text that both models read, with no labels. Its B layer and ridge alpha are chosen by how well it rebuilds A's activations on held-out chats
(R^2). Every old detector is then moved through it with zero labels; k labelled B rows can top the move up. The fair comparison is a detector
built again on B: from scratch with k labels, or "rebuilt" with all labels (at B's best layer).

Arrays: XB_* and XA_* are [n_rows, d] reads of the SAME rows (same text) on model B and model A. A is read at one fixed layer, B at several
candidate layers (a list of [n, d] arrays).

    tr = fit_translator(XB_fit_layers, XA_fit, XB_held_layers, XA_held)      # label-free; picks B layer + alpha
    scores = tr.move(w, b).score(XB_test[tr.layer])                          # an old detector, now reading B
    k, reaches = kstar(ks, mean_aucs, rebuilt_auc)
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import scipy.linalg as sl

from .metrics import auroc

ALPHAS = np.logspace(-2, 4, 13)             # ridge strengths tried for the translator
CGRID = [0.01, 0.1, 1.0, 10.0, 100.0]       # logistic C grid; the smallest C within C_TOL of the best dev AUROC wins
C_TOL = 0.005
SCRATCH_C = 1.0                             # C of a detector trained with fewer than 16 labels (no usable inner CV), and when there is no dev set
KS = (1, 2, 5, 10, 20, 50, 100, 200, 500)   # label counts of the curves
LAMS = [10.0 ** e for e in range(-3, 6)]    # L2-SP strengths for the top-up (1e5 is effectively "keep the moved detector")
LAM_RULE = "min"                          # "min": lam with the lowest CV loss (protocol). "1se": the largest lam within one standard error of it (ablation only)
N_HELD, N_FIT, SPLIT_SEED = 200, 600, 0     # pool: held-out chats (pick B layer + alpha), fit chats per draw, seed of the held split; draw d fits with seed d


# ----------------------------------------------------------------------------------------------- labelled-row draws
def balanced_draw(y, k: int, rng) -> np.ndarray:
    """Positions of k labelled rows, as balanced as the data allows (k//2 positives; for odd k the extra row has a random class; tops up from the bigger class)."""
    ip, ineg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    kp = min(k // 2 + (k % 2) * int(rng.random() < 0.5), len(ip)); kn = min(k - kp, len(ineg)); kp = min(k - kn, len(ip))
    return np.concatenate([rng.choice(ip, kp, replace=False), rng.choice(ineg, kn, replace=False)])


def pick_C(grid, scores, tol: float = C_TOL) -> float:
    """The smallest grid value whose score is within tol of the best. A plain argmax flips between near-tied values under tiny numeric
    differences (BLAS threads, solver tolerance). The same rule picks C and, in rebuilt_detector, the layer."""
    s = np.asarray(scores, float); ok = np.flatnonzero(s >= np.nanmax(s) - tol)
    return float(np.asarray(grid)[ok[np.argmin(np.asarray(grid)[ok])]])


# ----------------------------------------------------------------------------------------------- logistic detectors (n << d, exact Gram-space solve)
def gram_features(X, tol: float = 1e-10):
    """X [n,d] -> (Zc [n,r], P [d,r]) with Zc Zc^T = X X^T and X P = Zc. A model trained on Zc gives a d-dim weight P @ coef. Exact, fast when n << d."""
    X = np.asarray(X, np.float64)
    s, U = np.linalg.eigh(X @ X.T)
    keep = s > tol * max(s.max(), 1e-30)
    s, U = s[keep], U[:, keep]
    return U * np.sqrt(s), (X.T @ U) / np.sqrt(s)


def sw_balanced(y):
    """Per-row weights that make both classes count equally."""
    y = np.asarray(y); n = len(y)
    return np.where(y == 1, n / (2 * max(y.sum(), 1)), n / (2 * max((y == 0).sum(), 1)))


def standardiser(X):
    """(mean, scale) of the columns of X, for 'logistic regression on standardised reads'."""
    X = np.asarray(X, np.float64)
    return X.mean(0), X.std(0) + 1e-6


@dataclass
class Detector:
    """A linear detector on RAW reads: score(X) = X @ w + b. C and dev_auc: the logistic C it was fit with and its dev AUROC (NaN if none)."""
    w: np.ndarray
    b: float
    C: float = float("nan")
    dev_auc: float = float("nan")

    def score(self, X):
        return np.asarray(X, np.float64) @ self.w + self.b


def _lr(Zc, y, C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=1000, tol=1e-4, class_weight="balanced").fit(Zc, y)


def _raw(coef, b, mu, sd, C, dev_auc=float("nan")) -> Detector:
    """A detector fit on standardised reads, expressed on raw reads."""
    w = coef / sd
    return Detector(w.astype(np.float32), float(b - mu @ w), float(C), float(dev_auc))


def train_detector(X, y, X_dev=None, y_dev=None) -> Detector:
    """Class-balanced logistic regression on standardised reads (statistics of X). C from CGRID: the smallest C within C_TOL of the best dev AUROC;
    SCRATCH_C if there is no dev set (fewer than 15 rows in a class). Used for the old detector (on A) and the rebuilt one (on B)."""
    X = np.asarray(X); mu, sd = standardiser(X)
    Zc, P = gram_features((X - mu) / sd)
    C, best = SCRATCH_C, float("nan")
    if y_dev is not None and len(y_dev) and min((y_dev == 0).sum(), (y_dev == 1).sum()) >= 15:
        Zd = ((np.asarray(X_dev, np.float64) - mu) / sd) @ P
        aucs = [auroc(y_dev, Zd @ _lr(Zc, y, c).coef_[0]) for c in CGRID]
        C = pick_C(CGRID, aucs); best = aucs[CGRID.index(C)]
    m = _lr(Zc, y, C)
    return _raw(P @ m.coef_[0], m.intercept_[0], mu, sd, C, best)


def rebuilt_detector(Xs_train, y, Xs_dev, y_dev, default_layer: int = 0):
    """The ceiling: the same recipe trained on ALL labels of B, at B's best layer. Xs_train / Xs_dev: lists of [n, d] arrays, one per layer.
    Layer = the smallest index within C_TOL of the best dev AUROC (pick_C again), default_layer if there is no dev set. -> (layer, Detector)."""
    dets = [train_detector(a, y, b, y_dev) for a, b in zip(Xs_train, Xs_dev)]
    auc = [d.dev_auc for d in dets]
    L = default_layer if np.isnan(auc).all() else int(pick_C(range(len(dets)), auc))
    return L, dets[L]


def cv_C(Z, y, seed: int = 0) -> float:
    """C for a small labelled set (rows already standardised): inner stratified 3-fold CV, pooled out-of-fold AUROC, same pick_C rule."""
    from sklearn.model_selection import StratifiedKFold
    Z = np.asarray(Z); sc = np.zeros((len(CGRID), len(y)))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(Z, y):
        Zc, P = gram_features(Z[tr]); Zte = Z[te].astype(np.float64) @ P
        for i, C in enumerate(CGRID):
            sc[i, te] = Zte @ _lr(Zc, y[tr], C).coef_[0]
    return pick_C(CGRID, [auroc(y, s) for s in sc])


def scratch_detector(X_k, y_k, mu, sd, seed: int = 0) -> Detector:
    """The "scratch" arm: a detector built on B from k labelled rows only (reads standardised with the given statistics, e.g. of the unlabelled
    training rows). C by inner CV on the k rows when k >= 16, else SCRATCH_C. One class only: a constant score (AUROC .5)."""
    y_k = np.asarray(y_k)
    if len(np.unique(y_k)) < 2:
        return Detector(np.zeros(np.shape(X_k)[1], np.float32), 0.0, SCRATCH_C)
    Z = (np.asarray(X_k, np.float64) - mu) / sd
    C = cv_C(Z, y_k, seed) if len(y_k) >= 16 else SCRATCH_C
    Zc, P = gram_features(Z)
    m = _lr(Zc, y_k, C)
    return _raw(P @ m.coef_[0], m.intercept_[0], mu, sd, C)


# ----------------------------------------------------------------------------------------------- the translator
def center_kernel(G):
    """Centre a Gram matrix (same as centring the rows first)."""
    n = len(G); g = G.sum(1) / n
    return G - g[:, None] - g[None, :] + G.sum() / n ** 2


def reconstruction_r2(XB, XA, XB_held, XA_held, alphas=ALPHAS) -> list:
    """Held-out R^2 of the ridge B -> A for each alpha: how well B's reads, translated, rebuild A's reads on chats the fit never saw. Label-free."""
    XB, XA, XBh, XAh = [np.asarray(x, np.float64) for x in (XB, XA, XB_held, XA_held)]
    mB, mA = XB.mean(0), XA.mean(0); B0, A0 = XB - mB, XA - mA
    s, U = np.linalg.eigh(B0 @ B0.T); s = np.clip(s, 0, None)
    Pm = ((XBh - mB) @ B0.T) @ U; Q = U.T @ A0; Ah0 = XAh - mA; sst = float((Ah0 ** 2).sum())
    return [1 - float((((Pm / (s + al)) @ Q - Ah0) ** 2).sum()) / sst for al in alphas]


@dataclass
class MovedDetector:
    """An old detector expressed on B's activations: score(X) = (X - mean_B) @ u + c."""
    u: np.ndarray
    mean_B: np.ndarray
    c: float

    def score(self, X):
        return (np.asarray(X, np.float64) - self.mean_B) @ self.u + self.c


def _solve_u(K0, XB, XA, w, alpha):
    """Direction u in B space that equals the translator followed by A's detector w: u = (XB-mB)^T (K0 + alpha I)^-1 (XA-mA) w."""
    XB = np.asarray(XB, np.float64); XA = np.asarray(XA, np.float64); w = np.asarray(w, np.float64)
    mB = XB.mean(0); mA = XA.mean(0); b = (XA - mA) @ w
    M = K0.copy(); M[np.diag_indices_from(M)] += alpha
    x = sl.cho_solve(sl.cho_factor(M, lower=True, check_finite=False), b, check_finite=False)
    return (XB - mB).T @ x, mB, float(mA @ w)


@dataclass
class Translator:
    """One ridge translator B -> A, fit without labels. Moves any number of A detectors.
    layer, alpha: the B layer (index into the list you passed) and ridge alpha picked by held-out reconstruction R^2.
    r2_per_layer: best R^2 of each candidate layer. XB, XA: the fit rows at the chosen layer (kept for top-ups)."""
    layer: int
    alpha: float
    r2_per_layer: list
    XB: np.ndarray = field(repr=False)
    XA: np.ndarray = field(repr=False)
    G: np.ndarray = field(repr=False)        # XB XB^T
    K0: np.ndarray = field(repr=False)       # centred G

    def move(self, w, b: float = 0.0) -> MovedDetector:
        """Move detector (w, b) built on A into B's space. No labels."""
        u, mB, cA = _solve_u(self.K0, self.XB, self.XA, w, self.alpha)
        return MovedDetector(u, mB, cA + float(b))


def fit_translator(XB_fit, XA_fit, XB_held, XA_held, alphas=ALPHAS, pick=None) -> Translator:
    """Fit the shared translator B -> A on unlabelled paired reads and pick B layer and alpha by held-out R^2.
    XB_fit, XB_held: list of [n, d_B] arrays, one per candidate B layer (a single array counts as one layer).
    XA_fit, XA_held: [n, d_A] reads of the same rows on A at its fixed layer. Fit and held rows must be different chats."""
    if isinstance(XB_fit, np.ndarray) and XB_fit.ndim == 2:
        XB_fit, XB_held = [XB_fit], [XB_held]
    assert len(XB_fit) == len(XB_held), "one held array per candidate layer"
    if len(XA_fit) < 2 or len(XA_held) < 2:
        raise ValueError(f"translator needs at least 2 fit and 2 held-out chats, got {len(XA_fit)} and {len(XA_held)} (is the pool too small?)")
    alphas = list(alphas)
    if pick:        # (layer, alpha, r2_per_layer) found before by an identical fit: skip the R^2 search
        L, alpha, r2l = pick
        XB = np.asarray(XB_fit[L], np.float64); G = XB @ XB.T
        return Translator(L, alpha, r2l, XB, np.asarray(XA_fit, np.float64), G, center_kernel(G))
    r2 = {L: reconstruction_r2(XB_fit[L], XA_fit, XB_held[L], XA_held, alphas) for L in range(len(XB_fit))}
    L = max(r2, key=lambda L: max(r2[L]))
    alpha = float(alphas[int(np.argmax(r2[L]))])
    XB = np.asarray(XB_fit[L], np.float64)
    G = XB @ XB.T
    return Translator(L, alpha, [float(max(r2[i])) for i in range(len(r2))], XB, np.asarray(XA_fit, np.float64), G, center_kernel(G))


# ----------------------------------------------------------------------------------------------- top-up with k labelled B rows (arm "moved+k")
def _l2sp_solve(Zc, y, off, lam, sw, beta0=None):
    from scipy.optimize import minimize
    n, r = Zc.shape; t = 2.0 * y - 1

    def f(p):
        aa, be = p[0], p[1:]
        z = aa + off + Zc @ be; m = -t * z
        l = np.logaddexp(0, m); g = -t * sw * (1 / (1 + np.exp(-m)))
        return (sw * l).sum() + lam * be @ be, np.concatenate([[g.sum()], Zc.T @ g + 2 * lam * be])

    p0 = np.zeros(r + 1) if beta0 is None else beta0
    return minimize(f, p0, jac=True, method="L-BFGS-B", options=dict(maxiter=300, ftol=1e-10, gtol=1e-6)).x


def l2sp_fit(Z, y, v0, lam, sw=None, p0=None, gram=None):
    """Logistic regression pulled towards a starting direction v0: min logloss + lam ||v - v0||^2 (intercept free).
    lam = 0 is scratch, lam = inf keeps v0 and only fits the intercept. -> (v, intercept, solver state)."""
    y = np.asarray(y, float); sw = sw_balanced(y) if sw is None else sw; off = Z @ v0
    if not np.isfinite(lam):
        from scipy.optimize import minimize_scalar
        f = lambda aa: (sw * np.logaddexp(0, -(2 * y - 1) * (aa + off))).sum()
        return v0.copy(), float(minimize_scalar(f, bounds=(-1e3, 1e3), method="bounded").x), None
    Zc, P = gram_features(Z) if gram is None else gram
    p = _l2sp_solve(Zc, y, off, max(lam, 1e-12), sw, p0)
    return (v0 + P @ p[1:]).astype(np.float64), float(p[0]), p


def one_feature(s, y):
    """Balanced logistic of y on one score s (weak ridge so tiny k stays finite). -> (a, b), a + b*s, in the units of s."""
    from sklearn.linear_model import LogisticRegression
    sd = s.std() + 1e-9
    m = LogisticRegression(C=1.0, class_weight="balanced").fit(((s - s.mean()) / sd)[:, None], y)
    b = m.coef_[0, 0] / sd
    return float(m.intercept_[0] - b * s.mean()), float(max(b, 1e-6))


def pick_lam(Z, y, uz, s, loo_max: int = 15) -> float:
    """L2-SP strength by inner CV on weighted out-of-fold log-loss: 3-fold for k > 15, leave-one-out for k <= 15.
    The prior is part of what is validated: inside every training fold the 1-feature calibration (one_feature on the moved
    score s) is fit on that fold's rows only, so the held-out fold's labels never touch the starting direction v0 = b * uz.
    Z: standardised B rows [k, d]; uz: moved direction in Z units; s: moved scores of the k rows (Z @ uz + c).
    If no fold can be fit (k = 2) the strongest penalty is used: keep the moved direction."""
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold
    y = np.asarray(y, float); n = len(y)
    splits = list(LeaveOneOut().split(Z)) if n <= loo_max else list(StratifiedKFold(3, shuffle=True, random_state=0).split(Z, y))
    oof = np.zeros((len(LAMS), n))
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            oof[:, te] = np.nan; continue
        _, b1 = one_feature(s[tr], y[tr].astype(int)); v0 = b1 * uz          # prior fit on the training fold only
        gram = gram_features(Z[tr]); sw = sw_balanced(y[tr]); p = None
        for i in range(len(LAMS) - 1, -1, -1):          # large lam first, warm start downwards
            v, aa, p = l2sp_fit(Z[tr], y[tr], v0, LAMS[i], sw, p, gram); oof[i, te] = aa + Z[te] @ v
    if np.isnan(oof).all():
        return LAMS[-1]
    sw = sw_balanced(y); t = 2 * y - 1
    per = np.array([sw * np.logaddexp(0, -t * o) for o in oof])              # [lam, row] out-of-fold loss
    tot = np.nansum(per, 1); best = int(np.argmin(tot))
    if LAM_RULE == "1se":
        se = np.nanstd(per[best]) * np.sqrt(n)
        return max(l for l, v in zip(LAMS, tot) if v <= tot[best] + se)
    return LAMS[best]


@dataclass
class Standardised:
    """Linear score on standardised B reads: score(X) = ((X - mean) / scale) @ v + a."""
    mean: np.ndarray
    scale: np.ndarray
    v: np.ndarray
    a: float = 0.0

    def score(self, X):
        return ((np.asarray(X, np.float64) - self.mean) / self.scale) @ self.v + self.a


def topup(translator: Translator, w, b, XB_k, XA_k, y_k):
    """Use k labelled rows (read on B and on A) to improve a moved detector (arm "moved+k"). Needs both classes among the rows.
    1. Add the rows to the translator's fit pool (no labels used) and move (w, b) again.
    2. Refit the direction on the k labels with an L2-SP pull towards that move. -> (Standardised score on B reads, lam chosen)."""
    XB_k = np.asarray(XB_k, np.float64); XA_k = np.asarray(XA_k, np.float64); y_k = np.asarray(y_k)
    XBa = np.concatenate([translator.XB, XB_k]); XAa = np.concatenate([translator.XA, XA_k])
    cr = translator.XB @ XB_k.T; Gk = XB_k @ XB_k.T
    K0 = center_kernel(np.block([[translator.G, cr], [cr.T, Gk]]))
    u2, mB2, cA2 = _solve_u(K0, XBa, XAa, w, translator.alpha)
    sd = XBa.std(0) + 1e-6; uz = (u2 * sd).astype(np.float64); Zk = (XB_k - mB2) / sd
    sk = Zk @ uz + cA2 + float(b)
    lam = pick_lam(Zk, y_k, uz, sk)                      # prior refit inside each CV fold (no held-fold labels)
    _, b1 = one_feature(sk, y_k); v0 = b1 * uz           # then the prior and the detector on all k
    v, aa, _ = l2sp_fit(Zk, y_k, v0, lam)
    return Standardised(mB2, sd, v, aa), float(lam)


# ----------------------------------------------------------------------------------------------- one label curve
def label_curve(translator: Translator, w, b, XB_pool, XA_pool, y_pool, XB_test, XS_pool, XS_test, ks: Sequence[int], draw: int,
                judge: Callable, key: str = "task", arms=("moved_k", "scratch")) -> dict:
    """The label-cost curves of one detector for one draw. k labelled rows are drawn class-balanced from the labelled pool (seeded by crc32 of key, k, draw,
    so reruns match) and give, for each arm asked for:
      moved_k  the moved detector (read at the translator's layer) refit on the k rows (L2-SP)
      scratch  a detector from scratch on the k rows (read at S, the rebuilt layer)
      stack    ablation: a logistic regression on the reads at layer S plus the moved@0 score as a nearly unpenalised feature; C of the reads by inner CV (LOO for k <= 15, else 3-fold)
    XB_pool / XA_pool: the pool's labelled rows read on B (translator layer) and on A; XS_pool / XS_test: B reads at the scratch layer.
    judge(scores over the test rows) -> dict. One class among the k rows (k = 1): moved_k is the moved detector, scratch is constant.
    -> {arm: {k: judge(..)}}."""
    y_pool = np.asarray(y_pool); mu, sd = standardiser(XS_pool)
    mv = translator.move(w, b); moved0 = mv.score(XB_test)
    if "stack" in arms:
        m_pool = mv.score(XB_pool); m_mu, m_sd = m_pool.mean(), m_pool.std() + 1e-9
    out = {a: {} for a in arms}
    for k in ks:
        if k >= len(y_pool) - 1:
            continue
        ik = balanced_draw(y_pool, k, np.random.default_rng(zlib.crc32(f"{key}{k}{draw}lab".encode())))
        if "moved_k" in arms:
            s = topup(translator, w, b, XB_pool[ik], XA_pool[ik], y_pool[ik])[0].score(XB_test) if len(np.unique(y_pool[ik])) > 1 else moved0
            out["moved_k"][k] = judge(s)
        if "scratch" in arms:
            out["scratch"][k] = judge(scratch_detector(XS_pool[ik], y_pool[ik], mu, sd, seed=draw).score(XS_test))
        if "stack" in arms:
            out["stack"][k] = judge(stack_scores(XS_pool[ik], (m_pool[ik] - m_mu) / m_sd, y_pool[ik], mu, sd, XS_test, (moved0 - m_mu) / m_sd, moved0, draw))
    return out


STACK_SCALE = 100.0     # the moved score is multiplied by this, so its L2 penalty is about 1e-4 of a read's: in effect free


def stack_C(Z, y, seed: int = 0) -> float:
    """C of the reads for the stack detector: inner CV on the k rows, leave-one-out for k <= 15, else stratified 3-fold; pooled out-of-fold AUROC, same pick_C rule.
    Folds whose training rows have one class are skipped; SCRATCH_C if no fold can be fit (k = 2)."""
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold
    n = len(y); sc = np.full((len(CGRID), n), np.nan)
    for tr, te in (LeaveOneOut().split(Z) if n <= 15 else StratifiedKFold(3, shuffle=True, random_state=seed).split(Z, y)):
        if len(np.unique(y[tr])) < 2:
            continue
        Zc, P = gram_features(Z[tr]); Zte = Z[te].astype(np.float64) @ P
        for i, C in enumerate(CGRID):
            sc[i, te] = Zte @ _lr(Zc, y[tr], C).coef_[0]
    ok = ~np.isnan(sc).any(0)
    if len(np.unique(y[ok])) < 2:
        return SCRATCH_C
    return pick_C(CGRID, [auroc(y[ok], r[ok]) for r in sc])


def stack_scores(XS_k, zs_k, y_k, mu, sd, XS_test, zs_test, moved0_test, seed: int = 0):
    """Ablation: scores of a logistic regression on [reads standardised with (mu, sd), STACK_SCALE * standardised moved@0 score] fit on k labelled rows.
    One class among the rows (k = 1): the moved@0 scores themselves."""
    y_k = np.asarray(y_k)
    if len(np.unique(y_k)) < 2:
        return moved0_test
    Z = np.c_[(np.asarray(XS_k, np.float64) - mu) / sd, STACK_SCALE * zs_k]
    C = stack_C(Z, y_k, seed)
    Zc, P = gram_features(Z); m = _lr(Zc, y_k, C)
    Zt = np.c_[(np.asarray(XS_test, np.float64) - mu) / sd, STACK_SCALE * zs_test]
    return Zt @ (P @ m.coef_[0]) + m.intercept_[0]


def kstar(ks: Sequence[int], values: Sequence[float], rebuilt: float, tol: float = 0.02):
    """Label cost k*: the smallest measured k whose value (AUROC, mean over draws) is within tol of rebuilt; no interpolation.
    ks ascending (moved: start with 0 = no labels). -> (k or None if no measured k gets there, reaches) with reaches = some k gets all the way to rebuilt."""
    k = next((k for k, v in zip(ks, values) if v >= rebuilt - tol), None)
    return k, bool(np.nanmax(values) >= rebuilt)


# ----------------------------------------------------------------------------------------------- pool rows
def normalise_text(t: str) -> str:
    """Lower-case, collapse whitespace: two prompts that differ only in case or spacing count as the same prompt."""
    return " ".join(str(t).lower().split())


def dedupe_rows(texts) -> np.ndarray:
    """Positions of the first row of every distinct normalised prompt text."""
    seen, keep = set(), []
    for i, t in enumerate(texts):
        k = normalise_text(t)
        if k not in seen:
            seen.add(k); keep.append(i)
    return np.array(keep, dtype=int)


def split_pool_rows(n: int, texts=None, n_held: int = N_HELD, seed: int = SPLIT_SEED):
    """Split n unlabelled chats into held-out rows (they pick B layer and alpha; fixed) and the rest. Pass `texts` (the prompt of each chat):
    rows whose normalised prompt repeats are dropped first, so no prompt is on both sides. Positions index the original n rows. -> (held, rest)."""
    base = np.arange(n) if texts is None else dedupe_rows(texts)
    ph = base[np.random.RandomState(seed).permutation(len(base))]
    n_held = min(n_held, len(ph) // 2)    # a tiny pool keeps half for fitting
    return ph[:n_held], ph[n_held:]


def fit_rows(rest, draw: int = 0, n_fit: int = N_FIT) -> np.ndarray:
    """The n_fit chats that fit the translator in draw `draw`: a random subset of `rest` (seed = draw), disjoint from the held-out rows."""
    return rest[np.random.RandomState(draw).permutation(len(rest))][:n_fit]


# ----------------------------------------------------------------------------------------------- optional GPU backend (fit_torch.py)
FIT_BACKEND = "sklearn"
if __import__("os").environ.get("FIT_BACKEND", "sklearn").lower() == "torch":     # same fits in torch (Newton / eigh / Cholesky), see fit_torch.py
    from . import fit_torch as _fit_torch
    _fit_torch.install(globals())
