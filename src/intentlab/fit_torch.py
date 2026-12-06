"""GPU (torch) versions of the fits in transfer.py. Same inputs, outputs and selection rules; the sklearn/scipy path stays the reference.

Switch on with the environment variable FIT_BACKEND=torch (transfer.py then calls install() at import). FIT_DEVICE picks the device
(default cuda if available, else cpu). Data, objectives and gradients are float64; the Newton step uses a float32 Cholesky refined to the
float64 step (FIT_NEWTON=fp64 for an all-float64 solve, e.g. on an A100).

What is replaced (module globals of transfer.py, so every runner that calls T.<fn> gains):
  reconstruction_r2, fit_translator, _solve_u      eigh / closed-form ridge / Cholesky on the device
  train_detector, cv_C, scratch_detector           class-balanced L2 logistic regression, all C of CGRID in one batched Newton solve
  topup                                            pooled re-move on the device; its small L2-SP solves stay scipy (FIT_L2SP=torch: Newton,
  one_feature, l2sp_fit, pick_lam                  all LAMS of one fold in one batched solve; NOT equivalent at tiny lam, see L2SP)

The logistic objective is sklearn's: C * sum_i sw_i logloss_i + ||coef||^2 / 2, intercept free, sw = 'balanced' class weights.
sklearn's lbfgs stops at tol=1e-4; Newton here goes to the exact optimum (decrement < 1e-12), so tiny differences are the reference's
solver error, not this one's. Fold splits (StratifiedKFold / LeaveOneOut) are still sklearn's, so the rows in every fold are identical.
"""
from __future__ import annotations

import os

import numpy as np
import torch

DEV = torch.device(os.environ.get("FIT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
DT = torch.float64
torch.backends.cuda.matmul.allow_tf32 = False
# FIT_DTYPE=float32 (17 Nov, opt-in): the logistic side (batched Newton for train_detector / cv_C / scratch / L2-SP, and the eigh Gram factorisation
# gram_t) runs in float32 (the 3080 is ~64x faster in fp32). Newton stops at a float32-sized decrement and adds a diagonal jitter if a Cholesky
# fails; gram_t drops eigenvalues below 1e-6 of the largest. Results come back as float64. The translator ridge (reconstruction_r2, G, _chol_x) stays float64.
LDT = torch.float32 if os.environ.get("FIT_DTYPE", "float64") == "float32" else torch.float64
F32 = LDT == torch.float32


def _t(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=DT, device=DEV)


def _np(x):
    return x.detach().cpu().numpy()


# ------------------------------------------------------------------------------------------------ batched Newton, logistic + L2
NEWTON = os.environ.get("FIT_NEWTON", "mixed")   # "mixed": float32 Hessian + Cholesky as the solver, refined to the float64 Newton step with
                                                  # float64 Hessian-vector products (consumer GPUs are ~64x slower in float64). "fp64": all float64.


def _newton_dir(X, Xf, h, rv, g, refine: int = 6):
    """H^-1 g for H = X^T diag(h) X + diag(rv), batched. Objective, gradient and the refinement residuals are float64, so the step is
    the float64 Newton step up to the refinement tolerance; a batch whose float32 Cholesky fails falls back to float64."""
    if Xf is None:
        H = torch.einsum("bnr,bn,bnq->brq", X, h, X) + torch.diag_embed(rv)
        H[:, 0, 0] += 1e-12 * (1 + H[:, 0, 0].abs())
        if F32:   # float32: Jacobi-scaled Cholesky, jitter on failure
            dsc = torch.rsqrt(torch.clamp(H.diagonal(dim1=1, dim2=2), min=1e-30)); Hs = H * dsc[:, :, None] * dsc[:, None, :]
            eye = torch.eye(Hs.shape[1], dtype=Hs.dtype, device=Hs.device)
            for jit in (0.0, 1e-6, 1e-5, 1e-4, 1e-3):
                Lc, info = torch.linalg.cholesky_ex(Hs + jit * eye)
                if not bool((info > 0).any()):
                    break
            return torch.cholesky_solve((g * dsc).unsqueeze(2), Lc).squeeze(2) * dsc
        return torch.cholesky_solve(g.unsqueeze(2), torch.linalg.cholesky(H)).squeeze(2)
    Hf = (Xf * h.float()[:, :, None]).transpose(1, 2) @ Xf + torch.diag_embed(rv.float())
    dsc = torch.rsqrt(torch.clamp(Hf.diagonal(dim1=1, dim2=2), min=1e-30))
    Lc, info = torch.linalg.cholesky_ex(Hf * dsc[:, :, None] * dsc[:, None, :])
    if bool((info > 0).any()):
        return _newton_dir(X, None, h, rv, g)
    solve = lambda v: (torch.cholesky_solve((v.float() * dsc).unsqueeze(2), Lc).squeeze(2) * dsc).double()
    Hv = lambda v: torch.einsum("bnr,bn->br", X, h * torch.einsum("bnr,br->bn", X, v)) + rv * v
    d = solve(g); gn = g.norm(dim=1).clamp_min(1e-300)
    for _ in range(refine):
        res = g - Hv(d)
        if float((res.norm(dim=1) / gn).max()) < 1e-11:
            break
        d = d + solve(res)
    return d


def newton_logistic(Z, y, sw, reg, off=None, iters: int = 100, tol: float = 1e-12):
    """Solve B independent problems  min_{a, be}  sum_i sw_i softplus(-t_i (a + off_i + Z_i be)) + reg_b / 2 * ||be||^2   (t = 2y - 1).
    Z: [n, r] shared or [B, n, r]; y, sw: [n]; reg: [B]; off: None, [n] or [B, n]. Damped Newton with Armijo backtracking. -> (a [B], be [B, r])."""
    DT = LDT                                                                   # float64 unless FIT_DTYPE=float32 (local name shadows the module DT)
    _t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=DT, device=DEV)
    Z = (Z if torch.is_tensor(Z) else _t(Z)).to(DT)
    tol = max(tol, 1e-7) if F32 else tol
    reg = _t(np.minimum(np.atleast_1d(np.asarray(reg, float)), 1e30 if F32 else np.inf)); B = len(reg)
    if Z.dim() == 2:
        Z = Z.unsqueeze(0).expand(B, *Z.shape)
    n, r = Z.shape[1:]
    t = _t(2.0 * np.asarray(y, float) - 1); sw = _t(sw)
    off = torch.zeros(B, n, dtype=DT, device=DEV) if off is None else (off if torch.is_tensor(off) else _t(off)).to(DT).expand(B, n)
    X = torch.cat([torch.ones(B, n, 1, dtype=DT, device=DEV), Z], 2)          # [B, n, r+1]; column 0 = intercept
    rv = torch.cat([torch.zeros(B, 1, dtype=DT, device=DEV), reg[:, None].expand(B, r)], 1)   # penalty per coordinate
    p = torch.zeros(B, r + 1, dtype=DT, device=DEV)
    Xf = None if (NEWTON == "fp64" or F32) else X.float()

    def fval(p):
        z = off + torch.einsum("bnr,br->bn", X, p)
        return (sw * torch.nn.functional.softplus(-t * z)).sum(1) + 0.5 * (rv * p * p).sum(1), z

    f, z = fval(p); active = torch.ones(B, dtype=torch.bool, device=DEV)
    for _ in range(iters):
        s = torch.sigmoid(-t * z)                                              # = 1 - sigma(t z)
        g = torch.einsum("bnr,bn->br", X, -t * sw * s) + rv * p
        h = sw * s * (1 - s)
        d = -_newton_dir(X, Xf, h, rv, g)
        dec = -(g * d).sum(1)                                                  # Newton decrement^2
        active = active & (dec > tol * torch.clamp(f.abs(), min=1.0))
        if not bool(active.any()):
            break
        d = d * active[:, None]; step = torch.ones(B, dtype=DT, device=DEV); acc = ~active
        pn, fn, zn = p, f, z
        for _ in range(40):
            pc = p + step[:, None] * d; fc, zc = fval(pc)
            ok = (~acc) & (fc <= f - 1e-4 * step * dec)
            pn = torch.where(ok[:, None], pc, pn); fn = torch.where(ok, fc, fn); zn = torch.where(ok[:, None], zc, zn); acc = acc | ok
            if bool(acc.all()):
                break
            step = torch.where(acc, step, step * 0.5)
        p, f, z = pn, fn, zn
    p = p.to(torch.float64)
    return p[:, 0], p[:, 1:]


# ------------------------------------------------------------------------------------------------ linear algebra
def gram_t(X, tol: float = 1e-10):
    """Torch twin of gram_features: X [n,d] -> (Zc [n,r], P [d,r]) on the device, Zc Zc^T = X X^T, X P = Zc."""
    X = X if torch.is_tensor(X) else _t(X)
    if F32:
        Xf = X.to(LDT); s, U = torch.linalg.eigh(Xf @ Xf.T); tol = max(tol, 1e-6)
        keep = s > tol * max(float(s.max()), 1e-30); s, U = s[keep], U[:, keep]
        return (U * torch.sqrt(s)).to(torch.float64), ((Xf.T @ U) / torch.sqrt(s)).to(torch.float64)
    s, U = torch.linalg.eigh(X @ X.T)
    keep = s > tol * max(float(s.max()), 1e-30)
    s, U = s[keep], U[:, keep]
    return U * torch.sqrt(s), (X.T @ U) / torch.sqrt(s)


def gram_features(X, tol: float = 1e-10):
    Zc, P = gram_t(X, tol)
    return _np(Zc), _np(P)


def reconstruction_r2(XB, XA, XB_held, XA_held, alphas=None) -> list:
    """Torch twin of transfer.reconstruction_r2 (same ridge, same R^2, all alphas from one eigh)."""
    from .transfer import ALPHAS
    alphas = ALPHAS if alphas is None else alphas
    XB, XA, XBh, XAh = [_t(x) for x in (XB, XA, XB_held, XA_held)]
    mB, mA = XB.mean(0), XA.mean(0); B0, A0 = XB - mB, XA - mA
    s, U = torch.linalg.eigh(B0 @ B0.T); s = torch.clamp(s, min=0)
    Pm = ((XBh - mB) @ B0.T) @ U; Q = U.T @ A0; Ah0 = XAh - mA; sst = float((Ah0 ** 2).sum())
    return [1 - float(((((Pm / (s + al)) @ Q) - Ah0) ** 2).sum()) / sst for al in alphas]


_CACHE = []   # (array, tensor) of the big translator arrays, so a top-up does not re-send them; keyed by identity, newest first


def _cached(a, keep: int = 8):
    for i, (ref, ten) in enumerate(_CACHE):
        if ref is a:
            return ten
    ten = _t(a); _CACHE.insert(0, (a, ten)); del _CACHE[keep:]
    return ten


def _center_t(G):
    n = G.shape[0]; g = G.sum(1) / n
    return G - g[:, None] - g[None, :] + G.sum() / n ** 2


def _chol_x(K0, b, alpha):
    M = K0.clone() if torch.is_tensor(K0) else _t(K0); M.diagonal().add_(alpha)
    return torch.cholesky_solve(b[:, None], torch.linalg.cholesky(M))[:, 0]


def _solve_u(K0, XB, XA, w, alpha):
    """Torch twin of transfer._solve_u (same formula; Cholesky on the device; (XB - mB)^T x without the centred copy)."""
    XB = np.asarray(XB, np.float64); XA = np.asarray(XA, np.float64); w = np.asarray(w, np.float64)
    mB = XB.mean(0); mA = XA.mean(0); b = XA @ w - mA @ w
    x = _np(_chol_x(K0, _t(b), alpha))
    return XB.T @ x - mB * x.sum(), mB, float(mA @ w)


def fit_translator(XB_fit, XA_fit, XB_held, XA_held, alphas=None, pick=None):
    """Torch twin of transfer.fit_translator: same layer / alpha pick by held-out R^2; G = XB XB^T computed on the device."""
    from .transfer import ALPHAS, Translator, center_kernel
    alphas = list(ALPHAS if alphas is None else alphas)
    if isinstance(XB_fit, np.ndarray) and XB_fit.ndim == 2:
        XB_fit, XB_held = [XB_fit], [XB_held]
    assert len(XB_fit) == len(XB_held), "one held array per candidate layer"
    if len(XA_fit) < 2 or len(XA_held) < 2:
        raise ValueError(f"translator needs at least 2 fit and 2 held-out chats, got {len(XA_fit)} and {len(XA_held)} (is the pool too small?)")
    if pick:
        L, alpha, r2l = pick
    else:
        r2 = {L: reconstruction_r2(XB_fit[L], XA_fit, XB_held[L], XA_held, alphas) for L in range(len(XB_fit))}
        L = max(r2, key=lambda L: max(r2[L])); alpha = float(alphas[int(np.argmax(r2[L]))]); r2l = [float(max(r2[i])) for i in range(len(r2))]
    XB = np.asarray(XB_fit[L], np.float64); Xt = _t(XB); G = _np(Xt @ Xt.T); del Xt
    if os.environ.get("LOWMEM"):   # 17 Nov: keep the fit rows in float32 (every user casts them back to float64)
        XB = XB.astype(np.float32)
    return Translator(L, alpha, r2l, XB, np.asarray(XA_fit, np.float64), G, center_kernel(G))


# ------------------------------------------------------------------------------------------------ logistic detectors
def _lr_batch(Zc, y, Cs):
    """sklearn LogisticRegression(C, class_weight='balanced') on Zc for every C in Cs at once -> (intercepts [nC], coefs [nC, r]) as tensors."""
    from .transfer import sw_balanced
    y = np.asarray(y)
    return newton_logistic(Zc, y, sw_balanced(y), 1.0 / np.asarray(Cs, float))


def train_detector(X, y, X_dev=None, y_dev=None):
    from .metrics import auroc
    from .transfer import CGRID, SCRATCH_C, _raw, pick_C, standardiser
    y = np.asarray(y); Xt = _t(X); mu_t = Xt.mean(0); sd_t = Xt.std(0, correction=0) + 1e-6      # = transfer.standardiser, on the device
    mu, sd = _np(mu_t), _np(sd_t)
    Zc, P = gram_t((Xt - mu_t) / sd_t); del Xt
    C, best = SCRATCH_C, float("nan")
    if y_dev is not None and len(y_dev) and min((y_dev == 0).sum(), (y_dev == 1).sum()) >= 15:
        a, be = _lr_batch(Zc, y, CGRID)
        Zd = ((_t(X_dev) - _t(mu)) / _t(sd)) @ P
        aucs = [auroc(y_dev, s) for s in _np(be @ Zd.T)]
        C = pick_C(CGRID, aucs); i = CGRID.index(C); best = aucs[i]; a, be = a[i], be[i]
    else:
        a, be = _lr_batch(Zc, y, [C]); a, be = a[0], be[0]
    return _raw(_np(P @ be), float(a), mu, sd, C, best)


def cv_C(Z, y, seed: int = 0) -> float:
    from sklearn.model_selection import StratifiedKFold
    from .metrics import auroc
    from .transfer import CGRID, pick_C
    Z = np.asarray(Z); y = np.asarray(y); sc = np.zeros((len(CGRID), len(y)))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(Z, y):
        Zc, P = gram_t(Z[tr]); Zte = _t(Z[te]) @ P
        _, be = _lr_batch(Zc, y[tr], CGRID)
        sc[:, te] = _np(be @ Zte.T)
    return pick_C(CGRID, [auroc(y, s) for s in sc])


def scratch_detector(X_k, y_k, mu, sd, seed: int = 0):
    from .transfer import SCRATCH_C, Detector, _raw
    y_k = np.asarray(y_k)
    if len(np.unique(y_k)) < 2:
        return Detector(np.zeros(np.shape(X_k)[1], np.float32), 0.0, SCRATCH_C)
    Z = (np.asarray(X_k, np.float64) - mu) / sd
    C = cv_C(Z, y_k, seed) if len(y_k) >= 16 else SCRATCH_C
    Zc, P = gram_t(Z)
    a, be = _lr_batch(Zc, y_k, [C])
    return _raw(_np(P @ be[0]), float(a[0]), mu, sd, C)


# ------------------------------------------------------------------------------------------------ L2-SP top-up
def one_feature(s, y):
    from .transfer import sw_balanced
    y = np.asarray(y); sd = s.std() + 1e-9
    a, be = newton_logistic(_t(((s - s.mean()) / sd)[:, None]), y, sw_balanced(y), [1.0])
    b = float(be[0, 0]) / sd
    return float(float(a[0]) - b * s.mean()), float(max(b, 1e-6))


def _l2sp_batch(Zc, y, off, lams, sw):
    """min sum sw logloss(a + off + Zc be) + lam ||be||^2 for every lam (reg = 2 lam in newton_logistic's convention)."""
    return newton_logistic(Zc, y, sw, 2.0 * np.maximum(np.asarray(lams, float), 1e-12), off=off)


def l2sp_fit(Z, y, v0, lam, sw=None, p0=None, gram=None):
    from .transfer import sw_balanced
    y = np.asarray(y, float); sw = sw_balanced(y) if sw is None else sw; off = Z @ v0
    if not np.isfinite(lam):
        a, _ = newton_logistic(_t(np.zeros((len(y), 1))), y, sw, [1e300], off=_t(off))   # intercept only
        return v0.copy(), float(a[0]), None
    Zc, P = gram_t(Z) if gram is None else (_t(gram[0]), _t(gram[1]))
    a, be = _l2sp_batch(Zc, y, _t(off), [lam], sw)
    return (v0 + _np(P @ be[0])).astype(np.float64), float(a[0]), np.concatenate([[float(a[0])], _np(be[0])])


def pick_lam(Z, y, uz, s, loo_max: int = 15) -> float:
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold
    from .transfer import LAM_RULE, LAMS, sw_balanced
    y = np.asarray(y, float); n = len(y)
    splits = list(LeaveOneOut().split(Z)) if n <= loo_max else list(StratifiedKFold(3, shuffle=True, random_state=0).split(Z, y))
    oof = np.zeros((len(LAMS), n))
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            oof[:, te] = np.nan; continue
        _, b1 = one_feature(s[tr], y[tr].astype(int)); v0 = b1 * uz
        Ztr = _t(Z[tr]); Zc, P = gram_t(Ztr); off = Ztr @ _t(v0)
        a, be = _l2sp_batch(Zc, y[tr], off, LAMS, sw_balanced(y[tr]))
        V = _t(v0)[None, :] + be @ P.T                                         # [nlam, d]
        oof[:, te] = _np(a[:, None] + V @ _t(Z[te]).T)
    if np.isnan(oof).all():
        return LAMS[-1]
    sw = sw_balanced(y); t = 2 * y - 1
    per = np.array([sw * np.logaddexp(0, -t * o) for o in oof])
    tot = np.nansum(per, 1); best = int(np.argmin(tot))
    if LAM_RULE == "1se":
        se = np.nanstd(per[best]) * np.sqrt(n)
        return max(l for l, v in zip(LAMS, tot) if v <= tot[best] + se)
    return LAMS[best]


def _pooled_move(translator, w, XB_k, XA_k):
    """Add k rows (read on B and A) to the translator's fit pool and move w again, on the device: the same kernel ridge as
    topup / pool_k_scores in numpy, without host copies of the pool. -> (u [d] , mean_B [d], c, XB, XB_k) with tensors."""
    XB, XA, G = _cached(translator.XB), _cached(translator.XA), _cached(translator.G)
    Bk, Ak, wt = _t(np.asarray(XB_k, np.float64)), _t(np.asarray(XA_k, np.float64)), _t(np.asarray(w, np.float64))
    N = XB.shape[0] + Bk.shape[0]; nB = XB.shape[0]
    mB = (XB.sum(0) + Bk.sum(0)) / N; mA = (XA.sum(0) + Ak.sum(0)) / N
    cr = XB @ Bk.T
    K0 = _center_t(torch.cat([torch.cat([G, cr], 1), torch.cat([cr.T, Bk @ Bk.T], 1)], 0))
    x = _chol_x(K0, torch.cat([XA @ wt, Ak @ wt]) - mA @ wt, translator.alpha)
    return XB.T @ x[:nB] + Bk.T @ x[nB:] - mB * x.sum(), mB, float(mA @ wt), XB, Bk


def pool_k_scores(tr, w, b, XB_k, XA_k, X_test, rep=1):
    """Torch twin of the runners' pool_k_scores (run11 / run13_5m / run19 / run55 call it when FIT_BACKEND=torch)."""
    XB_k = np.repeat(np.asarray(XB_k, np.float64), rep, 0); XA_k = np.repeat(np.asarray(XA_k, np.float64), rep, 0)
    u, mB, cA, _, _ = _pooled_move(tr, w, XB_k, XA_k)
    return _np((_t(X_test) - mB) @ u) + cA + float(b)


def topup(translator, w, b, XB_k, XA_k, y_k):
    """Torch twin of transfer.topup: the same pooled re-move and L2-SP refit; the pool [translator rows + k rows] is never concatenated
    on the host (means, scales, kernel and the move direction are built on the device from the cached translator arrays)."""
    from .transfer import Standardised
    XB_k = np.asarray(XB_k, np.float64); y_k = np.asarray(y_k)
    u2, mB2, cA2, XB, Bk = _pooled_move(translator, w, XB_k, XA_k)
    var = (((XB - mB2) ** 2).sum(0) + ((Bk - mB2) ** 2).sum(0)) / (XB.shape[0] + Bk.shape[0])
    sd = _np(torch.sqrt(var)) + 1e-6; mB2 = _np(mB2); u2 = _np(u2)
    uz = (u2 * sd).astype(np.float64); Zk = (XB_k - mB2) / sd
    sk = Zk @ uz + cA2 + float(b)
    from . import transfer as _T                       # the small L2-SP solves (r <= k) use whatever transfer.py holds: by default
    lam = _T.pick_lam(Zk, y_k, uz, sk)                 # the scipy reference (see L2SP below)
    _, b1 = _T.one_feature(sk, y_k); v0 = b1 * uz
    v, aa, _ = _T.l2sp_fit(Zk, y_k, v0, lam)
    return Standardised(mB2, sd, v, aa), float(lam)


# L2-SP solves (pick_lam, l2sp_fit, one_feature) stay on scipy by default: they are tiny (r <= k rows), no faster on the GPU, and at
# lam = 1e-3 with k = 10 separable rows the scipy L-BFGS-B stop (maxiter 300) and the exact Newton optimum give different detectors
# (prompt_injection l2sp k=10 moved by .056 AUROC). FIT_L2SP=torch swaps in the Newton versions anyway.
L2SP = os.environ.get("FIT_L2SP", "scipy")
NAMES = ("reconstruction_r2", "fit_translator", "_solve_u", "train_detector", "cv_C", "scratch_detector", "topup", "pool_k_scores") + \
        (("gram_features", "one_feature", "l2sp_fit", "pick_lam") if L2SP == "torch" else ("gram_features",) if os.environ.get("FIT_GRAM") == "torch" else ())
# FIT_GRAM=torch (17 Nov): only the exact eigh Gram factorisation inside the scipy L2-SP path moves to the GPU (float64 eigh, same maths)


def install(ns: dict):
    """Replace the fit functions in a module namespace (transfer.py's globals())."""
    g = globals()
    for k in NAMES:
        ns["_sk_" + k] = ns.get(k); ns[k] = g[k]
    ns["FIT_BACKEND"] = "torch"
    print(f"[intentlab] FIT_BACKEND=torch on {DEV} (torch {torch.__version__})", flush=True)
