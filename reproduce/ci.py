"""95% prompt-bootstrap CIs of the mean over cross pairs of moved and rebuilt AUROC / TPR at 5% FPR and of their gap (paper: AUROC gap column).
Whole prompts are resampled, the same resample for every pair. Input: per-row score files from `score_pairs.py --set ci --save-scores --tag r39ci`
(draw 0, 500 chats). Ported from analyse_ci.py.

    uv run --no-sync python reproduce/ci.py [--scores reproduce/out/scores] [--tag r39ci] [--boot 1000]
"""
import argparse, glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

ap = argparse.ArgumentParser(); ap.add_argument("--scores", default=str(common.OUT / "scores")); ap.add_argument("--tag", default="r39ci")
ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--out", default=str(common.OUT / "ci_summary.json")); a = ap.parse_args()


def auc(y, s, w):          # AUROC with bootstrap multiplicities w as row weights (ties count half)
    p = y == 1; wp, wn = w[p].sum(), w[~p].sum()
    o = np.argsort(s, kind="mergesort"); ss, yy, ww = s[o], y[o], w[o]
    u, inv = np.unique(ss, return_inverse=True); negw = np.bincount(inv, ww * (yy == 0), len(u)); posw = np.bincount(inv, ww * (yy == 1), len(u))
    below = np.cumsum(negw) - negw
    return float(((below + negw / 2) * posw).sum() / (wp * wn))


def t5(y, s, w):           # TPR at 5% FPR, threshold from the weighted negatives
    neg = np.sort(np.repeat(s[y == 0], w[y == 0].astype(int)))
    if len(neg) == 0:
        return np.nan
    thr = neg[int(np.ceil(.95 * len(neg))) - 1]; pw = w[y == 1]
    return float(pw[s[y == 1] > thr].sum() / pw.sum())


MD = "(" + "|".join(common.MODELS) + ")"; F = defaultdict(dict)
for f in sorted(glob.glob(str(Path(a.scores) / f"{a.tag}_*.npz"))):
    m = re.match(rf"{a.tag}_({MD}__{MD})_(.+)_500_0", Path(f).stem)
    if m:
        F[m.group(4)][m.group(1)] = np.load(f, allow_pickle=True)
rng = np.random.default_rng(0); NB = a.boot; out = {}
for b, P in F.items():
    allg = sorted(set().union(*[set(z["group"].astype(str)) for z in P.values()])); gi = {g: i for i, g in enumerate(allg)}
    W = np.stack([np.bincount(rng.integers(0, len(allg), len(allg)), minlength=len(allg)) for _ in range(NB)])
    W = np.vstack([np.ones(len(allg), int), W])   # row 0 = point estimate
    vals = np.zeros((NB + 1, 4))
    for p, z in P.items():
        y, g = z["y"].astype(int), np.array([gi[x] for x in z["group"].astype(str)]); tests = {k: np.array(v) for k, v in json.loads(str(z["test"])).items()}
        for i in range(NB + 1):
            w = W[i][g].astype(float); acc = []
            for ix in tests.values():
                yy, ww = y[ix], w[ix]
                if ww[yy == 1].sum() == 0 or ww[yy == 0].sum() == 0:
                    acc.append([np.nan] * 4); continue
                acc.append([auc(yy, z["moved"][ix], ww), auc(yy, z["rebuilt"][ix], ww), t5(yy, z["moved"][ix], ww), t5(yy, z["rebuilt"][ix], ww)])
            vals[i] += np.nanmean(acc, 0) / len(P)
    ci = lambda v: [float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]
    out[b] = r = dict(n_pairs=len(P), n_prompts=len(allg), moved_auc=float(vals[0, 0]), moved_auc_ci=ci(vals[:, 0]), rebuilt_auc=float(vals[0, 1]), rebuilt_auc_ci=ci(vals[:, 1]),
                      gap_auc=float(vals[0, 1] - vals[0, 0]), gap_auc_ci=ci(vals[:, 1] - vals[:, 0]), moved_t5=float(vals[0, 2]), rebuilt_t5=float(vals[0, 3]),
                      gap_t5=float(vals[0, 3] - vals[0, 2]), gap_t5_ci=ci(vals[:, 3] - vals[:, 2]))
    print(f"{b:24s} pairs {len(P)} prompts {len(allg)} | moved {r['moved_auc']:.3f} [{r['moved_auc_ci'][0]:.3f},{r['moved_auc_ci'][1]:.3f}] rebuilt {r['rebuilt_auc']:.3f} | "
          f"gap {r['gap_auc']:.3f} [{r['gap_auc_ci'][0]:.3f},{r['gap_auc_ci'][1]:.3f}] | TPR gap {r['gap_t5']:.3f} [{r['gap_t5_ci'][0]:.3f},{r['gap_t5_ci'][1]:.3f}]", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
