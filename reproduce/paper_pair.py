"""The paper's recipe for one ordered pair A -> B, every behaviour: translator fit on 500 chats (ridge strength by 5-fold CV inside the chats),
old detector moved with 0 labels, detector retrained on B with all labels (layer and C picked on dev), detectors from scratch on k labels, and the
moved detector refit on k labels (L2-SP). CPU (or GPU with FIT_BACKEND=torch). Built from score_pairs.py (the six-model port, bit-identical to the
research runs) with three changes for the eight-model paper: all seven behaviours, the cv5 ridge strength, and k = "all" (0) in the top-up.

    uv run --no-sync python reproduce/paper_pair.py --pair qwen9b__gemma4_12b
    uv run --no-sync python reproduce/paper_pair.py --pair qwen9b__gemma4_12b --smoke      # 1 draw, sentiment and injection, k=10 only

Output: <out>/paper_<A>__<B>.json (resumable; one entry per behaviour, 3 draws). --alpha held gives the older held-out pick (200 chats).
Each draw also stores the moved detector on the held-out ridge strength ("moved0_held", the arm of the paper's interval and threshold runs)
and, at 500 chats, the alarm-threshold test of Section 4.5 ("thr": carried threshold, thresholds from k labelled negatives of B, and the
reference threshold from all of B's dev negatives; same seeds as the paper's run54_threshold.py). --save-scores keeps the per-text test
scores of draw 0 (moved, retrained, from scratch and refit at every k) for the prompt-bootstrap intervals: numbers only, no texts.
Figure 3 (chat count) is the same script with --set size (25 to 500 chats, moved detector only).
"""
import argparse, dataclasses, json, os, sys, time, zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.setup_library_env()
os.chdir(common.HERE.parent)          # behaviours/ is resolved from the repo root
import numpy as np
from intentlab import suite
from intentlab import transfer as T
from intentlab.suite import converters
from intentlab.transfer_data import A_LAYER, behaviour_task, pool_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True, help="A__B, e.g. qwen3_8b__qwen9b")
ap.add_argument("--set", default="paper", choices=list(common.SETS), help="behaviour set (see common.SETS); --behaviours overrides")
ap.add_argument("--behaviours"); ap.add_argument("--ks"); ap.add_argument("--draws", type=int)
ap.add_argument("--tag", default="paper", help="output prefix")
ap.add_argument("--alpha", default="cv5", choices=["cv5", "held"], help="ridge strength: 5-fold CV inside the fit chats (paper) or 200 held-out chats")
ap.add_argument("--smoke", action="store_true", help="quick check: 1 draw, sentiment and injection, k=10")
ap.add_argument("--sizes"); ap.add_argument("--prompt-max", type=int, default=150); ap.add_argument("--min-tok", type=int, default=8)
ap.add_argument("--pieces", default=str(common.PIECES)); ap.add_argument("--out", default=str(common.OUT))
ap.add_argument("--save-scores", action="store_true"); ap.add_argument("--max-minutes", type=float, default=120)
ap.add_argument("--no-threshold", action="store_true", help="skip the alarm-threshold test (Section 4.5)")
a = ap.parse_args()
if a.smoke:
    a.draws, a.behaviours, a.ks, a.tag = 1, "concept_sentiment,prompt_injection", "10", a.tag + "_smoke"
S = common.SETS[a.set]
names = (a.behaviours or S["behaviours"]).split(","); draws = a.draws or S["draws"]; ks = a.ks if a.ks is not None else S["ks"]
KS = [int(k) for k in ks.split(",") if k != ""]; sizes = [int(x) for x in (a.sizes or S.get("sizes", "500")).split(",")]
t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
OUT = Path(a.out); (OUT / "scores").mkdir(parents=True, exist_ok=True)
PATH = OUT / f"{a.tag}_{a.pair}.json"
res = json.load(open(PATH)) if PATH.exists() else {}
def save():
    json.dump(res, open(str(PATH) + ".tmp", "w")); os.replace(str(PATH) + ".tmp", PATH)
ALPHAS = [float(x) for x in np.logspace(-2, 5, 15)]
mean_auc = lambda d: float(np.mean([v["auc"] for v in d.values()]))

ALL = suite.load("behaviours"); BEH = {n: b for n, b in ALL.items() if n in names}
# pool chats that are also a behaviour prompt are dropped (the same list for every run)
DEDUP = "harmful_output,hallucinated_entity,assistant_axis,emotions_desperate,emotions_calm,emotions_afraid,emotions_happy,polyguard_harmful".split(",")
for n in set(DEDUP) | set(BEH):
    converters.build_table(ALL[n])
task_prompts = [p for n in DEDUP for p in ALL[n].rows().get("prompt", []) if isinstance(p, str)]




from intentlab.metrics import tpr_at_fpr
TARGET, KT = 0.05, [20, 50, 100, 200]   # alarm threshold: target false-alarm rate, numbers of labelled negatives of B


def per_test(t, s, thr):
    """false-alarm and catch rate of score s at threshold thr on each test set"""
    out = {}
    for name, p in t.pos.items():
        ss, yy = np.asarray(s[p], np.float64), np.asarray(t.y_test[p]).astype(bool)
        out[name] = dict(fpr=float((ss[~yy] > thr).mean()) if (~yy).any() else float("nan"), tpr=float((ss[yy] > thr).mean()) if yy.any() else float("nan"))
    return out


def cv5_alpha(XB, XA, grp, alphas):
    """Ridge strength by 5-fold CV over the fit chats, folds grouped by chat (all windows of a chat in one fold), squared error on the held fold.
    Same as the research repo's r71_alpha.py (criterion cv5)."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("FIT_BACKEND") == "torch" else "cpu")
    tt = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=dev)
    Xb = tt(XB); G = Xb @ Xb.T; del Xb; Ya = tt(XA)
    ug = np.unique(grp); perm = np.random.RandomState(0).permutation(ug); fold = {g: i % 5 for i, g in enumerate(perm)}; fr = np.array([fold[g] for g in grp])
    sse = np.zeros(len(alphas))
    for k in range(5):
        tr = torch.as_tensor(np.flatnonzero(fr != k), device=dev); te = torch.as_tensor(np.flatnonzero(fr == k), device=dev)
        Gtt = G[tr][:, tr]; Ght = G[te][:, tr]; m = len(tr)
        gt = Gtt.sum(1) / m; Kc = Gtt - gt[:, None] - gt[None, :] + Gtt.sum() / m ** 2
        Kh = Ght - Ght.sum(1, keepdim=True) / m - gt[None, :] + Gtt.sum() / m ** 2
        sk, Uk = torch.linalg.eigh(Kc); sk = sk.clamp(min=0); mA = Ya[tr].mean(0); Qk = Uk.T @ (Ya[tr] - mA); Ph = Kh @ Uk; Ah = Ya[te] - mA
        for j, al in enumerate(alphas):
            sse[j] += float(((((Ph / (sk + al)) @ Qk) - Ah) ** 2).sum())
    return float(alphas[int(np.argmin(sse))])


A_, B_ = a.pair.split("__"); POOLS = suite.load("behaviours/pools"); norm = T.normalise_text


def load_pieces(key, pool):
    ids, R, nt, pt = [], [], [], []
    for f in sorted((Path(a.pieces) / key / pool.reads_name).glob("part_*.npz")):
        z = np.load(f, allow_pickle=True); ids += [str(i) for i in z["ids"]]; R.append(z["R"]); nt.append(z["ntok"]); pt.append(z["ptok"])
    return ids, np.concatenate(R), np.concatenate(nt).astype(np.int64), np.concatenate(pt).astype(np.int64)


seen = {norm(p) for p in task_prompts}
PA, PB, NA, NB, TBk = [], [], [], [], []
for name in ("wildchat_48", "wild_old"):
    pool = POOLS[name]
    if not list((Path(a.pieces) / A_ / pool.reads_name).glob("part_*.npz")):
        log(f"pool {name}: no pieces, skipped"); continue
    ia, ra, na, _ = load_pieces(A_, pool); ib, rb, nb, tb = load_pieces(B_, pool)
    ids = sorted(set(ia) & set(ib)); pa = {i: k for k, i in enumerate(ia)}; pb = {i: k for k, i in enumerate(ib)}; keep = []
    for i, x in zip(ids, pool_prompts(pool, ids)):
        if norm(x) not in seen:
            seen.add(norm(x)); keep.append(i)
    sa, sb = [pa[i] for i in keep], [pb[i] for i in keep]
    PA.append(ra[sa]); PB.append(rb[sb]); NA.append(na[sa]); NB.append(nb[sb]); TBk.append(tb[sb])
    log(f"pool {name}: {len(ids)} chats read in pieces by both models, {len(keep)} kept")
PA, PB, NA, NB, TBk = map(np.concatenate, (PA, PB, NA, NB, TBk))
valid = (NA >= a.min_tok) & (NB >= a.min_tok); rest = np.flatnonzero(TBk <= a.prompt_max); nL = PB.shape[2]; nLA = PA.shape[2]
hp = np.sort(np.random.RandomState(7).permutation(rest)[:T.N_HELD]); rest = np.setdiff1d(rest, hp)   # held-out chats: ridge strength
wmean = lambda P, N: (np.einsum("cpld,cp->cld", P[hp].astype(np.float64), np.where(valid[hp], N[hp], 0).astype(np.float64))
                      / np.maximum(np.where(valid[hp], N[hp], 0).sum(1), 1)[:, None, None])
heldB5, heldA5 = wmean(PB, NB), wmean(PA, NA)
log(f"{len(PA)} chats, {len(rest)} usable with a prompt of at most {a.prompt_max} B tokens; held-out {len(hp)}")

TR = {}
for s in sizes:
    for dr in range(draws):
        chats = np.sort(np.random.RandomState(1000 + dr).permutation(rest)[:s]); ii, jj = np.nonzero(valid[chats]); ci = chats[ii]
        XBs, XAs = PB[ci, jj].astype(np.float64), PA[ci, jj].astype(np.float64)
        sc = [((XBs[:, L] - XBs[:, L].mean(0)) ** 2).sum() / len(XBs) for L in range(nL)]; sc = [float(np.sqrt(np.mean(sc) / v)) for v in sc]   # equal block energy
        cat = lambda f, sc=sc: np.concatenate([sc[L] * np.asarray(f(L), np.float64) for L in range(nL)], 1)
        trM = T.fit_translator([cat(lambda L: XBs[:, L])], XAs[:, A_LAYER], [cat(lambda L: heldB5[:, L])], heldA5[:, A_LAYER], alphas=ALPHAS)
        alpha_held = trM.alpha; alpha_cv5 = cv5_alpha(trM.XB, XAs[:, A_LAYER], ii, ALPHAS)
        trH = trM                                                   # held-out pick: the paper's interval and threshold runs
        if a.alpha == "cv5" and alpha_cv5 != trM.alpha:
            trM = dataclasses.replace(trM, alpha=alpha_cv5)     # same fit rows and Gram, other strength
        TR[s, dr] = (XAs, trM, cat, trH); tokB = int((TBk[chats] + NB[chats].sum(1)).sum())
        res.setdefault(str(s), dict(tasks={})).setdefault("translators", {})[str(dr)] = dict(
            chats=int(len(chats)), samples=int(len(XBs)), tokens_B=tokB, alpha=trM.alpha, alpha_held=alpha_held, alpha_cv5=alpha_cv5, r2=float(max(trM.r2_per_layer)))
        log(f"{a.pair} size {s} draw {dr}: {len(chats)} chats, {len(XBs)} piece samples, {tokB / 1e3:.0f}k B tokens, R2 {max(trM.r2_per_layer):.3f}, alpha {trM.alpha:g} (held {alpha_held:g}, cv5 {alpha_cv5:g})")
save()
for n in names:
    if time.time() - t0 > a.max_minutes * 60:
        log("time cap reached; rerun to resume"); raise SystemExit
    if all(str(draws - 1) in res[str(s)]["tasks"].get(n, {}).get("draws", {}) for s in sizes):
        continue
    try:
        t = behaviour_task(BEH[n], [A_, B_], ALL)
    except (FileNotFoundError, ValueError) as e:
        log(f"  {a.pair} {n}: skipped ({str(e)[:80]})"); continue
    fA = lambda r, L: t.feats(A_, r, L); fB = lambda r, L: t.feats(B_, r, L); y = np.asarray(t.y[t.train])
    La, detA = T.rebuilt_detector([fA(t.train, L) for L in range(nLA)], y, [fA(t.dev, L) for L in range(nLA)], t.y[t.dev], A_LAYER)   # old detector
    Lr, reb = T.rebuilt_detector([fB(t.train, L) for L in range(nL)], y, [fB(t.dev, L) for L in range(nL)], t.y[t.dev], A_LAYER)      # rebuilt on B
    base = dict(n_train=int(len(t.train)), old_layer=int(La), rebuilt_layer=int(Lr), old_best=t.judge(detA.score(fA(t.test_rows, La))), rebuilt=t.judge(reb.score(fB(t.test_rows, Lr))))
    rb_s = reb.score(fB(t.test_rows, Lr))
    log(f"  {n}: train {len(t.train)} | old@best(L{La}) {mean_auc(base['old_best']):.3f} rebuilt(L{Lr}) {mean_auc(base['rebuilt']):.3f}")
    XS, XSt = fB(t.train, Lr), fB(t.test_rows, Lr); mu, sd = T.standardiser(XS); XAtr = fA(t.train, La).astype(np.float64)
    THR = not a.no_threshold
    if THR:   # alarm threshold, Section 4.5 (as run54_threshold.py): the old model's line on its dev negatives, B's line on its dev negatives
        ydv = np.asarray(t.y[t.dev]).astype(bool); yte = np.asarray(t.y_test).astype(bool); negd = np.flatnonzero(~ydv)
        tauA = float(np.quantile(detA.score(fA(t.dev, La))[~ydv], 1 - TARGET))
        thr_e = float(np.quantile(reb.score(fB(t.dev, Lr))[~ydv], 1 - TARGET))
        base["thr_new"] = dict(n_dev_neg=int(len(negd)), e=per_test(t, rb_s, thr_e), oracle={k: tpr_at_fpr(yte[p], rb_s[p], TARGET, min_neg=1) for k, p in t.pos.items()})
    for s in sizes:
        info = res[str(s)]["tasks"].setdefault(n, dict(draws={})); info.update(base)
        for dr in range(draws):
            if str(dr) in info["draws"]:
                continue
            t1 = time.time(); XAs, trM, cat, trH = TR[s, dr]
            trN = dataclasses.replace(trM, XA=XAs[:, La]); Ctr, Cte = cat(lambda L: fB(t.train, L)), cat(lambda L: fB(t.test_rows, L))
            m0 = trN.move(detA.w, detA.b).score(Cte)                                 # moved detector, 0 labels
            mvH = dataclasses.replace(trH, XA=XAs[:, La]).move(detA.w, detA.b); m0h = mvH.score(Cte)   # same, held-out ridge strength
            SC = dict(moved=m0, moved_held=m0h, rebuilt=rb_s)
            D = dict(moved0=t.judge(m0), moved0_held=t.judge(m0h), scratch={}, l2sp={}, lam={})
            if THR and s == 500:
                m_dev = mvH.score(cat(lambda L: fB(t.dev, L))); thr_d = float(np.quantile(m_dev[~ydv], 1 - TARGET)); c = {}
                for k in KT:
                    if k > len(negd):
                        continue
                    acc = {name: dict(fpr=[], tpr=[]) for name in t.pos}
                    for j in range(3):
                        pick = np.random.RandomState(7000 + 100 * k + j).choice(negd, k, replace=False); r_ = per_test(t, m0h, float(np.quantile(m_dev[pick], 1 - TARGET)))
                        for name in t.pos:
                            acc[name]["fpr"].append(r_[name]["fpr"]); acc[name]["tpr"].append(r_[name]["tpr"])
                    c[str(k)] = {name: dict(fpr=float(np.mean(v["fpr"])), tpr=float(np.mean(v["tpr"]))) for name, v in acc.items()}
                D["thr"] = dict(a=per_test(t, m0h, tauA), c=c, d=per_test(t, m0h, thr_d), oracle={k: tpr_at_fpr(yte[p], m0h[p], TARGET, min_neg=1) for k, p in t.pos.items()})
            for k in KS:
                if k != 0 and k >= len(y) - 1:
                    continue
                ik = np.arange(len(y)) if k == 0 else T.balanced_draw(y, k, np.random.default_rng(zlib.crc32(f"{n}{k}{dr}lab".encode())))
                k = "all" if k == 0 else k; yk = y[ik]
                sk = T.scratch_detector(XS[ik], yk, mu, sd, seed=dr).score(XSt) if len(np.unique(yk)) > 1 else np.zeros(len(XSt))
                D["scratch"][k] = t.judge(sk); SC[f"scratch_{k}"] = sk
                if len(np.unique(yk)) > 1:
                    det2, lam = T.topup(trN, detA.w, detA.b, Ctr[ik], XAtr[ik], yk); lk = det2.score(Cte); D["l2sp"][k] = t.judge(lk); D["lam"][k] = lam; SC[f"l2sp_{k}"] = lk
            if a.save_scores and dr == 0:   # per-text test scores of draw 0, for the prompt-bootstrap intervals (no texts, no activations)
                np.savez_compressed(OUT / f"scores/{a.tag}_{a.pair}_{n}_{s}_{dr}.npz", **{k: np.asarray(v, np.float32) for k, v in SC.items()}, y=np.asarray(t.y_test, np.int8),
                                    group=np.asarray(t.group[t.test_rows]).astype(str), test=np.array(json.dumps({k: v.tolist() for k, v in t.pos.items()})))
            info["draws"][str(dr)] = D; save()
            log(f"    size {s} draw {dr} moved@0 {mean_auc(D['moved0']):.3f}  ({time.time() - t1:.0f}s)")
log("DONE")
