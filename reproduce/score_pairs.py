"""Fit the translator for one ordered pair (A -> B) and score every behaviour: moved detector (0 labels), detector rebuilt on B with all labels,
detectors from scratch on k labels, and the two top-up arms. CPU only. Ported from the research repo's run11_topup_pieces.py (same maths, same seeds).

    uv run --no-sync python reproduce/score_pairs.py --pair qwen3_8b__qwen9b --set main --tag r33new

Recipe: pool chats of both models, prompt dedup against the behaviours' own prompts, 200 held-out chats (token-weighted piece means, seed 7) for the
ridge strength, then `draws` draws of `size` chats with a prompt of at most 150 B-tokens (seed 1000+draw); five depths joined into one vector.
Output: <out>/<tag>_<pair>.json (resumable). With --save-scores, per-row scores go to <out>/scores/ (input of ci.py).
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
ap.add_argument("--set", default="main", choices=list(common.SETS), help="behaviour set (see common.SETS); --behaviours overrides")
ap.add_argument("--behaviours"); ap.add_argument("--ks"); ap.add_argument("--draws", type=int)
ap.add_argument("--tag", required=True, help="output prefix, e.g. r33new")
ap.add_argument("--sizes", default="500"); ap.add_argument("--prompt-max", type=int, default=150); ap.add_argument("--min-tok", type=int, default=8)
ap.add_argument("--pieces", default=str(common.PIECES)); ap.add_argument("--out", default=str(common.OUT))
ap.add_argument("--save-scores", action="store_true"); ap.add_argument("--max-minutes", type=float, default=120)
a = ap.parse_args()
S = common.SETS[a.set]
names = (a.behaviours or S["behaviours"]).split(","); draws = a.draws or S["draws"]; ks = a.ks if a.ks is not None else S["ks"]
KS = [int(k) for k in ks.split(",") if k]; sizes = [int(x) for x in a.sizes.split(",")]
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


def pool_k_scores(tr, w, b, XB_k, XA_k, X_test):
    """No labels: add k behaviour texts (read on B and on A) to the translator's fit pool and move the detector again (arm pool_k)."""
    XB_k, XA_k = np.asarray(XB_k, np.float64), np.asarray(XA_k, np.float64)
    XBa = np.concatenate([tr.XB, XB_k]); XAa = np.concatenate([tr.XA, XA_k]); cr = tr.XB @ XB_k.T
    K0 = T.center_kernel(np.block([[tr.G, cr], [cr.T, XB_k @ XB_k.T]]))
    u, mB, cA = T._solve_u(K0, XBa, XAa, w, tr.alpha)
    return (np.asarray(X_test, np.float64) - mB) @ u + cA + float(b)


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
        TR[s, dr] = (XAs, trM, cat); tokB = int((TBk[chats] + NB[chats].sum(1)).sum())
        res.setdefault(str(s), dict(tasks={})).setdefault("translators", {})[str(dr)] = dict(
            chats=int(len(chats)), samples=int(len(XBs)), tokens_B=tokB, alpha=trM.alpha, r2=float(max(trM.r2_per_layer)))
        log(f"{a.pair} size {s} draw {dr}: {len(chats)} chats, {len(XBs)} piece samples, {tokB / 1e3:.0f}k B tokens, R2 {max(trM.r2_per_layer):.3f}, alpha {trM.alpha:g}")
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
    for s in sizes:
        info = res[str(s)]["tasks"].setdefault(n, dict(draws={})); info.update(base)
        for dr in range(draws):
            if str(dr) in info["draws"]:
                continue
            t1 = time.time(); XAs, trM, cat = TR[s, dr]
            trN = dataclasses.replace(trM, XA=XAs[:, La]); Ctr, Cte = cat(lambda L: fB(t.train, L)), cat(lambda L: fB(t.test_rows, L))
            m0 = trN.move(detA.w, detA.b).score(Cte)                                 # moved detector, 0 labels
            if a.save_scores:
                np.savez(OUT / f"scores/{a.tag}_{a.pair}_{n}_{s}_{dr}.npz", moved=m0, rebuilt=rb_s, y=t.y_test, group=t.group[t.test_rows],
                         test=np.array(json.dumps({k: v.tolist() for k, v in t.pos.items()})))
            D = dict(moved0=t.judge(m0), scratch={}, l2sp={}, pool_k={}, lam={})
            for k in KS:
                if k >= len(y) - 1:
                    continue
                ik = T.balanced_draw(y, k, np.random.default_rng(zlib.crc32(f"{n}{k}{dr}lab".encode())))
                iu = np.random.default_rng(zlib.crc32(f"{n}{k}{dr}unl".encode())).choice(len(y), k, replace=False)
                yk = y[ik]
                D["scratch"][k] = t.judge(T.scratch_detector(XS[ik], yk, mu, sd, seed=dr).score(XSt)) if len(np.unique(yk)) > 1 else t.judge(np.zeros(len(XSt)))
                if len(np.unique(yk)) > 1:
                    det2, lam = T.topup(trN, detA.w, detA.b, Ctr[ik], XAtr[ik], yk); D["l2sp"][k] = t.judge(det2.score(Cte)); D["lam"][k] = lam
                D["pool_k"][k] = t.judge(pool_k_scores(trN, detA.w, detA.b, Ctr[iu], XAtr[iu], Cte))
            info["draws"][str(dr)] = D; save()
            log(f"    size {s} draw {dr} moved@0 {mean_auc(D['moved0']):.3f}  ({time.time() - t1:.0f}s)")
log("DONE")
