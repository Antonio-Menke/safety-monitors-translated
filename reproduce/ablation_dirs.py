"""Ablation directions (GPU-free). For one pair A__B: fit the draw-0 500-chat translator exactly as score_pairs.py, move A's Assistant Axis detector to B,
and save unit directions at B's first three read layers for every ablation arm: moved (joined five-depth map), moved_pl (one ridge per layer, --perlayer),
own (B's all-label detector), wrong (a moved detector of another behaviour), random0-2, plus the clamp constant c (mean projection of B's default replies).
Ported from 218_ablation/make_dirs.py. Output goes to <out>/ablation/dirs_<pair>[_pl].npz and is the input of ablation_read.py (GPU).

    uv run --no-sync python reproduce/ablation_dirs.py --pair qwen3_8b__qwen9b --wrong emotions_happy   [--perlayer]
"""
import argparse, dataclasses, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.setup_library_env()
os.chdir(common.HERE.parent)
import numpy as np
from intentlab import suite
from intentlab import transfer as T
from intentlab.suite import converters
from intentlab.transfer_data import A_LAYER, behaviour_task, pool_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--pieces", default=str(common.PIECES)); ap.add_argument("--out", default=str(common.OUT / "ablation"))
ap.add_argument("--wrong", default="emotions_happy", help="behaviour of the wrong-direction control (concept_sentiment for gemma4_12b / qwen27b, which have no emotions reads)")
ap.add_argument("--perlayer", action="store_true"); ap.add_argument("--prompt-max", type=int, default=150); ap.add_argument("--min-tok", type=int, default=8)
a = ap.parse_args()
t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
ALPHAS_ML = [float(x) for x in np.logspace(-2, 5, 15)]
ALL = suite.load("behaviours"); names = ["assistant_axis", a.wrong]; BEH = {n: ALL[n] for n in names}
DEDUP = "harmful_output,hallucinated_entity,assistant_axis,emotions_desperate,emotions_calm,emotions_afraid,emotions_happy,polyguard_harmful".split(",")
for n in set(DEDUP) | set(names):
    converters.build_table(ALL[n])
task_prompts = [p for n in DEDUP for p in ALL[n].rows().get("prompt", []) if isinstance(p, str)]
os.environ["WRONG_BEH"] = a.wrong
if a.perlayer:
    os.environ["PERLAYER"] = "1"
A_, B_ = a.pair.split("__"); POOLS = suite.load("behaviours/pools"); norm = T.normalise_text
def load_pieces(key, b):
    ids, R, nt, pt = [], [], [], []
    for f in sorted((Path(a.pieces) / key / b.reads_name).glob("part_*.npz")):
        z = np.load(f, allow_pickle=True); ids += [str(i) for i in z["ids"]]; R.append(z["R"]); nt.append(z["ntok"]); pt.append(z["ptok"])
    return ids, np.concatenate(R), np.concatenate(nt).astype(np.int64), np.concatenate(pt).astype(np.int64)
avoid = {norm(p) for p in task_prompts}
seen = set(avoid)
PA, PB, NA, NB, TBk = [], [], [], [], []
for name in ("wildchat_48", "wild_old"):
    b = POOLS[name]; ia, ra, na, ta = load_pieces(A_, b); ib, rb, nb, tb = load_pieces(B_, b); ids = sorted(set(ia) & set(ib)); pa = {i: k for k, i in enumerate(ia)}; pb = {i: k for k, i in enumerate(ib)}; keep = []
    for i, x in zip(ids, pool_prompts(b, ids)):
        if norm(x) not in seen:
            seen.add(norm(x)); keep.append(i)
    sa, sb = [pa[i] for i in keep], [pb[i] for i in keep]; PA.append(ra[sa]); PB.append(rb[sb]); NA.append(na[sa]); NB.append(nb[sb]); TBk.append(tb[sb]); log(f"pool {name}: {len(ids)} chats read in pieces by both models, {len(keep)} kept")
PA, PB, NA, NB, TBk = map(np.concatenate, (PA, PB, NA, NB, TBk)); valid = (NA >= a.min_tok) & (NB >= a.min_tok); rest = np.flatnonzero(TBk <= a.prompt_max); nL = PB.shape[2]; nLA = PA.shape[2]
hp = np.sort(np.random.RandomState(7).permutation(rest)[:T.N_HELD]); rest = np.setdiff1d(rest, hp)
wmean = lambda P, N: np.einsum("cpld,cp->cld", P[hp].astype(np.float64), np.where(valid[hp], N[hp], 0).astype(np.float64)) / np.maximum(np.where(valid[hp], N[hp], 0).sum(1), 1)[:, None, None]
heldB5, heldA5 = wmean(PB, NB), wmean(PA, NA); log(f"held-out: {len(hp)} run24 chats as token-weighted piece means")
log(f"{len(PA)} chats, {len(rest)} with a prompt of at most {a.prompt_max} B tokens, {valid[rest].sum(1).mean():.1f} valid pieces per chat; B tokens per chat: prompt {TBk[rest].mean():.0f}, reply {NB[rest].sum(1).mean():.0f}")

# --- ablation directions (exp 218): size 500, draw 0 translator, as in r25d3 ---
s, dr = 500, 0
chats = np.sort(np.random.RandomState(1000 + dr).permutation(rest)[:s]); ii, jj = np.nonzero(valid[chats]); ci = chats[ii]
XBs, XAs = PB[ci, jj].astype(np.float64), PA[ci, jj].astype(np.float64); sc = [((XBs[:, L] - XBs[:, L].mean(0)) ** 2).sum() / len(XBs) for L in range(nL)]
sc = [float(np.sqrt(np.mean(sc) / v)) for v in sc]
cat = lambda f, sc=sc: np.concatenate([sc[L] * np.asarray(f(L), np.float64) for L in range(nL)], 1)
trM = T.fit_translator([cat(lambda L: XBs[:, L])], XAs[:, A_LAYER], [cat(lambda L: heldB5[:, L])], heldA5[:, A_LAYER], alphas=ALPHAS_ML)
log(f"translator R2 {max(trM.r2_per_layer):.3f}")
ABL = [0, 1, 2]; OUT = {}
def moved_blocks(n):
    t = behaviour_task(BEH[n], [A_, B_], ALL); fA = lambda r, L: t.feats(A_, r, L); fB = lambda r, L: t.feats(B_, r, L); y = np.asarray(t.y[t.train])
    La, detA = T.rebuilt_detector([fA(t.train, L) for L in range(nLA)], y, [fA(t.dev, L) for L in range(nLA)], t.y[t.dev], A_LAYER)
    trN = dataclasses.replace(trM, XA=XAs[:, La]); mv = trN.move(detA.w, detA.b)
    Cte = cat(lambda L: fB(t.test_rows, L)); log(f"  {n}: moved AUC {np.mean([v['auc'] for v in t.judge(mv.score(Cte)).values()]):.3f}")
    d = len(mv.u) // nL
    return t, [sc[L] * mv.u[L * d:(L + 1) * d] for L in range(nL)]
t, mvb = moved_blocks("assistant_axis"); _, wrong = moved_blocks(os.environ.get("WRONG_BEH", "emotions_happy"))
fB = lambda r, L: t.feats(B_, r, L); y = np.asarray(t.y[t.train]); neg = np.asarray(t.train)[y == 0]
own = [T.train_detector(fB(t.train, L), y, fB(t.dev, L), t.y[t.dev]).w.astype(np.float64) for L in range(nL)]
rng = np.random.default_rng(0); d = len(own[0])
arms = dict(moved=[mvb[L] for L in ABL], own=[own[L] for L in ABL], wrong=[wrong[L] for L in ABL])
if os.environ.get("PERLAYER"):   # Fable 15 Nov caveat: one ridge translator per B layer (B layer L -> A's detector layer), no joined blocks
    yA = np.asarray(t.y[t.train]); fA = lambda r, L: t.feats(A_, r, L)
    La, detA = T.rebuilt_detector([fA(t.train, L) for L in range(nLA)], yA, [fA(t.dev, L) for L in range(nLA)], t.y[t.dev], A_LAYER)
    arms["moved_pl"] = []
    for L in ABL:
        trL = T.fit_translator([XBs[:, L]], XAs[:, La], [heldB5[:, L]], heldA5[:, La], alphas=ALPHAS_ML); mvL = trL.move(detA.w, detA.b)
        log(f"  per-layer L{L}: R2 {max(trL.r2_per_layer):.3f}, moved AUC {np.mean([v['auc'] for v in t.judge(mvL.score(fB(t.test_rows, L).astype(np.float64))).values()]):.3f}, cos(own) {float(mvL.u @ own[L] / np.linalg.norm(mvL.u) / np.linalg.norm(own[L])):.3f}")
        arms["moved_pl"].append(np.asarray(mvL.u, np.float64))
    arms = {"moved_pl": arms["moved_pl"]}
for k in (range(3) if not os.environ.get("PERLAYER") else []):
    arms[f"random{k}"] = [rng.standard_normal(d) for _ in ABL]
cos = {L: float(mvb[L] @ own[L] / np.linalg.norm(mvb[L]) / np.linalg.norm(own[L])) for L in range(nL)}; log(f"cos(moved, own) per layer {cos}")
save = {}
for arm, V in arms.items():
    for j, L in enumerate(ABL):
        u = V[j] / np.linalg.norm(V[j]); save[f"{arm}_u{j}"] = u.astype(np.float32); save[f"{arm}_c{j}"] = np.float32(np.mean(fB(neg, L).astype(np.float64) @ u))
meta = json.load(open(Path(os.environ["INTENTLAB_READS"]) / B_ / BEH["assistant_axis"].reads_name / "meta.json"))
save["layers"] = np.array([meta["layers"][L] for L in ABL]); save["read_layers"] = np.array(meta["layers"])
ids = []
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"dirs_{a.pair}{os.environ.get('PERLAYER') and '_pl' or ''}.npz", **save); json.dump(dict(pair=a.pair, cos=cos, layers=save["layers"].tolist(), n_test=len(t.test_rows), test_ids=ids), open(out / f"dirs_{a.pair}{os.environ.get('PERLAYER') and '_pl' or ''}.json", "w"))
log(f"saved dirs for {B_}: layers {save['layers'].tolist()}, {len(ids)} test ids; DONE")
