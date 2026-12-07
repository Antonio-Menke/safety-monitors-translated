"""Every main-text number of the paper from per-pair results, the same code for the paper's saved results and for a fresh run.

Input: a dict pair -> summary (one per ordered pair A__B), either
  load_saved()            the paper's own per-pair results (reproduce/results_paper/pairs/, built by build_results_paper.py), or
  load_fresh(out, pairs)  the output of paper_pair.py (--set paper and --set size) for the pairs you ran.
Summary of one pair: tasks[name] = moved / moved_held / new_all {auc, t5}, scratch[k] / refit[k] {auc, t5}, n_train, tokens_B, thr (threshold
cells); size[chats][name] = {moved, tokens_B}. A behaviour is one task, except "emotions12", the mean of the 12 emotion tasks.

Functions, one per paper result: accuracy (Fig 1), pair_matrix (Fig 2), chat_count (Fig 3), cost and worth (Fig 4, Section 4.3), topup (Fig 5),
threshold (Section 4.5), gap_ci and pair_ci (95 % prompt-bootstrap intervals). Plots copy the look of paper/figures/make_paper_figs.py.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SAVED = HERE / "results_paper"; EXPECTED = HERE / "expected"
EMO = "desperate calm afraid angry nervous guilty happy sad frustrated hostile loving proud".split()
BEH = ["harmful_output", "prompt_injection", "concept_sentiment", "concept_topic_politics", "assistant_axis_judged", "emotions12", "high_stakes"]
NICE = dict(harmful_output="Harmful output", prompt_injection="Prompt injection", concept_sentiment="Sentiment", concept_topic_politics="Politics",
            assistant_axis_judged="Assistant Axis", emotions12="Emotions", high_stakes="High stakes")
TASKS = {b: ([f"emotions_{e}" for e in EMO] if b == "emotions12" else [b]) for b in BEH}
MODELS8 = ["llama8b", "llama70b", "qwen9b", "qwen27b", "phi4_14b", "gemma4_12b", "gemma4_31b", "muse30b"]   # family order of Fig 2
LABEL = dict(llama8b="Llama-3.1-8B", llama70b="Llama-3.1-70B", qwen9b="Qwen3.5-9B", qwen27b="Qwen3.5-27B", phi4_14b="Phi-4-14B",
             gemma4_12b="Gemma-4-12B", gemma4_31b="Gemma-4-31B", muse30b="Muse-Glimmer-30B")
SIZE = dict(llama8b=8, qwen9b=9, phi4_14b=14, gemma4_12b=12, qwen27b=27, gemma4_31b=31, muse30b=30, llama70b=70)
FAM = dict(llama8b="llama", llama70b="llama", qwen9b="qwen", qwen27b="qwen", phi4_14b="phi", gemma4_12b="gemma", gemma4_31b="gemma", muse30b="muse")
# Table 1 of the paper: labelled train texts and tokens per text (the 12 emotions share one pool of stories)
TABLE1 = dict(harmful_output=(800, 560), prompt_injection=(1094, 210), assistant_axis_judged=(513, 250), emotions12=(1440, 230),
              concept_topic_politics=(1000, 56), concept_sentiment=(1000, 15), high_stakes=(3000, 88))
KS = ["10", "50", "100", "200", "500"]
mean = lambda x: float(np.mean(list(x)))
A_ = lambda p: p.split("__")[0]; B_ = lambda p: p.split("__")[1]


# ------------------------------------------------------------------ loading
def load_saved(pairs=None):
    """the paper's per-pair results (56 pairs), optionally only some pairs"""
    S = {f.stem: json.load(open(f)) for f in sorted((SAVED / "pairs").glob("*.json"))}
    return {p: S[p] for p in (pairs or S) if p in S}


def _mean_sets(d, m):
    return mean(v[m] for v in d.values())


def load_fresh(out, pairs, tag="paper", size_tag="size"):
    """summaries of paper_pair.py results in <out> (paper_<pair>.json, size_<pair>.json), in the format of load_saved()"""
    out = Path(out); S = {}
    for p in pairs:
        f = out / f"{tag}_{p}.json"
        if not f.exists():
            continue
        R = json.load(open(f))["500"]; tok = mean(t["tokens_B"] for t in R["translators"].values()); T = {}
        for n, t in R["tasks"].items():
            D = list(t.get("draws", {}).values())
            if not D:
                continue
            arm = lambda key, k=None, m="auc": mean(_mean_sets(d[key] if k is None else d[key][k], m) for d in D if (k is None or k in d[key]))
            e = dict(n_train=t["n_train"], tokens_B=tok, moved={m: arm("moved0", m=m) for m in ("auc", "t5")},
                     moved_held={m: arm("moved0_held", m=m) for m in ("auc", "t5")} if "moved0_held" in D[0] else None,
                     new_all={m: _mean_sets(t["rebuilt"], m) for m in ("auc", "t5")}, scratch={}, refit={})
            for k in D[0]["scratch"]:
                e["scratch"][k] = {m: arm("scratch", k, m) for m in ("auc", "t5")}
                if k in D[0]["l2sp"]:
                    e["refit"][k] = {m: arm("l2sp", k, m) for m in ("auc", "t5")}
            if "thr" in D[0]:
                cells = {}
                for ts in t["thr_new"]["e"]:
                    c = {a: [mean(d["thr"][a][ts]["fpr"] for d in D), mean(d["thr"][a][ts]["tpr"] for d in D)] for a in ("a", "d")}
                    for k in D[0]["thr"]["c"]:
                        c[f"c{k}"] = [mean(d["thr"]["c"][k][ts]["fpr"] for d in D), mean(d["thr"]["c"][k][ts]["tpr"] for d in D)]
                    c["e"] = [t["thr_new"]["e"][ts]["fpr"], t["thr_new"]["e"][ts]["tpr"]]
                    c["orM"] = mean(d["thr"]["oracle"][ts] for d in D); c["orN"] = t["thr_new"]["oracle"][ts]; cells[ts] = c
                e["thr"] = dict(cells=cells, n_dev_neg=t["thr_new"]["n_dev_neg"])
            T[n] = e
        size = {}
        fz = out / f"{size_tag}_{p}.json"
        if fz.exists():
            for z, Rz in json.load(open(fz)).items():
                tz = mean(t["tokens_B"] for t in Rz["translators"].values()); pts = {}
                for n, t in Rz["tasks"].items():
                    D = list(t.get("draws", {}).values())
                    if len(D) == 3:   # held-out ridge strength below 250 chats, cv5 at 250 and 500, as in the paper
                        key = "moved0" if int(z) >= 250 else "moved0_held"
                        pts[n] = dict(moved=mean(_mean_sets(d[key], "auc") for d in D), tokens_B=tz)
                size[z] = pts
        S[p] = dict(pair=p, source=str(f), tasks=T, size=size)
    return S


def beh_value(s, b, f):
    """value of behaviour b in one pair summary: f(task) for one task, the mean over the 12 emotions for emotions12; None if missing"""
    v = [f(s["tasks"][n]) if n in s["tasks"] else None for n in TASKS[b]]
    return None if any(x is None for x in v) else mean(v)


# ------------------------------------------------------------------ Figure 1: moved against retrained, AUROC and TPR at 5 % FPR
def accuracy(S):
    g = lambda arm, k=None, m="auc": (lambda t: (t[arm] if k is None else t[arm].get(k, {})).get(m))
    keys = dict(moved=g("moved"), moved_plus200=g("refit", "200"), scratch200=g("scratch", "200"), rebuilt=g("new_all"), moved_t5=g("moved", m="t5"), rebuilt_t5=g("new_all", m="t5"))
    out = {}
    for b in BEH:
        per = {p: {k: beh_value(s, b, f) for k, f in keys.items()} for p, s in S.items()}
        per = {p: v for p, v in per.items() if v["moved"] is not None}
        if per:
            out[b] = {k: (mean(v[k] for v in per.values() if v[k] is not None) if any(v[k] is not None for v in per.values()) else None) for k in keys} | dict(pairs=len(per))
    out["mean"] = {k: (mean(out[b][k] for b in BEH if b in out and out[b][k] is not None) if any(b in out and out[b][k] is not None for b in BEH) else None) for k in keys} | dict(n_behaviours=sum(b in out for b in BEH))
    return out


# ------------------------------------------------------------------ Figure 2: loss for every pair
def _groups(L):
    g = {}; P = list(L)
    if not P:
        return g
    same = [p for p in P if FAM[A_(p)] == FAM[B_(p)]]; s2l = [p for p in P if SIZE[A_(p)] < SIZE[B_(p)]]; l2s = [p for p in P if SIZE[A_(p)] > SIZE[B_(p)]]
    g["mean"] = mean(L.values()); g["min"] = min(L.values()); g["max"] = max(L.values())
    for name, sel in (("same_family", same), ("cross_family", [p for p in P if p not in same]), ("small_to_large", s2l), ("large_to_small", l2s)):
        g[name] = mean(L[p] for p in sel) if sel else float("nan")
    for m in MODELS8:
        if any(B_(p) == m for p in P):
            g[f"into_{m}"] = mean(L[p] for p in P if B_(p) == m)
        if any(A_(p) == m for p in P):
            g[f"out_of_{m}"] = mean(L[p] for p in P if A_(p) == m)
    return g


def pair_matrix(S):
    """loss = retrained on all labels minus moved AUROC, mean over the seven behaviours; diagonal = B's own retrained AUROC"""
    per = {p: [(beh_value(s, b, lambda t: t["new_all"]["auc"]), beh_value(s, b, lambda t: t["moved"]["auc"])) for b in BEH] for p, s in S.items()}
    per = {p: v for p, v in per.items() if all(x[0] is not None for x in v)}
    L = {p: mean(n - m for n, m in v) for p, v in per.items()}; NEW = {p: mean(n for n, _ in v) for p, v in per.items()}
    models = [m for m in MODELS8 if any(m in p.split("__") for p in L)]
    diag = {m: mean(NEW[p] for p in L if B_(p) == m) for m in models if any(B_(p) == m for p in L)}
    perbeh = {b: {p: beh_value(S[p], b, lambda t: t["new_all"]["auc"] - t["moved"]["auc"]) for p in L} for b in BEH}
    return dict(models=models, loss=L, diag=diag, stats=_groups(L), per_behaviour=perbeh)


# ------------------------------------------------------------------ Figure 3: number of translator chats
def chat_by_size(cc):
    """chat_count() keyed by chat count, so results with different chat counts can be compared"""
    return {b: dict(zip(map(str, cc["sizes"]), v)) for b, v in cc["behaviours"].items()}


def chat_count(S):
    """moved AUROC by chat count, mean over the pairs that were run at every chat count (the paper: 8 pairs)"""
    sizes = sorted({int(z) for s in S.values() for z in s["size"]})
    full = [p for p, s in S.items() if len(s["size"]) > 1 and all(str(z) in s["size"] for z in sizes)]
    out = dict(sizes=sizes, pairs=full, behaviours={})
    for b in BEH:
        ok = [p for p in full if all(n in S[p]["size"][str(z)] for n in TASKS[b] for z in sizes)]
        if ok:
            out["behaviours"][b] = [mean(mean(S[p]["size"][str(z)][n]["moved"] for n in TASKS[b]) for p in ok) for z in sizes]
    if len(out["behaviours"]) == len(BEH):
        out["mean"] = list(np.mean(list(out["behaviours"].values()), 0))
    return out


# ------------------------------------------------------------------ Figure 5: refit on k labelled texts
def topup(S):
    out = {}
    for b in BEH:
        per = {}
        for p, s in S.items():
            v = dict(k0=beh_value(s, b, lambda t: t["moved"]["auc"]), refit_all=beh_value(s, b, lambda t: t["refit"].get("all", {}).get("auc")),
                     new_all=beh_value(s, b, lambda t: t["new_all"]["auc"]))
            for k in KS:
                v[f"refit_{k}"] = beh_value(s, b, lambda t: t["refit"].get(k, {}).get("auc")); v[f"new_{k}"] = beh_value(s, b, lambda t: t["scratch"].get(k, {}).get("auc"))
            if all(x is not None for x in v.values()):
                per[p] = v
        if per:
            out[b] = {k: mean(v[k] for v in per.values()) for k in next(iter(per.values()))} | dict(pairs=len(per))
    if len(out) == len(BEH):
        out["mean"] = {k: mean(out[b][k] for b in BEH) for k in out[BEH[0]] if k != "pairs"}
    return out


# ------------------------------------------------------------------ Section 4.3 / Figure 4: cost in tokens
def _kstar(curve, n_train, rebuilt, moved):
    """labelled texts a retrained detector needs to match the moved one (monotone scratch curve, interpolated on log k; capped at all labels)"""
    pts = sorted(curve.items()); ks = [k for k, _ in pts] + [n_train]; au = np.maximum.accumulate(np.array([a for _, a in pts] + [rebuilt]))
    if moved > au[-1]:
        return float(n_train), True
    i = int(np.argmax(au >= moved))
    if i == 0:
        return float(ks[0]), False
    return float(np.exp(np.log(ks[i - 1]) + (moved - au[i - 1]) / (au[i] - au[i - 1]) * (np.log(ks[i]) - np.log(ks[i - 1])))), False


def worth(S, chats=500):
    """translator tokens (new model, chats) / mean tokens of the retrained detectors that match the moved ones (worth_r63_7m.py, no held-out chats)"""
    rows = {}
    for p, s in S.items():
        per, toks = {}, []
        for b, (_, tpt) in TABLE1.items():
            ts = [s["tasks"].get(n) for n in TASKS[b]]
            if any(t is None for t in ts):
                break
            ks = set.intersection(*[{int(k) for k in t["scratch"] if k.isdigit()} for t in ts])
            curve = {k: mean(t["scratch"][str(k)]["auc"] for t in ts) for k in ks}
            moved = mean(t["moved"]["auc"] for t in ts); tok = mean(t["tokens_B"] for t in ts)
            if chats != 500:
                z = s["size"].get(str(chats), {})
                if not all(n in z for n in TASKS[b]):
                    break
                moved = mean(z[n]["moved"] for n in TASKS[b]); tok = mean(z[n]["tokens_B"] for n in TASKS[b])
            k, cap = _kstar(curve, ts[0]["n_train"], mean(t["new_all"]["auc"] for t in ts), moved)
            per[b] = dict(kstar=k, capped=cap, cost=k * tpt); toks.append(tok)
        else:
            T = mean(toks); rows[p] = dict(translator_tokens=T, worth=T / mean(v["cost"] for v in per.values()), per_behaviour=per)
    return rows


def cost(S, acc=None):
    """Section 4.3: the translator in retrained detectors, counting that both models read the chats; and the rows of Figure 4"""
    out = {}
    for chats in (500, 250):
        W = worth(S, chats)
        if not W:
            continue
        tok_as_new = {}   # the old model reads the same chats: its tokens = the translator tokens of that model when it is the new model
        for p, r in W.items():
            tok_as_new.setdefault(B_(p), []).append(r["translator_tokens"])
        both = {p: r["worth"] * (1 + mean(tok_as_new[A_(p)]) / r["translator_tokens"]) for p, r in W.items() if A_(p) in tok_as_new}
        v = list(both.values()); w1 = [r["worth"] for r in W.values()]
        out[chats] = dict(pairs=len(W), both_median=float(np.median(v)) if v else None, both_mean=mean(v) if v else None, both_min=min(v) if v else None, both_max=max(v) if v else None,
                          new_only_median=float(np.median(w1)), new_only_mean=mean(w1), tokens_both_models=mean(W[p]["translator_tokens"] + mean(tok_as_new[A_(p)]) for p in both) if both else None)
    acc = acc or accuracy(S); per_text = mean(t for _, t in TABLE1.values()); all_lab = mean(n * t for n, t in TABLE1.values()); NB = 10
    chats = round(out.get(500, {}).get("tokens_both_models") or 331e3, -3)   # the paper rounds to 331k
    out["figure"] = [dict(row="retrained, all labels", translator=0, labels=NB * all_lab, auroc=acc["mean"]["rebuilt"]),
                     dict(row="retrained, 200 labels each", translator=0, labels=NB * 200 * per_text, auroc=acc["mean"]["scratch200"]),
                     dict(row="moved, no labels", translator=chats, labels=0, auroc=acc["mean"]["moved"]),
                     dict(row="moved, refit on 200 labels each", translator=chats, labels=2 * NB * 200 * per_text, auroc=acc["mean"]["moved_plus200"])]   # the 200 texts are also read by the old model (they join the translator fit again), so they are counted twice
    return out


# ------------------------------------------------------------------ Section 4.5: alarm threshold
ARMS = ["a", "c20", "c50", "c100", "c200", "d", "e"]


def _thr_agg(cells):
    import warnings; warnings.filterwarnings("ignore", "Mean of empty slice")   # arms c<k> exist only where B has k dev negatives
    d = {a: [float(np.nanmean([c[a][i] if a in c else np.nan for c in cells])) for i in (0, 1)] for a in ARMS}
    d["orM"] = mean(c["orM"] for c in cells); d["cells"] = len(cells)
    for a in ("a", "c20", "c50", "c100", "c200"):
        cc = [c for c in cells if a in c]
        d[f"within_{a}"] = mean(abs(c[a][0] - c["d"][0]) <= .025 for c in cc) if cc else None
    return d


def threshold(S):
    """share of (pair, test set) cells whose false-alarm rate is within .025 of the reference (threshold on all of B's dev negatives)"""
    T = {}
    for n in [n for b in BEH for n in TASKS[b]]:
        cells = [c for s in S.values() if "thr" in s["tasks"].get(n, {}) for c in s["tasks"][n]["thr"]["cells"].values()]
        if cells:
            T[n] = _thr_agg(cells)
    out = {}
    for b in BEH:
        if not all(n in T for n in TASKS[b]):
            continue
        ts = [T[n] for n in TASKS[b]]
        out[b] = {k: (mean(t[k] for t in ts) if not isinstance(ts[0][k], list) and ts[0][k] is not None else ([mean(t[k][i] for t in ts) for i in (0, 1)] if isinstance(ts[0][k], list) else None)) for k in ts[0]}
    if len(out) == len(BEH):
        out["mean"] = dict(within_a=mean(out[b]["within_a"] for b in BEH), tpr_a=mean(out[b]["a"][1] for b in BEH), tpr_d=mean(out[b]["d"][1] for b in BEH), oracle_moved=mean(out[b]["orM"] for b in BEH))
    return out


# ------------------------------------------------------------------ 95 % prompt-bootstrap intervals
def auc_k(y, s, W):
    """weighted AUROC for all rows of W [K, n] at once (bootstrap multiplicities), ties count half"""
    o = np.argsort(s, kind="mergesort"); ss, yy, Wo = s[o], y[o], W[:, o]
    neg = Wo * (yy == 0); pos = Wo * (yy == 1); CN = np.concatenate([np.zeros((Wo.shape[0], 1)), np.cumsum(neg, 1)], 1)
    lo, hi = np.searchsorted(ss, ss, "left"), np.searchsorted(ss, ss, "right")
    num = (pos * (CN[:, lo] + CN[:, hi]) / 2).sum(1); den = pos.sum(1) * neg.sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _weights(G, nb, rng):
    return np.vstack([np.ones(G)] + [np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(nb)]).astype(np.float64)


class Scores:
    """per-text test scores of draw 0: task -> (y, group ids, test sets) and (task, pair) -> arm -> scores.
    Saved: results_paper/scores_draw0_*.npz. Fresh: <out>/scores/paper_<pair>_<task>_500_0.npz from paper_pair.py --save-scores."""
    def __init__(self, saved=True, out=None, pairs=None, tag="paper"):
        self.base, self.arms = {}, {}
        if saved:
            z = {}
            for f in sorted(SAVED.glob("scores_draw0_*.npz")):   # one file per behaviour, each under 5 MB
                zf = np.load(f); z.update({k: zf[k] for k in zf.files})
            for k in z:
                parts = k.split("|")
                if len(parts) == 2 and parts[1] == "y":
                    n = parts[0]; self.base[n] = (z[k].astype(int), z[f"{n}|groups"][z[f"{n}|group"]], {a: np.array(v) for a, v in json.loads(str(z[f"{n}|test"])).items()})
            for k in list(z):
                parts = k.split("|")
                if len(parts) == 3 and parts[2] == "moved_held" and (pairs is None or parts[1] in pairs):
                    n, p = parts[:2]; reb = z[f"{n}|{p}|rebuilt"] if f"{n}|{p}|rebuilt" in z else z[f"{n}|{B_(p)}|rebuilt"]
                    self.arms[n, p] = dict(moved_held=z[k].astype(np.float64), rebuilt=reb.astype(np.float64))
        else:
            all_pairs = list(pairs) if pairs is not None else [f"{a}__{b}" for a in MODELS8 for b in MODELS8 if a != b]
            for f in sorted((Path(out) / "scores").glob(f"{tag}_*__*_500_0.npz")):
                stem = f.stem[len(tag) + 1:-len("_500_0")]; p = next((q for q in all_pairs if stem.startswith(q + "_")), None)
                if p is None:
                    continue
                n = stem[len(p) + 1:]; z = np.load(f, allow_pickle=True)
                self.base.setdefault(n, (z["y"].astype(int), z["group"].astype(str), {a: np.array(v) for a, v in json.loads(str(z["test"])).items()}))
                self.arms[n, p] = {k: z[k].astype(np.float64) for k in z.files if k not in ("y", "group", "test")}
        self.pairs = sorted({p for _, p in self.arms})

    def task_auc(self, n, p, arm, W, gi):
        """[K] mean over the test sets of the weighted AUROC"""
        y, g, tests = self.base[n]; s = self.arms[n, p][arm]; gx = np.array([gi[x] for x in g])
        return np.nanmean([auc_k(y[ix], s[ix], W[:, gx[ix]]) for ix in tests.values()], 0)


def gap_ci(SC, nb=1000):
    """Figure 1 intervals (fig_accuracy_eight.py): per behaviour one resample of the prompts (seed 0), shared by all pairs and, for the
    emotions, by the 12 emotions; moved detector (held-out ridge strength, draw 0) and retrained on all labels."""
    out = {}
    for b in BEH:
        tasks = [n for n in TASKS[b] if n in SC.base]
        if len(tasks) < len(TASKS[b]):
            continue
        allg = sorted(set().union(*[set(SC.base[n][1]) for n in tasks])); gi = {x: i for i, x in enumerate(allg)}
        W = _weights(len(allg), nb, np.random.default_rng(0)); acc = []
        for n in tasks:
            ps = [p for p in SC.pairs if (n, p) in SC.arms]
            acc.append(np.mean([[SC.task_auc(n, p, "moved_held", W, gi), SC.task_auc(n, p, "rebuilt", W, gi)] for p in ps], 0))
        v = np.mean(acc, 0); ci = lambda x: [float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))]
        out[b] = dict(moved=float(v[0, 0]), moved_ci=ci(v[0]), rebuilt=float(v[1, 0]), rebuilt_ci=ci(v[1]), gap=float(v[1, 0] - v[0, 0]), gap_ci=ci(v[1] - v[0]), n_prompts=len(allg))
    return out


def pair_ci(SC, nb=300):
    """Figure 2 intervals (analyse_r70_pairs.py): one resample of all prompts shared by every behaviour and pair; loss = retrained minus moved
    (draw 0, held-out ridge strength), mean over the seven behaviours; returns the group statistics with 95 % intervals."""
    tasks = [n for b in BEH for n in TASKS[b]]; ps = [p for p in SC.pairs if all((n, p) in SC.arms for n in tasks)]
    if not ps:
        return {}
    allg = sorted(set().union(*[set(SC.base[n][1]) for n in tasks])); gi = {x: i for i, x in enumerate(allg)}
    import warnings; warnings.filterwarnings("ignore", "All-NaN slice")   # groups with no pair (e.g. same family among two models)
    W = _weights(len(allg), nb, np.random.default_rng(0)); LB = np.zeros((nb + 1, len(ps)))
    for n in tasks:
        wt = 1 / 12 / len(BEH) if n.startswith("emotions_") else 1 / len(BEH)
        for j, p in enumerate(ps):
            LB[:, j] += wt * (SC.task_auc(n, p, "rebuilt", W, gi) - SC.task_auc(n, p, "moved_held", W, gi))
    G = [_groups({p: LB[i, j] for j, p in enumerate(ps)}) for i in range(nb + 1)]
    arr = {k: np.array([g[k] for g in G]) for k in G[0]}
    arr["same_minus_cross"] = arr["same_family"] - arr["cross_family"]; arr["s2l_minus_l2s"] = arr["small_to_large"] - arr["large_to_small"]
    return {k: dict(v=float(x[0]), ci=[float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))]) for k, x in arr.items()}


def topup_ci(SC, nb=1000):
    """Figure 5 intervals (ci_eight.py topup()): one prompt resample per behaviour, drawn from one stream (seed 0) in behaviour order;
    refit minus from-scratch at each k. Needs the per-text scores of every k (fresh runs only)."""
    rng = np.random.default_rng(0); VEC = {}; ks = ["0"] + KS + ["all"]
    for b in BEH:
        tasks = TASKS[b]
        if any(n not in SC.base for n in tasks):
            continue
        allg = sorted(set().union(*[set(SC.base[n][1]) for n in tasks])); gi = {x: i for i, x in enumerate(allg)}
        W = _weights(len(allg), nb, rng)
        for k in ks:
            arms = [("refit", "moved_held" if k == "0" else f"l2sp_{k}"), ("new", "rebuilt" if k == "all" else f"scratch_{k}")]
            for side, key in arms:
                if k == "0" and side == "new":
                    continue
                ps = [p for p in SC.pairs if all(key in SC.arms.get((n, p), {}) for n in tasks)]
                if ps:
                    VEC[b, f"{side}_{k}"] = np.mean([np.mean([SC.task_auc(n, p, key, W, gi) for n in tasks], 0) for p in ps], 0)
    ci = lambda v: dict(v=float(v[0]), ci=[float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))])
    out = dict(mean={}, diff={})
    for key in {k for _, k in VEC}:
        if all((b, key) in VEC for b in BEH):
            out["mean"][key] = ci(np.mean([VEC[b, key] for b in BEH], 0))
    for k in KS + ["all"]:
        if all((b, f"refit_{k}") in VEC and (b, f"new_{k}") in VEC for b in BEH):
            out["diff"][f"refit_{k}_minus_new_{k}"] = ci(np.mean([VEC[b, f"refit_{k}"] - VEC[b, f"new_{k}"] for b in BEH], 0))
    return out


# ------------------------------------------------------------------ plots (look of paper/figures/make_paper_figs.py)
FG, GREY, GREEN, DARK = "#5c6a72", "#939f91", "#8da101", "#2d353b"
LINE = dict(harmful_output=("#3a94c5", "o"), prompt_injection=("#dfa000", "v"), concept_sentiment=(GREEN, "P"), concept_topic_politics=("#35a77c", "s"),
            assistant_axis_judged=("#df69ba", "^"), emotions12=("#f57d26", "D"), high_stakes=("#f85552", "X"))


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
    return plt


def _grid(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)


def plot_accuracy(acc, ci=None, ref=None, metric=""):
    """Figure 1: bars moved (+200 labels on top) and retrained on 200 (+ all labels on top); dots = reference (paper) values"""
    plt = style(); from matplotlib.patches import Patch
    B = [b for b in BEH if b in acc]; x = np.arange(len(B)); w = .38; t = "_t5" if metric == "t5" else ""
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, b in enumerate(B):
        v = acc[b]
        if t:
            ax.bar(x[i] + w / 2 + .01, v["moved_t5"], w, color=GREEN, edgecolor=FG, lw=.3); ax.bar(x[i] - w / 2 - .01, v["rebuilt_t5"], w, color="#c4c4c4", edgecolor=FG, lw=.3, hatch="xxxx")
        else:
            for dx, base, top, c0, c1, h0, h1 in [(w / 2 + .01, v["moved"], v["moved_plus200"], GREEN, "#d4e09b", "", "...."), (-w / 2 - .01, v["scratch200"], v["rebuilt"], "#c4c4c4", "#ededed", "////", "xxxx")]:
                if base is None:
                    base = top
                if base is None:
                    continue
                ax.bar(x[i] + dx, base, w, color=c0, hatch=h0, edgecolor=FG, lw=.3)
                if top is not None:
                    ax.bar(x[i] + dx, max(top - base, 0), w, bottom=base, color=c1, hatch=h1, edgecolor=FG, lw=.3)
            if ci and b in ci:
                for dx, y, (lo, hi) in [(w / 2 + .01, v["moved"], ci[b]["moved_ci"]), (-w / 2 - .01, v["rebuilt"], ci[b]["rebuilt_ci"])]:
                    ax.errorbar(x[i] + dx, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt="none", lw=.6, capsize=1.3, ecolor="black")
        if ref and b in ref:
            ax.plot([x[i] + w / 2 + .01, x[i] - w / 2 - .01], [ref[b]["moved" + t], ref[b]["rebuilt" + t]], "o", color="black", ms=3, zorder=6)
    hand = [Patch(fc="#c4c4c4", ec=FG, lw=.3, hatch="////", label="retrained, 200 labels"), Patch(fc=GREEN, ec=FG, lw=.3, label="moved, no labels"),
            Patch(fc="#ededed", ec=FG, lw=.3, hatch="xxxx", label="+ all labels"), Patch(fc="#d4e09b", ec=FG, lw=.3, hatch="....", label="+ 200 labels")]
    ax.legend(handles=hand[:2] if t else hand, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([NICE[b] for b in B], rotation=30, ha="right"); _grid(ax)
    ax.set_ylim((.86, 1.003) if not t else (0, 1)); ax.set_ylabel("TPR at 5 % FPR" if t else "AUROC on the new model")
    return fig


def plot_pairs(pm):
    plt = style(); M = pm["models"]; n = len(M); L = np.full((n, n), np.nan)
    for i, a in enumerate(M):
        for j, b in enumerate(M):
            if a != b and f"{a}__{b}" in pm["loss"]:
                L[i, j] = pm["loss"][f"{a}__{b}"]
    fig, ax = plt.subplots(figsize=(1.2 + .55 * n, .9 + .5 * n)); im = ax.imshow(L, cmap="YlGn", vmin=0, vmax=.032)
    for i in range(n):
        for j in range(n):
            if i == j and M[i] in pm["diag"]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#eeeeee", ec="none")); ax.text(j, i, f"{pm['diag'][M[i]]:.3f}"[1:], ha="center", va="center", fontsize=6, style="italic")
            elif not np.isnan(L[i, j]):
                ax.text(j, i, f"{L[i, j]:.3f}".replace("0.", "."), ha="center", va="center", fontsize=6, color="white" if L[i, j] > .019 else DARK)
    ax.set_xticks(range(n)); ax.set_xticklabels([LABEL[m] for m in M], rotation=40, ha="right"); ax.set_yticks(range(n)); ax.set_yticklabels([LABEL[m] for m in M])
    ax.set_ylabel("old model A", color="#be2828"); ax.set_xlabel("new model B", color="#1e50b4"); ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=.045, pad=.03).set_label("AUROC lost by moving")
    return fig


def plot_lines(series, xs, xlabel, ylabel, ref=None, ylim=None):
    """one thin line per behaviour, thick dark line for the mean; ref = reference mean (dashed)"""
    plt = style(); fig, ax = plt.subplots(figsize=(4.2, 2.6)); X = range(len(xs))
    for b, y in series.items():
        if b == "mean":
            ax.plot(X, y, color=DARK, marker="*", ms=7, lw=1.9, label="mean of seven behaviours", zorder=5)
        else:
            c, m = LINE[b]; ax.plot(X, y, color=c, marker=m, ms=3.5, lw=1, label=NICE[b])
    if ref is not None:
        ax.plot(X, ref, color="black", ls=":", lw=1.2, label="paper, mean")
    ax.set_xticks(list(X)); ax.set_xticklabels([str(x) for x in xs]); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); _grid(ax)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower right")
    return fig


def plot_topup(tp, ci=None, ref=None):
    plt = style(); M = tp["mean"]; XS = list(range(1, 6)); XALL = 6.9
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ry = [M["k0"]] + [M[f"refit_{k}"] for k in KS]; ny = [M[f"new_{k}"] for k in KS]
    ax.plot([0] + XS, ry, color=GREEN, lw=2, marker="s", ms=4, label="moved, refit on k texts"); ax.plot([XALL], [M["refit_all"]], color=GREEN, marker="s", ms=4)
    ax.plot(XS, ny, color=DARK, lw=2, ls=(0, (4, 1.6)), marker="o", ms=4, mfc="white", label="retrained on k texts"); ax.plot([XALL], [M["new_all"]], color=DARK, marker="o", ms=4, mfc="white")
    if ci:
        for xv, yv, key in [(0, M["k0"], "refit_0")] + [(x, M[f"refit_{k}"], f"refit_{k}") for x, k in zip(XS, KS)] + [(x, M[f"new_{k}"], f"new_{k}") for x, k in zip(XS, KS)] + [(XALL, M["new_all"], "new_all")]:
            if key in ci.get("mean", {}):
                v = ci["mean"][key]; ax.errorbar(xv, yv, yerr=[[v["v"] - v["ci"][0]], [v["ci"][1] - v["v"]]], fmt="none", lw=.6, capsize=1.3, ecolor="black")
    if ref:
        ax.plot([0] + XS + [XALL], [ref["k0"]] + [ref[f"refit_{k}"] for k in KS] + [ref["refit_all"]], "o", color="black", ms=2.5, label="paper")
        ax.plot(XS + [XALL], [ref[f"new_{k}"] for k in KS] + [ref["new_all"]], "o", color="black", ms=2.5)
    ax.axvline((5 + XALL) / 2, color="#d0d0d0", lw=.6); ax.set_xticks([0] + XS + [XALL]); ax.set_xticklabels(["0"] + KS + ["all"])
    ax.set_ylim(.76, .98); _grid(ax); ax.set_xlabel("labelled texts on the new model (k)"); ax.set_ylabel("AUROC"); ax.legend(frameon=False, loc="lower right", fontsize=7)
    return fig


def plot_cost(rows):
    plt = style(); from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i; c = GREEN if r["translator"] else "#3a94c5"
        if r["translator"]:
            ax.barh(y, r["translator"] / 1e6, .6, color=GREEN, edgecolor=FG, lw=.3)
        if r["labels"]:
            ax.barh(y, r["labels"] / 1e6, .6, left=r["translator"] / 1e6, color="white", hatch="////", edgecolor=c, lw=.6)
        tot = (r["translator"] + r["labels"]) / 1e6; auc = "n/a" if r["auroc"] is None else f"{r['auroc']:.3f}"
        ax.text(tot + .05, y, f"{tot:.2f}M tokens, AUROC {auc}", va="center", fontsize=7)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["row"] for r in rows][::-1]); ax.set_xlim(0, 3.2); ax.set_xlabel("tokens read, millions (ten behaviours)")
    ax.legend(handles=[Patch(fc=GREEN, ec=FG, lw=.3, label="chats, both models"), Patch(fc="white", ec=FG, hatch="////", label="labelled texts (refit: both models)")], frameon=False, fontsize=7, loc="lower right")
    return fig


def plot_languages(L, ref=None):
    plt = style(); langs = L["langs"]; x = np.arange(len(langs)); w = .38
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    own = [L["mean"][l]["own"] for l in langs]; mv = [L["mean"][l]["moved"] for l in langs]
    ax.bar(x - w / 2 - .01, own, w, color="#c4c4c4", hatch="////", edgecolor=FG, lw=.3, label="new model's own detector")
    ax.bar(x + w / 2 + .01, mv, w, color=GREEN, edgecolor=FG, lw=.3, label="moved, no labels")
    for xi, l in enumerate(langs):
        for arm, dx, y in (("own", -w / 2 - .01, own[xi]), ("moved", w / 2 + .01, mv[xi])):
            if l in L.get("ci", {}):
                lo, hi = L["ci"][l][arm]["ci"]; ax.errorbar(xi + dx, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt="none", lw=.6, capsize=1.3, ecolor="black")
            if ref:
                ax.plot(xi + dx, ref["mean"][l][arm], "o", color="black", ms=2.5)
    ax.set_xticks(x); ax.set_xticklabels(langs); ax.set_ylim(.8, .98); _grid(ax); ax.set_ylabel("AUROC, mean of seven behaviours"); ax.legend(frameon=False, fontsize=7, loc="lower left")
    return fig


# ------------------------------------------------------------------ comparison helper
def compare(ours, ref, keys, tol=.01, label=""):
    """rows of (key, ours, reference, difference); prints them and returns the largest absolute difference"""
    worst = 0.0
    for k in keys:
        o, r = ours.get(k), ref.get(k)
        if o is None or r is None:
            print(f"  {label}{k:34s} ours {o}  paper {r}"); continue
        d = o - r; worst = max(worst, abs(d))
        print(f"  {label}{k:34s} ours {o:8.4f}  paper {r:8.4f}  diff {d:+.4f}" + ("" if abs(d) <= tol else "   <-- off by more than tol"))
    return worst


# ------------------------------------------------------------------ everything at once, and the paper's own values in the same shape
def analyse(S):
    """every main-text result from per-pair summaries (load_saved or load_fresh)"""
    acc = accuracy(S)
    return dict(accuracy=acc, pairs=pair_matrix(S), chat_count=chat_count(S), topup=topup(S), worth={c: {p: r["worth"] for p, r in worth(S, c).items()} for c in (500, 250)},
                cost=cost(S, acc), threshold=threshold(S))


def paper_figures():
    """the values behind the paper's figures and text (reproduce/expected/, all 56 pairs), in the shapes analyse() and the *_ci functions return"""
    J = lambda f: json.load(open(EXPECTED / f)); ren = lambda b: "emotions12" if b == "emotions" else b
    A = J("fig_accuracy_eight_cv5.json"); F = J("fig_pairs_eight_cv5.json"); Z = J("fig_size_eight_cv5.json"); T = J("fig_topup_eight_cv5.json"); E = J("r54six_table_eight.json")
    acc = {b: {k: v[k] for k in ("moved", "moved_plus200", "scratch200", "rebuilt", "moved_t5", "rebuilt_t5")} for b, v in A["values"].items()}
    acc["mean"] = dict(A["means"]["seven"])
    tp = {}
    for bb, e in T["behaviours"].items():
        tp[ren(bb)] = dict(k0=e["moved_plus_k"][0], refit_all=e["moved_plus_all"], new_all=e["new_all"]) | {f"refit_{k}": e["moved_plus_k"][i + 1] for i, k in enumerate(KS)} | {f"new_{k}": e["new_k"][i + 1] for i, k in enumerate(KS)}
    tp["mean"] = {k: mean(tp[b][k] for b in BEH) for k in tp[BEH[0]]}
    cc = dict(sizes=Z["sizes"], pairs=Z["pairs"], behaviours={ren(b): v["auroc"] for b, v in Z["behaviours"].items()})
    cc["mean"] = list(np.mean([cc["behaviours"][b] for b in BEH], 0))
    th = {}
    for b in BEH:
        e = E["EMO12" if b == "emotions12" else b]
        th[b] = {a: e[a] for a in ("a", "c20", "c50", "c100", "c200", "d", "e")} | dict(orM=e["orM"]) | {f"within_{a}": v for a, v in e["within"].items() if a in ("a", "c20", "c50", "c100", "c200")}
    th["mean"] = dict(within_a=mean(th[b]["within_a"] for b in BEH), tpr_a=mean(th[b]["a"][1] for b in BEH), tpr_d=mean(th[b]["d"][1] for b in BEH), oracle_moved=mean(th[b]["orM"] for b in BEH))
    W = {c: {r["pair"]: r["worth"] for r in J(f)["pairs"]} for c, f in ((500, "worth_r63_7m_eight_held0_cv5.json"), (250, "worth_r63_7m_eight_chats250_held0_cv5.json"))}
    C = J("fig_cost.json")["rows"]
    cost_ = {"figure": [dict(row=r["row"].replace(" (ours)", ""), translator=r["translator_tokens"], labels=r["label_tokens"], auroc=r["mean_auroc_six"]) for r in C]}
    gap = {b: dict(moved=v["ci"]["moved_auc"], moved_ci=v["ci"]["moved_auc_ci"], rebuilt=v["ci"]["rebuilt_auc"], rebuilt_ci=v["ci"]["rebuilt_auc_ci"], gap=v["ci"]["gap_auc"], gap_ci=v["ci"]["gap_auc_ci"]) for b, v in A["values"].items()}
    R = J("r70_pairs_summary_eight.json")["ci"]
    pci = {k: dict(v=v["draw0"], ci=[v["lo"], v["hi"]]) for k, v in R.items() if isinstance(v, dict) and "draw0" in v}
    tci = json.load(open(SAVED / "topup_ci.json"))
    return dict(accuracy=acc, pairs=dict(models=F["models"], loss=F["loss"], diag=F["diag"], stats=_groups(F["loss"])), chat_count=cc, topup=tp, worth=W, cost=cost_,
                threshold=th, gap_ci=gap, pair_ci=pci, topup_ci=dict(mean={k: dict(v=v["v"], ci=v["ci"]) for k, v in tci["mean"].items()},
                                                                       diff={k: dict(v=v["v"], ci=v["ci"]) for k, v in tci["diff"].items() if not k.endswith("_per_behaviour")}),
                text_baseline=json.load(open(SAVED / "text_baseline.json")), languages=json.load(open(SAVED / "languages.json")))


# numbers as the paper's text prints them (rounded), for the headline checks
PAPER_TEXT = {
    "Fig 1: moved, mean AUROC": .937, "Fig 1: retrained on 200, mean AUROC": .937, "Fig 1: retrained on all, mean AUROC": .953,
    "Fig 1: moved, TPR at 5% FPR": .75,
    "Fig 2: loss, mean over pairs": .016, "Fig 2: loss, smallest pair": .006, "Fig 2: loss, largest pair": .032,
    "Fig 2: same family": .015, "Fig 2: across families": .016, "Fig 2: small to large": .019, "Fig 2: large to small": .013,
    "Fig 2: small minus large, 95% low": .003, "Fig 2: small minus large, 95% high": .007,
    "4.3: translator / retrained detectors, median": 4.8, "4.3: mean": 5.6, "4.3: min": 2.6, "4.3: max": 11.7,
    "4.3: 250 chats, median": 3.6, "4.3: 250 chats, mean": 3.8,
    "4.5: old threshold right": .40, "4.5: TPR, old threshold": .54, "4.5: TPR, reference threshold": .73,
    "4.5: 100 negatives right, high stakes": .98, "4.5: 100 negatives right, emotions": .92,
    "4.5: 200 negatives right, high stakes": .99, "4.5: 200 negatives right, emotions": 1.00,
    "4.2: best text classifier (Qwen3-Embedding, all labels), AUROC": .875, "4.2: its TPR at 5% FPR": .55,
}


def headline(R):
    """the PAPER_TEXT numbers from analyse() / *_ci results (R: dict with the keys of paper_figures(); missing parts give None)"""
    g = lambda *ks: (lambda d: [d := (d or {}).get(k) if isinstance(d, dict) else None for k in ks][-1])(R)
    c5, c2, th = g("cost", 500) or {}, g("cost", 250) or {}, g("threshold") or {}
    tb = g("text_baseline", "arms", "qwen3emb", "all", "mean") or {}
    return {
        "Fig 1: moved, mean AUROC": g("accuracy", "mean", "moved"), "Fig 1: retrained on 200, mean AUROC": g("accuracy", "mean", "scratch200"),
        "Fig 1: retrained on all, mean AUROC": g("accuracy", "mean", "rebuilt"), "Fig 1: moved, TPR at 5% FPR": g("accuracy", "mean", "moved_t5"),
        "Fig 2: loss, mean over pairs": g("pairs", "stats", "mean"), "Fig 2: loss, smallest pair": g("pairs", "stats", "min"), "Fig 2: loss, largest pair": g("pairs", "stats", "max"),
        "Fig 2: same family": g("pairs", "stats", "same_family"), "Fig 2: across families": g("pairs", "stats", "cross_family"),
        "Fig 2: small to large": g("pairs", "stats", "small_to_large"), "Fig 2: large to small": g("pairs", "stats", "large_to_small"),
        "Fig 2: small minus large, 95% low": (g("pair_ci", "s2l_minus_l2s", "ci") or [None])[0], "Fig 2: small minus large, 95% high": (g("pair_ci", "s2l_minus_l2s", "ci") or [None, None])[1],
        "4.3: translator / retrained detectors, median": c5.get("both_median"), "4.3: mean": c5.get("both_mean"), "4.3: min": c5.get("both_min"), "4.3: max": c5.get("both_max"),
        "4.3: 250 chats, median": c2.get("both_median"), "4.3: 250 chats, mean": c2.get("both_mean"),
        "4.5: old threshold right": th.get("mean", {}).get("within_a"), "4.5: TPR, old threshold": th.get("mean", {}).get("tpr_a"), "4.5: TPR, reference threshold": th.get("mean", {}).get("tpr_d"),
        "4.5: 100 negatives right, high stakes": th.get("high_stakes", {}).get("within_c100"), "4.5: 100 negatives right, emotions": th.get("emotions12", {}).get("within_c100"),
        "4.5: 200 negatives right, high stakes": th.get("high_stakes", {}).get("within_c200"), "4.5: 200 negatives right, emotions": th.get("emotions12", {}).get("within_c200"),
        "4.2: best text classifier (Qwen3-Embedding, all labels), AUROC": tb.get("auc"), "4.2: its TPR at 5% FPR": tb.get("t5"),
    }


def flat(d, pre=""):
    o = {}
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d) if isinstance(d, list) else []):
        if isinstance(v, (dict, list)):
            o.update(flat(v, f"{pre}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and not ("pairs" in str(k) or "cells" in str(k) or str(k) in ("n_prompts", "n_behaviours")):
            o[f"{pre}{k}"] = float(v)
    return o


def check(ours, ref, tol=.01, show=5, label=""):
    """compare every number two results share; prints the count, the largest difference and the worst few keys; returns the largest difference"""
    a, b = flat(ours), flat(ref); ks = [k for k in a if k in b and np.isfinite(a[k]) and np.isfinite(b[k])]
    if not ks:
        print(f"{label}: nothing to compare"); return None
    d = sorted(((abs(a[k] - b[k]), k) for k in ks), reverse=True)
    print(f"{label}: {len(ks)} numbers compared, largest difference {d[0][0]:.2g}" + ("" if d[0][0] <= tol else f"  ({sum(x > tol for x, _ in d)} above {tol})"))
    for x, k in d[:show]:
        if x > 1e-6:   # float32 scores give differences of about 1e-7
            print(f"    {k:60s} ours {a[k]:.4f}  paper {b[k]:.4f}  diff {a[k] - b[k]:+.4f}")
    return d[0][0]
