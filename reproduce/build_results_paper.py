"""Build reproduce/results_paper/ from the research run files behind the paper (provenance script; it only runs on the author's machine).

The paper's numbers were assembled from many runs of exp 216 (one run per group of behaviours, extra runs for k = 100/300/500 and 'all', a
separate run for the cv5 ridge strength, the chat-count and threshold runs). This script merges them, pair by pair, with the same source rules
as the paper's figure scripts (fig_accuracy_eight.py + apply_cv5_seven.py, make_figures_r55.py, worth_r63_7m.py, analyse_r54six_eight.py,
ci_eight.py), into one small summary per ordered pair in the same format that reproduce/analysis.py makes from a fresh paper_pair.py run:

  results_paper/pairs/<A>__<B>.json   per task: moved (cv5) / moved_held / new_all AUROC and TPR at 5 % FPR, scratch_k and refit_k,
                                      n_train, tokens_B, threshold cells; chat-count points where the pair was run
  results_paper/scores_draw0_*.npz    per-text test scores of draw 0 (moved on the held-out ridge strength, retrained on all labels), float32,
                                      for the prompt-bootstrap intervals; labels and prompt-group ids shared per task (ids only, no text)
  results_paper/topup_ci.json         the paper's top-up intervals (their per-text scores at every k are too large to ship)

    PAPER_RUNS=<research exp 216 folder> PAPER_FIGS=<paper/figures> .venv/bin/python reproduce/build_results_paper.py
"""
import json, os, re, sys
from pathlib import Path
import numpy as np

H = Path(os.environ["PAPER_RUNS"]); O = H / "out"   # the research experiment folder with the run files (author's machine only)
sys.path.insert(0, str(H)); import eight_common as EC   # noqa: E402  (done markers of the Llama-3.1-70B runs)
DST = Path(__file__).resolve().parent / "results_paper"; (DST / "pairs").mkdir(parents=True, exist_ok=True)
FIG = Path(os.environ["PAPER_FIGS"])               # the paper's figure JSONs
M8 = EC.MODELS8; PAIRS = [f"{a}__{b}" for a in M8 for b in M8 if a != b]
EMO = "desperate calm afraid angry nervous guilty happy sad frustrated hostile loving proud".split()
TASKS = ["harmful_output", "prompt_injection", "concept_sentiment", "concept_topic_politics", "assistant_axis_judged", "high_stakes"] + [f"emotions_{e}" for e in EMO]
MAIN = {n: ["r33new", "r37new"] for n in TASKS[:4]}; MAIN.update(assistant_axis_judged=["r38axj"], high_stakes=["r63hs"], **{f"emotions_{e}": ["r50emo"] for e in EMO})
KTAG = dict(harmful_output="r25k", high_stakes="r76hsk", **{f"emotions_{e}": "r25k" for e in EMO})   # k = 100/500 source, else r55k
mean = lambda x: float(np.mean(list(x)))
_cache = {}
# the high-stakes top-up runs (k = 100/300/500/all) of these six 70B pairs finished after the paper's figures were made; left out, as in the paper
HS_K_LATE = {"qwen27b__llama70b", "gemma4_31b__llama70b", "muse30b__llama70b", "llama70b__qwen27b", "llama70b__gemma4_31b", "llama70b__muse30b"}


def tag(t, p):
    """tasks dict of out/<t>_<p>.json (500 chats); the 70B pairs read r80k for the k runs; gated by done markers"""
    if "llama70b" in p and t in ("r25k", "r55k", "r76hsk"):
        t = "r80k"
    k = (t, p)
    if k not in _cache:
        f = O / f"{t}_{p}.json"; _cache[k] = None
        if f.exists() and EC.done(t, p):
            j = json.load(open(f)); _cache[k] = j["500"] if "500" in j else None
    return _cache[k]


def task(tags, p, n):
    for t in tags:
        r = tag(t, p)
        if r and n in r["tasks"] and r["tasks"][n].get("draws"):
            return r["tasks"][n], r
    return None, None


def arm(t, a, k, m="auc"):
    v = [mean(x[m] for x in d[a][k].values()) for d in t["draws"].values() if d.get(a, {}).get(k)]
    return float(np.mean(v)) if v else None


CV = {}
def cv5_delta(p, n, size=500):
    """moved AUROC change from the held-out to the cv5 ridge strength (apply_cv5_seven.py)"""
    tg = "r71alpha" if size == 500 else "r71alpha250"
    items = ["al70_250"] if size == 250 else ["al70h"] if n == "high_stakes" else ["al70"]
    if not EC.done(tg, p, items):
        return 0.0
    if (tg, p) not in CV:
        f = O / f"{tg}_{p}.json"; CV[tg, p] = json.load(open(f)) if f.exists() else None
    R = CV[tg, p]
    if R is None or all(t["picks"]["cv5"] == t["picks"]["held"] for t in R["translators"].values()) or n not in R["tasks"]:
        return 0.0
    au = lambda d: mean(v["auc"] for v in d.values()); dr = R["tasks"][n]["draws"]
    return mean(au(dr[d]["cv5"]) - au(dr[d]["held"]) for d in dr)


def k300(p, n):
    if "llama70b" in p:
        t, _ = task(["r80k"], p, n); return arm(t, "scratch", "300") if t else None
    f = O / f"r73k300_{p}.json"
    if not f.exists():
        return None
    t = json.load(open(f))["tasks"].get(n)
    if not t or len(t.get("draws", {})) < 3 or not all("300" in d["scratch"] for d in t["draws"].values()):
        return None
    return arm(t, "scratch", "300")


THR = {}
for tg in ("r54six", "r54sixaxis", "r54hs", "r54c200", "r54c200hs"):
    for f in sorted(O.glob(f"{tg}_*__*.json")):
        if f.name.endswith(".partial.json"):
            continue
        r = json.load(open(f)); p = f.stem[len(tg) + 1:]
        if not r.get("done") or p not in PAIRS:
            continue
        if tg.startswith("r54c200"):
            for n, e in r["beh"].items():
                for dr, d in e.get("draws", {}).items():
                    if "200" in d["c"] and n in THR.get(p, {}) and dr in THR[p][n].get("draws", {}):
                        THR[p][n]["draws"][dr]["c"]["200"] = d["c"]["200"]
        else:
            THR.setdefault(p, {}).update(r["beh"])


def thr_cells(p, n):
    b = THR.get(p, {}).get(n)
    if not b or "skipped" in b:
        return None
    D = list(b["draws"].values()); out = {}
    for ts in b["tests"]:
        c = {a: [mean(d[a][ts]["fpr"] for d in D), mean(d[a][ts]["tpr"] for d in D)] for a in ("a", "d")}
        for k in ("20", "50", "100", "200"):
            ds = [d["c"][k][ts] for d in D if k in d["c"]]
            if ds:
                c[f"c{k}"] = [mean(x["fpr"] for x in ds), mean(x["tpr"] for x in ds)]
        c["e"] = [b["new"]["e"][ts]["fpr"], b["new"]["e"][ts]["tpr"]]; c["orM"] = mean(d["oracle"][ts] for d in D); c["orN"] = b["new"]["oracle"][ts]
        out[ts] = c
    return out


def size_points(p):
    """chat count -> task -> moved AUROC (held strength below 250 chats, cv5 at 250 and 500, as the paper) and tokens_B"""
    out = {}
    f = O / f"r55size_{p}.json"
    if not f.exists() or not EC.done("r55size", p):
        return out
    R = json.load(open(f)); fh = O / f"r76hssize_{p}.json"
    if fh.exists() and EC.done("r76hssize", p):
        for z, v in json.load(open(fh)).items():
            if z in R and "high_stakes" in v["tasks"]:
                R[z]["tasks"]["high_stakes"] = v["tasks"]["high_stakes"]; R[z]["translators_hs"] = v["translators"]
    if "500" in R:
        t, r = task(["r63hs"], p, "high_stakes")
        if t:
            R["500"]["tasks"]["high_stakes"] = t; R["500"]["translators_hs"] = r["translators"]
    for z, v in R.items():
        pts = {}
        for n, t in v["tasks"].items():
            if n not in TASKS or len(t.get("draws", {})) < 3:
                continue
            m = mean(mean(x["auc"] for x in d["moved0"].values()) for d in t["draws"].values())
            if int(z) in (250, 500):
                m += cv5_delta(p, n, int(z))
            tr = v.get("translators_hs") if n == "high_stakes" else v["translators"]
            pts[n] = dict(moved=m, tokens_B=mean(x["tokens_B"] for x in tr.values()))
        out[z] = pts
    return out


def pair_summary(p):
    S = dict(pair=p, source="research run files (exp 216), merged by reproduce/build_results_paper.py", tasks={}, size=size_points(p))
    for n in TASKS:
        t, r = task(MAIN[n], p, n)
        if t is None:
            continue
        St = list(t["rebuilt"]); D = list(t["draws"].values())
        mh = {m: mean(mean(d["moved0"][s][m] for s in St) for d in D) for m in ("auc", "t5")}
        e = dict(n_train=t["n_train"], tokens_B=mean(x["tokens_B"] for x in r["translators"].values()), moved_held=mh,
                 moved=dict(auc=mh["auc"] + cv5_delta(p, n), t5=mh["t5"]),
                 new_all={m: mean(v[m] for v in t["rebuilt"].values()) for m in ("auc", "t5")}, scratch={}, refit={})
        for k in ("10", "50", "200"):
            for a, key in (("scratch", "scratch"), ("l2sp", "refit")):
                if arm(t, a, k) is not None:
                    e[key][k] = dict(auc=arm(t, a, k), t5=arm(t, a, k, "t5"))
        for k in ("100", "500"):
            for tg in dict.fromkeys([KTAG.get(n, "r55k"), "r55k"]):
                tk, _ = task([tg], p, n)
                if tk and arm(tk, "l2sp", k) is not None:
                    for a, key in (("scratch", "scratch"), ("l2sp", "refit")):
                        if arm(tk, a, k) is not None:
                            e[key][k] = dict(auc=arm(tk, a, k), t5=arm(tk, a, k, "t5"))
                    break
        ta, _ = task(["r76hsk" if n == "high_stakes" else "r55k"], p, n)
        if ta and arm(ta, "l2sp", "all") is not None:
            e["refit"]["all"] = dict(auc=arm(ta, "l2sp", "all"), t5=arm(ta, "l2sp", "all", "t5"))
        x = k300(p, n) if n != "high_stakes" else None
        if n == "high_stakes":
            tk, _ = task(["r76hsk"], p, n); x = arm(tk, "scratch", "300") if tk else None
        if x is not None:
            e["scratch"]["300"] = dict(auc=x)
        if n == "high_stakes" and p in HS_K_LATE:
            for key in ("scratch", "refit"):
                e[key] = {k: v for k, v in e[key].items() if k in ("10", "50", "200")}
        c = thr_cells(p, n)
        if c:
            e["thr"] = dict(cells=c, n_dev_neg=THR[p][n].get("n_dev_neg"))
        S["tasks"][n] = e
    return S


def score_bundle():
    """draw-0 per-text scores of the paper's interval runs (r39ci, r51emoci, r63hsci; held-out ridge strength)"""
    A = {}; rows = 0
    for n in TASKS:
        tg = "r51emoci" if n.startswith("emotions_") else "r63hsci" if n == "high_stakes" else "r39ci"; base = None; reb = {}
        for p in PAIRS:
            f = O / f"scores/{tg}_{p}_{n}_500_0.npz"
            if not f.exists() or not EC.done(tg, p):
                continue
            z = np.load(f, allow_pickle=True); g = z["group"].astype(str)
            if base is None:
                ug = sorted(set(g)); gi = {x: i for i, x in enumerate(ug)}; base = (z["y"], g)
                # harmful output groups are the prompt texts: keep only their source and rank, which keeps the sort order (and so the bootstrap draws)
                names = [x.split("|")[0] + f"|{i:05d}" for i, x in enumerate(ug)] if n == "harmful_output" else ug
                A[f"{n}|y"] = z["y"].astype(np.int8); A[f"{n}|group"] = np.array([gi[x] for x in g], np.int32); A[f"{n}|groups"] = np.array(names); A[f"{n}|test"] = np.array(str(z["test"]))
            assert (z["y"] == base[0]).all() and (g == base[1]).all(), (n, p)
            A[f"{n}|{p}|moved_held"] = z["moved"].astype(np.float32); B = p.split("__")[1]
            if B in reb and np.allclose(reb[B], z["rebuilt"], atol=1e-6):
                continue
            if B in reb:   # retrained detector differs between pairs into B: keep it per pair
                A[f"{n}|{p}|rebuilt"] = z["rebuilt"].astype(np.float32); continue
            reb[B] = z["rebuilt"]; A[f"{n}|{B}|rebuilt"] = z["rebuilt"].astype(np.float32); rows += len(z["y"])
    part = lambda k: "emotions" if k.startswith("emotions_") else k.split("|")[0]   # one file per behaviour, each under 5 MB
    for q in sorted({part(k) for k in A}):
        sub = {k: v for k, v in A.items() if part(k) == q}
        np.savez_compressed(DST / f"scores_draw0_{q}.npz", **sub); print(f"scores_draw0_{q}.npz", len(sub), "arrays", flush=True)


if __name__ == "__main__":
    for i, p in enumerate(PAIRS):
        S = pair_summary(p); json.dump(S, open(DST / "pairs" / f"{p}.json", "w"), separators=(",", ":"))
        print(f"[{i + 1}/{len(PAIRS)}] {p}: {len(S['tasks'])} tasks, sizes {sorted(S['size'], key=int)}", flush=True)
    score_bundle()
    ci = json.load(open(FIG / "fig_topup_eight_cv5_ci_new.json")); json.dump(dict(source="paper/figures/fig_topup_eight_cv5_ci_new.json (exp 216 ci_eight.py)", mean=ci["mean"], diff=ci.get("diff")), open(DST / "topup_ci.json", "w"), indent=1)
