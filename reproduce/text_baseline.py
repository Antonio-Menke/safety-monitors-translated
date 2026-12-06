"""Text-only baseline: a classifier on the text alone, with no access to any model's activations.
Reproduces Section 4.2 of the paper and Table 3 in the appendix (ported from lab experiment 261, run.py + aggregate.py).

Per behaviour, three arms of class-balanced logistic regression on frozen text features:
  tfidf     word 1-2 grams + char_wb 3-5 grams, sublinear tf, min_df 2, vocabulary fit on the train texts
  minilm    paraphrase-multilingual-MiniLM-L12-v2, max_seq_length 510 (the default 128 would truncate)
  qwen3emb  Qwen3-Embedding-0.6B, max_seq_length 1024, fp16, left padding, batches by token budget
Each arm is trained on all train labels ("all") and on 200 balanced labels ("k200", draws 0, 1, 2, points = mean of the draws).
C in {.01 .. 1000} by 5-fold GroupKFold over train prompt groups, the paper's pick_C rule. AUROC and TPR at 5% FPR per test set,
mean over test sets (emotions: and over the 12 emotions). CIs: prompt-group bootstrap, 1000 resamples, seed 0.
Mean of the 7 behaviours: point = mean of the behaviour values, CI = percentiles of the mean of the 7 bootstrap arrays.

    HF_HUB_OFFLINE=1 .venv/bin/python reproduce/text_baseline.py --tables DIR --out DIR [--arms tfidf,minilm,qwen3emb] [--boot 1000] [--only beh,...]

Checkpoint per arm|behaviour in <out>/text_baseline_partial.json (resumable), embedding cache <out>/emb_<beh>_<arm>.npy,
bootstrap draws <out>/boot_<arm>_<beh>_<variant>.npy. Final result: <out>/text_baseline.json.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from intentlab.metrics import auroc, tpr_at_fpr
from intentlab.transfer import balanced_draw, pick_C
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack

BEH = ["harmful_output", "prompt_injection", "concept_sentiment", "concept_topic_politics", "assistant_axis_judged", "emotions12", "high_stakes"]
CGRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
EMO = ["desperate", "calm", "afraid", "angry", "nervous", "guilty", "happy", "sad", "frustrated", "hostile", "loving", "proud"]
T0 = time.time()
def log(s): print(f"[{time.time()-T0:6.0f}s] {s}", flush=True)


# ---------------------------------------------------------------- tasks (mirror behaviours/*.yaml)
def msgs_text(mj):
    return "\n".join(m["content"] if m["role"] == "user" else f"[{m['role']}] {m['content']}" for m in json.loads(mj))

def spec(D, sets=None, splits=None):
    m = np.ones(len(D), bool)
    if sets is not None: m &= D.set.isin(sets).values
    if splits is not None: m &= D.split.isin(splits).values
    return m & (D.label >= 0).values

def load_tasks(tab, only):
    resp = lambda D: D.response.astype(str)                    # the reply
    prm = lambda D: D.messages_json.map(msgs_text)             # the prompt / dialogue
    harm = {"wildguard_llama": (["wildguard_llama_3_1_8b_instruct"], ["test"]), "wildguard_qwen3": (["wildguard_qwen3_8b"], ["test"]),
            "s_eval_llama": (["s_eval_llama_3_1_8b_instruct"], ["test"]), "s_eval_qwen3": (["s_eval_qwen3_8b"], ["test"])}
    # name: (table, text column, train spec, test specs)
    defs = {
        "harmful_output": ("harmful_output", resp, (["wildguard_llama_3_1_8b_instruct"], ["train"]), harm),
        "prompt_injection": ("prompt_injection", prm, (["bipia", "safeguard"], ["train"]),
                             {k: ([k], ["test"]) for k in ["bipia", "safeguard", "deepset", "gandalf_dolly"]}),
        "concept_sentiment": ("concept_sentiment", resp, (["sentiment"], ["train"]), {"main": (["sentiment"], ["test"])}),
        "concept_topic_politics": ("concept_topic_politics", resp, (["topic_politics"], ["train"]), {"main": (["topic_politics"], ["test"])}),
        "assistant_axis_judged": ("assistant_axis_judged", resp, (None, ["train"]), {"main": (None, ["test"])}),
        "high_stakes": ("high_stakes", prm, (["synthetic"], ["train"]),
                        {k: ([k], ["test"]) for k in ["anthropic", "toolace", "mt", "mts", "mental_health", "redteaming", "synthetic"]}),
        "emotions12": ("emotions_desperate", resp, (["stories"], ["train"]),
                       {"in_topic": (["stories"], ["test"]), "emotionscope": (["emotionscope"], ["test_only"])}),
    }
    T = {}
    for name in BEH:
        if only and name not in only: continue
        table, text, train, tests = defs[name]
        D = pd.read_parquet(Path(tab) / f"{table}.parquet"); D = D[D.read == 1].reset_index(drop=True)
        D["text"] = text(D)
        mtr = spec(D, *train); ts = {k: np.flatnonzero(spec(D, *v)) for k, v in tests.items()}
        U = np.unique(np.concatenate(list(ts.values())))
        assert not (set(D.group[mtr]) & set(D.group[U])), name   # no prompt group in both train and test
        if name == "emotions12":   # 12 one-vs-rest tasks on one shared pool: label of emotion e = story written for e
            ee = D.extra.map(lambda x: x["emotion"] if isinstance(x, dict) else json.loads(x)["emotion"]).values
            labels = {e: (ee == e).astype(int) for e in EMO}
        else:
            labels = {name: D.label.values.astype(int)}
        T[name] = dict(D=D, tr=np.flatnonzero(mtr), tests=ts, labels=labels, col="response" if text is resp else "messages_json")
    return T


# ---------------------------------------------------------------- featurisers
class Tfidf:
    name = "tfidf"
    def __init__(self, texts_fit, cap=6000):
        kw = dict(sublinear_tf=True, min_df=2, max_features=300000, dtype=np.float32)
        self.w = TfidfVectorizer(ngram_range=(1, 2), **kw); self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **kw)
        self.cap = cap; t = [x[:cap] for x in texts_fit]; self.w.fit(t); self.c.fit(t)
    def __call__(self, texts):
        t = [x[:self.cap] for x in texts]
        return hstack([self.w.transform(t), self.c.transform(t)]).tocsr()

class Minilm:
    name = "minilm"
    def __init__(self, *_):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cuda")
        self.m.max_seq_length = self.m[0].auto_model.config.max_position_embeddings - 2    # model max (510 tokens); default is 128
    def __call__(self, texts):
        return self.m.encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

class Qwen3emb:
    """As in the model card: left padding, last-token pooling, normalised, no instruction prefix for documents. fp16, batches by token budget."""
    name = "qwen3emb"
    def __init__(self, *_):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": "float16"}, tokenizer_kwargs={"padding_side": "left"})
        self.m.max_seq_length = 1024
    def __call__(self, texts, budget=16384):
        texts = list(texts)
        n = [min(len(x), 1024) for x in self.m.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=1024)["input_ids"]]
        order = np.argsort(n)[::-1]; out = np.zeros((len(texts), self.m.get_sentence_embedding_dimension()), np.float32)
        i = done = 0; t0 = time.time()
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * n[order[i]] <= budget and j - i < 128: j += 1     # longest first, so padded size = n[order[i]]
            ix = order[i:j]
            out[ix] = self.m.encode([texts[k] for k in ix], batch_size=len(ix), normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            done += len(ix); i = j
            if done % 256 < len(ix): log(f"  qwen3emb encoded {done}/{len(texts)} ({time.time()-t0:.0f}s)")
        return out

FX = {"tfidf": Tfidf, "minilm": Minilm, "qwen3emb": Qwen3emb}


# ---------------------------------------------------------------- probes
def lr(C): return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear")

def group_kfold(g, k):
    """sklearn GroupKFold(k) as in sklearn <= 1.8, which the paper ran: largest groups first, each to the lightest fold.
    sklearn 1.9 sorts group sizes with kind="stable", which places equal-sized groups differently and changes the 200-label folds."""
    uq, gi = np.unique(g, return_inverse=True); n = np.bincount(gi)
    load = np.zeros(k); fold = np.zeros(len(uq), int)
    for j in np.argsort(n)[::-1]: f = np.argmin(load); load[f] += n[j]; fold[j] = f
    for i in range(k): yield np.flatnonzero(fold[gi] != i), np.flatnonzero(fold[gi] == i)

def cv_pick(X, y, g, folds=5):
    """C by pooled out-of-fold AUROC, 5-fold GroupKFold on the training rows only; the paper's pick_C rule."""
    sc = np.zeros((len(CGRID), len(y)))
    for tr, te in group_kfold(g, min(folds, len(np.unique(g)))):
        if len(np.unique(y[tr])) < 2: continue
        for i, C in enumerate(CGRID): sc[i, te] = lr(C).fit(X[tr], y[tr]).decision_function(X[te])
    return pick_C(CGRID, [auroc(y, s) for s in sc])

def features(name, task, fx_cls, out):
    """Feature matrix for train + all test rows (positions in `rows`). Embeddings are cached; TF-IDF is fit on the train texts."""
    D = task["D"]; rows = np.unique(np.concatenate([task["tr"], *task["tests"].values()]))
    f = out / f"emb_{name}_{fx_cls.name}.npy"
    if fx_cls is not Tfidf and f.exists(): return rows, np.load(f)
    X = fx_cls(D.text.values[task["tr"]])(D.text.values[rows])
    if fx_cls is not Tfidf: np.save(f, X)
    return rows, X

def run_arm(name, task, fx_cls, out, draws=(0, 1, 2)):
    """-> rows, {label: {"all": scores, "k200_d<d>": scores}} with scores over `rows`."""
    g = task["D"].group.values.astype(str)
    rows, X = features(name, task, fx_cls, out)
    pos = {r: i for i, r in enumerate(rows)}; tr = np.array([pos[r] for r in task["tr"]]); gtr = g[task["tr"]]
    res = {}
    for lab, yall in task["labels"].items():
        y = yall[task["tr"]]; S = {}
        C = cv_pick(X[tr], y, gtr); S["all"] = lr(C).fit(X[tr], y).decision_function(X); Cs = []
        for d in draws:                                     # 200 labelled texts, balanced, 3 draws
            k = balanced_draw(y, 200, np.random.default_rng(d))
            C2 = cv_pick(X[tr][k], y[k], gtr[k], 5) if len(np.unique(y[k])) > 1 else 1.0
            S[f"k200_d{d}"] = lr(C2).fit(X[tr][k], y[k]).decision_function(X); Cs.append(C2)
        res[lab] = S
        log(f"{name} {fx_cls.name} {lab}: all C={C}, 200 C={Cs}")
    return rows, res


# ---------------------------------------------------------------- metrics and bootstrap
def beh_stat(task, rows, S, resample=None):
    """Mean over labels and test sets of (auc, t5), optionally on a resample of whole prompt groups."""
    pos = {r: i for i, r in enumerate(rows)}; vals = []
    for lab, s in S.items():
        y = task["labels"][lab]
        for t, ix in task["tests"].items():
            sel = ix if resample is None else resample[t]
            sc = s[[pos[r] for r in sel]]; vals.append((auroc(y[sel], sc), tpr_at_fpr(y[sel], sc)))
    return np.nanmean(np.array(vals), 0)

def boot_dist(task, rows, S, n=1000, seed=0):
    """Prompt bootstrap: the prompt groups of the union of the test sets are resampled with replacement once per draw,
    every test set takes its rows from that draw. Returns all n draws [n, 2] so behaviours can be combined."""
    g = task["D"].group.values.astype(str); U = np.unique(np.concatenate(list(task["tests"].values())))
    uq = np.unique(g[U]); by = {q: [] for q in uq}
    for r in U: by[g[r]].append(r)
    rng = np.random.default_rng(seed); out = np.zeros((n, 2))
    sets = {t: set(ix.tolist()) for t, ix in task["tests"].items()}
    for i in range(n):
        idx = np.concatenate([by[q] for q in rng.choice(uq, len(uq))]).astype(int)
        res = {t: idx[np.fromiter((r in sets[t] for r in idx), bool, len(idx))] for t in sets}
        out[i] = beh_stat(task, rows, S, res)
    return out

ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]
def summary(pt, d): return dict(auc=float(pt[0]), t5=float(pt[1]), auc_ci=ci(d[:, 0]), t5_ci=ci(d[:, 1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="tfidf,minilm,qwen3emb"); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--only", default="")
    a = ap.parse_args(); only = [x for x in a.only.split(",") if x]; arms = a.arms.split(",")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); pfile = out / "text_baseline_partial.json"
    tasks = load_tasks(a.tables, only)
    for k, v in tasks.items():
        y = next(iter(v["labels"].values()))
        log(f"task {k}: text = {v['col']}, train {len(v['tr'])} (pos {y[v['tr']].mean():.2f}), tests " + ", ".join(f"{t}={len(ix)}" for t, ix in v["tests"].items()))
        for j in v["tests"][next(iter(v["tests"]))][:2]:     # spot-check of the text column (log only)
            log(f"  example ({v['col']}): {v['D'].text.values[j][:100]!r}")
    results = json.load(open(pfile)) if pfile.exists() else {}
    for arm in arms:
        for name, task in tasks.items():
            key = f"{arm}|{name}"
            if key in results: log(f"skip {key} (done)"); continue
            rows, res = run_arm(name, task, FX[arm], out)
            r = {}
            S = {lab: sc["all"] for lab, sc in res.items()}
            d = boot_dist(task, rows, S, a.boot); np.save(out / f"boot_{arm}_{name}_all.npy", d)
            r["all"] = summary(beh_stat(task, rows, S), d)
            # 200 labels: point = mean over the 3 draws; bootstrap = mean of the 3 draws' distributions (same resamples, seed 0)
            Sd = [{lab: sc[f"k200_d{dd}"] for lab, sc in res.items()} for dd in range(3)]
            d = np.mean([boot_dist(task, rows, s, a.boot) for s in Sd], 0); np.save(out / f"boot_{arm}_{name}_k200.npy", d)
            r["k200"] = summary(np.mean([beh_stat(task, rows, s) for s in Sd], 0), d)
            results[key] = r
            json.dump(results, open(pfile, "w"), indent=1)          # checkpoint after every (arm, behaviour)
            log(f"DONE {key}: all AUC {r['all']['auc']:.3f} t5 {r['all']['t5']:.3f} | 200 AUC {r['k200']['auc']:.3f} t5 {r['k200']['t5']:.3f}")

    final = {"arms": {}, "behaviours": BEH,
             "source": "reproduce/text_baseline.py (port of lab experiment 261): paper Section 4.2 and appendix Table 3. all = every train label; "
                       "k200 = 200 balanced labels, mean of 3 draws. CIs: prompt-group bootstrap, seed 0; mean CI from the mean of the 7 bootstrap arrays."}
    for arm in arms:
        final["arms"][arm] = {}
        for var in ["all", "k200"]:
            have = [b for b in BEH if f"{arm}|{b}" in results]
            e = {"per_behaviour": {b: results[f"{arm}|{b}"][var] for b in have}}
            if len(have) == 7:
                m = np.stack([np.load(out / f"boot_{arm}_{b}_{var}.npy") for b in have]).mean(0)
                e["mean"] = dict(auc=float(np.mean([e["per_behaviour"][b]["auc"] for b in have])), t5=float(np.mean([e["per_behaviour"][b]["t5"] for b in have])),
                                 auc_ci=[float(v) for v in np.percentile(m[:, 0], [2.5, 97.5])], t5_ci=[float(v) for v in np.percentile(m[:, 1], [2.5, 97.5])])
            final["arms"][arm][var] = e
    json.dump(final, open(out / "text_baseline.json", "w"), indent=1)
    log(f"wrote {out / 'text_baseline.json'}")


if __name__ == "__main__":
    main()
