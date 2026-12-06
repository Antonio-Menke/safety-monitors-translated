"""Summarise paper_pair.py results and compare them with the paper's per-pair numbers (reproduce/expected/fig_pairs_eight_cv5_perbeh.json).

    uv run --no-sync python reproduce/compare_paper.py --pairs qwen9b__gemma4_12b,gemma4_12b__qwen9b
    uv run --no-sync python reproduce/compare_paper.py --tag paper_smoke --pairs qwen9b__gemma4_12b

Per behaviour (emotions = mean of the 12 emotion sets) and pair: moved detector (0 labels), detector retrained on all labels ("new"), AUROC and
TPR at 5 % FPR, mean over test sets and chat draws. The paper file holds AUROC means over 3 draws for moved and new; the table shows the difference.
Writes <out>/compare_<tag>.json (input of the notebook's figures).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="qwen9b__gemma4_12b,gemma4_12b__qwen9b"); ap.add_argument("--tag", default="paper")
ap.add_argument("--out", default=str(common.OUT)); ap.add_argument("--paper", default=str(common.HERE / "expected/fig_pairs_eight_cv5_perbeh.json"))
ap.add_argument("--tol", type=float, default=0.01, help="largest AUROC difference to the paper that still counts as reproduced")
a = ap.parse_args()
P = json.load(open(a.paper))["behaviours"]
BEH = ["harmful_output", "prompt_injection", "concept_sentiment", "concept_topic_politics", "assistant_axis_judged", "high_stakes", "emotions12"]
NICE = dict(harmful_output="Harmful output", prompt_injection="Prompt injection", concept_sentiment="Sentiment", concept_topic_politics="Politics",
            assistant_axis_judged="Assistant Axis", high_stakes="High stakes", emotions12="Emotions (12)")


def arms(t):
    """moved / new-all / scratch k / refit k for one behaviour task: AUROC and TPR at 5 % FPR, mean over test sets and draws."""
    S = list(t["rebuilt"]); dr = list(t["draws"].values()); o = {}
    for m in ("auc", "t5"):
        o[f"moved_{m}"] = float(np.mean([np.mean([d["moved0"][s][m] for s in S]) for d in dr]))
        o[f"new_{m}"] = float(np.mean([t["rebuilt"][s][m] for s in S]))
        for arm in ("scratch", "l2sp"):
            for k in dr[0][arm]:
                o[f"{arm}{k}_{m}"] = float(np.mean([np.mean([d[arm][k][s][m] for s in S]) for d in dr if k in d[arm]]))
    o["draws"] = len(dr)
    return o


rows, bad = {}, []
print(f"{'behaviour':16s} {'pair':26s} {'moved':>7s} {'paper':>7s} {'diff':>7s} | {'new':>7s} {'paper':>7s} {'diff':>7s} | TPR moved/new")
for p in a.pairs.split(","):
    f = Path(a.out) / f"{a.tag}_{p}.json"
    if not f.exists():
        print(f"{p}: no results ({f})"); continue
    T = json.load(open(f))["500"]["tasks"]
    for b in BEH:
        names = [n for n in T if n.startswith("emotions_")] if b == "emotions12" else [b]
        names = [n for n in names if n in T and T[n].get("draws")]
        if not names:
            continue
        R = [arms(T[n]) for n in names]; r = {k: float(np.mean([x[k] for x in R if k in x])) for k in R[0]}
        r["n_sets"] = len(names)
        ref_m, ref_n = P[b]["moved"].get(p), P[b]["new"].get(p)
        r["paper_moved"], r["paper_new"] = ref_m, ref_n
        dm = r["moved_auc"] - ref_m if ref_m is not None else float("nan"); dn = r["new_auc"] - ref_n if ref_n is not None else float("nan")
        part = (b == "emotions12" and len(names) < 12) or r["draws"] < 3
        if not part and max(abs(dm), abs(dn)) > a.tol:
            bad.append((b, p, dm, dn))
        rows.setdefault(p, {})[b] = r
        print(f"{NICE[b]:16s} {p:26s} {r['moved_auc']:7.3f} {ref_m:7.3f} {dm:+7.3f} | {r['new_auc']:7.3f} {ref_n:7.3f} {dn:+7.3f} | "
              f"{r['moved_t5']:.2f}/{r['new_t5']:.2f}" + ("   (partial run: draws or emotion sets missing, not compared)" if part else ""))
json.dump(dict(tag=a.tag, tol=a.tol, rows=rows, off=bad), open(Path(a.out) / f"compare_{a.tag}.json", "w"), indent=1)
print(f"\n{'REPRODUCED' if not bad else 'DIFFERS'}: {len(bad)} behaviour-pair cells off by more than {a.tol} AUROC" + "".join(f"\n  {b} {p} moved {dm:+.3f} new {dn:+.3f}" for b, p, dm, dn in bad))
