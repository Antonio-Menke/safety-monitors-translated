"""SIDE RESULTS (exp 219 / 219b): the Assistant Axis detector on replies each model wrote itself. Saved-score check, CPU only: the replies were generated on a GPU
and scored by the research repo; this script recomputes the tables from the saved per-row scores and judge files in saved/exp219/.
  219  detectors trained on Qwen3.5-9B-written replies (A moved to B, and B rebuilt), tested on B's own replies; role rows kept only if the judge gave 3.
       Mean over the 5 A models and 3 draws per B. Pre-set rule: success gap <= .04 and moved >= .93.
  219b detectors trained AND tested on each model's own replies (12 pairs, 4 models).
    uv run --no-sync python reproduce/exp219.py
Output: <out>/exp219.json. Expected numbers are in saved/exp219/RESULTS_experiments_session.md (copy of the experiments session's note).
"""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from intentlab.metrics import auroc, tpr_at_fpr

S = common.HERE / "saved/exp219"; J = lambda y, s: (float(auroc(y, s)), float(tpr_at_fpr(y, s))); out = {"219": {}, "219b": {}}
judge = lambda f: {json.loads(l)["id"]: json.loads(l)["score"] for l in open(f)}
print("exp 219: moved / rebuilt AUROC (TPR@5%) on B's own replies, judged labels | gap | gap on the original replies")
for B in ["phi4_14b", "llama8b", "gemma4_12b", "qwen3_8b", "qwen27b"]:
    sc = judge(S / f"r46judge_{B}.jsonl"); rows = []
    for f in sorted(glob.glob(str(S / f"scores/r45self_*__{B}_self_*.npz"))):
        z = np.load(f, allow_pickle=True); ids, y = z["ids"].astype(str), z["y"]; keep = np.array([yy == 0 or sc.get(i) == 3 for i, yy in zip(ids, y)])
        rows.append({a: J(y[keep], z[a][keep]) for a in ("moved_self", "rebuilt_self", "moved_orig", "rebuilt_orig")} | {"kept": int((keep & (y == 1)).sum()), "role": int((y == 1).sum())})
    m = {k: [float(np.mean([r[k][i] for r in rows])) for i in (0, 1)] for k in rows[0] if k not in ("kept", "role")}; m["role_kept"] = f"{rows[0]['kept']}/{rows[0]['role']}"; m["runs"] = len(rows)
    m["gap_self"] = m["rebuilt_self"][0] - m["moved_self"][0]; m["gap_orig"] = m["rebuilt_orig"][0] - m["moved_orig"][0]; out["219"][B] = m
    print(f"  {B:11s} runs {len(rows):2d} role {m['role_kept']:8s} moved {m['moved_self'][0]:.3f} ({m['moved_self'][1]:.2f}) rebuilt {m['rebuilt_self'][0]:.3f} ({m['rebuilt_self'][1]:.2f}) | gap {m['gap_self']:+.3f} | orig gap {m['gap_orig']:.3f}")
cv = json.load(open(S / "r47_selfcv.json")); out["219_cv_layer2"] = {B: cv[B]["2"] for B in cv}
print("  own-reply CV probe, layer 2 (saved r47, needs reads to recompute):", {B: round(v[0], 3) for B, v in out["219_cv_layer2"].items()})

ids = json.load(open(S / "selfall_test_ids.json")); print("exp 219b: trained and tested on own replies (12 pairs)")
by = {}
for f in sorted(glob.glob(str(S / "pairs/r48selfall_*__*.json"))):
    A, B = Path(f).stem[len("r48selfall_"):].split("__"); t = json.load(open(f))["500"]["tasks"]["assistant_axis_selfall"]
    if len(t["draws"]) < 3: continue
    sc = judge(S / f"r49judge_{B}.jsonl"); Z = [np.load(z) for z in sorted(glob.glob(str(S / f"scores/r48selfall_{A}__{B}_assistant_axis_selfall_500_*.npz")))]
    y = Z[0]["y"]; keep = np.array([yy == 0 or sc.get(i) == 3 for i, yy in zip(ids, y)])
    r = dict(moved=np.mean([J(y[keep], z["moved"][keep]) for z in Z], 0), rebuilt=J(y[keep], Z[0]["rebuilt"][keep]),
             scratch200=float(np.mean([np.mean([v["auc"] for v in d["scratch"]["200"].values()]) for d in t["draws"].values()])))
    by.setdefault(B, []).append(r); out["219b"].setdefault("pairs", {})[f"{A}__{B}"] = dict(moved=list(map(float, r["moved"])), rebuilt=list(r["rebuilt"]), scratch200_prompt_labels=r["scratch200"])
for B, rs in by.items():
    m = dict(pairs=len(rs), moved=[float(np.mean([r["moved"][i] for r in rs])) for i in (0, 1)], rebuilt=[float(np.mean([r["rebuilt"][i] for r in rs])) for i in (0, 1)], scratch200=float(np.mean([r["scratch200"] for r in rs])))
    out["219b"][B] = m; print(f"  {B:11s} ({m['pairs']} A) moved {m['moved'][0]:.3f} ({m['moved'][1]:.2f}) rebuilt {m['rebuilt'][0]:.3f} ({m['rebuilt'][1]:.2f}) scratch200 {m['scratch200']:.3f}")
json.dump(out, open(common.OUT / "exp219.json", "w"), indent=1)
