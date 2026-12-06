"""Main table (paper: moved vs rebuilt on 30 pairs). Mean over cross pairs and draws of moved@0 / rebuilt AUROC and TPR at 5% FPR, scratch at k labels,
worst pair, PolyGuard per language. Ported from analyse_r35.py + analyse_r41.py (+ axis and entity rows, which sit in their own tags).

    uv run --no-sync python reproduce/summarise.py [--results reproduce/out] [--tags r33new,r37new,r38axj,r41ent]
Output: <results>/main_table.json, printed table.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

ap = argparse.ArgumentParser(); ap.add_argument("--results", default=str(common.OUT)); ap.add_argument("--tags", default="r33new,r37new,r38axj,r41ent")
ap.add_argument("--fresh", default="r41fresh2", help="tag of the replication run on the second chat set ('' to skip)")
a = ap.parse_args(); R = Path(a.results)
F = common.load_pairs(R, a.tags.split(","))     # pair -> behaviour -> task
pairs = sorted(F); print(f"{len(pairs)} cross pairs")


cell = common.cell


out = {"pairs": pairs}
print(f"{'behaviour':26s}{'n':>3s} moved auc/t5   rebuilt auc/t5   scratch 10/50/200   worst pair (moved-rebuilt)")
for name, b in common.ROWS:
    P = [p for p in pairs if b in F[p]]
    if not P:
        continue
    rows = []
    for p in P:
        t = F[p][b]; reb = lambda m: float(np.mean([v[m] for v in t["rebuilt"].values()]))
        r = dict(pair=p, m=cell(t, None, "auc"), t5=cell(t, None, "t5"), r=reb("auc"), rt5=reb("t5"))
        for k in ("10", "50", "200"):
            r[f"s{k}"] = cell(t, ("scratch", k), "auc") if k in next(iter(t["draws"].values()))["scratch"] else np.nan
        rows.append(r)
    m = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k != "pair"}; m["n_pairs"] = len(P)
    w = min(rows, key=lambda r: r["m"] - r["r"]); m["worst"] = dict(pair=w["pair"], moved=w["m"], rebuilt=w["r"]); out[b] = m
    print(f"{name:26s}{len(P):3d}  {m['m']:.3f}/{m['t5']:.3f}    {m['r']:.3f}/{m['rt5']:.3f}    {m['s10']:.3f} {m['s50']:.3f} {m['s200']:.3f}    {w['m'] - w['r']:+.3f} ({w['pair']})")
b = "polyguard_harmful_b"; P = [p for p in pairs if b in F[p]]
if P:
    out["pgb_lang"] = {}; print("PolyGuard per language: moved / rebuilt AUROC")
    for l in F[P[0]][b]["rebuilt"]:
        mv = np.mean([np.mean([d["moved0"][l]["auc"] for d in F[p][b]["draws"].values()]) for p in P]); rb = np.mean([F[p][b]["rebuilt"][l]["auc"] for p in P])
        out["pgb_lang"][l] = dict(moved=float(mv), rebuilt=float(rb)); print(f"  {l}: {mv:.3f} / {rb:.3f}")
if a.fresh:                                      # replication on the second translator-chat set vs the standard run, same pairs
    FR = {Path(f).stem[len(a.fresh) + 1:]: json.load(open(f))["500"]["tasks"] for f in sorted(glob.glob(str(R / f"{a.fresh}_*__*.json")))}
    FR = {p: v for p, v in FR.items() if p.split("__")[0] != p.split("__")[1]}
    if FR:
        out["fresh"] = {}; print(f"fresh chat set ({len(FR)} pairs): moved AUROC fresh vs standard")
        for name, b in common.ROWS:
            P = [p for p in FR if b in FR[p] and p in F and b in F[p]]
            if P:
                fa = np.mean([cell(FR[p][b], None, "auc") for p in P]); sa = np.mean([cell(F[p][b], None, "auc") for p in P])
                out["fresh"][b] = dict(fresh=float(fa), standard=float(sa), n_pairs=len(P)); print(f"  {name:26s}{fa:.3f} vs {sa:.3f}  (n={len(P)})")
json.dump(out, open(R / "main_table.json", "w"), indent=1)
