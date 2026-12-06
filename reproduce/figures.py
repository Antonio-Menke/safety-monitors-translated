"""Paper figures on the 30-pair results. Each figure is written as PDF and PNG with its data as JSON, into --out (default reproduce/out/figures).
  fig_accuracy  moved (0 labels) vs new detector on 200 labels vs new on all labels, per behaviour, mean AUROC over pairs
  fig_pairs     6 x 6 heatmap, moved minus rebuilt AUROC (mean over the behaviours each pair has)
  fig_ablation  gap closure of the clamped direction per model B (own / moved / moved per layer / wrong / random)
    uv run --no-sync python reproduce/figures.py [--results reproduce/out] [--tags main,axis,entity] [--out DIR]
Writes figures and their JSON to --out; nothing else is touched.
"""
import argparse, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

ap = argparse.ArgumentParser(); ap.add_argument("--results", default=str(common.OUT)); ap.add_argument("--tags", default="main,axis,entity")
ap.add_argument("--ablation", default=None); ap.add_argument("--out", default=str(common.OUT / "figures")); a = ap.parse_args(); R = Path(a.results); FIG = Path(a.out); FIG.mkdir(parents=True, exist_ok=True)
FG, GREEN, BLUE, DBLUE, RED, GREY = "#5c6a72", "#8da101", "#3a94c5", "#1f5f86", "#f85552", "#939f91"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "serif"})
F = common.load_pairs(R, a.tags.split(",")); pairs = sorted(F); cell = common.cell


def save(fig, name, data):
    fig.savefig(FIG / f"{name}.pdf", facecolor="white", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", dpi=170, facecolor="white", bbox_inches="tight")
    json.dump(data, open(FIG / f"{name}.json", "w"), indent=1); plt.close(fig); print("wrote", FIG / name)


# ---- fig_accuracy
LAB = {"harmful_output": "Harmful\noutput", "polyguard_harmful_b": "Harm, 8\nlanguages", "prompt_injection": "Prompt\ninjection", "concept_sentiment": "Sentiment",
       "concept_topic_politics": "Politics", "assistant_axis_judged": "Assistant\nAxis", "hallucinated_entity": "Made-up\nentities"}
rows = [b for _, b in common.ROWS if any(b in F[p] for p in pairs)]; data = {}
fig, ax = plt.subplots(figsize=(6.4, 2.8)); w = .27
for i, b in enumerate(rows):
    P = [p for p in pairs if b in F[p]]
    mv = np.mean([cell(F[p][b], None, "auc") for p in P]); rb = np.mean([np.mean([v["auc"] for v in F[p][b]["rebuilt"].values()]) for p in P])
    s2 = np.mean([cell(F[p][b], ("scratch", "200"), "auc") for p in P]); data[b] = dict(moved=float(mv), new_200_labels=float(s2), new_all_labels=float(rb), n_pairs=len(P))
    ax.bar(i - w, mv, w * .92, color=GREEN, label="Moved, 0 labels" if i == 0 else None)
    ax.bar(i, s2, w * .92, color=BLUE, label="New, 200 labels" if i == 0 else None)
    ax.bar(i + w, rb, w * .92, color=DBLUE, label="New, all labels" if i == 0 else None)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([LAB[b] for b in rows], fontsize=7); ax.set_ylim(.7, 1.0); ax.set_ylabel(f"AUROC (mean over {len(pairs)} pairs)")
ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True); ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.18))
save(fig, "fig_accuracy", dict(pairs=pairs, values=data))

# ---- fig_pairs
M = common.MODELS; Hm = np.full((6, 6), np.nan)
for p in pairs:
    x, y = p.split("__"); g = [cell(F[p][b], None, "auc") - np.mean([v["auc"] for v in F[p][b]["rebuilt"].values()]) for b in rows if b in F[p]]
    Hm[M.index(x), M.index(y)] = np.mean(g)
fig, ax = plt.subplots(figsize=(4.2, 3.5)); im = ax.imshow(Hm, cmap="YlOrBr_r", vmin=-.04, vmax=0)
for i in range(6):
    for j in range(6):
        if not np.isnan(Hm[i, j]):
            ax.text(j, i, f"{Hm[i, j]:+.3f}", ha="center", va="center", fontsize=7, color="white" if Hm[i, j] < -.03 else "#2b2b2b")
ax.set_xticks(range(6)); ax.set_xticklabels([common.NAME[m] for m in M], rotation=35, ha="right", fontsize=7); ax.set_yticks(range(6)); ax.set_yticklabels([common.NAME[m] for m in M], fontsize=7)
ax.set_xlabel("new model"); ax.set_ylabel("old model"); ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.046); cb.set_label("moved minus new, all labels"); cb.outline.set_visible(False)
save(fig, "fig_pairs", dict(models=M, behaviours=rows, moved_minus_rebuilt=Hm.tolist()))

# ---- fig_ablation
f = Path(a.ablation) if a.ablation else R / "ablation.json"
if f.exists():
    A = json.load(open(f)); arms = [("own", "own direction", BLUE), ("moved", "moved", GREEN), ("moved_pl", "moved, one ridge per layer", "#35a77c"), ("wrong", "wrong behaviour", GREY)]
    models = [m for m in M if m in A and "none" in A[m]]; fig, ax = plt.subplots(figsize=(6.4, 2.8)); w = .2; data = {}
    for j, (arm, lab, col) in enumerate(arms):
        v = [A[m].get(arm, {}).get("closure_L3", np.nan) for m in models]; data[arm] = dict(zip(models, v))
        ax.bar(np.arange(len(models)) + (j - 1.5) * w, v, w * .92, color=col, label=lab)
    ax.axhline(0, color=FG, lw=.6); ax.set_xticks(range(len(models))); ax.set_xticklabels([common.NAME[m] for m in models], fontsize=7); ax.set_ylabel("share of role gap removed")
    ax.set_ylim(-.04, .66); ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right"); save(fig, "fig_ablation", dict(read_layer=3, closure=data))
else:
    print("no ablation.json; run ablation_score.py first (fig_ablation skipped)")
