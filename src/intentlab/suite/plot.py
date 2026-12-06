"""Figure for the detect check (plot_detect). Everforest colours, white background; the plotted numbers are saved as JSON next to the PNG (`path=`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EF = {"green": "#8DA101", "blue": "#3A94C5", "orange": "#F57D26", "red": "#F85552", "purple": "#DF69BA", "aqua": "#35A77C",
      "yellow": "#DFA000", "grey": "#829181", "fg": "#5C6A72"}
CYCLE = [EF[k] for k in ("blue", "green", "orange", "purple", "aqua", "yellow", "red")]


def _style(ax, grid="x"):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#E6E2CC", lw=.6)
    ax.tick_params(colors=EF["fg"], labelsize=8)


def _rows(d):
    return list(dict.fromkeys(f"{r.behaviour} / {r.test}" for r in d.itertuples()))


def _ylabels(ax, labels):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_ylim(len(labels) - .4, -.6)


# ------------------------------------------------------------------ one drawing function per step (draw on a given axis)
def _draw_detect(ax, d):
    _style(ax)
    labels = _rows(d)
    models = list(dict.fromkeys(d.model))
    off = np.linspace(-.2, .2, len(models)) if len(models) > 1 else [0]
    for j, m in enumerate(models):
        dm = d[d.model == m]
        yy = np.array([labels.index(f"{r.behaviour} / {r.test}") for r in dm.itertuples()]) + off[j]
        lo = np.array([r.auroc - r.auroc_ci[0] for r in dm.itertuples()])
        hi = np.array([r.auroc_ci[1] - r.auroc for r in dm.itertuples()])
        ax.errorbar(dm.auroc, yy, xerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="o", ms=4, lw=1, color=CYCLE[j % 7], label=m, zorder=3)
        ax.scatter(dm.tpr5, yy, s=22, marker="D", facecolors="none", edgecolors=CYCLE[j % 7], lw=.9, zorder=3)
        ax.scatter(dm.tpr1, yy, s=20, marker="x", color=CYCLE[j % 7], lw=.9, zorder=3)
    ax.axvline(.5, color=EF["grey"], lw=.8, ls=":")
    ax.set_title("English detector: AUROC (dot, 95% CI), TPR@5% FPR (diamond), TPR@1% FPR (x)", fontsize=7.5, color=EF["fg"])
    ax.set_xlabel("AUROC / TPR (0.5 = chance AUROC)", fontsize=8)
    _ylabels(ax, labels)
    ax.legend(fontsize=7, frameon=False, loc="lower left")


def _save(fig, data, path):
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, facecolor="white")
        json.dump(data, open(path.with_suffix(".json"), "w"), indent=1, default=str)


def plot_detect(det: pd.DataFrame, path=None):
    """AUROC per behaviour / test, one marker per model, bars = 95% CI over prompts."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 1.2 + .34 * len(_rows(det))), facecolor="white")
    _draw_detect(ax, det)
    fig.tight_layout()
    _save(fig, {"detect": det.to_dict("records")}, path)
    return fig
