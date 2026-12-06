"""Ablation readout (CPU). Reads taken on B with a direction clamped at B's early layers are scored with B's untouched own Assistant Axis detector at
read layers 3 and 4 (69% and 81% depth). Gap closure = 1 - gap_arm / gap_none, gap = mean score role - mean score default. Ported from score_abl.py.
Arms: none, moved (A's detector moved to B), moved_pl (one ridge per layer), own (B's own detector), wrong (another moved behaviour), random0-2.

    uv run --no-sync python reproduce/ablation_score.py --root <ablation reads root>      # root/<arm>/<model>/<reads name>/part_*.npz (written by ablation_read.py, GPU)
Arms or models whose reads are missing are skipped, so a partial cache gives a partial table. Output: <out>/ablation.json
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.setup_library_env()
os.chdir(common.HERE.parent)
import numpy as np
from intentlab import suite, transfer as T
from intentlab.transfer_data import _table
from intentlab.metrics import auroc

ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(common.ABL_ROOT)); ap.add_argument("--out", default=str(common.OUT / "ablation.json"))
ap.add_argument("--models", default=",".join(common.MODELS)); a = ap.parse_args(); R = Path(a.root)
ARMS = ["none", "moved", "moved_pl", "own", "wrong", "random0", "random1", "random2"]
b = suite.load("behaviours")["assistant_axis"]; res = {}
for key in a.models.split(","):
    D, X = _table(b, [key]); X = X[key]; tr, dv = b.mask(D, b.train), b.mask(D, b.dev); y = D.label.values
    dets = {L: T.train_detector(X[tr, L], y[tr], X[dv, L], y[dv]) for L in (3, 4)}      # B's own detector on unablated reads
    lab = dict(zip(D.id.astype(str), y)); res[key] = {}
    for arm in ARMS:
        fs = sorted((R / arm / key / b.reads_name).glob("part_*.npz"))
        if not fs:
            continue
        zs = [np.load(f, allow_pickle=True) for f in fs]; ids = np.concatenate([z["ids"] for z in zs]); Xa = np.concatenate([z["R"][:, 0] for z in zs])   # pool 0 = mean
        ya = np.array([lab.get(str(i), -1) for i in ids]); ok = ya >= 0; r = {"n": int(ok.sum())}
        for L, d in dets.items():
            s = d.score(Xa[ok, L].astype(np.float64)); r[f"auc_L{L}"] = float(auroc(ya[ok], s)); r[f"gap_L{L}"] = float(s[ya[ok] == 1].mean() - s[ya[ok] == 0].mean())
        res[key][arm] = r
    for arm, r in res[key].items():
        if "none" in res[key]:
            for L in (3, 4):
                r[f"closure_L{L}"] = 1 - r[f"gap_L{L}"] / res[key]["none"][f"gap_L{L}"]
        print(key, arm, {k: round(v, 3) for k, v in r.items()}, flush=True)
json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)
