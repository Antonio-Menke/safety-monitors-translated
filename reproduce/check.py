"""Compare reproduced numbers with the paper's (expected.json). Skips whatever was not computed. Tolerance .0015 (the paper rounds to 3 digits; CI limits .002).
    uv run --no-sync python reproduce/check.py [--results reproduce/out] [--ablation PATH] [--pairs-ok N]
Exit 1 if any compared number is off."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
ap = argparse.ArgumentParser(); ap.add_argument("--results", default=str(common.OUT)); ap.add_argument("--ablation", default=str(common.HERE / "saved/ablation_stepA_6models.json"), help="default: the saved six-model result; pass out/ablation.json for a local recompute"); ap.add_argument("--tol", type=float, default=.0015)
ap.add_argument("--ci", default=None); a = ap.parse_args(); R = Path(a.results); E = json.load(open(common.HERE / "expected.json")); bad = n = 0


def chk(label, got, want, tol=a.tol):
    global bad, n
    n += 1; ok = abs(got - want) <= tol; bad += not ok; print(f"{'ok ' if ok else 'OFF'} {label:50s} got {got:.3f} want {want:.3f}")


f = R / "main_table.json"
FULL = False
if f.exists():
    M = json.load(open(f)); FULL = len(M["pairs"]) == 30; print(f"main table over {len(M['pairs'])} pairs" + ("" if FULL else "  -> PARTIAL RUN: the paper numbers are 30-pair means, so the main table and CIs are NOT compared (not a failure). Run run_all.sh all."))
    for b, e in E["main"].items():
        if FULL and b in M:
            chk(f"{b} moved AUROC", M[b]["m"], e["moved"][0]); chk(f"{b} moved TPR@5%", M[b]["t5"], e["moved"][1], .006); chk(f"{b} rebuilt AUROC", M[b]["r"], e["rebuilt"][0])
            if "scratch" in e:
                for k, v in zip(("s10", "s50", "s200"), e["scratch"]): chk(f"{b} scratch {k[1:]} labels", M[b][k], v)
f = Path(a.ci) if a.ci else R / "ci_summary.json"
if f.exists() and FULL:
    C = json.load(open(f))
    for b, (g, lo, hi) in E["ci_gap_auc"].items():
        if b in C: chk(f"{b} AUROC gap", C[b]["gap_auc"], g); chk(f"{b} gap CI low", C[b]["gap_auc_ci"][0], lo, .0025); chk(f"{b} gap CI high", C[b]["gap_auc_ci"][1], hi, .0025)
f = Path(a.ablation)
if f.exists():
    A = json.load(open(f))
    for m, arms in E["ablation_closure_L3"].items():
        for arm, v in arms.items():
            if m in A and arm in A[m] and "closure_L3" in A[m][arm]: chk(f"ablation {m} {arm} closure L3", A[m][arm]["closure_L3"], v, .006)
f = R / "exp219.json"
if f.exists():
    X = json.load(open(f)); print("side results exp 219 / 219b (moved, rebuilt AUROC)")
    for part, d in E["exp219_side"].items():
        for B, (mv, rb) in d.items():
            g = X[part].get(B)
            if g: chk(f"exp{part} {B} moved", g["moved_self"][0] if part == "219" else g["moved"][0], mv, .0015); chk(f"exp{part} {B} rebuilt", g["rebuilt_self"][0] if part == "219" else g["rebuilt"][0], rb, .0015)
print(f"{n - bad}/{n} match"); sys.exit(1 if bad else 0)
