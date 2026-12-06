"""Ablation reads (GPU, run on the machine that has model B). Reads assistant_axis TEST rows on model B while a direction is clamped at B's first three
read layers on every token: h <- h - (h.u - c) u, u a unit direction, c the mean projection of B's default (negative) train replies.
Arms (directions from ablation_dirs.py): none, moved, moved_pl, own, wrong, random0-2. Reads of all five depths go to <root>/<arm>/<model>/...;
ablation_score.py (CPU) scores them. Resumable (one ARM_OK file per arm). Ported from 218_ablation/ablate_reads.py.

    python reproduce/ablation_read.py --key qwen9b --hf Qwen/Qwen3.5-9B --dirs reproduce/out/ablation/dirs_qwen3_8b__qwen9b.npz --root <ablation root>
"""
import argparse, os, time
import numpy as np, torch, transformers
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--hf", required=True); ap.add_argument("--dirs", required=True)
ap.add_argument("--root", required=True); ap.add_argument("--arms", default="none,moved,own,wrong,random0,random1,random2"); ap.add_argument("--max-minutes", type=float, default=40)
a = ap.parse_args(); t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
Z = np.load(a.dirs); LAY = [int(x) for x in Z["layers"]]
from intentlab import suite
ARM = {"name": "none"}
_orig = transformers.AutoModelForCausalLM.from_pretrained.__func__
def _patched(cls, *args, **kw):
    mdl = _orig(cls, *args, **kw)
    if ARM["name"] == "none":
        return mdl
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
        o = mdl
        try:
            for p in path.split("."): o = getattr(o, p)
            if len(o) > 4: layers = o; break
        except AttributeError: pass
    for j, l in enumerate(LAY):
        u = torch.tensor(Z[f"{ARM['name']}_u{j}"], dtype=torch.float32, device=next(layers[l].parameters()).device); c = float(Z[f"{ARM['name']}_c{j}"])
        def hook(m, i, o, u=u, c=c):
            h = o[0] if isinstance(o, tuple) else o; hf = h.float(); hn = (hf - ((hf @ u) - c)[..., None] * u).to(h.dtype)
            return (hn,) + tuple(o[1:]) if isinstance(o, tuple) else hn
        layers[l].register_forward_hook(hook)
    log(f"arm {ARM['name']}: clamp hooks on layers {LAY}")
    return mdl
transformers.AutoModelForCausalLM.from_pretrained = classmethod(_patched)
b = suite.load("behaviours")["assistant_axis"]; D = b.rows()
m = np.zeros(len(D), bool)
for spec in b.tests.values(): m |= b.mask(D, spec)
Dt = D[m].reset_index(drop=True); log(f"assistant_axis: {len(Dt)} test rows")
b.layers = [.30, .43, .56, .69, .81]; b.paper_layer = None; b.rows = (lambda D=Dt: D)
for arm in a.arms.split(","):
    ok = os.path.join(a.root, arm, a.key, "ARM_OK")
    if os.path.exists(ok): continue
    ARM["name"] = arm; os.environ["INTENTLAB_READS"] = os.path.join(a.root, arm); log(f"=== arm {arm}")
    suite.extract({"assistant_axis": b}, a.key, hf_id=a.hf, max_minutes=a.max_minutes)
    open(ok, "w").write("ok\n"); log(f"arm {arm} done")
log("ABL_DONE")
