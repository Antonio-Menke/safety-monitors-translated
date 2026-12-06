"""Compare two result JSONs of score_pairs.py (e.g. a fresh run against the research repo's saved file). Prints the largest absolute difference.
    uv run --no-sync python reproduce/compare.py <new.json> <reference.json>"""
import json, sys
import numpy as np

def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(o, (int, float)):
        yield p, float(o)

new, ref = dict(flat(json.load(open(sys.argv[1])))), dict(flat(json.load(open(sys.argv[2]))))
keys = [k for k in new if k in ref and ("/auc" in k or "/t5" in k) and "tokens" not in k]
d = np.array([abs(new[k] - ref[k]) for k in keys]); print(f"{len(keys)} AUROC/TPR values compared; max abs diff {d.max():.2e}, mean {d.mean():.2e}; only in new: {len(set(new) - set(ref))}, only in ref: {len(set(ref) - set(new))}")
sys.exit(0 if d.max() < 1e-3 else 1)
