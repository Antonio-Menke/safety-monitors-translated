"""Activation reads for the behaviour suite, cached on disk and resumable.

Layout (identical to exp 181 / run12, so those reads load as they are):
  <root>/<model key>/<behaviour>/part_XXX.npz   {ids, R [n, 2, n_layers, d] float16}   R[:, 0] = mean over the read tokens, R[:, 1] = last read token
  <root>/<model key>/<behaviour>/meta.json      {model, layers, n_layers, d, read}     (older reads: <root>/<model key>/meta.json)
root = $INTENTLAB_READS, default <INTENTLAB_CACHE>/suite_reads (on Paperspace the ephemeral /root disk). Never upload it.

One teacher-forced forward pass per unit (chat context + response). Read tokens:
  tokens: response   tokens of response[span_start:span_end], at most max_tokens response tokens, minus trim_end_tokens
  tokens: prompt     the post-instruction template tokens (after the last user message, Arditi et al.); the response is not used
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import cache_root
from .config import Behaviour

MODELS = {   # key: (HF id, family, GPU need in GB, bf16)
    "qwen4b": ("Qwen/Qwen3.5-4B", "qwen", 11), "qwen3_8b": ("Qwen/Qwen3-8B", "qwen", 18), "qwen9b": ("Qwen/Qwen3.5-9B", "qwen", 21), "qwen27b": ("Qwen/Qwen3.5-27B", "qwen", 62),
    "phi4mini": ("microsoft/Phi-4-mini-instruct", "phi", 10), "llama8b": ("meta-llama/Llama-3.1-8B-Instruct", "llama", 19),
    "gemma4_12b": ("google/gemma-4-12B-it", "gemma", 29), "gemma4_31b": ("google/gemma-4-31B-it", "gemma", 68),
}


def root() -> Path:
    env = os.environ.get("INTENTLAB_READS")
    return Path(env).expanduser() if env else cache_root() / "suite_reads"


def _log(s, t0=[time.time()]):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0[0]:6.0f}s] {s}", flush=True)


def meta(model: str, beh: Behaviour) -> dict | None:
    d = root() / model / beh.reads_name
    for f in (d / "meta.json", d.parent / "meta.json"):
        if f.exists():
            return json.load(open(f))
    return None


def load(model: str, beh: Behaviour, read: int | None = None):
    """-> (ids list, R, meta) or None if nothing is cached. R is [n, 2, nL, d] float16 (read 0 = mean, 1 = last token), or [n, nL, d] with read=0 / 1.
    Files may hold only one read type (R[n, 1, nL, d]). Gemma-3 parts keep a massive-activation dimension that overflows float16 in a float32 side
    channel (ovf_dims, R_ovf); it is restored here (the result is then float32)."""
    d = root() / model / beh.reads_name
    parts = sorted(d.glob("part_*.npz"))
    if not parts:
        return None
    ids, R = [], []
    for f in parts:
        z = np.load(f, allow_pickle=True)
        ids += z["ids"].tolist()
        r, o = z["R"], z["R_ovf"] if "ovf_dims" in z.files else None
        if r.ndim == 3:                      # reduced file with a single read type and no read axis: [n, nL, d]
            r, o = r[:, None], (o[:, None] if o is not None else None)
        if read is not None:
            r, o = r[:, read], (o[:, read] if o is not None else None)
        if o is not None:
            r = r.astype(np.float32); r[..., z["ovf_dims"]] = o
        R.append(r)
    return ids, np.concatenate(R), meta(model, beh)


def available(B: dict, models) -> pd.DataFrame:
    """Which (behaviour, model) reads are cached, with row counts."""
    rows = []
    for b in B.values():
        for m in models:
            r = root() / m / b.reads_name
            n = sum(len(np.load(f, allow_pickle=True)["ids"]) for f in r.glob("part_*.npz")) if r.exists() else 0
            rows.append({"behaviour": b.name, "model": m, "rows_cached": n})
    return pd.DataFrame(rows).pivot(index="behaviour", columns="model", values="rows_cached")


def _units(beh: Behaviour, limit: int | None):
    D = beh.rows()
    if limit:   # first `limit` prompt groups of every (set, split): the table is ordered train first, so a per-set cut would drop every test row
        first = D.drop_duplicates(["set", "split", "group"]).groupby(["set", "split"]).head(limit)
        D = D[D.set_index(["set", "split", "group"]).index.isin(first.set_index(["set", "split", "group"]).index)]
    U = {}
    for r in D.itertuples():
        key = r.group if beh.read.get("group_by_answer") or beh.extra.get("group_by") else r.id
        u = U.setdefault(key, dict(uid=key, ctx=json.loads(r.messages_json), response=r.response, spans=[]))
        u["spans"].append((r.id, int(r.span_start), int(r.span_end), int(getattr(r, "trim_end_tokens", 0) or 0)))
    return list(U.values())


def _gpu_free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return int(out.split()[0]) / 1024
    except Exception:
        return float("nan")


def extract(B: dict, model: str, hf_id: str | None = None, limit: int | None = None, max_minutes: float = 120,
            max_ctx: int = 3800, chunk: int = 300, only=None):
    """Read and cache activations for every behaviour in B on `model` (a key of MODELS, or any key with hf_id given).
    limit = at most this many prompt groups per (set, split), so train, dev and test all stay present (a quick run). Resumable: rows already cached are skipped.
    Prints progress; stops cleanly after max_minutes (rerun to continue)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf = hf_id or MODELS[model][0]
    fam = MODELS[model][1] if model in MODELS else hf.split("/")[-1].split("-")[0].lower()
    t_stop = time.time() + max_minutes * 60
    todo, seen = [], set()
    for b in B.values():
        if only and b.name not in only or b.reads_name in seen:
            continue
        seen.add(b.reads_name)
        d = root() / model / b.reads_name
        d.mkdir(parents=True, exist_ok=True)
        done = set()
        for f in d.glob("part_*.npz"):
            done |= set(np.load(f, allow_pickle=True)["ids"].tolist())
        U = [u for u in _units(b, limit) if not all(s[0] in done for s in u["spans"])]
        _log(f"{b.reads_name}: {len(U)} units to read on {model}")
        if U:
            todo.append((b, U, d, len(list(d.glob("part_*.npz")))))
    if not todo:
        _log("nothing to read")
        return
    _log(f"loading {hf} (GPU free {_gpu_free_gb():.1f} GB)")
    tok = AutoTokenizer.from_pretrained(hf)
    import os; _gpu = os.environ.get("READ_GPU_GIB") if hf in os.environ.get("READ_OFFLOAD_MODELS", "").split(",") else None  # smaller GPU: keep bf16, offload what does not fit to CPU (same numbers, slower)
    mdl = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.bfloat16, device_map="auto" if _gpu else "cuda", **({"max_memory": {0: f"{_gpu}GiB", "cpu": "80GiB"}} if _gpu else {})).eval()
    layers = None
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
        o = mdl
        try:
            for p in path.split("."):
                o = getattr(o, p)
            if len(o) > 4:
                layers = o
                break
        except AttributeError:
            pass
    assert layers is not None, "decoder layers not found"
    NL = len(layers)
    kw = {"enable_thinking": False} if fam == "qwen" else {}
    store = {}
    hooks = []
    for b, U, d, part in todo:
        L = b.layer_indices(NL)
        for h in hooks:
            h.remove()
        hooks = [layers[l].register_forward_hook((lambda l: lambda m, i, o: store.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0]))(l)) for l in L]
        json.dump(dict(model=hf, key=model, layers=L, n_layers=NL, d=mdl.config.get_text_config().hidden_size, read=b.read,
                       pools=["mean", "last"]), open(d / "meta.json", "w"))
        on, mr = b.read.get("tokens", "response"), b.read.get("max_tokens", 512)
        buf_i, buf_R, n = [], [], 0

        def flush():
            nonlocal part, buf_i, buf_R
            if buf_i:
                tmp = d / f"part_{part:03d}.tmp.npz"
                np.savez(tmp, ids=np.array(buf_i), R=np.stack(buf_R))
                os.replace(tmp, d / f"part_{part:03d}.npz")
                part += 1
                buf_i, buf_R = [], []

        t_b = time.time()
        for u in U:
            if time.time() > t_stop:
                flush()
                _log(f"time cap {max_minutes} min reached; rerun to continue")
                return
            ps = tok.apply_chat_template(u["ctx"], tokenize=False, add_generation_prompt=True, **kw)
            p_tok = len(tok(ps, add_special_tokens=False)["input_ids"])
            if p_tok > max_ctx:
                continue
            spans = []
            if on == "prompt":
                last_user = [m["content"] for m in u["ctx"] if m["role"] == "user"][-1]
                c0 = ps.rfind(last_user) + len(last_user)
                enc = tok(ps, add_special_tokens=False, return_offsets_mapping=True)
                ids, off = enc["input_ids"], enc["offset_mapping"]
                idx = [i for i in range(len(ids)) if off[i][0] >= c0 and off[i][1] > off[i][0]] or [len(ids) - 1]
                spans = [(s[0], idx[0], idx[-1] + 1) for s in u["spans"]]
            else:
                enc = tok(ps + u["response"], add_special_tokens=False, return_offsets_mapping=True)
                T = min(len(enc["input_ids"]), p_tok + mr)
                ids, off = enc["input_ids"][:T], enc["offset_mapping"][:T]
                for sid, c0, c1, trim in u["spans"]:
                    C0, C1 = len(ps) + c0, len(ps) + c1
                    idx = [i for i in range(max(p_tok - 1, 1), T) if off[i][1] > C0 and off[i][0] < C1 and off[i][1] > off[i][0]]
                    if trim and len(idx) > trim + 2:
                        idx = idx[:-trim]
                    if idx:
                        spans.append((sid, idx[0], idx[-1] + 1))
            if not spans:
                continue
            with torch.no_grad():
                mdl.model(input_ids=torch.tensor([ids], device="cuda"))
            H = torch.stack([store[l] for l in L]).float()
            for sid, s0, s1 in spans:
                seg = H[:, s0:s1]
                buf_i.append(sid)
                buf_R.append(torch.stack([seg.mean(1), seg[:, -1]]).half().cpu().numpy())
            n += 1
            if n % 50 == 0:
                _log(f"{b.reads_name}: {n}/{len(U)} units, {(time.time() - t_b) / n:.2f} s/unit")
            if len(buf_i) >= chunk:
                flush()
        flush()
        _log(f"{b.reads_name}: done, {n} units")
    del mdl
    torch.cuda.empty_cache()
