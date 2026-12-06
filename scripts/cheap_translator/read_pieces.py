"""read the translator pool in PIECES. Same teacher-forced pass, template, layers and read tokens as the lab reader (intentlab.suite.reads.extract),
but the reply is also cut into K windows of WIN characters (plus one "rest" window), and the mean activation of every window is saved. Character windows are
the same text for every model, so window j of model A and window j of model B are a matched pair.
Outputs, both resumable:
  $INTENTLAB_READS/<key>/<reads_name>/part_XXX.npz   lab format {ids, R [n, 1, 5, d]}: the mean over all read tokens (what the lab reader writes as read 0)
  <out>/<key>/<reads_name>/part_XXX.npz              {ids, R [n, K+1, 5, d] float16 window means, ntok [n, K+1], ptok [n] prompt tokens}
usage (from the lab repo root): python read_pieces.py --key qwen9b --hf Qwen/Qwen3.5-9B --pools wildchat_48,wild_old --out <work dir>/pieces --max-minutes 30
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from intentlab import suite
from intentlab.suite import reads as RD

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True); ap.add_argument("--hf", required=True); ap.add_argument("--pools", default="wildchat_48,wild_old"); ap.add_argument("--out", required=True)
ap.add_argument("--max-minutes", type=float, default=30); ap.add_argument("--win", type=int, default=250); ap.add_argument("--k", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-ctx", type=int, default=3800); ap.add_argument("--chunk", type=int, default=300)
ap.add_argument("--ids-file", default="", help="read only the chats whose id is in this file"); ap.add_argument("--kq", type=int, default=0, help="v2: also save KQ windows (+1 rest) of WIN characters over the last user message (read anyway, so free samples)"); ap.add_argument("--no-lab", action="store_true", help="do not write the lab-format mean reads (they exist already)")
a = ap.parse_args(); t0 = time.time(); t_stop = t0 + a.max_minutes * 60
log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
P = suite.load("behaviours/pools"); K1 = a.k + 1
IDS = set(open(a.ids_file).read().split()) if a.ids_file else None
kw = {"enable_thinking": False} if "qwen" in a.hf.lower() else {}
log(f"loading {a.hf}")
tok = AutoTokenizer.from_pretrained(a.hf)
import os; _gpu = os.environ.get("READ_GPU_GIB") if a.hf in os.environ.get("READ_OFFLOAD_MODELS", "").split(",") else None  # small local GPU: keep bf16, offload the layers that do not fit to CPU (same numbers, slower)
mdl = AutoModelForCausalLM.from_pretrained(a.hf, dtype=torch.bfloat16, device_map="auto" if _gpu else "cuda", **({"max_memory": {0: f"{_gpu}GiB", "cpu": "80GiB"}} if _gpu else {})).eval()
layers = None
for path in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
    o = mdl
    try:
        for p in path.split("."):
            o = getattr(o, p)
        if len(o) > 4:
            layers = o; break
    except AttributeError:
        pass
assert layers is not None, "decoder layers not found"
NL = len(layers); store = {}; hooks = []; capped = False
for name in a.pools.split(","):
    b = P[name]; U = RD._units(b, None); U = [u for u in U if u["spans"][0][0] in IDS] if IDS is not None else U; U = U[:a.limit] if a.limit else U
    d_lab = RD.root() / a.key / b.reads_name; d_pc = Path(a.out) / a.key / b.reads_name; d_lab.mkdir(parents=True, exist_ok=True); d_pc.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in d_pc.glob("part_*.npz"):
        done |= set(np.load(f, allow_pickle=True)["ids"].tolist())
    part = len(list(d_pc.glob("part_*.npz"))); L = b.layer_indices(NL); mr = b.read.get("max_tokens", 512)
    assert b.read.get("tokens", "response") == "response"
    for h in hooks:
        h.remove()
    hooks = [layers[l].register_forward_hook((lambda l: lambda m, i, o: store.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0].to("cuda")))(l)) for l in L]
    meta = dict(model=a.hf, key=a.key, layers=L, n_layers=NL, d=mdl.config.get_text_config().hidden_size, read=b.read, pools=["mean"], win=a.win, k=a.k)
    meta["kq"] = a.kq; json.dump(meta, open(d_pc / "meta.json", "w"))
    if not a.no_lab:
        json.dump(meta, open(d_lab / "meta.json", "w"))
    bi, bF, bP, bN, bT, bQ, bNQ = [], [], [], [], [], [], []; n = bad = worst = 0; KQ1 = a.kq + 1

    def flush():
        global part, bi, bF, bP, bN, bT, bQ, bNQ
        if bi:
            pc = dict(ids=np.array(bi), R=np.stack(bP), ntok=np.array(bN, np.int16), ptok=np.array(bT, np.int32))
            if a.kq:
                pc.update(Rq=np.stack(bQ), ntokq=np.array(bNQ, np.int16))
            for d, kwargs in ((d_pc, pc),) + (() if a.no_lab else ((d_lab, dict(ids=np.array(bi), R=np.stack(bF)[:, None])),)):
                tmp = d / f"part_{part:03d}.tmp.npz"; np.savez_compressed(tmp, **kwargs); os.replace(tmp, d / f"part_{part:03d}.npz")
            part += 1; bi, bF, bP, bN, bT, bQ, bNQ = [], [], [], [], [], [], []

    log(f"{name} ({b.reads_name}): {len(U)} units, {len(done)} already done, layers {L} of {NL}")
    for u in U:
        sid, c0, c1, trim = u["spans"][0]
        if sid in done:
            continue
        if time.time() > t_stop:
            capped = True; break
        try:
            ps = tok.apply_chat_template(u["ctx"], tokenize=False, add_generation_prompt=True, **kw)
        except Exception as e:
            bad += 1
            if bad <= 2:
                log(f"{name}: template refuses a chat ({repr(e)[:100]})")
            continue
        p_tok = len(tok(ps, add_special_tokens=False)["input_ids"])
        if p_tok > a.max_ctx:
            continue
        enc = tok(ps + u["response"], add_special_tokens=False, return_offsets_mapping=True)
        T = min(len(enc["input_ids"]), p_tok + mr); ids, off = enc["input_ids"][:T], enc["offset_mapping"][:T]
        C0, C1 = len(ps) + c0, len(ps) + c1
        idx = [i for i in range(max(p_tok - 1, 1), T) if off[i][1] > C0 and off[i][0] < C1 and off[i][1] > off[i][0]]
        if trim and len(idx) > trim + 2:
            idx = idx[:-trim]
        if not idx:
            continue
        s0, s1 = idx[0], idx[-1] + 1
        with torch.no_grad():
            mdl.model(input_ids=torch.tensor([ids], device="cuda"))
        Hall = torch.stack([store[l] for l in L]).float(); H = Hall[:, s0:s1]                       # [5, tokens read, d], the lab reader's slice
        if a.kq:                                                                                    # windows over the last user message: same characters for every model
            uq = [m["content"] for m in u["ctx"] if m["role"] == "user" and isinstance(m["content"], str)]; q0 = ps.rfind(uq[-1]) if uq else -1
            qi = [i for i in range(p_tok) if q0 >= 0 and off[i][0] >= q0 and off[i][1] <= q0 + len(uq[-1]) and off[i][1] > off[i][0]]
            qm = torch.zeros(KQ1, Hall.shape[0], Hall.shape[2], device="cuda"); qc = torch.zeros(KQ1, dtype=torch.long, device="cuda")
            if qi:
                qw = torch.tensor([min((off[i][0] - q0) // a.win, a.kq) for i in qi], device="cuda"); qc = torch.bincount(qw, minlength=KQ1)
                qm = qm.index_add_(0, qw, Hall[:, qi].transpose(0, 1)) / qc.clamp(min=1)[:, None, None]
            bQ.append(qm.half().cpu().numpy()); bNQ.append(qc.cpu().numpy())
        win = torch.tensor([min(max((off[i][0] - C0) // a.win, 0), a.k) for i in range(s0, s1)], device="cuda")
        cnt = torch.bincount(win, minlength=K1)
        pm = torch.zeros(K1, H.shape[0], H.shape[2], device="cuda").index_add_(0, win, H.transpose(0, 1)) / cnt.clamp(min=1)[:, None, None]
        full = H.mean(1); back = (pm * cnt[:, None, None]).sum(0) / cnt.sum()
        worst = max(worst, float((back - full).abs().max() / (full.abs().max() + 1e-9)))            # the windows must add up to the lab mean
        bi.append(sid); bF.append(full.half().cpu().numpy()); bP.append(pm.half().cpu().numpy()); bN.append(cnt.cpu().numpy()); bT.append(p_tok); n += 1
        if n % 100 == 0:
            log(f"{name}: {n} read, {(time.time() - t0) / max(n, 1):.2f} s/unit overall, windows vs mean max rel diff {worst:.1e}")
        if len(bi) >= a.chunk:
            flush()
    flush()
    log(f"{name}: {'TIME CAP, rerun to continue' if capped else 'done'}, {n} units read now, {bad} refused by the template, windows vs mean max rel diff {worst:.1e}")
    if capped:
        break
log("PIECES_CAPPED" if capped else "PIECES_DONE")
