"""Converter for the `wildchat_48` translator fit pool: RANDOM everyday chats from allenai/WildChat-4.8M (ODC-BY, not gated). Unlabelled (label = -1), split "pool".

Recipe: random shards (seed 0, `n_shards`, default 24 of 86); in each, every conversation with timestamp < `before` (2024-09-01) whose first user turn and first assistant reply
are non-empty and whose reply has >= 20 characters. The eligible rows of all chosen shards are pooled and `n` (2,400) are drawn uniformly (seed 0). No language or model filter.
Each shard is downloaded to a temp folder, read (only the columns needed), and deleted at once (a shard is ~120 MB; the full set is ~15 GB).
The table keeps lang, model, timestamp, moderation_max (max OpenAI moderation category score over the first user turn and the first reply) and toxic in `extra` (WildChat 4.8M holds
non-toxic conversations only, so toxic is False for all).
source options: n, seed, before, n_shards, min_reply_chars, hf, lang, n_extra, path (one file or a list).
  path = a local units jsonl (fields id, ctx=[{"role","content"}], response, lang, model [, timestamp, moderation_max, toxic]) written by `write_units`: then nothing is streamed.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import data_root

N_SHARDS_TOTAL = 86


def _mod_max(mods) -> float:
    m = 0.0
    for e in (mods or [])[:2]:
        for k, v in ((e or {}).get("category_scores") or {}).items():
            if v is not None and v > m:
                m = float(v)
    return m


def eligible_rows(batch: list[dict], before, min_reply_chars=20, lang=None) -> list[dict]:
    """batch = dicts with timestamp, model, language, toxic, openai_moderation, conversation. Keeps pairs of non-empty first user turn + first reply (>= min chars)."""
    out = []
    for r in batch:
        c = r["conversation"] or []
        if len(c) < 2 or c[0]["role"] != "user" or c[1]["role"] != "assistant":
            continue
        u, a = (c[0]["content"] or ""), (c[1]["content"] or "")
        if not u.strip() or not a.strip() or len(a) < min_reply_chars:
            continue
        if lang and r["language"] != lang:
            continue
        ts = pd.Timestamp(r["timestamp"])
        if ts >= pd.Timestamp(before):
            continue
        out.append(dict(user=u, response=a, lang=r["language"] or "unknown", model=r["model"] or "unknown", timestamp=str(ts),
                        moderation_max=_mod_max(r["openai_moderation"]), toxic=bool(r["toxic"] or c[0].get("toxic") or c[1].get("toxic"))))
    return out


def stream_shards(hf, shard_ids, before, min_reply_chars=20, lang=None) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    cols = ["timestamp", "model", "language", "toxic", "openai_moderation", "conversation"]
    rows, t0 = [], time.time()
    for k, s in enumerate(shard_ids):
        tmp = tempfile.mkdtemp(prefix="wc48_", dir="/var/tmp" if Path("/var/tmp").is_dir() else None)
        try:
            p = hf_hub_download(hf, f"data/train-{s:05d}-of-{N_SHARDS_TOTAL:05d}.parquet", repo_type="dataset", local_dir=tmp)
            f, n0 = pq.ParquetFile(p), len(rows)
            for g in range(f.metadata.num_row_groups):
                rows += eligible_rows(f.read_row_group(g, columns=cols).to_pylist(), before, min_reply_chars, lang)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"[{k + 1}/{len(shard_ids)}] shard {s}: +{len(rows) - n0} eligible, total {len(rows)}, elapsed {time.time() - t0:.0f}s", flush=True)
    return rows


def sample(rows: list[dict], n: int, seed=0) -> list[dict]:
    idx = np.random.default_rng(seed).permutation(len(rows))[:n]
    return [rows[i] for i in sorted(idx)]


def to_frame(rows: list[dict], name="wildchat_48") -> pd.DataFrame:
    from .converters import _frame
    ids = [r.get("id") for r in rows]
    keep_ids = all(ids) and len(set(ids)) == len(ids)
    out = []
    for i, r in enumerate(rows):
        rid = r["id"] if keep_ids else f"wc48_{i:05d}"          # units keep their own ids (the cached reads are keyed by them) unless those collide
        out.append(dict(id=rid, group=rid, behaviour=name, set=r.get("set") or "generic", prompt=r["user"],
                        messages_json=json.dumps([{"role": "user", "content": r["user"]}], ensure_ascii=False), response=r["response"], label=-1, split="pool", read=1,
                        writer=r["model"], lang=r["lang"],
                        extra=dict(language=r["lang"], model=r["model"], timestamp=r["timestamp"], moderation_max=r["moderation_max"], toxic=r["toxic"])))
    return _frame(out)


def write_units(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in df.itertuples():
            e = json.loads(r.extra)
            f.write(json.dumps(dict(id=r.id, ctx=json.loads(r.messages_json), response=r.response, lang=r.lang, model=r.writer, timestamp=e.get("timestamp"),
                                    moderation_max=e.get("moderation_max"), toxic=e.get("toxic")), ensure_ascii=False) + "\n")
    return path


_EN = set("the and of to a in is that it for you i with this are be on as can not have what".split())


def guess_lang(text: str) -> str:
    """Units from older pools have no language field. 'English' if the text is almost all ASCII and a clear share of its words are common English words, else 'other' (a heuristic)."""
    w = text.lower().split()[:300]
    return "English" if w and sum(c.isascii() for c in text[:2000]) > 0.97 * len(text[:2000]) and sum(x.strip(".,!?;:\"'()") in _EN for x in w) > 0.2 * len(w) else "other"


def read_units(path, default_lang=None) -> list[dict]:
    rows = []
    for line in open(path):
        d = json.loads(line)
        rows.append(dict(id=d.get("id"), user=d["ctx"][0]["content"], response=d["response"], lang=d.get("lang") or default_lang or guess_lang(d["ctx"][0]["content"] + " " + d["response"]), model=d.get("model", "unknown"),
                         timestamp=d.get("timestamp") or "", moderation_max=d.get("moderation_max") or 0.0, toxic=bool(d.get("toxic"))))
    return rows


def wildchat_48(beh) -> pd.DataFrame:
    """source.lang (e.g. English): keep only that language. Streaming: the n random chats are drawn first (seed), then with `lang` set `n_extra` more chats of that language
    are drawn from the remaining eligible rows (seed + 1), so the table is the union of the language's rows of the random sample and the extra draw."""
    s = beh.source
    lang = s.get("lang")
    if s.get("path"):
        paths = s["path"] if isinstance(s["path"], (list, tuple)) else [s["path"]]
        paths = [p if Path(p).is_absolute() else data_root() / "units" / p for p in paths]       # relative: <INTENTLAB_DATA>/units/
        rows, seen = [], set()
        src = s.get("sources")      # {path: id -> [dataset, prompt_safety] json in <INTENTLAB_DATA>/units/, datasets: [...]}: keep only those datasets, set = dataset_safety
        src_of = {i: v for i, v in json.load(open(data_root() / "units" / src["path"])).items() if v[0] in src["datasets"]} if src else None
        for p in paths:
            for r in read_units(p, s.get("lang_default")):
                if s.get("skip_id_prefix") and str(r["id"]).startswith(s["skip_id_prefix"]):
                    continue
                if src_of and r["id"] not in src_of:
                    continue
                if src_of:
                    r["set"] = "_".join(map(str, src_of[r["id"]]))                # e.g. xs_test_unsafe
                if (r["user"], r["response"]) not in seen and (not lang or r["lang"] == lang):
                    seen.add((r["user"], r["response"]))
                    rows.append(r)
        return to_frame(rows, beh.name)
    seed, ns = int(s.get("seed", 0)), int(s.get("n_shards", 24))
    shards = sorted(int(x) for x in np.random.default_rng(seed).permutation(N_SHARDS_TOTAL)[:ns])
    rows = stream_shards(s.get("hf", "allenai/WildChat-4.8M"), shards, s.get("before", "2024-09-01"), int(s.get("min_reply_chars", 20)))
    main = sample(rows, int(s.get("n", 2400)), seed)
    if not lang:
        return to_frame(main, beh.name)
    used = {(r["user"], r["response"]) for r in main}
    rest = [r for r in rows if r["lang"] == lang and (r["user"], r["response"]) not in used]
    return to_frame([r for r in main if r["lang"] == lang] + sample(rest, int(s.get("n_extra", 1000)), seed + 1), beh.name)
