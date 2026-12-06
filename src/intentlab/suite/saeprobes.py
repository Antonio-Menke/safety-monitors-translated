"""Converter for four CONCEPT detectors (not safety behaviours) from the SAE-Probes benchmark (Kantamneni, Engels et al. 2025, "Are Sparse Autoencoders Useful? A Case
Study in Sparse Probing", arXiv 2502.16681, repo github.com/JoshEngels/SAE-Probes). Purpose: test whether a translator fit on ordinary chats also moves detectors of
concepts that are not safety behaviours.

Source: the benchmark's raw texts (`cleaned_data/<n>_<tag>.csv`, columns prompt, [prompt_len], target), from the authors' Dropbox folder (one 2.6 GB zip of the whole
folder; `fetch_raw()` downloads it, pulls out the 4 files and deletes the zip). Files go to <INTENTLAB_DATA>/raw/saeprobes (never commit).
Concepts (source.concept):
  topic_politics  97_news_class.csv     Politics (1) vs Sport / Technology / Entertainment (0)   = the paper's dataset news_class_Politics (AG News headlines + text)
  code            159_code_Python.csv   a code chunk in Python (1) vs another programming language (0) = code_Python
  sentiment       92_glue_sst2.csv      SST-2 movie-review phrase, positive (1) vs negative (0)   = glue_sst2
  ai_text         94_ai_gen.csv         essay written by an AI (1) vs by a human (0)             = ai_gen
Per concept: exact duplicate texts dropped; n_train + n_dev + n_test rows (default 1000 / 200 / 400), every split class balanced; seed 0. Every row is its own `group`
(the benchmark has no prompt or document id; chunks of one code file or essays on one prompt may still be related, which a row-wise split cannot exclude).
Read: chat context [user: PROMPT], the text is the assistant reply (like emotions); the paper instead feeds the raw text to a base model and reads the LAST token
(max 1024 tokens, left-truncated). The suite stores mean and last read token; max_tokens in the YAML cuts the text to its first 256 tokens (paper: last 1024).
For storage, texts are cut to MAX_CHARS characters (only some code chunks are longer; 256 tokens is far below this).
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd

PROMPT = "Write some text."
MAX_CHARS = 6000
DROPBOX = "https://www.dropbox.com/scl/fo/lvajx9100jsy3h9cvis7q/AIocXXICIwHsz-HsXSekC3Y?rlkey=tq7td61h1fufm01cbdu2oqsb5&st=aorlnph5&dl=1"
FILES = {"topic_politics": "97_news_class.csv", "code": "159_code_Python.csv", "sentiment": "92_glue_sst2.csv", "ai_text": "94_ai_gen.csv"}


def _label(concept: str, d: pd.DataFrame) -> pd.Series:
    t = d.target
    return (t == "Politics").astype(int) if concept == "topic_politics" else t.astype(int)


def raw_dir():
    from .converters import raw_root
    return raw_root() / "saeprobes"


def fetch_raw(dest=None):
    """Download the authors' Dropbox folder (2.6 GB zip, needs about 3 GB free), extract the 4 csv files with 7z, delete the zip. The zip is streamed, so Python's
    zipfile cannot open it; `7z e` can. The download of the whole folder is the only way: Dropbox gives no single-file link."""
    import urllib.request
    dest = dest or raw_dir()
    dest.mkdir(parents=True, exist_ok=True)
    z = dest / "folder.zip"
    urllib.request.urlretrieve(DROPBOX, z)
    subprocess.run(["7z", "e", "-y", f"-o{dest}", str(z)] + [f"cleaned_data/{f}" for f in FILES.values()], check=False)
    z.unlink()
    return dest


def build(raw: pd.DataFrame, concept: str, name: str, n_train=1000, n_dev=200, n_test=400, seed=0) -> pd.DataFrame:
    """raw = one benchmark csv (columns prompt, target). Balanced splits; no text in two splits (duplicates dropped first)."""
    from .converters import _frame
    d = raw.dropna(subset=["prompt"]).copy()
    d["prompt"] = d.prompt.astype(str).str.strip()
    d = d[d.prompt.str.len() > 0].drop_duplicates("prompt").reset_index(drop=True)
    d["label"] = _label(concept, d)
    d = d[d.label.map(d.label.value_counts()) > 0]
    rng = np.random.default_rng(seed)
    need = {"train": n_train, "dev": n_dev, "test": n_test}
    pos, neg = (list(rng.permutation(d.index[d.label == v])) for v in (1, 0))
    picked, a, b = {}, 0, 0
    for sp, n in need.items():
        k = n // 2
        if a + k > len(pos) or b + k > len(neg):
            raise ValueError(f"{name}: not enough rows for {need} (have {len(pos)} positive, {len(neg)} negative after dedup)")
        for i in pos[a:a + k] + neg[b:b + k]:
            picked[i] = sp
        a += k; b += k
    ctx = json.dumps([{"role": "user", "content": PROMPT}], ensure_ascii=False)
    rows = []
    for i, sp in picked.items():
        r = d.loc[i]
        extra = dict(row=int(i), chars=len(r.prompt))
        if concept == "topic_politics":
            extra["topic"] = r.target
        rows.append(dict(id=f"sae_{concept}_{i}", group=f"sae_{concept}_{i}", behaviour=name, set=concept, prompt=PROMPT, messages_json=ctx, response=r.prompt[:MAX_CHARS],
                         label=int(r.label), writer="benchmark text", split=sp, read=1, extra=extra))
    return _frame(rows)


def saeprobes(beh) -> pd.DataFrame:
    """beh.source: concept (topic_politics | code | sentiment | ai_text), dir (optional folder with the csv), n_train / n_dev / n_test, seed."""
    s = beh.source
    c = s.get("concept")
    if c not in FILES:
        raise ValueError(f"{beh.name}: source.concept must be one of {sorted(FILES)}, got {c!r}")
    from pathlib import Path
    d = Path(s["dir"]) if s.get("dir") else raw_dir()
    shipped = Path(__file__).resolve().parents[3] / "behaviours/data/saeprobes" / f"{beh.name}.parquet"
    if not (d / FILES[c]).exists() and shipped.exists():
        return pd.read_parquet(shipped)     # the built table (public SST-2 / news texts) ships with the repo: the 2.6 GB Dropbox folder is fragile to fetch
    if not (d / FILES[c]).exists():
        fetch_raw(d)
    return build(pd.read_csv(d / FILES[c]), c, beh.name, s.get("n_train", 1000), s.get("n_dev", 200), s.get("n_test", 400), s.get("seed", 0))
