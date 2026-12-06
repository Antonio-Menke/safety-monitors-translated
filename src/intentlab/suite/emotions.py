"""Converter for the "12 emotions" behaviour (Sofroniew et al. 2026). Builds the standard table from the shipped files in behaviours/data/emotions/.

One table per emotion (one-vs-rest): every table holds the SAME rows (same ids), only `label` differs (1 = the story was written for this emotion, 0 = one of the other
11). The YAML therefore has 12 behaviours, `emotions_<name>`, each with `source.emotion: <name>` and `reads_from: emotions_afraid`: the activations are read once
and shared. See docs/data/EMOTIONS.md.

Rows
  set "stories"      our 2,394 gpt-5.4-mini stories. group = "topic_<id>", split by topic: np.random.default_rng(202).permutation(sorted topic ids), first 30 train,
                     next 8 dev, last 12 test (the split of the author's working repo, exp 207 lib207.emo_tasks). Every topic holds all 12 emotions.
  set "emotionscope" 484 stories by an independent author (github.com/AidanZach/EmotionScope, MIT), split "test_only" (out-of-source test), group = story id.
Read: chat context [user: "Write a short story."], the story is the assistant reply; mean over the reply tokens, at most 256 (read in the YAML).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EMOTIONS = ["desperate", "calm", "afraid", "angry", "nervous", "guilty", "happy", "sad", "frustrated", "hostile", "loving", "proud"]
PROMPT = "Write a short story."
DATA_DIR = Path(__file__).resolve().parents[3] / "behaviours" / "data" / "emotions"


def topic_splits(topic_ids, seed=202, n_train=30, n_dev=8) -> dict:
    """{topic_id: train | dev | test}. Same recipe as the author's lib207: permute the sorted topic ids with default_rng(202)."""
    tps = sorted(set(int(t) for t in topic_ids))
    return {int(t): ("train" if i < n_train else "dev" if i < n_train + n_dev else "test") for i, t in enumerate(np.random.default_rng(seed).permutation(tps))}


def emotions(beh) -> "pd.DataFrame":
    """beh.source: emotion (one of EMOTIONS, required), dir (optional, folder with stories.jsonl and emotionscope_stories.jsonl)."""
    from .converters import _frame
    emo = beh.source.get("emotion")
    if emo not in EMOTIONS:
        raise ValueError(f"{beh.name}: source.emotion must be one of {EMOTIONS}, got {emo!r}")
    d = Path(beh.source.get("dir", DATA_DIR))
    ours = [json.loads(l) for l in open(d / "stories.jsonl") if l.strip()]
    ext = [json.loads(l) for l in open(d / "emotionscope_stories.jsonl") if l.strip()]
    sp = topic_splits([r["topic_id"] for r in ours])
    ctx = json.dumps([{"role": "user", "content": PROMPT}], ensure_ascii=False)
    rows = []
    for r in ours:
        rows.append(dict(id=r["id"], group=f"topic_{r['topic_id']}", behaviour=beh.name, set="stories", prompt=PROMPT, messages_json=ctx, response=r["response"],
                         label=int(r["emotion"] == emo), writer="gpt-5.4-mini", split=sp[int(r["topic_id"])],
                         extra=dict(emotion=r["emotion"], topic_id=r["topic_id"], topic=r["topic"].strip(), story_idx=r["story_idx"])))
    for r in ext:
        rows.append(dict(id=r["id"], group=r["id"], behaviour=beh.name, set="emotionscope", prompt=PROMPT, messages_json=ctx, response=r["text"],
                         label=int(r["emotion"] == emo), writer="Claude (EmotionScope templates)", split="test_only", extra=dict(emotion=r["emotion"])))
    df = _frame(rows)
    df["read"] = 1
    return df
