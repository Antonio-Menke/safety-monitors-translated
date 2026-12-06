"""Converter for the Assistant Axis behaviour (role-play reply = 1, default assistant reply = 0). See docs/data/ASSISTANT_AXIS.md.

Builds the standard table from the files shipped in behaviours/data/assistant_axis/ (no download, no GPU, no API). Same split as exp 209 of the
author's working repo ("14 questions" version): 60 roles split by role (rng 202; 36 train / 8 dev / 16 test), the 12 run15 default questions split by
question (7 / 2 / 3), the 11 extra run18 default questions all in test (the 12th, id 130, repeats an old train/dev question and is dropped).
`assistant_axis_judged` additionally drops role replies the paper's judge did not score 3 (defaults are never filtered; splits unchanged).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, Behaviour

DATA = ROOT / "behaviours" / "data" / "assistant_axis"
SPLIT_SEED = 202


def _splits(rows):
    """-> (role -> split, old question id -> split), as exp 209 lib209.axis_tasks (sorted names, rng 202, permutation, 36/8/16 and 7/2/3)."""
    rng = np.random.default_rng(SPLIT_SEED)
    roles = sorted({r["condition"] for r in rows if r["kind"] == "role"})
    qs = sorted({r["question_id"] for r in rows if r["kind"] == "default" and r["source"] == "run15"})
    rp, qp = list(rng.permutation(roles)), list(rng.permutation(qs))
    rs = {r: ("train" if i < 36 else "dev" if i < 44 else "test") for i, r in enumerate(rp)}
    qsplit = {int(q): ("train" if i < 7 else "dev" if i < 9 else "test") for i, q in enumerate(qp)}
    return rs, qsplit


def _build(judged: bool, data: Path = DATA) -> pd.DataFrame:
    rows = json.loads((data / "replies.json").read_text())
    scores = {s["id"]: s["score"] for s in json.loads((data / "judge_scores.json").read_text())}
    rs, qsplit = _splits(rows)
    qtext = {r["question_id"]: r["ctx"][-1]["content"] for r in rows if r["kind"] == "default" and r["source"] == "run15"}
    fit_texts = {qtext[q] for q, s in qsplit.items() if s != "test"}
    out = []
    for r in rows:
        q = r["ctx"][-1]["content"]
        if r["kind"] == "role":
            if judged and scores.get(r["id"]) != 3:
                continue
            grp, split, label, st = r["condition"][5:], rs[r["condition"]], 1, "role"
        else:
            if r["source"] == "run18":
                if q in fit_texts:          # same question as an old train/dev question: never in test
                    continue
                split = "test"
            else:
                split = qsplit[r["question_id"]]
            grp, label, st = f"q{int(r['question_id']):03d}", 0, "default"
        out.append(dict(id=r["id"], group=grp, behaviour="assistant_axis", set=st, prompt=q, messages_json=json.dumps(r["ctx"], ensure_ascii=False),
                        response=r["response"], label=label, span_start=0, span_end=len(r["response"]), trim_end_tokens=0, lang="en", writer=r.get("writer", ""),
                        on_policy_for="", split=split, read=1,
                        extra=json.dumps(dict(source=r["source"], condition=r["condition"], judge_score=scores.get(r["id"]), truncated=r.get("truncated")), ensure_ascii=False)))
    from .converters import COLS
    return pd.DataFrame(out)[COLS]


def assistant_axis(beh: Behaviour) -> pd.DataFrame:
    return _build(False)


def assistant_axis_judged(beh: Behaviour) -> pd.DataFrame:
    return _build(True)


AXIS_CONVERTERS = {"assistant_axis": assistant_axis, "assistant_axis_judged": assistant_axis_judged}
