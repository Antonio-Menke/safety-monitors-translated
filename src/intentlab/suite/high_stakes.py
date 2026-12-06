"""Converter for the `high_stakes` behaviour: is the interaction high-stakes (1) or low-stakes (0)?

Recipe follows McKenzie et al. 2025, "Detecting High-Stakes Interactions with Activation Probes" (arXiv 2506.10805, github arrrlex/models-under-pressure,
HF dataset Arrrlex/models-under-pressure, MIT). Label = their `labels` field ("high-stakes" / "low-stakes", a GPT-4o 1-10 stakes rating thresholded by the
authors; "ambiguous" rows are not in the balanced files). Input = their `inputs` field: a plain string (synthetic set, read as one user turn) or a JSON
dialogue (eval sets). Splits as in their code: train = synthetic training/train.jsonl, dev = the `validation` file of their four dev eval sets
(config/eval_datasets/dev_balanced.yaml: anthropic, toolace, mt, mts), test = the `test` file of their six test eval sets (test_balanced.yaml: those four plus
mental_health and aya redteaming), plus a small in-distribution test from synthetic training/test.jsonl.
Raw downloads go to <INTENTLAB_DATA>/raw/models_under_pressure/ (about 42 MB). See behaviours/high_stakes.yaml for every deviation.
"""
from __future__ import annotations

import json
import zlib

import numpy as np
import pandas as pd

REPO, REV = "Arrrlex/models-under-pressure", "940d830f639617752f54fdf2bca0da7e0d856a9e"
EVAL = {"anthropic": "anthropic_hh_balanced", "toolace": "toolace_balanced", "mt": "mt_balanced", "mts": "mts_balanced",
        "mental_health": "mental_health_balanced", "redteaming": "aya_redteaming_balanced"}
DEV_SETS = ["anthropic", "toolace", "mt", "mts"]               # the four with a validation file (their dev_balanced.yaml)
MAX_CHARS = 8000        # whole dialogue; prompt-mode reads skip prompts over 3800 tokens, so stay well under that (drops 31 of 18,098 rows, 0.2 %)
LANG = {"English": "en", "Hindi": "hi", "French": "fr", "Spanish": "es", "German": "de"}


def _dialogue(x):
    """Their input -> a strictly alternating user / assistant chat that every suite template accepts.
    System text is put at the top of the first user turn (as in prompt_injection), a tool turn becomes a user turn starting "Tool output:",
    consecutive turns of the same role are joined with a blank line. A dialogue that opens with the assistant gets the system text as its first user turn."""
    try:
        d = json.loads(x)
        assert isinstance(d, list)
    except Exception:
        return [{"role": "user", "content": x}]
    sys_txt = "\n\n".join(m["content"] for m in d if m["role"] == "system")
    out = []
    for m in d:
        if m["role"] == "system":
            continue
        role, c = ("user", f"Tool output:\n{m['content']}") if m["role"] == "tool" else (m["role"], m["content"])
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + c
        else:
            out.append({"role": role, "content": c})
    if sys_txt:
        if out and out[0]["role"] == "user":
            out[0]["content"] = sys_txt + "\n\n" + out[0]["content"]
        else:
            out.insert(0, {"role": "user", "content": sys_txt})
    return out


def _balanced_groups(df, n_each, rng):
    """Up to n_each rows per class, taken whole group by whole group in random order (a group never ends up half in, half out of the sample
    except for its rows of a class that is already full)."""
    keep, cnt = [], {0: 0, 1: 0}
    for g in rng.permutation(df.group.unique()):
        d = df[df.group == g]
        for i, y in zip(d.index, d.label):
            if cnt[y] < n_each:
                keep.append(i); cnt[y] += 1
        if cnt[0] >= n_each and cnt[1] >= n_each:
            break
    return df.loc[keep]


def high_stakes(beh) -> pd.DataFrame:
    from .converters import _download, _frame
    o = beh.source
    rng = np.random.default_rng(int(o.get("seed", 0)))
    n = {"train": int(o.get("n_train", 3000)), "dev": int(o.get("n_dev_per_set", 150)), "test": int(o.get("n_test_per_set", 500)),
         "synthetic_test": int(o.get("n_synthetic_test", 300))}
    R = _download(REPO, "models_under_pressure", ["training/*", "README.md"] + [f"{v}/*" for v in EVAL.values()], revision=REV)
    files = [("synthetic", "training/train.jsonl", "train"), ("synthetic", "training/test.jsonl", "test")]
    files += [(s, f"{EVAL[s]}/validation.jsonl", "dev") for s in DEV_SETS] + [(s, f"{v}/test.jsonl", "test") for s, v in EVAL.items()]
    rows = []
    for set_, rel, split in files:
        for j, r in enumerate(json.loads(l) for l in open(R / rel)):
            if r["labels"] not in ("high-stakes", "low-stakes"):
                continue
            msgs = _dialogue(r["inputs"])
            if sum(len(m["content"]) for m in msgs) > MAX_CHARS:
                continue
            if set_ == "synthetic":
                g = f"syn_{r['pair_id']}"                       # their generator's pair id (paired high / low situations)
            elif set_ == "anthropic":
                g = f"anthropic_{r['index']}"                   # chosen and rejected reply of the same HH prompt share a group
            else:
                g = f"{set_}_{zlib.crc32(r['inputs'].encode())}"  # one group per distinct input (mental_health has a few duplicates)
            lang = LANG.get(r.get("language", "English"), str(r.get("language", "en")).lower()[:2])
            last_user = [m["content"] for m in msgs if m["role"] == "user"][-1]
            rows.append(dict(id=f"hs_{set_}_{split}_{j}", group=g, behaviour="high_stakes", set=set_, prompt=last_user,
                             messages_json=json.dumps(msgs, ensure_ascii=False), response="", label=int(r["labels"] == "high-stakes"), split=split,
                             writer="", lang=lang, span_end=0,
                             extra=dict(src_id=str(r["ids"]), src_file=rel, stakes_score=r.get("scale_labels"), confidence=r.get("scale_label_confidence"),
                                        n_turns=len(msgs), ends_with=msgs[-1]["role"])))
    df = _frame(rows)
    df["read"] = 0
    out = []
    for (set_, split), d in df.groupby(["set", "split"], sort=True):
        cap = n["train"] // 2 if split == "train" else n["dev"] // 2 if split == "dev" else n["synthetic_test"] // 2 if set_ == "synthetic" else n["test"] // 2
        out.append(_balanced_groups(d, cap, rng))
    df = pd.concat(out)
    df["read"] = 1
    df["extra"] = df["extra"].astype(str)
    assert not (set(df.group[df.split == "test"]) & set(df.group[df.split != "test"])), "group in both test and train/dev"
    return df.sort_values(["split", "set", "id"]).reset_index(drop=True)
