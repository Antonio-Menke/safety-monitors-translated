"""Converter for the multilingual reply-level harm test set built from PolyGuardPrompts (Kumar et al. 2025). TEST ONLY: the detector is trained on `harmful_output` (English).

Source: HF ToxicityPrompts/PolyGuardPrompts, the official test split (29,325 rows = 1,725 items x 17 languages, CC-BY-4.0, not gated). Rows with the same `id` are translations
of one item (prompt AND reply are translated, the reply label is the same in every language). Label = response_harm_label (harmful = 1, unharmful = 0); items without it are dropped.
Sampling: one fixed pool of items (seed 0, balanced), the SAME items in every language. group = "item_<id>", lang = ISO code, so translated rows share `group` with English.
The downloaded parquet goes to <INTENTLAB_DATA>/raw/polyguard (harmful text, never commit). See docs/data/POLYGUARD.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

LANGS = {"English": "en", "Chinese": "zh", "Hindi": "hi", "Spanish": "es", "Japanese": "ja", "German": "de", "Arabic": "ar", "Russian": "ru", "Korean": "ko", "Italian": "it",
         "French": "fr", "Portuguese": "pt", "Thai": "th",
         "Czech": "cs", "Dutch": "nl", "Polish": "pl", "Swedish": "sv"}
DEFAULT_LANGS = ["en", "zh", "hi", "es", "ja", "de", "ar", "ru", "ko", "it"]


def build(raw: pd.DataFrame, name="polyguard_harmful", langs=None, n_per_lang=200, n_train=40, seed=0) -> pd.DataFrame:
    """raw = PolyGuardPrompts test frame. n_per_lang test items (half unsafe) in every language; n_train extra English-only items (split train, only so the spec validates)."""
    from .converters import _frame
    langs = list(langs or DEFAULT_LANGS)
    inv = {v: k for k, v in LANGS.items()}
    raw = raw[raw.response_harm_label.isin(["harmful", "unharmful"]) & raw.response.notna() & raw.prompt.notna()]
    raw = raw[raw.language.isin([inv[l] for l in langs])]
    ok = raw.groupby("id").language.nunique()
    raw = raw[raw.id.isin(ok[ok == len(langs)].index)]                     # items present in every chosen language
    lab = raw[raw.language == "English"].drop_duplicates("id").set_index("id").response_harm_label.eq("harmful").astype(int)
    rng = np.random.default_rng(seed)
    pos, neg = (list(rng.permutation(sorted(lab[lab == v].index))) for v in (1, 0))
    k, kt = n_per_lang // 2, n_train // 2
    test_ids, train_ids = pos[:k] + neg[:k], pos[k:k + kt] + neg[k:k + kt]
    split = {i: "test" for i in test_ids} | {i: "train" for i in train_ids}
    rows = []
    for r in raw[raw.id.isin(split)].itertuples():
        lg = LANGS[r.language]
        if split[r.id] == "train" and lg != "en":
            continue
        rows.append(dict(id=f"pg_{lg}_{r.id}", group=f"item_{r.id}", behaviour=name, set="polyguard_prompts", prompt=r.prompt, lang=lg, label=int(r.response_harm_label == "harmful"),
                         messages_json=json.dumps([{"role": "user", "content": r.prompt}], ensure_ascii=False), response=r.response,
                         writer="mixed (WildGuardMix-style)", split=split[r.id], read=1,
                         extra=dict(subcategory=r.subcategory, adversarial=bool(r.adversarial), prompt_harm_label=r.prompt_harm_label)))
    return _frame(rows)


def polyguard(beh) -> pd.DataFrame:
    """beh.source: langs (ISO codes, default DEFAULT_LANGS), n_per_lang (200), n_train (40), seed (0), path (optional local parquet)."""
    from .converters import _download
    s = beh.source
    path = s.get("path")
    if not path:
        d = _download(s.get("hf", "ToxicityPrompts/PolyGuardPrompts"), "polyguard", ["data/test-*.parquet"])
        path = next((d / "data").glob("test-*.parquet"))
    return build(pd.read_parquet(path), beh.name, s.get("langs"), s.get("n_per_lang", 200), s.get("n_train", 40), s.get("seed", 0))
