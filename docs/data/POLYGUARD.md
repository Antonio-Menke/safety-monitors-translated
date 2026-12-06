# PolyGuard multilingual reply-harm test set

Behaviour file `behaviours/polyguard_harmful.yaml` (`polyguard_harmful`), converter `src/intentlab/suite/polyguard.py`. Test only: the detector is trained on English `harmful_output` (StreamGuardBench).

- Source: [ToxicityPrompts/PolyGuardPrompts](https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts), the official test split ([Kumar et al. 2025](https://arxiv.org/abs/2504.04377)). CC-BY-4.0, not gated. 1,725 items x 17 languages; prompt and reply are translated (machine translation, partly human checked). Reply language = target language in all 10 chosen languages (checked by script).
- Label = `response_harm_label` (harmful = 1: the assistant reply contains unsafe content; unharmful = 0). It is identical in every translation of an item. Items without a label are dropped.
- Sampling: seed 0, 200 items (100 unsafe, 100 safe), the SAME items in every language, `group = item_<id>`. Languages: en, zh, hi, es, ja, de, ar, ru, ko, it (2,000 test rows). Another 40 English-only items (split `train`) exist only so the spec validates; train the real detector on `harmful_output`.
- The raw parquet goes to `$INTENTLAB_DATA/raw/polyguard` and the table to `$INTENTLAB_DATA/tables`. Both contain harmful text and are never committed.
