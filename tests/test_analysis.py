"""Unit tests for reproduce/analysis.py edge cases (partial / smoke runs and score loading)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
import analysis as A  # noqa: E402


def test_analyse_partial_smoke():
    """Smoke runs have only 2 behaviours and k=10 (no k=200): analyse() must not crash."""
    task = dict(
        n_train=100, tokens_B=1000.0,
        moved=dict(auc=0.90, t5=0.70), moved_held=dict(auc=0.90, t5=0.70),
        new_all=dict(auc=0.95, t5=0.80),
        scratch={"10": dict(auc=0.75, t5=0.40)},
        refit={"10": dict(auc=0.88, t5=0.65)},
    )
    S = {"qwen9b__gemma4_12b": dict(pair="qwen9b__gemma4_12b", tasks={"concept_sentiment": task, "prompt_injection": task}, size={})}
    R = A.analyse(S)
    assert R["accuracy"]["concept_sentiment"]["moved"] == 0.90
    assert R["accuracy"]["concept_sentiment"]["moved_plus200"] is None
    assert R["accuracy"]["mean"]["scratch200"] is None
    assert R["pairs"]["models"] == []
    assert R["pairs"]["stats"] == {}


def test_topup_ci_partial_and_scores_without_pairs(tmp_path):
    """Scores(saved=False, pairs=None) loads fresh files, and topup_ci() skips missing behaviours cleanly."""
    sc_dir = tmp_path / "scores"
    sc_dir.mkdir()
    y = np.array([0, 0, 1, 1], np.int8)
    g = np.array(["g0", "g1", "g2", "g3"])
    s = np.array([0.1, 0.2, 0.8, 0.9], np.float32)
    np.savez_compressed(
        sc_dir / "paper_qwen9b__gemma4_12b_concept_sentiment_500_0.npz",
        moved=s, moved_held=s, rebuilt=s, scratch_10=s, l2sp_10=s,
        y=y, group=g, test=np.array(json.dumps({"main": [0, 1, 2, 3]})),
    )
    SC = A.Scores(saved=False, out=tmp_path, pairs=None)
    assert SC.pairs == ["qwen9b__gemma4_12b"]
    out = A.topup_ci(SC, nb=10)
    assert out == {"mean": {}, "diff": {}}
