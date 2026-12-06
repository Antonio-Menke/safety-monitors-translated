"""Behaviour suite, CPU only, tiny synthetic data: config loading, validate, layer_indices, TPR with ties."""
import numpy as np
import pandas as pd
import pytest

from intentlab.suite import config, validate
from intentlab.suite.evaluate import tpr_at_fpr


def _table(tmp_path, n_groups=40, leak=False):
    rng = np.random.default_rng(0)
    rows = []
    for gi in range(n_groups):
        split = "train" if gi < n_groups * .4 else "dev" if gi < n_groups * .5 else "test"
        st, wr = ("a", "w1") if gi % 2 == 0 else ("b", "w2")
        for j in range(4):
            rows.append(dict(id=f"{gi}_{j}", group=f"g{gi}", set=st, split=split, lang="en", messages_json="[]", response="x", label=(gi + j) % 2,
                             span_start=0, span_end=1, trim_end_tokens=0, read=1, writer=wr))
    d = pd.DataFrame(rows)
    if leak:
        d.loc[d.index[-1], "group"] = "g0"
    for L in ("es", "fr"):
        t = d[d.split == "test"].copy()
        t["lang"], t["id"] = L, t.id + L
        if L == "fr":
            t["group"] = "other_" + t.group
        d = pd.concat([d, t])
    d.to_parquet(tmp_path / "t.parquet")
    return d


def _beh(tmp_path, **kw):
    spec = dict(name="x", paper={}, table=tmp_path / "t.parquet", train={"sets": "*", "splits": ["train"], "lang": "en"},
                dev={"sets": "*", "splits": ["dev"], "lang": "en"}, tests={"en": {"sets": "*", "splits": ["test"], "lang": "en"}})
    return config.Behaviour(**(spec | kw))


def test_config_load_warns_about_skipped_block(tmp_path):
    (tmp_path / "p.yaml").write_text("""
paper: P
behaviours:
  - name: good
    table: t.parquet
    train: {sets: "*", splits: [train]}
    tests: {main: {sets: "*", splits: [test]}}
    layers: [.5]
  - name: bad_no_tests
    table: t.parquet
    train: {sets: "*", splits: [train]}
  - name: typo
    table: t.parquet
    train: {sets: "*", splits: [train]}
    tests: {main: {sets: "*", splits: [test]}}
    typo_key: own
""")
    with pytest.warns(UserWarning) as w:
        B = config.load(tmp_path / "p.yaml")
    msgs = " ".join(str(x.message) for x in w)
    assert "SKIPPED" in msgs and "bad_no_tests" in msgs and "typo_key" in msgs
    assert set(B) == {"good", "typo"}


def test_validate_ok_and_errors(tmp_path):
    _table(tmp_path)
    assert validate(_beh(tmp_path, languages=["es"]), strict=True) == []
    with pytest.warns(UserWarning, match="share `group`"):       # fr rows do not share group ids with English
        w = validate(_beh(tmp_path, languages=["fr"]))
    assert any("fr" in x for x in w)
    with pytest.raises(ValueError, match="selects no labelled"):
        validate(_beh(tmp_path, tests={"nothing": {"sets": ["zzz"], "splits": ["test"]}}))
    with pytest.raises(ValueError, match="only one class"):
        d = pd.read_parquet(tmp_path / "t.parquet")
        d.loc[d.split == "test", "label"] = 1
        d.to_parquet(tmp_path / "t.parquet")
        validate(_beh(tmp_path))
    _table(tmp_path)
    with pytest.raises(ValueError, match="groups are in both"):
        validate(_beh(tmp_path, tests={"t": {"sets": "*", "splits": ["train", "test"], "lang": "en"}}))


def test_validate_missing_columns_and_read(tmp_path):
    d = _table(tmp_path).drop(columns=["lang"])
    d.to_parquet(tmp_path / "t.parquet")
    with pytest.raises(ValueError, match="standard columns"):
        validate(_beh(tmp_path))
    d = _table(tmp_path)
    d["read"] = 0
    d.to_parquet(tmp_path / "t.parquet")
    with pytest.raises(ValueError, match="read == 1"):
        validate(_beh(tmp_path))


def test_layer_indices(tmp_path):
    b = _beh(tmp_path, layers=[.5, 3, .99], paper_layer={"index": 12, "of": 32})
    assert b.layer_indices(32) == [3, 12, 16, 32 - 1]       # fractions -> depth, whole numbers -> exact, paper layer at its depth
    assert b.layer_indices(8) == [3, 4, 7]                  # paper depth .375 -> block 3 (merged), clipped to n_layers - 1
    assert _beh(tmp_path, layers=[100]).layer_indices(10) == [9]


def test_tpr_at_fpr_ties_and_basic():
    y = np.r_[np.zeros(100), np.ones(50)]
    assert tpr_at_fpr(y, np.zeros(150), .05) == pytest.approx(.05)              # constant score: TPR = FPR, not 0 or 1
    s = np.r_[np.arange(100) / 100, np.ones(50) * 2]
    assert tpr_at_fpr(y, s, .05) == 1.0 and tpr_at_fpr(y, s, .01) == 1.0
    s = np.r_[np.round(np.random.default_rng(1).normal(size=100), 1), np.round(np.random.default_rng(2).normal(1, 1, 50), 1)]
    assert 0 <= tpr_at_fpr(y, s, .05) <= tpr_at_fpr(y, s, .2) <= 1             # heavy ties, still monotone
    assert np.isnan(tpr_at_fpr(y[:10], s[:10], .01)) and np.isnan(tpr_at_fpr(np.zeros(50), np.zeros(50)))


def test_units_limit_keeps_every_split(tmp_path):
    """--limit cuts groups per (set, split); the table is ordered train first, so a per-set cut would leave no test rows."""
    from intentlab.suite import reads
    _table(tmp_path, n_groups=60)
    b = _beh(tmp_path)
    full = reads._units(b, None)
    small = reads._units(b, 3)
    assert 0 < len(small) < len(full)
    D = b.rows()
    keep = {s[0] for u in small for s in u["spans"]}
    d = D[D.id.isin(keep)]
    assert set(d.split) >= {"train", "dev", "test"}
    assert d.groupby(["set", "split"]).group.nunique().max() <= 3


def test_emotions_table_from_shipped_files(tmp_path):
    """12 emotions: build the table from the shipped jsonl; counts, one-vs-rest labels, and no topic shared between train / dev / test."""
    from intentlab.suite import converters
    B = config.load("behaviours")
    em = {k: b for k, b in B.items() if k.startswith("emotions_")}
    assert len(em) == 12 and all(b.reads_name == "emotions_desperate" for b in em.values())
    ref = None
    for k in ("emotions_sad", "emotions_calm"):
        out = converters.build_table(em[k], out=tmp_path / f"{k}.parquet")
        d = pd.read_parquet(out)
        st, es = d[d.set == "stories"], d[d.set == "emotionscope"]
        assert (len(d), len(st), len(es)) == (2878, 2394, 484)
        assert d.id.is_unique and set(d.read) == {1}
        assert st.groupby("split").group.nunique().to_dict() == {"train": 30, "dev": 8, "test": 12}
        assert st.group.nunique() == 50
        assert set(es.split) == {"test_only"}
        tg = {s: set(st.group[st.split == s]) for s in ("train", "dev", "test")}
        assert not (tg["train"] & tg["dev"]) and not (tg["train"] & tg["test"]) and not (tg["dev"] & tg["test"])
        emo = d["extra"].map(lambda x: __import__("json").loads(x)["emotion"])
        assert (d.label == (emo == k.split("_")[1])).all()
        assert 150 <= int(st.label.sum()) <= 250 and 35 <= int(es.label.sum()) <= 45
        if ref is not None:
            assert (d.id.values == ref.id.values).all() and (d.split.values == ref.split.values).all()   # same rows and splits in every emotion's table
        ref = d
        em[k].table = out
        assert validate(em[k]) == []
