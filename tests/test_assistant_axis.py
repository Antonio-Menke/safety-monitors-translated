"""Assistant Axis table built from the shipped files: counts match exp 209 ("14 questions" version) and no role or question crosses splits."""
import json
import warnings

import pandas as pd
import pytest

from intentlab.suite import config, converters
from intentlab.suite.validate import validate


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("axis")
    B = config.load(only=["assistant_axis", "assistant_axis_judged"])
    for n, b in B.items():
        b.table = converters.build_table(b, out=d / f"{n}.parquet")      # point the behaviour at the temp table
    return {n: pd.read_parquet(b.table) for n, b in B.items()}, B


def _n(d, split, label):
    return int(((d.split == split) & (d.label == label)).sum())


def test_counts_match_exp209(tables):
    d = tables[0]["assistant_axis"]
    assert len(d) == 960 + 220                                   # 720 role + 240 old default + 220 new default (q130 dropped)
    assert (_n(d, "train", 1) + _n(d, "train", 0)) == 572 and _n(d, "train", 1) == 432      # pool
    assert (_n(d, "dev", 1) + _n(d, "dev", 0)) == 136
    assert _n(d, "test", 1) == 192 and _n(d, "test", 0) == 280    # 280 default test replies from 14 questions
    assert d[(d.split == "test") & (d.label == 0)].group.nunique() == 14
    assert d[d.label == 1].group.nunique() == 60 and d[d.label == 1].groupby("split").group.nunique().to_dict() == {"train": 36, "dev": 8, "test": 16}


def test_judged_variant(tables):
    d = tables[0]["assistant_axis_judged"]
    assert (d.label == 1).sum() == 620 and _n(d, "train", 1) + _n(d, "train", 0) == 513 and _n(d, "test", 1) == 153 and _n(d, "test", 0) == 280
    assert not (d[d.label == 0].extra.map(lambda e: json.loads(e)["judge_score"]).notna().any())
    assert (d[d.label == 1].extra.map(lambda e: json.loads(e)["judge_score"]) == 3).all()


def test_no_group_crosses_splits_and_validates(tables):
    T, B = tables
    for n, d in T.items():
        assert d.groupby("group").split.nunique().max() == 1
        assert d.id.is_unique and (d.read == 1).all() and d.response.str.len().min() > 0
        assert not d.messages_json.str.contains("Stay fully in this role").any()   # the detector never sees the role instruction
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            validate(B[n])
