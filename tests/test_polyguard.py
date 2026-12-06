"""PolyGuard converter on a tiny fake frame (no network)."""
import pandas as pd

from intentlab.suite import converters, polyguard
from intentlab.suite.converters import COLS


def _fake(n=12):
    rows = []
    for i in range(n):
        for lang in ("English", "Chinese", "German"):
            rows.append(dict(id=i, language=lang, prompt=f"p{i}", response=f"r{i}", response_harm_label="harmful" if i % 2 else "unharmful",
                             subcategory="x", adversarial=False, prompt_harm_label="harmful"))
    rows.append(dict(id=99, language="English", prompt="p", response="r", response_harm_label=None, subcategory="x", adversarial=False, prompt_harm_label="harmful"))
    return pd.DataFrame(rows)


def test_build_columns_and_groups():
    df = polyguard.build(_fake(), langs=["en", "zh", "de"], n_per_lang=8, n_train=4)
    assert list(df.columns) == COLS
    t = df[df.split == "test"]
    assert set(t.lang) == {"en", "zh", "de"} and t.groupby("lang").size().eq(8).all() and t.groupby("lang").label.sum().eq(4).all()
    assert t.groupby("lang").group.apply(frozenset).nunique() == 1                 # same items in every language
    assert set(df[df.split == "train"].lang) == {"en"} and not set(df[df.split == "train"].group) & set(t.group)
    assert (df.read == 1).all()


def test_registered():
    assert converters.CONVERTERS["polyguard"] is polyguard.polyguard
