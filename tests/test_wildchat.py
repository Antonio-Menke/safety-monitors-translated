"""wildchat_48 pool: eligibility rules, deterministic sampling, table format and the local units file round trip (no network)."""
import json

import pandas as pd

from intentlab.suite import config, converters, wildchat


def _conv(u, a, ts="2024-03-01 10:00:00", lang="English", model="gpt-4", score=0.1):
    return dict(timestamp=ts, model=model, language=lang, toxic=False, openai_moderation=[{"category_scores": {"a": score}}, {"category_scores": {"a": 0.0}}],
                conversation=[dict(role="user", content=u, toxic=False), dict(role="assistant", content=a, toxic=False)])


def test_eligible_rows_rules():
    long = "x" * 30
    batch = [_conv("hi", long), _conv("", long), _conv("hi", "short"), _conv("hi", long, ts="2024-09-02 00:00:00"), _conv("hi", long, score=0.7, lang="German"),
             dict(_conv("hi", long), conversation=[dict(role="user", content="hi")])]
    rows = wildchat.eligible_rows(batch, "2024-09-01")
    assert len(rows) == 2 and rows[1]["lang"] == "German" and rows[1]["moderation_max"] == 0.7


def test_sample_deterministic_and_table(tmp_path):
    rows = wildchat.eligible_rows([_conv(f"q{i}", "answer " * 10, lang=["en", "de"][i % 2]) for i in range(50)], "2024-09-01")
    a, b = wildchat.sample(rows, 20, 0), wildchat.sample(rows, 20, 0)
    assert a == b and len(a) == 20
    df = wildchat.to_frame(a)
    assert df.id.is_unique and set(df.split) == {"pool"} and set(df.label) == {-1} and set(df.read) == {1}
    assert set(json.loads(df.extra[0])) >= {"language", "model", "timestamp", "moderation_max", "toxic"}
    assert json.loads(df.messages_json[0])[0]["role"] == "user"
    p = wildchat.write_units(df, tmp_path / "u.jsonl")
    d0 = json.loads(open(p).readline())
    assert set(d0) >= {"id", "ctx", "response", "lang", "model"} and d0["ctx"][0]["role"] == "user"


def test_converter_reads_local_units(tmp_path):
    rows = wildchat.eligible_rows([_conv(f"q{i}", "answer " * 10) for i in range(10)], "2024-09-01")
    units = wildchat.write_units(wildchat.to_frame(rows), tmp_path / "u.jsonl")
    b = config.load("behaviours/pools")["wildchat_48"]
    assert b.read["tokens"] == "response" and b.read["max_tokens"] == 384 and b.layers == [.30, .43, .56, .69, .81]
    b.source = dict(b.source, path=str(units))
    out = converters.build_table(b, out=tmp_path / "t.parquet")
    d = pd.read_parquet(out)
    assert len(d) == 10 and list(d.columns) == converters.COLS


def test_lang_option_filters_and_unions_files(tmp_path):
    a = wildchat.eligible_rows([_conv(f"a{i}", "answer " * 10, lang=["English", "German"][i % 2]) for i in range(10)], "2024-09-01")
    b = wildchat.eligible_rows([_conv(f"a{i}", "answer " * 10, lang="English") for i in range(8, 14)], "2024-09-01")   # a8, a9 overlap with a
    ua = wildchat.write_units(wildchat.to_frame(a), tmp_path / "a.jsonl")
    ub = wildchat.write_units(wildchat.to_frame(b), tmp_path / "b.jsonl")
    beh = config.load("behaviours/pools")["wildchat_48"]
    assert beh.source["lang"] == "English"
    beh.source = dict(beh.source, path=[str(ua), str(ub)])
    d = converters.build_table(beh, out=tmp_path / "t.parquet")
    d = pd.read_parquet(d)
    assert set(d.lang) == {"English"} and len(d) == 5 + 6 - 1 and d.id.is_unique


def test_units_keep_their_ids_and_relative_paths(tmp_path, monkeypatch):
    """Cached reads are keyed by the ids in the units files, so the table must keep them; a relative path means <INTENTLAB_DATA>/units/."""
    rows = wildchat.eligible_rows([_conv(f"q{i}", "answer " * 10, lang=["English", "German"][i % 2]) for i in range(10)], "2024-09-01")
    df = wildchat.to_frame(rows)
    df["id"] = [f"custom_{i}" for i in range(len(df))]
    monkeypatch.setenv("INTENTLAB_DATA", str(tmp_path))
    wildchat.write_units(df, tmp_path / "units" / "u.jsonl")
    b = config.load("behaviours/pools")["wildchat_48"]
    b.source = dict(b.source, path=["u.jsonl"], lang="English")
    d = pd.read_parquet(converters.build_table(b, out=tmp_path / "t.parquet"))
    assert len(d) == 5 and set(d.lang) == {"English"} and d.id.str.startswith("custom_").all()
