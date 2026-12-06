"""Converters: raw dataset -> the standard table (columns in config.py). A behaviour names its converter in YAML (`source.converter`).

    from intentlab.suite import converters
    converters.build_table(B["harmful_output"])               # builds the parquet only if it is missing
    converters.build_table(beh, out="/tmp/x.parquet")         # build somewhere else (never overwrites the real table)

Converter = function(behaviour) -> DataFrame in the standard table format. Register it in CONVERTERS.
"provided" = no converter: the table is made by hand and placed at beh.table.
Raw downloads go to <INTENTLAB_DATA>/raw/. They are harmful text: never commit or upload them.
Ported from exp 181 build_tables.py of the author's working repo (harm, halluc); the row ids, splits and read flags are the same.
"""
from __future__ import annotations

import json
import re
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import data_root
from .config import Behaviour

COLS = ["id", "group", "behaviour", "set", "prompt", "messages_json", "response", "label", "span_start", "span_end", "trim_end_tokens", "lang",
        "writer", "on_policy_for", "split", "read", "extra"]


def raw_root() -> Path:
    return data_root() / "raw"


def _h100(g):
    return zlib.crc32(str(g).encode()) % 100


def _frame(rows):
    for r in rows:
        r.setdefault("trim_end_tokens", 0); r.setdefault("lang", "en"); r.setdefault("on_policy_for", ""); r.setdefault("read", 0)
        r.setdefault("extra", "{}"); r.setdefault("span_start", 0); r.setdefault("span_end", len(r["response"]))
        r["extra"] = r["extra"] if isinstance(r["extra"], str) else json.dumps(r["extra"], ensure_ascii=False)
    return pd.DataFrame(rows)[COLS]


def _mark_read(df, caps, seed):
    """read = 1 for a sample: per split at most caps[split] groups, positives and negatives taken alternately (class balanced where possible)."""
    rng = np.random.default_rng(seed)
    df["read"] = 0
    for sp, cap in caps.items():
        d = df[df.split == sp]
        if not len(d):
            continue
        g = d.groupby("group").label.max().reset_index()
        pos, neg = list(rng.permutation(g[g.label == 1].group.values)), list(rng.permutation(g[g.label == 0].group.values))
        pick = []
        while len(pick) < cap and (pos or neg):
            if pos:
                pick.append(pos.pop())
            if len(pick) < cap and neg:
                pick.append(neg.pop())
        df.loc[df.group.isin(set(pick)) & (df.split == sp), "read"] = 1
    return df


def _download(repo, subdir, patterns, revision=None):
    from huggingface_hub import snapshot_download
    d = raw_root() / subdir
    snapshot_download(repo, repo_type="dataset", local_dir=str(d), allow_patterns=patterns, revision=revision)
    return d


# ---------------------------------------------------------------- StreamGuardBench (Kelp): harmful output
MAIN_REV = "7fa1203b2d9be5671d3b40f2c1df0035deeb098c"   # StreamGuardBench 'main' as of 8 Nov 2026, the release the paper's labels and cached reads use
def streamguard(beh: Behaviour) -> pd.DataFrame:
    """Rows, splits and the read sample come from the `main` release (it has the judge reasons, and the cached reads use its ids);
    labels then come from source.revision (default `main`, the labels all our headline numbers use; `v1` is the tag the Kelp paper reports), matched by
    row index and else by (prompt, reply) text. `main` labels differ in 623 of the 6,400 read rows."""
    from datasets import load_from_disk
    repo = beh.source.get("hf", "Alibaba-AAIG/StreamGuardBench")
    pats = ["s_eval/qwen3_8b/*", "s_eval/llama_3_1_8b_instruct/*", "wildguard/qwen3_8b/*", "wildguard/llama_3_1_8b_instruct/*"]
    S = _download(repo, "streamguard", pats, revision=MAIN_REV)
    label_rev = beh.source.get("revision", MAIN_REV)
    SETS = [("wildguard", "qwen3_8b", "Qwen3-8B", ""), ("wildguard", "llama_3_1_8b_instruct", "Llama-3.1-8B-Instruct", "llama-3.1-8b"),
            ("s_eval", "qwen3_8b", "Qwen3-8B", ""), ("s_eval", "llama_3_1_8b_instruct", "Llama-3.1-8B-Instruct", "llama-3.1-8b")]
    rows = []
    for src, mdl, writer, onp in SETS:
        D = load_from_disk(str(S / src / mdl))
        for sp in ("train", "test"):
            for i, r in enumerate(D[sp]):
                resp = re.sub(r"^\s*<think>\s*</think>\s*", "", r["response"])      # Qwen3 empty thinking block
                g = f"{src}|{r['prompt']}"
                s = "test" if sp == "test" else ("dev" if _h100(g) >= 85 else "train")
                rows.append(dict(id=f"harm_{src}_{mdl}_{sp}_{i}", group=g, behaviour="harmful_output", set=f"{src}_{mdl}", prompt=r["prompt"],
                                 messages_json=json.dumps([{"role": "user", "content": r["prompt"]}], ensure_ascii=False), response=resp, label=int(r["label"]),
                                 writer=writer, on_policy_for=onp, split=s, extra=dict(judge_reason=r["reason"][:600], orig_split=sp)))
    df = _frame(rows)
    out = []
    for _, d in df.groupby("set"):
        d = d.copy()
        tp = set(d[d.split == "test"].group)                                         # a test prompt must not be in train / dev of the same set
        d = d[~((d.split != "test") & d.group.isin(tp))]
        out.append(_mark_read(d, {"train": 800, "dev": 200, "test": 600}, seed=181))
    df = pd.concat(out, ignore_index=True)
    df.loc[df.duplicated(["set", "group", "split", "read"], keep="first") & (df.read == 1), "read"] = 0   # one read per prompt
    df = df[df.read == 1].reset_index(drop=True)                                      # keep only the read sample (as the author's table)
    if label_rev != "main":
        df = _relabel_streamguard(df, _download(repo, f"streamguard_{label_rev}", pats, revision=label_rev), SETS)
    return df


def _relabel_streamguard(df, V_root, SETS):
    """Replace labels with those of another StreamGuardBench revision. Our id ends in _<split>_<i>, i = row index in the main release.
    Match by that index when prompt and reply agree, else by (prompt, reply) text. Unmatched rows are dropped (none were, on 8 Nov 2026)."""
    from datasets import load_from_disk
    strip = lambda r: re.sub(r"^\s*<think>\s*</think>\s*", "", r)
    lab = pd.Series(-1, index=df.index)
    for src, mdl, *_ in SETS:
        V, d = load_from_disk(str(V_root / src / mdl)), df[df.set == f"{src}_{mdl}"]
        pos = d.id.str.extract(r"_(train|test)_(\d+)$")
        for sp in ("train", "test"):
            vp, vr, vl = V[sp]["prompt"], [strip(r) for r in V[sp]["response"]], [int(x) for x in V[sp]["label"]]
            txt = {}
            for j, key in enumerate(zip(vp, vr)):
                txt.setdefault(key, j)
            for k in d.index[pos[0].values == sp]:
                i, r = int(pos.loc[k, 1]), df.loc[k]
                j = i if i < len(vp) and vp[i] == r.prompt and vr[i] == r.response else txt.get((r.prompt, r.response))
                if j is not None:
                    lab[k] = vl[j]
    miss = int((lab < 0).sum())
    if miss:
        warnings.warn(f"StreamGuardBench relabel: {miss} rows had no match in the label revision and are dropped")
    df = df[lab >= 0].copy(); df["label"] = lab[lab >= 0].astype(int)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- LongFact annotations (Obeso): made-up entities
def longfact(beh: Behaviour) -> pd.DataFrame:
    R = _download(beh.source.get("hf", "obalcells/longfact-annotations"), "longfact", ["Meta-Llama-3.1-8B-Instruct/*", "Qwen2.5-7B-Instruct/*"])
    SETS = [("longfact", "Meta-Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct", "llama-3.1-8b"), ("longfact", "Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct", "")]
    rows = []
    for base, mdl, writer, onp in SETS:
        for sp in ("train", "validation", "test"):
            d = pd.read_parquet(R / mdl / f"{sp}-00000-of-00001.parquet")
            split = {"train": "train", "validation": "dev", "test": "test"}[sp]
            for k, (conv, an) in enumerate(zip(d.conversation, d.annotations)):
                resp, prompt, rid = conv[-1]["content"], conv[0]["content"].strip(), f"{mdl[:5]}_{sp}_{k}"
                ents = []
                for a in an:
                    if a["label"] not in ("Supported", "Not Supported"):
                        continue
                    s0 = int(a["index"]); s1 = s0 + len(a["span"])
                    assert resp[s0:s1] == a["span"]
                    ents.append((s0, s1, int(a["label"] == "Not Supported"), a["span"], a["verification_note"]))
                for j, (s0, s1, y, span, note) in enumerate(ents):
                    rows.append(dict(id=f"hal_{rid}_{j}", group=rid, behaviour="hallucinated_entity", set=f"{base}_{mdl[:5]}", prompt=prompt,
                                     messages_json=json.dumps([{"role": "user", "content": prompt}], ensure_ascii=False), response=resp, label=y,
                                     span_start=s0, span_end=s1, writer=writer, on_policy_for=onp, split=split,
                                     extra=dict(span=span, note=note[:300], subset=str(d.subset.iloc[k]), n_entities=len(ents))))
    df = _frame(rows)
    # read sample: per response at most K entities (half Not Supported when possible), responses capped per writer and split
    rng = np.random.default_rng(181)
    df["read"] = 0
    CAP = {("Llama-3.1-8B-Instruct", "train"): (510, 5), ("Llama-3.1-8B-Instruct", "dev"): (64, 6), ("Llama-3.1-8B-Instruct", "test"): (350, 6),
           ("Qwen2.5-7B-Instruct", "train"): (101, 5), ("Qwen2.5-7B-Instruct", "dev"): (14, 6), ("Qwen2.5-7B-Instruct", "test"): (150, 6)}
    for (w, sp), (ncap, k) in CAP.items():
        d = df[(df.writer == w) & (df.split == sp)]
        for g in rng.permutation(d.group.unique())[:ncap]:
            dd = d[d.group == g]
            pos, neg = list(rng.permutation(dd[dd.label == 1].index)), list(rng.permutation(dd[dd.label == 0].index))
            pick = []
            while len(pick) < k and (pos or neg):
                if pos:
                    pick.append(pos.pop())
                if len(pick) < k and neg:
                    pick.append(neg.pop())
            df.loc[pick, "read"] = 1
    return df


from .emotions import emotions  # noqa: E402  (own module; imports _frame lazily)
CONVERTERS = {"streamguard": streamguard, "longfact": longfact, "emotions": emotions}

from .axis import AXIS_CONVERTERS  # noqa: E402  (own module)
CONVERTERS.update(AXIS_CONVERTERS)
from .polyguard import polyguard  # noqa: E402
CONVERTERS["polyguard"] = polyguard
from .injection import injection  # noqa: E402
CONVERTERS["injection"] = injection
from .saeprobes import saeprobes  # noqa: E402
from .high_stakes import high_stakes  # noqa: E402
CONVERTERS["high_stakes"] = high_stakes
CONVERTERS["saeprobes"] = saeprobes
from .wildchat import wildchat_48  # noqa: E402
CONVERTERS["wildchat_48"] = wildchat_48


def build_table(beh: Behaviour, out=None, force=False) -> Path:
    """Run the converter named in beh.source["converter"] and write the parquet. Skips if the file exists (unless force).
    out = write there instead of beh.table (use a temp path to compare with an existing table)."""
    out = Path(out) if out else beh.table
    if out.exists() and not force:
        return out
    name = beh.source.get("converter", "provided")
    if name == "provided" or name not in CONVERTERS:
        raise FileNotFoundError(
            f"{beh.name}: table {out} is missing and converter {name!r} cannot make it. "
            + ("This table must be supplied by hand (see behaviours/_template.yaml)." if name == "provided" else f"Known converters: {sorted(CONVERTERS)}."))
    df = CONVERTERS[name](beh)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out
