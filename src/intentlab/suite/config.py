"""Behaviour configs: one YAML file per paper, one entry per behaviour (see behaviours/*.yaml).

Every behaviour points at a table in one standard format (one row = one labelled unit):
  id, group (unit of independence: prompt / scenario / answer), set (sub-dataset), split (train / dev / test / test_only),
  lang, messages_json (chat context before the response, JSON list of {role, content}), response, label (1 / 0; -1 = unlabelled),
  span_start, span_end (characters of `response` that are read), trim_end_tokens (drop the last N span tokens), read (1 = in the read sample).
The converters also write behaviour, prompt, writer (model that wrote the reply), on_policy_for, extra (JSON).
Translated rows must share `group` with their English source row (checked by validate).
A new behaviour = convert its dataset to this table once, then add a block to a YAML file.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import data_root

ROOT = Path(__file__).resolve().parents[3]           # repo root


def tables_root() -> Path:
    """Behaviour tables (harmful text: never commit them). <INTENTLAB_DATA>/tables, e.g. ~/.cache/intentlab/data/tables."""
    return data_root() / "tables"
DEFAULT_LAYERS = [.30, .43, .56, .69, .81]
KNOWN_EXTRA = {"group_by", "train_from"}
STANDARD_COLS = ["id", "group", "set", "split", "lang", "messages_json", "response", "label", "span_start", "span_end", "trim_end_tokens", "read"]
PAPER_KEYS = ("paper", "arxiv", "code", "original_model", "original_data", "paper_read", "paper_layer", "paper_metric")


@dataclass
class Behaviour:
    name: str
    paper: dict                                   # the paper-level fields (PAPER_KEYS)
    table: Path
    train: dict
    tests: dict
    dev: dict | None = None
    languages: list = field(default_factory=list)
    read: dict = field(default_factory=lambda: {"tokens": "response", "max_tokens": 512})
    layers: list = field(default_factory=lambda: list(DEFAULT_LAYERS))
    reads_from: str | None = None                 # reuse another behaviour's activations (same rows)
    source: dict = field(default_factory=dict)    # where the data comes from: {hf, kind: fixed_text | generated, converter}
    paper_layer: dict | None = None               # the paper's own layer: {index: 22, of: 80, model: HF id of the model it is from}; read in addition to `layers`
    description: str = ""
    note: str = ""
    extra: dict = field(default_factory=dict)

    def layer_indices(self, n_layers: int) -> list[int]:
        """Decoder blocks to read on a model with n_layers blocks. A float in (0, 1) is a depth fraction, a whole number an exact block index.
        The paper's layer is added at the same depth (index / of)."""
        out = set()
        for x in self.layers:
            out.add(int(x) if isinstance(x, int) or float(x) >= 1 else int(round(float(x) * n_layers)))
        if self.paper_layer_depth is not None:
            out.add(int(round(self.paper_layer_depth * n_layers)))
        return sorted(min(max(l, 0), n_layers - 1) for l in out)

    @property
    def paper_layer_depth(self) -> float | None:
        p = self.paper_layer
        return float(p["index"]) / float(p["of"]) if p and p.get("index") is not None and p.get("of") else None

    @property
    def reads_name(self) -> str:
        return self.reads_from or self.name

    def rows(self) -> pd.DataFrame:
        """The labelled rows of the table that are in the read sample, index reset."""
        d = pd.read_parquet(self.table)
        if "read" in d:
            d = d[d.read == 1]
        return d.reset_index(drop=True)

    def mask(self, D: pd.DataFrame, spec: dict | None, labelled: bool = True) -> np.ndarray:
        """Boolean mask of D for a {sets, splits, lang} spec. sets "*" = all."""
        if not spec:
            return np.zeros(len(D), bool)
        m = np.ones(len(D), bool)
        sets = spec.get("sets", "*")
        if sets != "*":
            m &= D.set.isin(sets if isinstance(sets, list) else [sets]).values
        if "splits" in spec:
            m &= D.split.isin(spec["splits"]).values
        if spec.get("lang"):
            m &= (D.lang == spec["lang"]).values
        if labelled:
            m &= (D.label >= 0).values
        return m

    def __repr__(self):
        return f"Behaviour({self.name!r}, paper={self.paper.get('arxiv')}, tests={list(self.tests)}, languages={self.languages})"


def _warn(msg):
    warnings.warn(f"BEHAVIOUR CONFIG: {msg}", UserWarning, stacklevel=3)


def load(path="behaviours", only=None) -> dict[str, Behaviour]:
    """Load every *.yaml under `path` (a folder or one file). Returns {behaviour name: Behaviour}.
    A block that is skipped (missing a required key, bad name, duplicate name) or a key that is not understood gives a UserWarning."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    files = sorted(f for f in p.glob("*.yaml") if not f.name.startswith("_")) if p.is_dir() else [p]   # _template.yaml is skipped
    out = {}
    for f in files:
        y = yaml.safe_load(f.read_text()) or {}
        if not y.get("behaviours"):
            _warn(f"{f.name} has no `behaviours:` list, nothing loaded from it")
        paper = {k: y.get(k) for k in PAPER_KEYS} | {"file": f.name}   # every paper field is optional text
        for i, b in enumerate(y.get("behaviours") or []):
            b = {k: v for k, v in dict(b).items() if v is not None}   # an empty `key:` in the YAML counts as not given
            missing = [k for k in ("name", "table", "train", "tests") if not b.get(k)]
            if missing:
                _warn(f"SKIPPED block {i} ({b.get('name', '?')}) in {f.name}: missing required {missing}")
                continue
            name = str(b.pop("name"))
            if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                _warn(f"SKIPPED block {i} in {f.name}: name {name!r} must be letters, digits and underscore only")
                continue
            if name in out:
                _warn(f"SKIPPED block {i} in {f.name}: name {name!r} is already used by {out[name].paper.get('file')}")
                continue
            if only and name not in only:
                continue
            known = {k: b.pop(k) for k in list(b) if k in Behaviour.__dataclass_fields__}
            for k in b:
                if k not in KNOWN_EXTRA:
                    _warn(f"{name}: key {k!r} is not understood and is ignored (typo?)")
            t = Path(known.pop("table"))
            out[name] = Behaviour(name=name, paper=paper, table=t if t.is_absolute() else tables_root() / t, extra=b, **known)
    if only:
        for n in set(only) - set(out):
            _warn(f"requested behaviour {n!r} was not found (or was skipped)")
    return out


def show(B: dict[str, Behaviour]) -> pd.DataFrame:
    """One row per behaviour: what the paper did and what the suite will do."""
    rows = []
    for b in B.values():
        pl = f"{b.paper_layer['index']} of {b.paper_layer['of']}" if b.paper_layer_depth is not None else "-"
        if b.paper_layer_depth is not None and b.paper_layer.get("model"):
            pl += f" ({b.paper_layer['model'].split('/')[-1]})"
        rows.append({"behaviour": b.name, "arxiv": b.paper.get("arxiv") or "-", "original model": b.paper.get("original_model") or "-",
                     "data": b.source.get("hf") or b.source.get("url") or "-", "data kind": b.source.get("kind", "-"),
                     "read tokens": b.read.get("tokens", "response"), "layers (depth or index)": ", ".join(f"{x:g}" for x in b.layers),
                     "paper layer": pl,
                     "tests": ", ".join(b.tests)})
    return pd.DataFrame(rows).set_index("behaviour")
