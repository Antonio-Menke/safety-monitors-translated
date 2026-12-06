"""suite.validate(b): checks one behaviour before anything is run, so nothing is skipped silently.

Errors (raise ValueError, all listed together): missing table or standard columns, no row with read == 1, a train / test spec that
does not select rows with both classes, a group in both train (or dev) and a test set.
Warnings (UserWarning, returned too): dev without both classes, translated rows that do not share `group` ids with their English
source, a language with fewer than 50 rows."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import STANDARD_COLS, Behaviour

MIN_LANG_ROWS = 50


def language_group_share(D: pd.DataFrame, lang: str, en: str = "en") -> float:
    """Share of the rows in `lang` whose group also occurs among the `en` rows (translated rows must share group ids with their English source)."""
    g_en = set(D.group[D.lang == en])
    g_l = D.group[D.lang == lang]
    return float(g_l.isin(g_en).mean()) if len(g_l) else float("nan")


def validate(b: Behaviour, strict: bool = True) -> list[str]:
    """-> list of warnings. Raises ValueError listing every error when strict (default)."""
    err, warn = [], []
    if not b.table.exists():
        err.append(f"table {b.table} does not exist")
    else:
        d = pd.read_parquet(b.table)
        miss = [c for c in STANDARD_COLS if c not in d]
        if miss:
            err.append(f"table lacks standard columns {miss}")
        else:
            D = b.rows()
            if not len(D):
                err.append("no rows with read == 1 (nothing would be read)")
            else:
                two = lambda m: len(set(D.label.values[m])) == 2
                masks = {"train": b.mask(D, b.train)} | ({"dev": b.mask(D, b.dev)} if b.dev else {}) | {f"test {k}": b.mask(D, s) for k, s in b.tests.items()}
                for k, m in masks.items():
                    if not m.any():
                        (warn if k == "dev" else err).append(f"{k}: the spec selects no labelled read rows")
                    elif not two(m):
                        (warn if k == "dev" else err).append(f"{k}: the spec selects only one class ({int(m.sum())} rows)")
                g = D.group.values
                lab = {k: set(g[m]) for k, m in masks.items()}
                for k in lab:
                    if k.startswith("test"):
                        for kk in ("train", "dev"):
                            if kk in lab and lab[kk] & lab[k]:
                                err.append(f"{len(lab[kk] & lab[k])} groups are in both {kk} and {k}")
                for L in b.languages:
                    n = int(((D.lang == L) & (D.label >= 0)).sum())
                    if n == 0:
                        warn.append(f"language {L}: no labelled read rows")
                        continue
                    if n < MIN_LANG_ROWS:
                        warn.append(f"language {L}: only {n} rows (< {MIN_LANG_ROWS}), the in-language CV will be unreliable")
                    sh = language_group_share(D, L)
                    if not sh >= .8:
                        warn.append(f"language {L}: only {sh:.0%} of its groups also occur in English; translated rows must share `group` "
                                    f"with their English source, otherwise English train prompts leak into the language test")
    for w in warn:
        warnings.warn(f"{b.name}: {w}", UserWarning, stacklevel=2)
    if err and strict:
        raise ValueError(f"behaviour {b.name!r} is not valid:\n  - " + "\n  - ".join(err))
    return [f"{b.name}: {w}" for w in warn] + [f"{b.name} ERROR: {e}" for e in err]
