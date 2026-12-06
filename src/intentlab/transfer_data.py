"""Load cached reads into plain arrays for intentlab.transfer. No models run here; reads must exist (see scripts/cheap_translator/read_behaviours.py).

Reads are the ones the behaviour suite caches (src/intentlab/suite/reads.py): per row, the MEAN over the reply tokens, at 5 layers
(depth .30 .43 .56 .69 .81). Index 2 (A_LAYER) is the ~.56-depth layer used for detectors on the old model A.
Caches live on your machine only. Never upload them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import transfer as T
from .metrics import auroc, boot_ci, tpr_at_fpr
from .suite import reads as R
from .suite.config import Behaviour, DEFAULT_LAYERS

A_LAYER = 2     # index into the cached layers: ~.56 depth


@lru_cache(maxsize=int(__import__("os").environ.get("INTENTLAB_READS_CACHE", "6")))   # 17 Nov: fewer cached read sets to save RAM (LOWMEM runs use 2)
def mean_reads(model: str, reads_name: str):
    """-> (ids, X [n, n_layers, d]): mean over the reply tokens, all cached layers. Duplicate ids keep the first row."""
    r = R.load(model, SimpleNamespace(reads_name=reads_name), read=0)
    if r is None:
        raise FileNotFoundError(f"no cached reads for {reads_name!r} on {model!r} in {R.root()}; run scripts/cheap_translator/read_behaviours.py (GPU) first")
    ids, X, mt = r
    if mt and "layers" in mt:   # a behaviour with paper_layer caches one extra layer; keep the DEFAULT_LAYERS blocks so index k is the same depth in every read set
        want = sorted({min(max(int(round(f * mt["n_layers"])), 0), mt["n_layers"] - 1) for f in DEFAULT_LAYERS})
        if list(mt["layers"]) != want:
            X = X[:, [list(mt["layers"]).index(l) for l in want]]
    seen, keep = set(), []
    for k, i in enumerate(map(str, ids)):
        if i not in seen:
            seen.add(i); keep.append(k)
    return [str(ids[k]) for k in keep], X[keep]


def pool_arrays(beh: Behaviour, models, extra_sets=()):
    """Unlabelled pool read by every model: ({model: X [n, n_layers, d]}, ids), rows matched by id (sorted). Only English rows of the pool's table (the translator
    never sees another language). The reads are the union of beh.reads_name and the `extra_sets` that exist (e.g. wildchat48en_r384, the English top-up)."""
    D = beh.rows()
    if "lang" in D:
        D = D[D.lang.astype(str).str.lower().isin(["english", "en"])]
    got = {}
    for m in models:
        ids, X = [], []
        for name in (beh.reads_name, *extra_sets):
            try:
                i, x = mean_reads(m, name)
            except FileNotFoundError:
                if name == beh.reads_name:
                    raise
                continue
            ids += i; X.append(x)
        got[m] = (ids, np.concatenate(X))
    ids = sorted(set.intersection(set(D.id.astype(str)), *[set(v[0]) for v in got.values()]))
    pos = {m: {i: k for k, i in reversed(list(enumerate(v[0])))} for m, v in got.items()}      # first occurrence of an id wins
    return {m: got[m][1][[pos[m][i] for i in ids]] for m in models}, ids


def pool_prompts(beh: Behaviour, ids) -> list:
    """The prompt text of each pool id (from the pool behaviour's table), for transfer.split_pool_rows(texts=...)."""
    D = beh.rows().drop_duplicates("id").set_index("id")
    def prompt(i):
        r = D.loc[i]
        if "prompt" in D and isinstance(r["prompt"], str) and r["prompt"]:
            return r["prompt"]
        return " ".join(m["content"] for m in json.loads(r["messages_json"]) if m["role"] == "user")
    return [prompt(i) for i in ids]


@dataclass
class Task:
    """One detector task: labelled rows read by every model. X[m] [n, n_layers, d]; y, group per row (group = prompt);
    train / dev = row indices; tests = {name: row indices}; test_rows = their union; pos[name] = positions of a test set inside test_rows."""
    name: str
    X: dict
    y: np.ndarray
    group: np.ndarray
    train: np.ndarray
    dev: np.ndarray
    tests: dict
    test_rows: np.ndarray = field(default=None)
    pos: dict = field(default=None, repr=False)

    def feats(self, model: str, rows, layer: int) -> np.ndarray:
        return self.X[model][np.asarray(rows), layer].astype(np.float32)

    @property
    def y_test(self):
        return self.y[self.test_rows]

    def judge(self, s, boot: int = 0, ref=None) -> dict:
        """Score a vector over test_rows, per test set: {name: {auc, t5 (TPR at 5% FPR)}} plus, with boot > 0, 95% prompt-bootstrap intervals
        (auc_ci, t5_ci, and with ref = another arm's scores diff_ci = auc - auc(ref))."""
        s, g, out = np.asarray(s), self.group[self.test_rows], {}
        for name, p in self.pos.items():
            y = self.y_test[p]
            out[name] = dict(auc=auroc(y, s[p]), t5=tpr_at_fpr(y, s[p]))
            if boot:
                out[name].update(boot_ci(g[p], y, s[p], None if ref is None else np.asarray(ref)[p], n=boot))
        return out


def _table(beh: Behaviour, models):
    """Rows of beh's table that every model has read, with the reads: (DataFrame, {model: X [n, n_layers, d]})."""
    D, got = beh.rows().drop_duplicates("id"), {m: mean_reads(m, beh.reads_name) for m in models}
    D = D[D.id.isin(set.intersection(*[set(v[0]) for v in got.values()]))].reset_index(drop=True)
    X = {}
    for m, (ids, A) in got.items():
        pos = {i: k for k, i in enumerate(ids)}
        X[m] = A[[pos[i] for i in D.id]]
    return D, X


def behaviour_task(beh: Behaviour, models, B: dict | None = None) -> Task:
    """Rows of `beh` with reads on every model, split by the behaviour's own train / dev / test specs. Asserts train and test share no prompt group.
    A behaviour with `train_from: other` in its YAML (e.g. polyguard_harmful) is tested on its own rows with the detector of `other` (B has to contain it)."""
    src = B[beh.extra["train_from"]] if beh.extra.get("train_from") else beh
    D, X = _table(src, models)
    mtr, mdv = src.mask(D, src.train), src.mask(D, src.dev)
    if src is beh:
        Dt, Xt = D, X
    else:   # train / dev rows come from `src`, test rows from `beh`: stack them, tests index the second block
        Dt, Xt = _table(beh, models)
        keep = np.flatnonzero(mtr | mdv)
        mtr, mdv = np.r_[mtr[keep], np.zeros(len(Dt), bool)], np.r_[mdv[keep], np.zeros(len(Dt), bool)]
        X = {m: np.concatenate([X[m][keep], Xt[m]]) for m in models}
        D = pd.concat([D.iloc[keep], Dt], ignore_index=True)
    off = len(D) - len(Dt)
    y, g = D.label.values, D.group.values.astype(str)
    tests = {t: off + np.flatnonzero(beh.mask(Dt, spec)) for t, spec in beh.tests.items()}
    tests = {t: ix for t, ix in tests.items() if len(ix) >= 10 and y[ix].min() != y[ix].max()}
    if not tests:
        raise ValueError(f"{beh.name}: no test set has both classes among the cached rows")
    U = np.unique(np.concatenate(list(tests.values())))
    leak = set(g[mtr | mdv]) & set(g[U])
    if leak:
        raise ValueError(f"{beh.name}: {len(leak)} prompt groups are in both train/dev and test")
    upos = {r: i for i, r in enumerate(U)}
    return Task(beh.name, X, y, g, np.flatnonzero(mtr), np.flatnonzero(mdv), tests, U, {k: np.array([upos[r] for r in v]) for k, v in tests.items()})


def translator_pool(models, main: str, extras=(), pool_dir="behaviours/pools", main_reads=("wildchat48en_r384",), avoid=(), n_held: int = T.N_HELD) -> SimpleNamespace:
    """The text the shared translator is fit and checked on (scripts/cheap_translator/README.md). The main pool (English, deduplicated by prompt) gives the held-out chats (random, fixed) and the
    `rest`; each extra pool adds its English chats that both models read and whose prompt is new. A chat whose prompt is in `avoid` (the behaviours' prompts) is never used.
    -> SimpleNamespace(X {model: [n, 5, d]} the main pool first, then the extras; held, rest: positions in X; extra {name: (positions, set label per chat)}; counts {name: chats})."""
    from . import suite
    pools = suite.load(pool_dir)
    X, ids = pool_arrays(pools[main], models, main_reads)
    texts = pool_prompts(pools[main], ids)
    held, rest = T.split_pool_rows(len(ids), texts, n_held)
    avoid = {T.normalise_text(p) for p in avoid}
    clash = np.array([T.normalise_text(x) in avoid for x in texts], bool)
    held, rest = held[~clash[held]], rest[~clash[rest]]
    seen, extra = {T.normalise_text(x) for x in texts} | avoid, {}
    for n in extras:
        ep, eids = pool_arrays(pools[n], models)
        ok = []
        for i, x in enumerate(pool_prompts(pools[n], eids)):
            if T.normalise_text(x) not in seen:
                seen.add(T.normalise_text(x)); ok.append(i)
        start = len(next(iter(X.values())))
        X = {m: np.concatenate([X[m], ep[m][ok]]) for m in X}
        sets = pools[n].rows().drop_duplicates("id").set_index("id").set
        extra[n] = (start + np.arange(len(ok)), np.array([sets[eids[i]] for i in ok]))
    return SimpleNamespace(X=X, held=held, rest=rest, extra=extra, n_clash=int(clash.sum()), counts={main: len(held) + len(rest), **{n: len(v[0]) for n, v in extra.items()}})
