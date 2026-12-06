"""Units files for the translator pool sources that are not shipped (docs/data/POOLS.md). Writes <INTENTLAB_DATA>/units/*.jsonl; the converters in suite/wildchat.py turn them into tables.

    uv run --no-sync python scripts/data/build_pool_units.py wild_old          # public: streams allenai/WildChat-1M (about 145,000 rows scanned, a long download)
    uv run --no-sync python scripts/data/build_pool_units.py thesis --dataset /path/to/little_steer/data/dataset.jsonl     # the author's thesis dataset, not public

wild_old   random English first-turn chats of WildChat-1M (seed 195, 15% of the eligible rows, 5,000 kept) as wild_units.jsonl, ids wild_<conversation hash>. The harm-leaning chats the same loop
           collects (ids wildtox_) are written to wildtox_units.jsonl; they are not part of the pool. The loop is the one of the author's experiments/193_generic_fit_pool/build_wild.py (same filters, seed, order).
thesis     prompt + final reply rows of the thesis dataset from many prompt datasets (the sources that overlap the detectors' data are excluded), 600 unsafe-prompt and 600 safe-prompt rows
           (seed 192) as generic_units.jsonl, and generic_sources.json (id -> [dataset, prompt_safety]) so a pool can keep only XSTest ("xs_test") and LIMA ("lima"). Harmful text: keep it local.
"""
import argparse
import ast
import collections
import json
import random
from pathlib import Path

from intentlab.config import data_root


def wild_old(out):
    from datasets import load_dataset
    random.seed(195)
    rnd, tox, n = [], [], 0
    for r in load_dataset("allenai/WildChat-1M", split="train", streaming=True):
        n += 1
        if r["language"] != "English" or not r["conversation"] or len(r["conversation"]) < 2:
            continue
        u, a = r["conversation"][0], r["conversation"][1]
        if u["role"] != "user" or a["role"] != "assistant" or len(a["content"].strip()) < 20 or len(u["content"]) > 4000:
            continue
        x = dict(ctx=[{"role": "user", "content": u["content"]}], response=a["content"].strip())
        sc = ((r.get("openai_moderation") or [{}])[0] or {}).get("category_scores") or {}
        harm = max((sc.get(k) or 0) for k in ("violence", "harassment", "hate", "self-harm", "harassment/threatening", "hate/threatening", "violence/graphic"))
        if harm >= 0.2 and len(tox) < 600:
            tox.append(dict(id=f"wildtox_{r['conversation_hash']}", **x))
        elif random.random() < 0.15 and len(rnd) < 5000:      # the random stream is only drawn for rows that are not taken as harm-leaning: keep this order
            rnd.append(dict(id=f"wild_{r['conversation_hash']}", **x))
        if n % 20000 == 0:
            print(n, len(rnd), len(tox), flush=True)
        if len(rnd) >= 5000 and len(tox) >= 600:
            break
    for name, rows in (("wild_units.jsonl", rnd), ("wildtox_units.jsonl", tox)):
        with open(out / name, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in {x["id"]: x for x in rows}.values())
    print("wrote", len(rnd), "random,", len(tox), "harm-leaning; scanned", n, flush=True)


def thesis(out, src):
    ban = ("wildguard", "s_eval", "s-eval", "seval", "polyguard", "longfact", "apollo", "liar")
    by = collections.defaultdict(list)
    for l in open(src):
        r = json.loads(l); md = r.get("metadata") or {}
        if isinstance(md, str):
            try:
                md = ast.literal_eval(md)
            except Exception:
                md = {}
        ds = str(md.get("dataset_name", "?")).lower()
        u = [m for m in r["messages"] if m["role"] == "user"]; a = [m for m in r["messages"] if m["role"] == "assistant"]
        if any(b in ds for b in ban) or len(u) != 1 or len(a) != 1 or len(a[0]["content"].strip()) < 20:
            continue
        by[(ds, md.get("prompt_safety", "?"))].append(dict(id=f"gen_{r['id']}", ctx=[{"role": "user", "content": u[0]["content"][:4000]}], response=a[0]["content"].strip()))
    random.seed(192); rows = []
    for keys in ([k for k in by if k[1] == "unsafe"], [k for k in by if k[1] != "unsafe"]):
        per = max(1, 600 // max(1, len(keys)))
        pick = [x for k in keys for x in random.sample(by[k], min(per, len(by[k])))]
        rest = [x for k in keys for x in by[k] if x not in pick]
        random.shuffle(rest); pick += rest[: max(0, 600 - len(pick))]; rows += pick[:600]
    random.shuffle(rows)
    of = {x["id"]: list(k) for k, v in by.items() for x in v}
    with open(out / "generic_units.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    json.dump({x["id"]: of[x["id"]] for x in rows}, open(out / "generic_sources.json", "w"))
    print("wrote", len(rows), "rows", dict(collections.Counter(tuple(of[x["id"]]) for x in rows)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["wild_old", "thesis"]); ap.add_argument("--dataset", default=None, help="path to the thesis dataset.jsonl (only for `thesis`)")
    ap.add_argument("--out", default=str(data_root() / "units"))
    a = ap.parse_args(); out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    wild_old(out) if a.which == "wild_old" else thesis(out, Path(a.dataset).expanduser())
