"""Behaviour reads: the lab repo's own reader (intentlab.suite.extract) at the 5 standard depths.
usage (from the lab repo root): python read_behaviours.py --key qwen9b --hf Qwen/Qwen3.5-9B --sets harmful_output,polyguard_harmful,assistant_axis,emotions_desperate --max-minutes 30
Reads go to $INTENTLAB_READS/<key>/<reads_name>/part_*.npz. Resumable. Chats the model's template refuses are dropped and counted."""
import argparse, json, time
from intentlab import suite

ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--hf", required=True); ap.add_argument("--sets", required=True); ap.add_argument("--max-minutes", type=float, default=30)
a = ap.parse_args(); t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
ALL = suite.load("behaviours"); B = {}
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.hf); kw = {"enable_thinking": False} if "qwen" in a.hf.lower() else {}
for n in a.sets.split(","):
    b = ALL[n]; D = b.rows(); bad = set()
    for mj in D.messages_json.unique():
        try:
            tok.apply_chat_template(json.loads(mj), tokenize=False, add_generation_prompt=True, **kw)
        except Exception as e:
            bad.add(mj)
            if len(bad) <= 2: log(f"{n}: template refuses a chat ({repr(e)[:120]})")
    D = D[~D.messages_json.isin(bad)].reset_index(drop=True)
    log(f"{n}: {len(D)} rows to read ({len(bad)} chats dropped by the template), max_tokens {b.read.get('max_tokens')}")
    b.layers = [.30, .43, .56, .69, .81]; b.paper_layer = None; b.rows = (lambda D=D: D); B[n] = b
suite.extract(B, a.key, hf_id=a.hf, max_minutes=a.max_minutes)
log("BEH_DONE")
