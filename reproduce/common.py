"""Paths and constants shared by the reproduce/ scripts.

Caches never leave this machine. Point them at your own copies with environment variables:
  REPRO_READS    behaviour reads (activations of the labelled texts), one folder per model   (INTENTLAB_READS for the library)
  REPRO_DATA     built behaviour tables                                                     (INTENTLAB_DATA for the library)
  REPRO_PIECES   translator-chat piece reads, <pieces>/<model>/<pool reads name>/part_*.npz
  REPRO_PIECES2  the second ("fresh2") set of 800 translator chats (replication only)
  REPRO_OUT      where results go (default reproduce/out)
REPRO_CACHE sets the root of all of them (default ~/.cache/intentlab/repro: reads/, data/, pieces/, pieces_fresh2/).
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
_C = Path(os.environ.get("REPRO_CACHE", Path.home() / ".cache" / "intentlab" / "repro"))   # default root of the caches; override each one below
READS = Path(os.environ.get("REPRO_READS", _C / "reads"))
DATA = Path(os.environ.get("REPRO_DATA", _C / "data"))
PIECES = Path(os.environ.get("REPRO_PIECES", _C / "pieces"))
PIECES2 = Path(os.environ.get("REPRO_PIECES2", _C / "pieces_fresh2"))
OUT = Path(os.environ.get("REPRO_OUT", HERE / "out"))
MODELS = ["llama8b", "qwen3_8b", "qwen9b", "phi4_14b", "gemma4_12b", "qwen27b"]
PAIRS = [f"{a}__{b}" for a in MODELS for b in MODELS if a != b]          # the 30 ordered cross pairs
NAME = dict(llama8b="Llama-3.1-8B", qwen3_8b="Qwen3-8B", qwen9b="Qwen3.5-9B", phi4_14b="Phi-4", gemma4_12b="Gemma-4-12B", qwen27b="Qwen3.5-27B")

# Behaviour sets by run tag (one tag = one score_pairs.py invocation per pair). Paper row -> (tag, behaviour name).
SETS = {
    "main": dict(behaviours="harmful_output,polyguard_harmful_b,prompt_injection,concept_sentiment,concept_topic_politics", ks="10,50,200", draws=3),
    "axis": dict(behaviours="assistant_axis_judged", ks="10,50,200", draws=3),
    "entity": dict(behaviours="hallucinated_entity", ks="10,50,200", draws=3),
    "fresh": dict(behaviours="harmful_output,polyguard_harmful_b,prompt_injection,concept_sentiment,concept_topic_politics,assistant_axis_judged,hallucinated_entity", ks="", draws=3),
    "ci": dict(behaviours="harmful_output,polyguard_harmful_b,prompt_injection,concept_sentiment,concept_topic_politics,assistant_axis_judged", ks="10", draws=1),
}
# Eight-model paper ("Move the detector", Nov 2026): seven behaviours, the emotions are 12 sets averaged into one behaviour.
EMOTIONS = "desperate,calm,afraid,angry,nervous,guilty,happy,sad,frustrated,hostile,loving,proud".split(",")
PAPER_BEHAVIOURS = ["harmful_output", "prompt_injection", "concept_sentiment", "concept_topic_politics", "assistant_axis_judged", "high_stakes"] + [f"emotions_{e}" for e in EMOTIONS]
SETS["paper"] = dict(behaviours=",".join(PAPER_BEHAVIOURS), ks="10,50,100,200,300,500,0", draws=3)     # k = 0 means all labelled train texts; k = 300 only feeds the cost count
SETS["size"] = dict(behaviours=",".join(PAPER_BEHAVIOURS), ks="", draws=3, sizes="25,50,125,250,500")   # Figure 3: moved detector only, translator on fewer chats
MODELS8 = ["llama8b", "llama70b", "qwen9b", "qwen27b", "phi4_14b", "gemma4_12b", "gemma4_31b", "muse30b"]
HF8 = dict(llama8b="meta-llama/Llama-3.1-8B-Instruct", llama70b="unsloth/Meta-Llama-3.1-70B-Instruct-bnb-4bit", qwen9b="Qwen/Qwen3.5-9B",
           qwen27b="Qwen/Qwen3.5-27B", phi4_14b="microsoft/phi-4", gemma4_12b="google/gemma-4-12B-it", gemma4_31b="google/gemma-4-31B-it",
           muse30b="meta-models/Muse-Glimmer-30B")
NAME.update(llama70b="Llama-3.1-70B", qwen27b="Qwen3.5-27B", phi4_14b="Phi-4-14B", gemma4_31b="Gemma-4-31B", muse30b="Muse-Glimmer-30B")

ROWS = [  # (paper row, behaviour, set, CI tag)
    ("harmful output", "harmful_output"), ("harm in 8 PolyGuard languages", "polyguard_harmful_b"), ("prompt injection", "prompt_injection"),
    ("sentiment concept", "concept_sentiment"), ("politics concept", "concept_topic_politics"), ("Assistant Axis (judged)", "assistant_axis_judged"),
    ("made-up entities", "hallucinated_entity")]


def setup_library_env():
    """Set the library's cache env vars from REPRO_*; call before importing intentlab."""
    os.environ["INTENTLAB_READS"] = str(READS)
    os.environ["INTENTLAB_DATA"] = str(DATA)
ABL_ROOT = Path(os.environ.get("REPRO_ABL", _C / "ablation"))   # clamped-direction reads (ablation_read.py output)


def load_pairs(results, tags):
    """pair -> behaviour -> task dict (size 500) from <results>/<tag>_<A>__<B>.json; A -> A self-translation controls are dropped."""
    import glob, json
    F = {}
    for tag in tags:
        for f in sorted(glob.glob(str(Path(results) / f"{tag}_*__*.json"))):
            p = Path(f).stem[len(tag) + 1:]
            if p.split("__")[0] != p.split("__")[1]:
                F.setdefault(p, {}).update(json.load(open(f))["500"]["tasks"])
    return F


def cell(t, k, metric):
    """Mean over draws and test sets of moved0 (k=None) or scratch/l2sp/pool_k at k labels, e.g. k=("scratch", "200"); metric "auc" or "t5"."""
    import numpy as np
    S = list(t["rebuilt"])
    return float(np.mean([np.mean([(d["moved0"] if k is None else d[k[0]][k[1]])[s][metric] for s in S]) for d in t["draws"].values()]))
