"""Behaviour suite: one YAML config per paper, the same extraction and detect check for every behaviour.

    from intentlab import suite
    B = suite.load()                       # behaviours/*.yaml
    suite.extract(B, "llama8b", limit=20)  # GPU; cached and resumable
    det = suite.detect(B, ["llama8b"])     # does a linear detector work on this behaviour?
"""
from .config import Behaviour, load, show
from .reads import MODELS, available, extract
from .evaluate import detect, tpr_at_fpr
from .validate import validate
from .plot import plot_detect

__all__ = ["Behaviour", "load", "show", "MODELS", "available", "extract", "detect", "validate", "tpr_at_fpr", "plot_detect"]
