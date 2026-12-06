"""Paths shared by the code.

Environment variables
---------------------
INTENTLAB_CACHE   root of the activation cache (default: /root/intentlab-cache on Paperspace, else ~/.cache/intentlab/cache)
INTENTLAB_DATA    root of downloaded / built data tables (default: /root/intentlab-data on Paperspace, else ~/.cache/intentlab/data)

Paperspace /storage and /notebooks are billed above the plan's quota, so nothing here writes there.
Data, activation caches and model weights go on the machine's own disk (/root), which is wiped when the machine stops.
"""
from __future__ import annotations

import os
from pathlib import Path


def _on_paperspace() -> bool:
    return os.path.isdir("/storage") and os.access("/storage", os.W_OK)


def _persistent_root(kind: str) -> Path:
    """Paperspace: the ephemeral /root disk (never the billed /storage). Elsewhere ~/.cache/intentlab/<kind>."""
    if _on_paperspace():
        return Path("/root") / f"intentlab-{kind}"
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "intentlab" / kind


def cache_root() -> Path:
    env = os.environ.get("INTENTLAB_CACHE")
    return Path(env).expanduser() if env else _persistent_root("cache")


def data_root() -> Path:
    env = os.environ.get("INTENTLAB_DATA")
    return Path(env).expanduser() if env else _persistent_root("data")
