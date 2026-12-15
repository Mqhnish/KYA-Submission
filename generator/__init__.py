"""Deterministic synthetic session generator for KYA (see docs/DATA.md).

    python -m generator                  # writes data/sessions.jsonl, data/split.json, data/history.json
    python -m generator --scale 0.1      # smaller dataset (same rules)
"""

from .dataset import generate, load_sessions, load_split, write_dataset

__all__ = ["generate", "write_dataset", "load_sessions", "load_split"]
