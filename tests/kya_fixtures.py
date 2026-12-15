"""Shared test data: a small generated dataset, a model trained on it, and dashboard samples chosen from it.

Built once per test process in a temporary directory, so the tests never depend on `make data` or `make train`.
The fixture's "test" split is only a subset of this temporary fixture; it is not the finals held-out dataset and
shares no seed with it (see FIXTURE_SEEDS and docs/finals/TESTING.md).
"""

from __future__ import annotations

import functools
import tempfile
from pathlib import Path

SCALE = 0.08  # about 480 sessions, all classes and splits present
# Seeds for test data. Disjoint from the production seed (2026) and the finals test seed (1215), so no fixture
# session, account draw or task is a real train, val or held-out one; tests/conftest.py refuses the protected seeds.
FIXTURE_SEEDS = range(900_000, 901_000)
FIXTURE_SEED = FIXTURE_SEEDS[1]


@functools.lru_cache(maxsize=1)
def small_data() -> Path:
    from generator import write_dataset

    d = Path(tempfile.mkdtemp(prefix="kya-test-data-"))
    write_dataset(d, seed=FIXTURE_SEED, scale=SCALE)
    return d


@functools.lru_cache(maxsize=1)
def small_dataset():
    from kya.model import build_dataset

    return build_dataset(small_data())


@functools.lru_cache(maxsize=1)
def small_model():
    from kya.model import GRID, load_histories, load_ledgers, load_mandate_key, load_registry, train

    d = small_data()
    X, metas, split_of = small_dataset()
    return train(X, metas, split_of, mandate_key=load_mandate_key(d / "split.json"),
                 histories=load_histories(d / "history.json"), ledgers=load_ledgers(d / "history.json"),
                 registry=load_registry(d / "registry.json"), grid=GRID[:1], log=lambda s: None)


def sessions(split: str | None = None):
    """(meta, events) pairs of the small dataset, optionally only one split."""
    from generator import load_sessions, load_split

    d = small_data()
    sp = load_split(d / "split.json")
    return [(m, e) for m, e in load_sessions(d / "sessions.jsonl") if split is None or sp[m["session_id"]] == split]


@functools.lru_cache(maxsize=1)
def _samples_json() -> str:
    import json

    from eval.run import choose_samples

    return json.dumps({"note": "fixture samples: chosen by eval.run.choose_samples from the fixture's test split",
                       "sessions": choose_samples(sessions("test"))}, separators=(",", ":")) + "\n"


def samples() -> list[dict]:
    """Dashboard samples chosen exactly as `make eval` chooses them, but from the fixture, not the real test split."""
    import json

    return json.loads(_samples_json())["sessions"]


def write_samples(dashboard_dir: Path) -> Path:
    """Write fixture samples as <dashboard_dir>/samples.json, in the format eval/run.py writes."""
    p = Path(dashboard_dir) / "samples.json"
    p.write_text(_samples_json(), encoding="utf-8")
    return p
