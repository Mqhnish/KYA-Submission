"""Test-wide settings and the holdout guard.

Decision receipts from API tests go to a temporary directory, never to data/receipts/.

The guard keeps the default test run away from the finals holdout and from anything built from it:
  * reading a protected root artifact (data/, models/, dashboard samples, evaluation results and
    reports for both rounds) raises PermissionError and fails the test, even if the error is caught;
  * seeding a generator stream (random.Random("kya-<name>/<seed>/...")) with a protected seed (the production
    seed 2026, the finals test seed 1215, or generator.dataset.TEST_SEED when it exists) does the same.
Tests build their data from tests/kya_fixtures.py, whose seeds lie in FIXTURE_SEEDS and never meet these.

Two markers lift the guard for one test, and are skipped unless asked for:
  * root_artifacts: reads data/ or models/ in the working tree (KYA_ROOT_ARTIFACTS=1);
  * holdout: may touch held-out sessions; only for the single scored test run (KYA_HOLDOUT=1).
"""

from __future__ import annotations

import builtins
import io
import os
import random
import re
import tempfile
from pathlib import Path

import pytest

from kya_fixtures import FIXTURE_SEEDS

os.environ.setdefault("KYA_RECEIPTS", os.path.join(tempfile.mkdtemp(prefix="kya-test-receipts-"), "decisions.jsonl"))

ROOT = Path(__file__).resolve().parent.parent
PROTECTED_PATHS = tuple(os.path.realpath(p) for p in (
    ROOT / "data", ROOT / "models", ROOT / "dashboard" / "samples.json",
    ROOT / "eval" / "results.json", ROOT / "report" / "RESULTS.md",
    ROOT / "dashboard" / "samples-round2b.json", ROOT / "eval" / "results-round2b.json",
    ROOT / "report" / "RESULTS-ROUND2B.md"))
PROTECTED_SEEDS = {2026, 1215}
try:  # follow the generator if the finals test seed moves
    from generator import dataset as _ds

    PROTECTED_SEEDS |= {_ds.DEFAULT_SEED} | ({_ds.TEST_SEED} if hasattr(_ds, "TEST_SEED") else set())
except ImportError:
    pass
assert not PROTECTED_SEEDS & set(FIXTURE_SEEDS), "fixture seeds must never equal a protected seed"
SEED_NS = re.compile(r"^kya-[a-z0-9-]+/(\d+)(?:/|$)")
OPT_IN = {"root_artifacts": "KYA_ROOT_ARTIFACTS", "holdout": "KYA_HOLDOUT"}

_state = {"active": True, "violations": []}
_open, _os_open, _seed = builtins.open, os.open, random.Random.seed


def protected_path(p) -> str | None:
    if isinstance(p, int):
        return None
    try:
        real = os.path.realpath(os.fsdecode(p))
    except TypeError:
        return None
    for root in PROTECTED_PATHS:
        if real == root or real.startswith(root + os.sep):
            return real
    return None


def protected_seed(a) -> int | None:
    if isinstance(a, (bytes, bytearray)):
        a = a.decode("utf-8", "replace")
    if isinstance(a, str):
        m = SEED_NS.match(a)
        if m and int(m.group(1)) in PROTECTED_SEEDS:
            return int(m.group(1))
    return None


def _refuse(what: str):
    _state["violations"].append(what)
    raise PermissionError(f"holdout guard: {what} (see tests/conftest.py)")


def _guarded_open(file, *args, **kwargs):
    if _state["active"] and (hit := protected_path(file)):
        _refuse(f"read of protected artifact {hit}")
    return _open(file, *args, **kwargs)


def _guarded_os_open(path, *args, **kwargs):
    if _state["active"] and (hit := protected_path(path)):
        _refuse(f"read of protected artifact {hit}")
    return _os_open(path, *args, **kwargs)


def _guarded_seed(self, a=None, version=2):
    if _state["active"] and (s := protected_seed(a)) is not None:
        _refuse(f"generator stream {a!r} uses protected seed {s}")
    return _seed(self, a, version)


def install() -> None:
    builtins.open = io.open = _guarded_open
    os.open = _guarded_os_open
    random.Random.seed = _guarded_seed


install()


def pytest_configure(config):
    for name, env in OPT_IN.items():
        config.addinivalue_line("markers", f"{name}: lifts the holdout guard; runs only with {env}=1")


def pytest_collection_modifyitems(config, items):
    for item in items:
        for name, env in OPT_IN.items():
            if item.get_closest_marker(name) and os.environ.get(env) != "1":
                item.add_marker(pytest.mark.skip(reason=f"{name}: set {env}=1 to run"))


@pytest.fixture(autouse=True)
def holdout_guard(request):
    lifted = any(request.node.get_closest_marker(n) and os.environ.get(e) == "1" for n, e in OPT_IN.items())
    _state["active"], _state["violations"] = not lifted, []
    yield
    hits, _state["active"], _state["violations"] = list(_state["violations"]), True, []
    if hits:
        pytest.fail("holdout guard refused: " + "; ".join(sorted(set(hits))), pytrace=False)
