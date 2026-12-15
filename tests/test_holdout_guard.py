"""The holdout guard in tests/conftest.py: protected artifacts and protected generator seeds are refused."""

from __future__ import annotations

import json
import os
import random

import pytest

import conftest
from kya_fixtures import FIXTURE_SEED, FIXTURE_SEEDS

ROOT = conftest.ROOT


def _refused(fn) -> bool:
    """True when fn is refused; clears the recorded violation so this test itself passes."""
    try:
        fn()
    except PermissionError:
        conftest._state["violations"].clear()
        return True
    return False


@pytest.mark.parametrize("rel", ["data/split.json", "data/sessions.jsonl", "models/kya_model.joblib",
                                 "dashboard/samples.json", "eval/results.json", "report/RESULTS.md",
                                 "dashboard/samples-round2b.json", "eval/results-round2b.json",
                                 "report/RESULTS-ROUND2B.md"])
def test_protected_artifacts_are_refused_even_if_missing(rel):
    p = ROOT / rel
    assert _refused(lambda: open(p, "rb"))
    assert _refused(lambda: p.read_text())
    assert _refused(lambda: os.open(p, os.O_RDONLY))
    assert _refused(lambda: open(os.path.relpath(p), "rb"))


def test_other_repo_files_open_normally():
    assert "Synthetic data" in (ROOT / "dashboard" / "index.html").read_text()


@pytest.mark.parametrize("ns", ["kya-gen/2026/0", "kya-split/2026", "kya-acc/2026/ACC1001", "kya-real-task/1215/1",
                                "kya-gen-test/1215/3", "kya-acc-test/1215/ACC1001", "kya-ring-test/1215/ACC9101"])
def test_protected_seeds_are_refused(ns):
    assert _refused(lambda: random.Random(ns))
    assert _refused(lambda: random.Random(ns.encode()))
    r = random.Random(0)
    assert _refused(lambda: r.seed(ns))


def test_fixture_and_unrelated_seeds_are_allowed():
    random.Random(f"kya-gen/{FIXTURE_SEED}/0")
    random.Random("kya-gen/20261/0")  # a different number that merely starts with 2026
    random.Random(2026)  # integer seeds are not generator namespaces
    random.Random("anything else")


def test_fixture_seeds_are_disjoint_from_protected_seeds():
    assert not conftest.PROTECTED_SEEDS & set(FIXTURE_SEEDS)
    assert {2026, 1215} <= conftest.PROTECTED_SEEDS and FIXTURE_SEED in FIXTURE_SEEDS


def test_a_swallowed_refusal_still_fails_the_test(pytester, monkeypatch):
    """A test that catches the PermissionError is still failed by the guard at teardown."""
    tests = ROOT / "tests"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tests), str(ROOT)]))
    pytester.makeconftest((tests / "conftest.py").read_text())
    pytester.makepyfile(test_swallow="""
        from pathlib import Path

        def test_swallowed():  # the copied conftest guards <its parent>/data
            try:
                open(Path(__file__).resolve().parent.parent / "data" / "split.json")
            except PermissionError:
                pass

        def test_clean():
            pass
    """)
    res = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    res.assert_outcomes(passed=2, errors=1)  # the body passes; teardown errors
    res.stdout.fnmatch_lines(["*holdout guard refused: read of protected artifact*data/split.json*"])


@pytest.mark.root_artifacts
def test_root_artifacts_marker_is_skipped_by_default():
    assert os.environ.get("KYA_ROOT_ARTIFACTS") == "1"
    json.dumps({})
