"""The dashboard's sample sessions must show what POST /score returns.

dashboard/index.html replays each session in dashboard/samples.json through POST /score/stream, one event per
request with reset on the first, and shows the response after every event. These tests replay samples chosen the
same way as `make eval` chooses them (eval.run.choose_samples), but from the fixture's test split, so they never read
the real held-out sessions. Every intermediate response is checked against KYAModel.score() on the same prefix, and
the final one against POST /score on the complete log.

Opt-in checks (tests/conftest.py): the trained model in models/kya_model.joblib replays the fixture samples with
KYA_ROOT_ARTIFACTS=1; the committed dashboard/samples.json, which is built from the real test split, is checked only
with KYA_ROOT_ARTIFACTS=1 and KYA_HOLDOUT=1, after the single scored test run.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pytest

from kya_fixtures import samples as fixture_samples
from kya_fixtures import sessions, small_model

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from kya.api import create_app

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "dashboard" / "samples.json"
PAGE = ROOT / "dashboard" / "index.html"
TRAINED = ROOT / "models" / "kya_model.joblib"
SPLIT = ROOT / "data" / "split.json"
FIELDS = ("agent_class", "trust_score", "action", "reasons")
# documented additions the page draws (docs/SCHEMA.md); receipt_id and latency_ms differ per call and are not compared
EXTRA = ("class_confidence", "review_queue", "expected_costs_inr", "chosen_by", "analyst_counterfactual", "mandate_check")
FONTS = ROOT / "dashboard" / "fonts"
DEMO_KEYS = ("human", "legit_agent", "malicious_agent")  # the brief's three-session demo



def _samples() -> list[dict]:
    return fixture_samples()


def _decision(d: dict) -> tuple:
    return tuple(d[k] for k in FIELDS)


def _shown(d: dict) -> dict:
    """Every field the dashboard shows and checks against POST /score."""
    return {k: d[k] for k in FIELDS + EXTRA}


def _replay_like_dashboard(client: TestClient, s: dict) -> list[dict]:
    out = []
    for i, ev in enumerate(s["events"]):
        r = client.post("/score/stream", json={"session_id": s["session_id"], "events": [ev], "reset": i == 0})
        assert r.status_code == 200, r.text
        out.append(r.json())
    return out


def _check(model, samples: list[dict] | None = None) -> None:
    client = TestClient(create_app(model), headers={"X-KYA-Role": "analyst"})
    for s in _samples() if samples is None else samples:
        steps = _replay_like_dashboard(client, s)
        for i, got in enumerate(steps):
            want = model.score(s["events"][: i + 1])
            assert _decision(got) == (want.agent_class, want.trust_score, want.action, want.reasons), \
                f"{s['key']}: dashboard response after event {i + 1} differs from score() on that prefix"
            assert _shown(got) == _shown(want.model_dump(mode="json")), \
                f"{s['key']}: an added field after event {i + 1} differs from score() on that prefix"
        full = client.post("/score", json={"events": s["events"]})
        assert full.status_code == 200, full.text
        assert _decision(steps[-1]) == _decision(full.json()), f"{s['key']}: final dashboard output != POST /score"
        assert _shown(steps[-1]) == _shown(full.json()), f"{s['key']}: an added field differs from POST /score"


def test_samples_cover_the_demo_and_are_replayable():
    samples = _samples()
    keys = [s["key"] for s in samples]
    assert set(DEMO_KEYS) <= set(keys) and len(keys) == len(set(keys))
    for s in samples:
        ts = [e["ts_ms"] for e in s["events"]]
        # the page sends events in file order, one per request; the stream must see the order /score sorts into
        assert ts == sorted(ts), s["key"]
        assert {e["session_id"] for e in s["events"]} == {s["session_id"]}
        assert any(e["type"] == "txn_initiate" for e in s["events"]), s["key"]


def test_samples_are_fixture_test_sessions():
    """Chosen from the fixture's test split, so no sample is a real session of any split."""
    test_ids = {m["session_id"] for m, _ in sessions("test")}
    assert all(s["session_id"] in test_ids for s in _samples())


def test_dashboard_replay_matches_scoring_path_small_model():
    _check(small_model())


@pytest.mark.root_artifacts
def test_dashboard_replay_matches_scoring_path_trained_model():
    from kya.model import KYAModel

    if not TRAINED.exists():
        pytest.skip("no trained model; run `make train`")
    _check(KYAModel.load(TRAINED))


@pytest.mark.root_artifacts
@pytest.mark.holdout  # dashboard/samples.json holds real held-out test sessions
def test_committed_samples_are_held_out_and_replayable():
    from generator import load_split
    from kya.model import KYAModel

    if not (SAMPLES.exists() and SPLIT.exists() and TRAINED.exists()):
        pytest.skip("needs dashboard/samples.json, data/split.json and models/kya_model.joblib")
    committed = json.loads(SAMPLES.read_text())["sessions"]
    split = load_split(SPLIT)
    assert set(DEMO_KEYS) <= {s["key"] for s in committed}
    assert all(split.get(s["session_id"]) == "test" for s in committed)
    _check(KYAModel.load(TRAINED), committed)


def test_page_labels_synthetic_data_and_checks_against_score():
    html = PAGE.read_text()
    assert "Synthetic data" in html and "Synthetic session" in html
    assert 'fetch("/score"' in html and 'fetch("/score/stream"' in html
    assert '"txn_initiate"' in html  # the page mirrors the decision point when it reports latency


def test_page_checks_the_added_fields_it_draws():
    html = PAGE.read_text()
    for k in FIELDS + EXTRA:
        assert f'"{k}"' in html, k  # listed in the page's agreement check
    assert "expected_costs_inr" in html and "mandate_check" in html and "review_queue" in html


def test_page_is_offline_light_and_accessible():
    import re

    html = PAGE.read_text()
    # no CDN: every URL the page loads is local (data: URIs aside)
    assert not re.findall(r'(?:src|href)="https?://', html)
    assert "url(http" not in html and "@import" not in html
    assert '/dashboard/fonts/fonts.css' in html
    assert 'aria-live="polite"' in html and "prefers-reduced-motion" in html and ":focus-visible" in html
    assert 'data-theme="light"' in html and "Synthetic data" in html
    sizes = [int(x) for x in re.findall(r"--t-[a-z]+: (\d+)px", html)]
    assert sizes and min(sizes) >= 14  # projector floor: nothing under 14px


def test_vendored_fonts_and_licences():
    css = (FONTS / "fonts.css").read_text()
    files = re.findall(r"url\(([^)]+\.woff2)\)", css)
    assert files and all((FONTS / f).exists() and (FONTS / f).read_bytes()[:4] == b"wOF2" for f in files)
    for lic in ("OFL-AnekLatin.txt", "OFL-Mukta.txt"):
        assert "SIL Open Font License" in (FONTS / lic).read_text(encoding="utf-8-sig")
    client = TestClient(create_app(small_model(), receipts=False))
    r = client.get("/dashboard/fonts/fonts.css")
    assert r.status_code == 200 and "Anek Latin" in r.text
    r = client.get("/dashboard/fonts/" + files[0])
    assert r.status_code == 200 and r.content[:4] == b"wOF2"
    assert client.get("/dashboard/fonts/../../kya/api.py").status_code == 404


def test_live_leaf_says_whether_the_bank_paid():
    """Run the page's own outcome function in Node. It reads the bank's events, never the advice alone."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "does not enforce" not in html
    body = html[html.index("function bankOutcome"):]
    body = body[:body.index("\n}\n") + 3]
    txn = {"type": "txn_initiate", "txn_id": "a"}
    paid = {"type": "txn_confirm", "txn_id": "a", "source": "server"}
    cases = [([txn], "block", " No money has moved."), ([txn, {**paid, "txn_id": "b"}], "allow", " No money has moved."),
             ([txn, {**paid, "source": "client"}], "allow", " No money has moved."),
             ([txn, paid], "allow", " The bank has paid it."), ([txn, paid], "step_up", " The bank has paid it."),
             ([txn, paid], "block", " This bank paid it anyway."), ([txn, paid], "hold", " This bank paid it anyway.")]
    calls = json.dumps([[events, 0, action] for events, action, _ in cases])
    out = subprocess.run([node, "-e", f"{body}console.log(JSON.stringify({calls}.map(c => bankOutcome(...c))))"],
                         capture_output=True, text=True, check=True, timeout=30).stdout
    assert json.loads(out) == [want for _, _, want in cases]


def test_public_dashboard_entry_points():
    from demo.scripted_agent import BANK_URL

    page = PAGE.read_text(encoding="utf-8")
    assert BANK_URL == "http://127.0.0.1:8011"
    assert "make bank-public" in page and "port 8011" in page
    assert "make stagebank" not in page and "make eval" not in page
    assert "13 Dec 2026" not in page
