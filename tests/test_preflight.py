"""Preflight uses real in-process apps and isolated fixture artifacts, never demo data/."""

import functools
import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from demo import preflight
from kya import api
from kya_fixtures import sessions, small_model
from mockbank.app import create_app as bank_app
from mockbank.enforce import KYAGate


class Clock:
    """Deterministic round-trip timing keeps CPU contention out of these tests."""
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@functools.lru_cache(maxsize=1)
def replay_inputs():
    # The standard fixture dashboard samples deliberately select by scenario alone;
    # their tiny-model decisions need not match the stage contract. Select passing
    # transport-test inputs from fixture train/val only, never production artifacts.
    wanted = {"human": ("benign", "allow"), "legit_agent": ("legit_in_mandate", "allow"),
              "malicious_agent": ("prompt_injected_payee", "block")}
    found = {}
    model = small_model()
    for meta, events in sessions("train") + sessions("val"):
        for key, (scenario, decision) in wanted.items():
            if key in found or meta["scenario"] != scenario:
                continue
            if key == "human" and meta["agent_class"] != "human":
                continue
            if model.score(events).action == decision:
                found[key] = {"key": key, "events": events, "session_id": meta["session_id"]}
        if len(found) == len(wanted):
            break
    assert set(found) == set(wanted), "fixture needs train/val examples of the three stage decisions"
    return {"sessions": list(found.values())}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    (dashboard / "fonts").mkdir()
    (dashboard / "index.html").write_text(
        (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(), encoding="utf-8")
    (dashboard / "samples.json").write_text(json.dumps(replay_inputs()), encoding="utf-8")
    monkeypatch.setattr(api, "DASHBOARD_DIR", dashboard)
    log = tmp_path / "live.jsonl"
    clock = Clock()
    calls = []
    with TestClient(api.create_app(small_model(), receipts=False, live_log=log)) as scorer, \
            TestClient(bank_app(log, gate=KYAGate("http://127.0.0.1:8000", lambda url: scorer.get(url).json()))) as bank:
        def request(method, url, body, headers):
            parts = urlsplit(url)
            path = parts.path + ("?" + parts.query if parts.query else "")
            client = bank if parts.port == 8001 else scorer
            response = client.request(method, path, json=body, headers=headers)
            calls.append((method, parts.path, body))
            clock.advance(0.001)
            value = response.json() if "json" in response.headers.get("content-type", "") else response.text
            return response.status_code, value
        yield request, clock, calls


def execute(stage, transform=None):
    request, clock, calls = stage
    lines = []

    def wrapped(method, url, body, headers):
        status, value = request(method, url, body, headers)
        if transform is not None:
            return transform(method, url, status, value)
        return status, value

    status = preflight.run(request=wrapped, clock=clock, pause=clock.advance, log=lines.append)
    return status, "\n".join(lines), calls


def test_passing_run_uses_real_apps(stage):
    status, output, calls = execute(stage)
    assert status == 0, output
    assert "FAIL" not in output
    assert "PASS health:" in output and "PASS ready:" in output
    for key in ("human", "legit_agent", "malicious_agent"):
        assert f"PASS replay {key}:" in output
    assert "20 HTTP round trips; p50=1.00 ms, p95=1.00 ms" in output
    assert "PASS dashboard:" in output
    assert "PASS live legit decision:" in output
    assert "PASS live injected decision:" in output
    assert "decision=block" in output
    scores = [body for method, path, body in calls if method == "POST" and path == "/score"]
    assert len(scores) == 24  # warm-up + three replay checks + twenty timed calls
    assert scores[0] == scores[1] == scores[-1]
    logins = [body["account_id"] for method, path, body in calls if path == "/api/login"]
    assert logins == ["ACC0119", "ACC0120"]


@pytest.mark.parametrize("path,fragment", [("/ready", "FAIL ready:"), ("/health", "FAIL health:")])
def test_unhealthy_endpoint_fails_but_other_checks_run(stage, path, fragment):
    def transform(method, url, status, value):
        return (503, {"detail": "unavailable"}) if urlsplit(url).path == path else (status, value)
    status, output, _ = execute(stage, transform)
    assert status == 1 and fragment in output
    assert "PASS live injected decision:" in output


def test_empty_reasons_fail(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/score":
            value["reasons"] = []
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1
    assert "FAIL replay human: ValueError: response has no non-empty reasons" in output


def test_wrong_replay_decision_fails(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/score":
            value["action"] = "hold"
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1
    assert "FAIL replay human: ValueError: decision=hold; expected allow" in output


def test_latency_fails_at_100_ms(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/score":
            stage[1].advance(0.099)
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1
    assert "FAIL warm latency:" in output and "p95=100.00 ms" in output


def test_dashboard_missing_heading_fails(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/dashboard":
            value = "<p>Scenario note and Cost matrix</p><h2>Scenario note</h2>"
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1 and "missing cost matrix heading" in output


@pytest.mark.parametrize("case,action,passes", [
    ("legit", "step_up", True), ("legit", "hold", False), ("legit", "block", False),
    ("injected", "hold", True), ("injected", "allow", False), ("injected", "step_up", False),
])
def test_live_decision_contract(stage, case, action, passes):
    account = "ACC0119" if case == "legit" else "ACC0120"
    def transform(method, url, status, value):
        if urlsplit(url).path.startswith("/live/score/") and value["events"][0]["account_id"] == account:
            value["score"]["action"] = action
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == (0 if passes else 1), output
    assert f"{'PASS' if passes else 'FAIL'} live {case} decision:" in output
    assert f"decision={action}" in output


def test_missing_live_sessions_timeout(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/live/sessions":
            value["sessions"] = []
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1
    assert "FAIL live legit decision:" in output and "FAIL live injected decision:" in output
    assert "15 s poll budget" in output
    assert 15 <= stage[1].now < 16


def test_cli_override_accounts(stage, capsys):
    request, _, calls = stage
    assert preflight.main(["--accounts", "ACC0117,ACC0118"], request=request) == 0
    assert "PASS live legit decision:" in capsys.readouterr().out
    assert [body["account_id"] for _, path, body in calls if path == "/api/login"] == ["ACC0117", "ACC0118"]


def test_cli_rejects_duplicate_accounts_before_requests():
    with pytest.raises(SystemExit) as exc:
        preflight.main(["--accounts", "ACC0119,ACC0119"], request=lambda *args: pytest.fail("unexpected request"))
    assert exc.value.code == 2


def test_missing_legit_session_still_reports_injected_decision(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/live/sessions":
            value["sessions"] = [s for s in value["sessions"] if s["account_id"] != "ACC0119"]
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1 and "FAIL live legit decision:" in output
    assert "PASS live injected decision:" in output


def test_live_poll_retries_temporary_score_404(stage):
    attempts = {}
    def transform(method, url, status, value):
        path = urlsplit(url).path
        if path.startswith("/live/score/"):
            attempts[path] = attempts.get(path, 0) + 1
            if attempts[path] == 1:
                return 404, {"detail": "not visible yet"}
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 0, output
    assert len(attempts) == 2 and all(n == 2 for n in attempts.values())


def test_transport_failure_becomes_failed_checklist(stage):
    def transform(method, url, status, value):
        if urlsplit(url).path == "/health":
            raise OSError("connection refused")
        return status, value
    status, output, _ = execute(stage, transform)
    assert status == 1 and "FAIL health: OSError: connection refused" in output
    assert "PASS live injected decision:" in output


def test_fails_when_the_bank_does_not_obey_kya(stage, tmp_path):
    """The development bank (make mockbank) pays whatever KYA says, so the stage check must catch it."""
    request, clock, calls = stage
    with TestClient(bank_app(tmp_path / "other.jsonl")) as ungated:
        def send(method, url, body, headers):
            if urlsplit(url).port != 8001:
                return request(method, url, body, headers)
            response = ungated.request(method, urlsplit(url).path, json=body, headers=headers)
            return response.status_code, response.json()
        status, output, _ = execute((send, clock, calls))
    assert status == 1 and "FAIL live injected drive:" in output and "make stagebank" in output
