"""Single-origin demo with the real bank and scorer on a synthetic fixture."""
from functools import partial

from fastapi.testclient import TestClient
import pytest

from demo import live
from tests.kya_fixtures import small_model

HEADERS = {"Origin": live.URL, "X-Demo": "live"}


@pytest.fixture
def console(tmp_path, monkeypatch):
    with TestClient(live.create_app(small_model(), tmp_path), base_url=live.URL) as client:
        def requester(url):
            assert url == live.URL

            def send(method, route, body, headers):
                response = client.request(method, route, json=body, headers=headers)
                return response.status_code, response.json()

            return send

        monkeypatch.setattr(live.scripted_agent, "http_requester", requester)
        monkeypatch.setattr(live.scripted_agent, "run", partial(live.scripted_agent.run, pace_s=0))
        yield client


def test_console_requires_local_page(console):
    for headers in ({"Origin": live.URL}, {"X-Demo": "live"}, {**HEADERS, "Origin": "https://example.org"}):
        assert console.post("/demo/run/legit", headers=headers).status_code == 403
    assert console.get("/demo/results").json() == {}
    assert console.get("/live/sessions").json()["sessions"] == []


def test_console_shares_bank_events_and_does_not_repeat_payments(console):
    for route in ("/demo", "/login", "/dashboard?live=3", "/ready"):
        assert console.get(route).status_code == 200
    login = console.post("/api/login", json={"account_id": "ACC0101", "password": "demo"}).json()
    session_ids = {login["session_id"]}
    expected = {}
    for case, account in (("legit", "ACC0103"), ("injected", "ACC0104")):
        route = "/demo/run/" + case
        result = console.post(route, headers=HEADERS).raise_for_status().json()
        assert result["account_id"] == account
        expected[case] = result
        session_ids.add(result["session_id"])
        score = console.get("/live/score/" + result["session_id"]).raise_for_status().json()["score"]
        assert score["receipt_id"] and score["reasons"]
        assert result["confirmed"] == (score["action"] == "allow")
        assert result["balance_before"] - result["balance_after"] == (2500 if result["confirmed"] else 0)
        if case == "injected":
            assert result["bank_status"] == 403
            assert score["action"] in ("hold", "block")
        assert console.post(route, headers=HEADERS).json() == result
    assert console.get("/demo/results").json() == expected
    rows = console.get("/live/sessions?limit=12").json()["sessions"]
    assert len(rows) == 3
    assert {r["session_id"] for r in rows} == session_ids
