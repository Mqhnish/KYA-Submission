"""Tests for kya/api.py: POST /score contract, validation, incremental endpoint and the dashboard routes."""

from __future__ import annotations

import warnings

import pytest

from kya_fixtures import sessions, small_model, write_samples

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from kya.api import create_app

BRIEF_FIELDS = {"agent_class", "trust_score", "action", "reasons", "latency_ms"}  # brief output contract
ADDED_FIELDS = {"review_queue", "expected_costs_inr", "chosen_by", "analyst_counterfactual", "receipt_id", "mandate_check", "class_confidence"}  # documented additions (docs/SCHEMA.md)
CONTRACT = BRIEF_FIELDS | ADDED_FIELDS


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(small_model()))


@pytest.fixture(scope="module")
def test_sessions():
    return sessions("test")


def test_score_contract_for_every_class(client, test_sessions):
    seen = set()
    for meta, events in test_sessions:
        if meta["agent_class"] in seen:
            continue
        seen.add(meta["agent_class"])
        r = client.post("/score", json={"events": events})
        assert r.status_code == 200, r.text
        d = r.json()
        assert set(d) == CONTRACT
        assert d["agent_class"] in ("human", "scripted_bot", "llm_agent")
        assert 0 <= d["trust_score"] <= 100
        assert d["action"] in ("allow", "step_up", "hold", "block")
        assert d["reasons"] and all(isinstance(s, str) and s.strip() for s in d["reasons"])
        assert d["latency_ms"] >= 0
    assert seen == {"human", "scripted_bot", "llm_agent"}


def test_every_response_has_reasons(client, test_sessions):
    for meta, events in test_sessions[::5]:
        d = client.post("/score", json={"events": events}).json()
        assert len(d["reasons"]) >= 1


def test_same_answer_as_in_process(client, test_sessions):
    m = small_model()
    meta, events = test_sessions[3]
    d = client.post("/score", json={"events": events}).json()
    r = m.score(events)
    assert (d["agent_class"], d["action"], d["trust_score"], d["reasons"]) == \
           (r.agent_class, r.action, r.trust_score, r.reasons)


def test_unsorted_events_are_sorted(client, test_sessions):
    meta, events = test_sessions[0]
    a = client.post("/score", json={"events": events}).json()
    # Newest first, keeping events with the same ts_ms in their original order: the server's stable sort can only
    # restore the order of distinct timestamps (a plain reversal also swaps tied key/input events, which changes
    # features legitimately).
    b = client.post("/score", json={"events": sorted(events, key=lambda e: -e["ts_ms"])}).json()
    assert (a["agent_class"], a["action"], a["trust_score"]) == (b["agent_class"], b["action"], b["trust_score"])


@pytest.mark.parametrize("body", [
    {},
    {"events": []},
    {"events": [{"session_id": "s", "account_id": "A", "ts_ms": 1, "type": "nonsense", "page": "x"}]},
    {"events": [{"session_id": "s", "account_id": "A", "ts_ms": 1, "type": "txn_initiate", "page": "transfer"}]},
    {"events": [{"session_id": "s", "account_id": "A", "ts_ms": 1, "type": "page_view", "page": "x", "text": "hi"}]},
    {"events": [{"session_id": "s", "account_id": "A", "ts_ms": 1, "type": "page_view", "page": "x"}], "extra": 1},
])
def test_invalid_input_is_422(client, body):
    assert client.post("/score", json=body).status_code == 422


def _txn_session(amount):
    base = {"session_id": "s1", "account_id": "ACC0001"}
    return [dict(base, ts_ms=1, type="page_view", page="transfer"),
            dict(base, ts_ms=2, type="txn_initiate", page="transfer", amount_inr=amount, payee_id="PAYX",
                 payee_new=True)]


def test_batch_score_counts_a_retried_transaction_once(client):
    page, txn = _txn_session(700)
    txn["event_id"] = "txn-1"
    baseline = client.post("/score", json=[page, txn]).raise_for_status().json()
    retried = client.post("/score", json={"events": [txn, page, txn]}).raise_for_status().json()
    for field in CONTRACT - {"latency_ms", "receipt_id"}:
        assert retried[field] == baseline[field]


def test_batch_score_rejects_conflicting_event_id(client):
    page, txn = _txn_session(700)
    txn["event_id"] = "txn-1"
    response = client.post("/score", json=[page, txn, dict(txn, amount_inr=1700)])
    assert response.status_code == 422
    assert response.json()["detail"] == "Conflicting events share an event_id"


def test_batch_scores_mixed_sources_and_isolates_bad_items(client):
    page, txn = _txn_session(700)
    sparse = [dict(txn, source="server", session_id="new", account_id="new-account")]
    merchant = [dict(txn, target="merchant", mcc="5411", source="server")]
    other = [dict(page, session_id="different"), txn]
    valid = [[page, txn], sparse, merchant]
    response = client.post("/score/batch", json={"sessions": [
        valid[0], {"events": valid[1]}, other, None, {"events": valid[2]},
    ]}).raise_for_status().json()
    assert [r["index"] for r in response] == list(range(5))
    assert [r["status"] for r in response] == [200, 200, 422, 422, 200]
    for single, index in zip(valid, (0, 1, 4)):
        expected = client.post("/score", json=single).raise_for_status().json()
        score = response[index]["score"]
        assert set(score) == CONTRACT
        for field in CONTRACT - {"latency_ms", "receipt_id"}:
            assert score[field] == expected[field]
    assert all(response[i]["score"] is None and response[i]["detail"] for i in (2, 3))


@pytest.mark.parametrize("sessions", [[], [None] * 51, [[None] * 25_001]])
def test_batch_size_limits(client, sessions):
    assert client.post("/score/batch", json={"sessions": sessions}).status_code == 422


def test_nested_non_finite_values_are_rejected_without_poisoning_stream(client):
    import json

    event = dict(_txn_session(700)[0], session_id="finite-check", meta={"extra": float("nan")})
    stream = {"session_id": event["session_id"], "events": [event]}
    headers = {"Content-Type": "application/json"}
    assert client.post("/score", content=json.dumps([event]), headers=headers).status_code == 422
    batch = client.post("/score/batch", content=json.dumps({"sessions": [[event]]}), headers=headers)
    assert batch.raise_for_status().json()[0]["status"] == 422
    assert client.post("/score/stream", content=json.dumps(stream), headers=headers).status_code == 422
    event.pop("meta")
    retry = client.post("/score/stream", json=stream).raise_for_status()
    assert retry.headers["X-KYA-Revision"] == "1"


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e308"])
def test_non_finite_or_huge_amount_is_422_not_500(client, literal):
    import json as _json

    body = _json.dumps({"events": _txn_session(1.0)}).replace('"amount_inr": 1.0', f'"amount_inr": {literal}')
    assert literal in body
    r = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    assert "input" not in r.text  # the error body never echoes the raw input


def test_non_finite_pointer_is_422(client):
    import json as _json

    evs = [{"session_id": "s", "account_id": "A", "ts_ms": 1, "type": "click", "page": "x",
            "pointer": {"x": 1.0, "y": 2.0}}]
    body = _json.dumps({"events": evs}).replace('"x": 1.0', '"x": NaN')
    r = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_full_log_gives_the_evaluated_decision(client, test_sessions):
    """POST /score on a complete test session returns the decision the eval measured (cut at the last
    txn_initiate), whether or not the caller cuts the log first."""
    from kya.model import decision_prefix

    checked = 0
    for meta, events in test_sessions:
        pre = decision_prefix(events)
        if len(pre) == len(events):
            continue
        a = client.post("/score", json={"events": events}).json()
        b = client.post("/score", json={"events": pre}).json()
        assert (a["agent_class"], a["action"], a["trust_score"], a["reasons"]) == \
               (b["agent_class"], b["action"], b["trust_score"], b["reasons"])
        checked += 1
        if checked >= 15:
            break
    assert checked > 0


def test_mixed_sessions_are_422(client):
    evs = [{"session_id": "s1", "account_id": "A", "ts_ms": 1, "type": "page_view", "page": "login"},
           {"session_id": "s2", "account_id": "A", "ts_ms": 2, "type": "page_view", "page": "login"}]
    assert client.post("/score", json={"events": evs}).status_code == 422


def test_single_event_session(client):
    evs = [{"session_id": "s1", "account_id": "ACC0001", "ts_ms": 1, "type": "page_view", "page": "login"}]
    d = client.post("/score", json={"events": evs}).json()
    # nothing is at stake, so the model alone never holds or blocks; a step-up is allowed only via the
    # RISKY_SESSION_NO_AMOUNT guard (p_fraud >= 0.9), which the tiny fixture model can reach on one event
    assert set(d) == CONTRACT and d["action"] in ("allow", "step_up") and d["reasons"]


def test_stream_matches_full_score(client, test_sessions):
    meta, events = test_sessions[2]
    sid = meta["session_id"]
    last = None
    for i, ev in enumerate(events):
        r = client.post("/score/stream", json={"session_id": sid, "events": [ev], "reset": i == 0})
        assert r.status_code == 200, r.text
        last = r.json()
        assert set(last) == CONTRACT and last["reasons"]
    full = client.post("/score", json={"events": events}).json()
    assert (last["agent_class"], last["action"], last["trust_score"], last["reasons"]) == \
           (full["agent_class"], full["action"], full["trust_score"], full["reasons"])


def test_stream_rejects_foreign_events(client, test_sessions):
    meta, events = test_sessions[0]
    r = client.post("/score/stream", json={"session_id": "other", "events": events[:1]})
    assert r.status_code == 422


def test_dashboard_page(client):
    r = client.get("/dashboard")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/score/stream" in r.text and "samples.json" in r.text
    assert "https://" not in r.text and "http://" not in r.text  # offline: no external resources


def test_dashboard_samples_route(client, tmp_path, monkeypatch):
    """Served from the dashboard directory; here a temporary one holding fixture samples, not the real file."""
    import kya.api

    monkeypatch.setattr(kya.api, "DASHBOARD_DIR", tmp_path)
    assert client.get("/dashboard/samples.json").status_code == 404
    write_samples(tmp_path)
    r = client.get("/dashboard/samples.json")
    assert r.status_code == 200 and "application/json" in r.headers["content-type"]
    keys = {s["key"] for s in r.json()["sessions"]}
    assert {"human", "bot", "legit_agent", "malicious_agent"} <= keys


def test_health(client):
    d = client.get("/health").json()
    assert d["ok"] is True and d["features"] > 0


# ------------------------------------------------------------------ analyst counterfactual and the live log
ANALYST = {"X-KYA-Role": "analyst"}


def test_counterfactual_only_for_analysts(client, test_sessions):
    with_cf = 0
    for _, events in test_sessions[:20]:
        plain = client.post("/score", json={"events": events}).json()
        analyst = client.post("/score", json={"events": events}, headers=ANALYST).json()
        assert plain["analyst_counterfactual"] is None
        with_cf += analyst["analyst_counterfactual"] is not None
        assert {k: v for k, v in plain.items() if k not in ("analyst_counterfactual", "receipt_id", "latency_ms")} == \
            {k: v for k, v in analyst.items() if k not in ("analyst_counterfactual", "receipt_id", "latency_ms")}
    assert with_cf > 0


def _write(path, events, mode="w"):
    import json
    with open(path, mode, encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")


def test_live_log_scores_the_session_so_far(tmp_path, test_sessions):
    meta, events = next((m, e) for m, e in test_sessions if m["txn_count"] >= 1)
    log = tmp_path / "live.jsonl"
    half = len(events) // 2
    first = list(reversed(events[:half]))  # client and server lines interleave, out of time order
    _write(log, first)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("not json\n{\"session_id\": \"partial")  # a bad line, then a line still being written
    c = TestClient(create_app(small_model(), receipts=False, live_log=log), headers=ANALYST)

    rows = c.get("/live/sessions").json()["sessions"]
    assert rows[0]["session_id"] == meta["session_id"] and rows[0]["n_events"] == half
    d = c.get(f"/live/score/{meta['session_id']}").json()
    assert d["n_events"] == half
    assert [e["ts_ms"] for e in d["events"]] == sorted(e["ts_ms"] for e in events[:half])
    want = c.post("/score", json={"events": events[:half]}).json()
    assert {k: d["score"][k] for k in ("agent_class", "trust_score", "action", "reasons", "analyst_counterfactual")} == \
        {k: want[k] for k in ("agent_class", "trust_score", "action", "reasons", "analyst_counterfactual")}

    with open(log, "a", encoding="utf-8") as fh:
        fh.write("\n")  # finish the partial line (it is invalid and skipped)
    _write(log, events[half:], mode="a")
    d = c.get(f"/live/score/{meta['session_id']}").json()
    assert d["n_events"] == len(events)
    assert d["score"]["action"] == c.post("/score", json={"events": events}).json()["action"]
    assert c.get("/live/sessions").json()["skipped_lines"] == 2
    assert c.get("/live/score/nope").status_code == 404


def test_live_score_without_analyst_header_hides_counterfactual(tmp_path, test_sessions):
    meta, events = test_sessions[0]
    log = tmp_path / "live.jsonl"
    _write(log, events)
    c = TestClient(create_app(small_model(), receipts=False, live_log=log))
    assert c.get(f"/live/score/{meta['session_id']}").json()["score"]["analyst_counterfactual"] is None


def test_missing_live_log_is_empty(tmp_path):
    c = TestClient(create_app(small_model(), receipts=False, live_log=tmp_path / "none.jsonl"))
    assert c.get("/live/sessions").json()["sessions"] == []


def test_mandate_issuer_key_from_environment(monkeypatch, test_sessions):
    """KYA_MANDATE_PUBKEY replaces the synthetic issuer key: a mandate the seed key signed no longer verifies."""
    from nacl.signing import SigningKey

    from kya.mandate import public_key_b64

    _, events = next((m, e) for m, e in test_sessions if m["mandate_status"] == "valid" and m["txn_count"] >= 1)
    model = small_model()
    before = TestClient(create_app(model, receipts=False)).post("/score", json={"events": events}).json()
    assert before["mandate_check"]["status"] in ("valid", "violated")
    monkeypatch.setenv("KYA_MANDATE_PUBKEY", public_key_b64(SigningKey(b"\x09" * 32).verify_key))
    after = TestClient(create_app(model, receipts=False)).post("/score", json={"events": events}).json()
    assert after["mandate_check"]["status"] == "unverified"
    assert model.mandate_key != public_key_b64(SigningKey(b"\x09" * 32).verify_key)  # the caller's model is untouched
