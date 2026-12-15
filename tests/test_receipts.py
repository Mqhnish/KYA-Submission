"""Decision receipts: chosen_by, the closed-form amount counterfactual, the signed hash-chained log, tamper detection
and the API fields (docs/SCHEMA.md, "Decision receipts")."""

from __future__ import annotations

import json
import math
import os
import warnings

import pytest
from nacl.signing import SigningKey

from kya import policy
from kya.receipts import (GENESIS, InputDigest, ReceiptLog, entry_hash, load_verify_key, main, verify)
from kya_fixtures import sessions, small_model

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from kya.api import create_app

P_GRID = [0.001, 0.003, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.89, 0.9, 0.95, 0.999]


# ---------------------------------------------------------------------------------------------- policy side
@pytest.mark.parametrize("p", P_GRID)
def test_allow_max_amount_is_the_allow_boundary(p):
    x = policy.allow_max_amount(p)
    assert x is not None and math.isfinite(x) and x > 0
    # inside the boundary allow is cost-optimal; just above it some other action is cheaper
    assert policy.cost_optimal_action(p, x * (1 - 1e-9)) == "allow"
    assert policy.cost_optimal_action(p, x * (1 + 1e-6) + 0.01) != "allow"
    # and it agrees with the full decision (guards on, no mandate codes) for a positive amount
    assert policy.decide(p, x * (1 - 1e-9)).action == "allow"
    assert policy.decide(p, x * (1 + 1e-6) + 0.01).action != "allow"


def test_allow_max_amount_closed_form_default_matrix():
    # with the default matrix the binding alternative is step-up: A <= (1 - p) * 20 / (0.7 * p)
    for p in P_GRID:
        assert policy.allow_max_amount(p) == pytest.approx((1 - p) * 20 / (0.7 * p))


def test_allow_max_amount_edges():
    assert policy.allow_max_amount(0.0) == math.inf
    weird = policy.CostMatrix(legit={"allow": 50.0, "step_up": 20.0, "hold": 150.0, "block": 500.0})
    assert policy.allow_max_amount(0.2, weird) is None  # step-up is cheaper than allow at every amount


def test_chosen_by():
    assert policy.decide(0.001, 500).chosen_by == "cost_optimal"
    assert policy.decide(0.95, 0).chosen_by == "guard"  # no-amount guard
    assert policy.decide(0.5, 100_000).chosen_by == "guard"  # low-confidence guard turns block into hold
    assert policy.decide(0.001, 500, ["SCOPE_PAYEE_NOT_ALLOWED"]).chosen_by == "mandate_override"
    assert policy.decide(0.001, 500, ["MANDATE_BAD_SIGNATURE"]).chosen_by == "mandate_override"
    # a floor that does not raise the action is not an override
    assert policy.decide(0.95, 100_000, ["SCOPE_PAYEE_NOT_ALLOWED"]).chosen_by == "cost_optimal"
    for p in P_GRID:
        assert policy.decide(p, 5_000).chosen_by in policy.CHOSEN_BY


def test_counterfactual_amount_text_and_threshold():
    d = policy.decide(0.05, 3_000)
    cf = policy.counterfactual(d, 0.05, 3_000)
    assert d.action == "step_up" and cf["audience"] == "analyst"
    assert cf["allow_max_amount_inr"] == pytest.approx(policy.allow_max_amount(0.05))
    assert "₹542 or less" in cf["text"] and "now ₹3,000" in cf["text"]
    d = policy.decide(0.001, 5_000)
    cf = policy.counterfactual(d, 0.001, 5_000)
    assert d.action == "allow" and cf["text"].startswith("Stays allowed up to ₹28,542")
    cf = policy.counterfactual(policy.decide(0.999, 5_000), 0.999, 5_000)
    assert cf["text"].startswith("No amount of ₹1 or more")


def test_counterfactual_mandate_override():
    codes = ["SCOPE_PAYEE_NOT_ALLOWED"]
    d = policy.decide(0.01, 500, codes)
    cf = policy.counterfactual(d, 0.01, 500, codes)
    assert d.action == "hold" and cf["allow_max_amount_inr"] is None
    assert cf["text"].startswith("If the payee were in the mandate, the payment would be allowed")
    codes = ["MANDATE_BAD_SIGNATURE"]
    d = policy.decide(0.3, 9_000, codes)
    cf = policy.counterfactual(d, 0.3, 9_000, codes)
    assert d.action == "block" and "MANDATE_BAD_SIGNATURE" in cf["text"] and "would be hold" in cf["text"]


def test_counterfactual_floor_that_does_not_set_the_action():
    codes = ["AFA_REQUIRED"]
    d = policy.decide(0.2, 50_000, codes)  # model holds, the AFA floor (step_up) is below it
    cf = policy.counterfactual(d, 0.2, 50_000, codes)
    assert d.action == "hold" and cf["text"].startswith("Would be allowed only if the amount were ₹114 or less")
    assert "no-AFA threshold" in cf["text"]


# ---------------------------------------------------------------------------------------------- receipt log
def _write(tmp_path, n=5, key=None):
    log = ReceiptLog(tmp_path / "decisions.jsonl", signing_key=key or SigningKey(b"\x07" * 32))
    ids = [log.append({"i": i, "action": "allow", "amount_inr": 100.0 * i}) for i in range(n)]
    return log, ids


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_log_verifies_and_chains(tmp_path):
    log, ids = _write(tmp_path)
    res = verify(log.path, log.verify_key)
    assert res.ok and res.entries == 5 and res.head == ids[-1]
    entries = [json.loads(x) for x in _lines(log.path)]
    assert entries[0]["prev"] == GENESIS and entries[0]["seq"] == 0
    for a, b in zip(entries, entries[1:]):
        assert b["prev"] == a["hash"] and b["seq"] == a["seq"] + 1
    assert [e["hash"] for e in entries] == ids and all(entry_hash(e) == e["hash"] for e in entries)


def test_log_resumes_the_chain_after_restart(tmp_path):
    key = SigningKey(b"\x09" * 32)
    log, ids = _write(tmp_path, 3, key)
    again = ReceiptLog(log.path, signing_key=key)
    again.append({"i": 3})
    res = verify(log.path, key.verify_key)
    assert res.ok and res.entries == 4
    assert json.loads(_lines(log.path)[-1])["prev"] == ids[-1]


def test_key_created_on_first_use_and_cli(tmp_path, capsys):
    log = ReceiptLog(tmp_path / "r" / "decisions.jsonl")
    assert not (tmp_path / "r").exists()  # nothing is written before the first append
    log.append({"x": 1})
    sk_file = tmp_path / "r" / "receipt_signing_key.hex"
    vk_file = tmp_path / "r" / "receipt_verify_key.hex"
    assert sk_file.exists() and vk_file.exists()
    if os.name != "nt":
        assert (sk_file.stat().st_mode & 0o077) == 0
    assert bytes(load_verify_key(vk_file)) == bytes(log.verify_key)
    assert main(["verify", "--log", str(log.path)]) == 0
    assert "OK: 1 entries" in capsys.readouterr().out
    assert main(["verify", "--log", str(tmp_path / "missing.jsonl")]) == 2


def _tamper(path, fn):
    lines = _lines(path)
    lines = fn(lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _edit(i, fn):
    def go(lines):
        e = json.loads(lines[i])
        fn(e)
        lines[i] = json.dumps(e, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return lines
    return go


@pytest.mark.parametrize("name,fn,expect", [
    ("edited body", _edit(2, lambda e: e["body"].update(action="block")), "entry edited"),
    ("edited amount", _edit(1, lambda e: e["body"].update(amount_inr=1.0)), "entry edited"),
    ("rehashed without key", _edit(2, lambda e: (e["body"].update(action="block"),
                                                  e.update(hash=entry_hash(e)))), "signature does not verify"),
    ("deleted entry", lambda ls: ls[:2] + ls[3:], "chain broken"),
    ("reordered", lambda ls: [ls[0], ls[2], ls[1], *ls[3:]], "seq"),
    ("duplicated", lambda ls: ls[:3] + [ls[2]] + ls[3:], "seq"),
    ("swapped signature", _edit(3, lambda e: e.update(sig=json.loads(json.dumps(e))["sig"][::-1])),
     "signature does not verify"),
    ("malformed line", lambda ls: ls[:1] + ["{not json"] + ls[1:], "malformed"),
])
def test_tampering_is_detected(tmp_path, name, fn, expect):
    log, _ = _write(tmp_path)
    _tamper(log.path, fn)
    res = verify(log.path, log.verify_key)
    assert not res.ok, name
    assert any(expect in msg for _, msg in res.problems), (name, res.problems)
    assert main(["verify", "--log", str(log.path), "--key", str(_vk_file(tmp_path, log))]) == 1


def _vk_file(tmp_path, log):
    p = tmp_path / "vk.hex"
    p.write_text(bytes(log.verify_key).hex(), encoding="utf-8")
    return p


def test_resigned_with_another_key_is_detected(tmp_path):
    log, _ = _write(tmp_path)
    forger = ReceiptLog(tmp_path / "forged.jsonl", signing_key=SigningKey(b"\x01" * 32))
    for i in range(5):
        forger.append({"i": i, "action": "block"})
    res = verify(forger.path, log.verify_key)
    assert not res.ok and any("key id" in m for _, m in res.problems)


def test_full_rewrite_with_replaced_adjacent_key_needs_a_pin(tmp_path, capsys):
    """A writer of the log directory rewrites every entry, re-signs with a new key and replaces the verify key file:
    an unpinned check passes (with a warning), a pinned key id or a key kept elsewhere catches it."""
    d = tmp_path / "r"
    log = ReceiptLog(d / "decisions.jsonl")
    for i in range(3):
        log.append({"i": i, "action": "block"})
    genuine_kid = main(["kid", "--log", str(log.path)]) == 0 and capsys.readouterr().out.strip()
    genuine_vk = tmp_path / "pinned_vk.hex"
    genuine_vk.write_text(bytes(log.verify_key).hex(), encoding="utf-8")
    assert main(["verify", "--log", str(log.path), "--expect-kid", genuine_kid]) == 0
    capsys.readouterr()
    # the forgery: same entries with entry 0 changed to allow, signed with a fresh key; verify key file replaced
    bodies = [json.loads(x)["body"] for x in _lines(log.path)]
    bodies[0]["action"] = "allow"
    log.path.unlink()
    forged_sk = SigningKey.generate()
    forged = ReceiptLog(log.path, signing_key=forged_sk)
    for b in bodies:
        forged.append(b)
    (d / "receipt_verify_key.hex").write_text(bytes(forged_sk.verify_key).hex(), encoding="utf-8")
    assert main(["verify", "--log", str(log.path)]) == 0  # unpinned: consistent, but proves nothing about who signed
    cap = capsys.readouterr()
    assert "WARNING" in cap.err and "key not pinned" in cap.out
    assert main(["verify", "--log", str(log.path), "--expect-kid", genuine_kid]) == 1
    assert "not the pinned" in capsys.readouterr().out
    assert main(["verify", "--log", str(log.path), "--key", str(genuine_vk)]) == 1


def test_truncated_tail_needs_an_anchored_head(tmp_path):
    log, ids = _write(tmp_path)
    _tamper(log.path, lambda ls: ls[:3])
    assert verify(log.path, log.verify_key).ok  # a shorter chain is still a valid chain
    res = verify(log.path, log.verify_key, expect_head=ids[-1])
    assert not res.ok and "truncated" in res.problems[0][1]


def test_input_digest_matches_one_by_one():
    _, events = sessions("test")[0]
    d = InputDigest()
    for e in events:
        d.add(e)
    assert d.hexdigest() == InputDigest(events).hexdigest() and d.n == len(events)


# ---------------------------------------------------------------------------------------------- API side
@pytest.fixture()
def api(tmp_path):
    log = ReceiptLog(tmp_path / "decisions.jsonl", signing_key=SigningKey(b"\x05" * 32))
    return TestClient(create_app(small_model(), receipts=log), headers={"X-KYA-Role": "analyst"}), log


def test_score_appends_a_verifiable_receipt(api):
    client, log = api
    seen = 0
    for meta, events in sessions("test")[:6]:
        d = client.post("/score", json={"events": events}).json()
        seen += 1
        last = json.loads(_lines(log.path)[-1])
        assert d["receipt_id"] == last["hash"]
        body = last["body"]
        assert body["session_id"] == meta["session_id"] and body["endpoint"] == "/score"
        assert {k: body["decision"][k] for k in ("agent_class", "trust_score", "action", "reasons")} == \
            {k: d[k] for k in ("agent_class", "trust_score", "action", "reasons")}
        assert body["expected_costs_inr"] == d["expected_costs_inr"]
        assert body["chosen_by"] == d["chosen_by"] in policy.CHOSEN_BY
        assert body["analyst_counterfactual"] == d["analyst_counterfactual"]
        assert body["input"]["n_events"] == len(events)
        assert "events" not in body  # only a digest of the input is kept
    res = verify(log.path, log.verify_key)
    assert res.ok and res.entries == seen


def test_receipt_fields_match_in_process_decision(api):
    client, _ = api
    _, events = sessions("test")[2]
    d = client.post("/score", json={"events": events}).json()
    r, out = small_model().score(events, details=True)
    assert d["expected_costs_inr"] == {a: round(v, 2) for a, v in out["expected_costs"].items()}
    assert d["analyst_counterfactual"] == r.analyst_counterfactual.model_dump()
    assert d["chosen_by"] == r.chosen_by


def test_stream_receipts_and_held_back_events(api):
    client, log = api
    meta, events = next((m, e) for m, e in sessions("test")
                        if m["txn_count"] >= 1 and e[-1]["type"] != "txn_initiate")
    sid = meta["session_id"]
    txns = [i for i, e in enumerate(events) if e["type"] == "txn_initiate"]
    last_txn = txns[-1]
    # A new decision on every event up to the first txn_initiate; after it, events are held back until the next
    # txn_initiate, which releases them as one decision (kya.model, the stream's decision point).
    new = [i for i in range(len(events)) if i <= txns[0] or i in txns]
    rids = []
    for i, ev in enumerate(events):
        d = client.post("/score/stream", json={"session_id": sid, "events": [ev]}).json()
        rids.append(d["receipt_id"])
    n_entries = len(_lines(log.path))
    assert n_entries == len(new)  # one receipt per new decision; held-back events add none
    assert all(rids[i] == rids[i - 1] for i in range(1, len(events)) if i not in new)
    assert all(r == rids[last_txn] for r in rids[last_txn:])
    assert len(set(rids)) == len(new)
    assert verify(log.path, log.verify_key).ok
    final = json.loads(_lines(log.path)[-1])["body"]
    assert final["input"]["sha256"] == InputDigest(events[: last_txn + 1]).hexdigest()


def test_receipts_off(monkeypatch):
    monkeypatch.setenv("KYA_RECEIPTS", "off")
    client = TestClient(create_app(small_model()), headers={"X-KYA-Role": "analyst"})
    _, events = sessions("test")[0]
    d = client.post("/score", json={"events": events}).json()
    assert d["receipt_id"] is None and d["analyst_counterfactual"]["audience"] == "analyst"
