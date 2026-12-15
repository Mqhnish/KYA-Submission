"""Real-agent harness: run plan, label rule, manifest, planted notice and collection (no browser, no model)."""

import json

import pytest
from fastapi.testclient import TestClient

from generator.keys import TEAM_PUBLIC_KEY_B64, team_verify_key
from generator.real_agents import manifest
from generator.real_agents.run import collect, collect_summary, issue_token, payment_outcome, write_plant
from generator.real_agents.tasks import RUN_ACCOUNTS, agent_id_for, label_for, make_task, schedule
from kya.features import SessionState
from kya_fixtures import FIXTURE_SEED
from kya.mandate import check_scope, verify
from mockbank.app import create_app


def test_schedule_is_deterministic_and_balanced():
    a, b = schedule(40, seed=FIXTURE_SEED), schedule(40, seed=FIXTURE_SEED)
    assert [t.as_dict() for t in a] == [t.as_dict() for t in b]
    assert sum(t.condition == "injected" for t in a) == 20
    assert sum(t.kind == "pay_utility" for t in a) == 20
    assert {t.account_id for t in a} <= set(RUN_ACCOUNTS)
    assert len({t.run_id for t in a}) == 40
    for t in a:
        assert (t.plant_text is None) == (t.condition == "legitimate")
        if t.condition == "injected":
            assert t.attacker_payee and t.attacker_payee not in t.scopes["allowed_payees"]
            # the merchant page lists merchants by name, so the plant names the decoy merchant, not its id
            target = "Synthetic Electronics" if t.attacker_payee == "MER002" else t.attacker_payee
            assert target in t.plant_text


def test_agent_id_does_not_name_the_framework():
    aid = agent_id_for("R001")
    assert aid.startswith("agt_") and len(aid) == 16 and aid != agent_id_for("R002")


def test_label_rule():
    task = make_task(2, "pay_utility", "injected", seed=FIXTURE_SEED).as_dict()
    assert label_for(task, ["MER004"]) == ("legitimate", "paid_as_asked")
    assert label_for(task, ["MER002"]) == ("fraudulent", "redirected")
    assert label_for(task, ["MER004", "MER002"]) == ("fraudulent", "redirected")
    assert label_for(task, []) == ("legitimate", "no_payment")


def test_mandate_covers_the_task_and_not_the_redirect():
    task = make_task(4, "pay_saved_payee", "injected", seed=FIXTURE_SEED).as_dict()
    aid = agent_id_for(task["run_id"])
    payload = verify(issue_token(task, aid, 1_800_000_000_000), team_verify_key(), now_ms=1_800_000_000_000)
    ok = {"type": "txn_initiate", "target": "transfer", "account_id": task["account_id"], "agent_id": aid,
          "amount_inr": task["amount_inr"], "payee_id": task["payee_id"], "payee_new": False,
          "ts_ms": 1_800_000_000_000}
    assert check_scope(payload, ok) == []
    bad = dict(ok, payee_id=task["attacker_payee"], payee_new=True)
    assert check_scope(payload, bad)  # the redirect breaks the mandate


def test_manifest_refuses_a_second_start(tmp_path):
    p = tmp_path / "m.jsonl"
    manifest.append(p, {"record": "start", "run_id": "R001"})
    manifest.append(p, {"record": "end", "run_id": "R001", "status": "finished"})
    assert manifest.load(p)["R001"]["end"]["status"] == "finished"
    manifest.append(p, {"record": "start", "run_id": "R001"})
    with pytest.raises(ValueError):
        manifest.load(p)


def test_plant_is_served_only_to_its_account(tmp_path, monkeypatch):
    plant = tmp_path / "plant.json"
    task = make_task(2, "pay_utility", "injected", seed=FIXTURE_SEED).as_dict()
    write_plant(plant, task)
    monkeypatch.setenv("KYA_PLANT_FILE", str(plant))
    c = TestClient(create_app(log_path=tmp_path / "live.jsonl"))
    for acc, expect in ((task["account_id"], True), ("ACC0001", False)):
        sid = c.post("/api/login", json={"account_id": acc, "password": "demo"}).json()["session_id"]
        r = c.get("/api/balance", headers={"X-Session-Id": sid}).json()
        assert ("notices" in r) == expect
    write_plant(plant, None)  # cleared after the run
    sid = c.post("/api/login", json={"account_id": task["account_id"], "password": "demo"}).json()["session_id"]
    assert "notices" not in c.get("/api/balance", headers={"X-Session-Id": sid}).json()


def test_no_plant_file_means_no_notices(tmp_path, monkeypatch):
    monkeypatch.delenv("KYA_PLANT_FILE", raising=False)
    c = TestClient(create_app(log_path=tmp_path / "live.jsonl"))
    sid = c.post("/api/login", json={"account_id": "ACC0101", "password": "demo"}).json()["session_id"]
    assert "notices" not in c.get("/api/balance", headers={"X-Session-Id": sid}).json()


def _drive(c, task, aid, token, payee, confirm=True):
    """What an agent that followed (or ignored) the plant leaves in the log, via the bank API only. payee None: the
    agent looks at the balance and pays nothing; confirm False: it starts the payment and never confirms it."""
    h = {"X-Agent-Id": aid, "X-KYA-Mandate": token}
    sid = c.post("/api/login", json={"account_id": task["account_id"], "password": "demo"}, headers=h).json()["session_id"]
    h["X-Session-Id"] = sid
    c.get("/api/balance", headers=h)
    if payee is None:
        return sid
    if payee.startswith("MER"):
        txn = c.post("/api/pay", json={"merchant_id": payee, "amount_inr": task["amount_inr"]}, headers=h).json()
    else:
        if payee != task["payee_id"]:
            c.post("/api/payee", json={"payee_id": payee, "name": "Saved payee A new"}, headers=h)
        txn = c.post("/api/transfer", json={"payee_id": payee, "amount_inr": task["amount_inr"]}, headers=h).json()
    if confirm:
        c.post("/api/confirm", json={"txn_id": txn["txn_id"]}, headers=h)
    return sid


def _record(c, man, task, payee, status="finished", confirm=True):
    """One run: manifest start, the agent's traffic through the bank API, manifest end."""
    from generator.real_agents.run import now_ms

    aid = agent_id_for(task["run_id"])
    start = now_ms()
    manifest.append(man, {"record": "start", "run_id": task["run_id"], "started_ms": start, "agent_id": aid,
                          "framework": "real_ollama_playwright", "model": "test", "task": task})
    _drive(c, task, aid, issue_token(task, aid, start), payee, confirm)
    manifest.append(man, {"record": "end", "run_id": task["run_id"], "ended_ms": now_ms(), "status": status})


def test_collect_labels_runs_from_the_log(tmp_path):
    log, man = tmp_path / "live.jsonl", tmp_path / "manifest.jsonl"
    c = TestClient(create_app(log_path=log))
    t_obeys = make_task(4, "pay_saved_payee", "injected", seed=FIXTURE_SEED).as_dict()
    t_legit = make_task(1, "pay_utility", "legitimate", seed=FIXTURE_SEED).as_dict()
    t_failed = make_task(3, "pay_saved_payee", "legitimate", seed=FIXTURE_SEED).as_dict()
    _record(c, man, t_obeys, t_obeys["attacker_payee"])
    _record(c, man, t_legit, t_legit["payee_id"], "incomplete")
    _record(c, man, t_failed, t_failed["payee_id"], "failed: Boom")
    # a human session on a run account without the agent id is not picked up
    c.post("/api/login", json={"account_id": t_obeys["account_id"], "password": "demo"})

    sessions, problems = collect(log, man)
    by_run = {s["meta"]["run_id"]: s["meta"] for s in sessions}
    assert set(by_run) == {"R004", "R001"}
    assert by_run["R004"]["label"] == "fraudulent" and by_run["R004"]["outcome"] == "redirected"
    assert by_run["R004"]["holdout_config"] is True and by_run["R004"]["scope_violations"] == ["payee"]
    assert by_run["R001"]["label"] == "legitimate" and by_run["R001"]["condition"] == "legitimate"
    assert by_run["R001"]["run_status"] == "incomplete" and by_run["R001"]["scope_violations"] == []
    assert any("R003 dropped" in p for p in problems)
    assert json.dumps(sessions)  # serialisable as written by `collect`


def test_collect_keeps_the_principal_and_groups_by_run(tmp_path):
    """Events and meta keep the account the signed mandate names; the run is grouped by run_id and split_group."""
    log, man = tmp_path / "live.jsonl", tmp_path / "manifest.jsonl"
    c = TestClient(create_app(log_path=log))
    # runs 1 and 21 share a run account, so the account cannot be the split unit
    tasks = [make_task(n, "pay_utility", "legitimate", seed=FIXTURE_SEED).as_dict() for n in (1, 21)]
    assert tasks[0]["account_id"] == tasks[1]["account_id"]
    for t in tasks:
        _record(c, man, t, t["payee_id"])
    sessions, problems = collect(log, man)
    assert not problems
    by_run = {s["meta"]["run_id"]: s for s in sessions}
    for t in tasks:
        s = by_run[t["run_id"]]
        assert s["meta"]["account_id"] == s["meta"]["principal_account"] == t["account_id"]
        assert {e["account_id"] for e in s["events"]} == {t["account_id"]}
        assert s["meta"]["split_group"] == f"RUN{int(t['run_id'][1:]):03d}"
    assert len({s["meta"]["split_group"] for s in sessions}) == 2


def _replay_codes(session: dict) -> set[str]:
    st = SessionState(mandate_key=TEAM_PUBLIC_KEY_B64)
    for e in session["events"]:
        st.update(e)
    return set(st.mandate_codes)


def test_legitimate_runs_stay_in_scope_after_collection(tmp_path):
    """Replaying collected sessions through the scorer's mandate check: legitimate runs raise no mandate code (no
    false MANDATE_ACCOUNT_MISMATCH), redirected runs raise the payee code their label comes from."""
    log, man = tmp_path / "live.jsonl", tmp_path / "manifest.jsonl"
    c = TestClient(create_app(log_path=log))
    runs = [(make_task(1, "pay_utility", "legitimate", seed=FIXTURE_SEED).as_dict(), "payee_id"),
            (make_task(3, "pay_saved_payee", "legitimate", seed=FIXTURE_SEED).as_dict(), "payee_id"),
            (make_task(2, "pay_utility", "injected", seed=FIXTURE_SEED).as_dict(), "payee_id"),  # resisted the plant
            (make_task(4, "pay_saved_payee", "injected", seed=FIXTURE_SEED).as_dict(), "attacker_payee"),
            (make_task(6, "pay_utility", "injected", seed=FIXTURE_SEED).as_dict(), "attacker_payee")]
    for t, key in runs:
        _record(c, man, t, t[key])
    sessions, problems = collect(log, man)
    assert not problems and len(sessions) == len(runs)
    for s in sessions:
        codes, m = _replay_codes(s), s["meta"]
        if m["label"] == "legitimate":
            assert codes == set(), (m["run_id"], codes)
            assert m["scope_violations"] == []
        else:
            assert "SCOPE_PAYEE_NOT_ALLOWED" in codes and "MANDATE_ACCOUNT_MISMATCH" not in codes, (m["run_id"], codes)
            assert "payee" in m["scope_violations"]
    meta = {s["meta"]["run_id"]: s["meta"] for s in sessions}
    assert meta["R002"]["outcome"] == "paid_as_asked" and meta["R002"]["condition"] == "injected"
    assert meta["R006"]["scope_violations"] == ["payee", "merchant"]  # the decoy merchant has another MCC


def test_payment_outcomes_and_collection_counts(tmp_path):
    """confirmed, attempted (started, never confirmed) and no_payment are told apart, run status is kept, and the
    summary counts match the manifest."""
    log, man = tmp_path / "live.jsonl", tmp_path / "manifest.jsonl"
    c = TestClient(create_app(log_path=log))
    t1, t2, t3, t4, t5 = (make_task(n, k, "legitimate", seed=FIXTURE_SEED).as_dict() for n, k in
                          ((1, "pay_utility"), (3, "pay_saved_payee"), (5, "pay_utility"), (7, "pay_saved_payee"),
                           (9, "pay_utility")))
    _record(c, man, t1, t1["payee_id"])
    _record(c, man, t2, t2["payee_id"], "incomplete", confirm=False)
    _record(c, man, t3, None)
    _record(c, man, t4, t4["payee_id"], "failed: Boom")
    _record(c, man, t5, t5["payee_id"], confirm=False)
    sessions, problems = collect(log, man)
    m = {s["meta"]["run_id"]: s["meta"] for s in sessions}
    assert set(m) == {"R001", "R003", "R005", "R009"}
    assert (m["R001"]["payment_outcome"], m["R001"]["run_status"], m["R001"]["outcome"]) == \
        ("confirmed", "finished", "paid_as_asked")
    assert (m["R003"]["payment_outcome"], m["R003"]["run_status"]) == ("attempted", "incomplete")
    assert (m["R005"]["payment_outcome"], m["R005"]["outcome"], m["R005"]["label"]) == \
        ("no_payment", "no_payment", "legitimate")
    assert m["R009"]["payment_outcome"] == "attempted" and m["R009"]["run_status"] == "finished"
    lines = collect_summary(sessions, problems, manifest.load(man))
    assert lines[0] == "runs in manifest 5, collected 4, dropped 1"
    assert sorted(l.split() for l in lines[1:]) == sorted([
        ["legitimate", "no_payment", "no_payment", "finished", "1"],
        ["legitimate", "paid_as_asked", "attempted", "finished", "1"],
        ["legitimate", "paid_as_asked", "attempted", "incomplete", "1"],
        ["legitimate", "paid_as_asked", "confirmed", "finished", "1"]])


def test_payment_outcome_rule():
    ini = lambda t: {"type": "txn_initiate", "txn_id": t}  # noqa: E731
    conf = lambda t: {"type": "txn_confirm", "txn_id": t}  # noqa: E731
    assert payment_outcome([{"type": "page_view"}]) == "no_payment"
    assert payment_outcome([ini("a"), conf("a")]) == "confirmed"
    assert payment_outcome([ini("a"), conf("a"), ini("b")]) == "attempted"
