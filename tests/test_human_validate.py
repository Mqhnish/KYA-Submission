import json

from generator.humans.validate import check_session, load_jsonl, main


def session(n_keys=12, sid="s1", participant="P07", task="T2"):
    """A small recorded session in the kya/schema.py format, as the mock bank writes it."""
    view = {"session_id": sid, "account_id": "ACC0007", "ts_ms": 1000, "type": "page_view", "page": "login",
            "source": "client", "user_agent": "Mozilla/5.0", "webdriver_flag": False,
            "viewport": {"w": 1280, "h": 720, "screen_w": 1920, "screen_h": 1080}}
    if participant:
        view["meta"] = {"participant": participant, "task": task}
    evs = [view]
    t = 1000
    for i in range(n_keys):
        t += 80
        evs.append({"session_id": sid, "account_id": "ACC0007", "ts_ms": t, "type": "key", "page": "transfer",
                    "source": "client", "target": "amount", "key_phase": "down" if i % 2 == 0 else "up",
                    "key_class": "char", "trusted": True})
    evs.append({"session_id": sid, "account_id": "ACC0007", "ts_ms": t + 500, "type": "click", "page": "transfer",
                "source": "client", "target": "send", "pointer": {"x": 10, "y": 20}, "trusted": True})
    evs.append({"session_id": sid, "account_id": "ACC0007", "ts_ms": t + 510, "type": "txn_initiate", "page": "api",
                "source": "server", "target": "transfer", "amount_inr": 500.0, "payee_id": "PAY0007A",
                "payee_new": False})
    return evs


def test_valid_session_passes():
    r = check_session("s1", session(20), consented=True)
    assert r.ok, r.errors
    assert r.warnings == []
    assert r.counts["key"] == 20
    assert (r.participant, r.task) == ("P07", "T2")


def test_events_out_of_order_are_fine():
    evs = session(20)
    evs.reverse()  # client and server lines interleave in the log
    assert check_session("s1", evs).ok


def test_typed_content_is_rejected():
    evs = session(20)
    evs[3]["meta"] = {"key": "7"}
    r = check_session("s1", evs)
    assert not r.ok
    assert any("forbidden" in e for e in r.errors)


def test_nested_personal_data_is_rejected():
    evs = session(20)
    evs[0]["meta"]["email"] = "x@y.z"
    assert any("meta.email" in e for e in check_session("s1", evs).errors)


def test_schema_errors_are_reported():
    evs = session(20)
    evs[-1]["amount_inr"] = "lots"
    evs[2]["key_class"] = "digit"
    errs = check_session("s1", evs).errors
    assert any("amount_inr" in e for e in errs)
    assert any("key_class" in e for e in errs)


def test_page_view_must_carry_client_attributes():
    evs = session(20)
    del evs[0]["viewport"]
    assert any("viewport" in e for e in check_session("s1", evs).errors)


def test_participant_code_required_only_when_consented():
    evs = session(20, participant=None)
    assert check_session("s1", evs).ok
    assert any("participant" in e for e in check_session("s1", evs, consented=True).errors)
    assert not check_session("s1", session(20, participant="Mohnish")).ok


def test_short_and_scripted_sessions_warn_but_pass():
    evs = session(2)
    evs[1]["trusted"] = False
    r = check_session("s1", evs)
    assert r.ok
    assert any("aborted" in w for w in r.warnings)
    assert any("untrusted" in w for w in r.warnings)


def test_cli_groups_sessions_and_reports(tmp_path, capsys):
    good = session(20)
    other = session(20, sid="s2")
    other[2]["type"] = "telepathy"
    p = tmp_path / "x.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in good + other) + "\nnot json\n", encoding="utf-8")
    sessions, parse_errors = load_jsonl([p])
    assert set(sessions) == {"s1", "s2"}
    assert len(parse_errors) == 1
    assert main([str(p)]) == 1
    out = capsys.readouterr().out
    assert "OK  s1" in out and "BAD s2" in out
