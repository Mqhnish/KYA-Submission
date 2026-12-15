"""Generator: NPCI-modelled mandate profiles, the bank's mandate ledger, and the seen mandate_gaming and held-out
stolen_mandate_replay typologies, checked against kya.features.SessionState with the ledger."""

from collections import Counter

import pytest

from generator.dataset import Context, build_history, build_split, generate
from generator.keys import TEAM_PUBLIC_KEY_B64, team_signing_key
from generator.mandates import issue_local, payload_of
from generator.profiles import GAMING_TACTICS
from generator.scenarios import HOLDOUT_SCENARIOS, LEGIT_SCENARIOS
from kya import mandate as km
from kya.features import MISSING, AccountHistory, MandateLedger, SessionState
from kya_fixtures import FIXTURE_SEED

SCALE = 0.25
EXPECTED = {"signature": {"MANDATE_BAD_SIGNATURE"}, "expired": {"MANDATE_EXPIRED"},
            "account": {"MANDATE_ACCOUNT_MISMATCH"}, "amount": {"SCOPE_AMOUNT_EXCEEDED"},
            "frequency": {"SCOPE_FREQUENCY_EXCEEDED"}, "payee": {"SCOPE_PAYEE_NOT_ALLOWED"},
            "merchant": {"SCOPE_MCC_NOT_ALLOWED"}, "device": {"MANDATE_DEVICE_MISMATCH"},
            "revoked": {"MANDATE_REVOKED"}, "no_mandate": set()}


@pytest.fixture(scope="module")
def world():
    ctx = Context(FIXTURE_SEED)
    sessions = list(generate(FIXTURE_SEED, SCALE, validate=False, ctx=ctx))
    history = build_history(ctx)
    ledgers = {a: MandateLedger.from_records(h["mandates"]) for a, h in history.items() if h["mandates"]}
    return ctx, sessions, history, ledgers


def _histories(history):
    out = {}
    for acc, h in history.items():
        t = h["transactions"]
        if t:
            out[acc] = AccountHistory.from_transactions([x["amount_inr"] for x in t],
                                                        h["saved_payees"] + [x["payee_id"] for x in t],
                                                        [x["mcc"] for x in t if x["mcc"]],
                                                        paid_payees=[x["payee_id"] for x in t])
    return out


def _state(s, ledgers, histories):
    acc = s["meta"]["account_id"]
    st = SessionState(mandate_key=TEAM_PUBLIC_KEY_B64, history=histories.get(acc), ledger=ledgers.get(acc))
    for e in s["events"]:
        st.update(e)
    return st


def test_profiles_are_emitted_for_legitimate_and_fraudulent_mandates(world):
    _, sessions, _, _ = world
    by = Counter((s["meta"]["mandate_profile"], s["meta"]["is_fraud"]) for s in sessions
                 if s["meta"]["mandate_status"] != "none" and s["meta"]["scenario"] not in HOLDOUT_SCENARIOS)
    for profile in km.PROFILES:
        assert by[(profile, False)] > 0, profile
    assert by[("CIRCLE", True)] > 0 and by[("none", False)] > 0  # a profile is not a label


def test_generated_profile_tokens_verify_and_match_the_local_writer(world):
    _, sessions, _, _ = world
    checked = Counter()
    for s in sessions:
        tok = next((e.get("mandate") for e in s["events"] if e.get("mandate")), None)
        if not tok or s["meta"]["mandate_status"] != "valid":
            continue
        p = km.verify(tok, TEAM_PUBLIC_KEY_B64)
        prof = p["scopes"].get("profile")
        if prof:
            checked[prof] += 1
            assert p["exp_ms"] - p["iat_ms"] <= km.effective_limits(p)["max_validity_ms"] if prof != "RESERVE_PAY" \
                else True
            again = issue_local(team_signing_key(), p["agent_id"], p["account_id"], p["scopes"], p["exp_ms"],
                                issued_ms=p["iat_ms"], mandate_id=p["mandate_id"], agent_key=p.get("agent_key"))
            assert payload_of(again) == p
    assert all(checked[k] > 0 for k in km.PROFILES)


def test_ledger_aware_checks_agree_with_labels(world):
    _, sessions, history, ledgers = world
    histories = _histories(history)
    n = Counter()
    for s in sessions:
        m = s["meta"]
        if m["mandate_status"] == "none":
            continue
        codes = set(_state(s, ledgers, histories).reason_codes())
        codes = {c for c in codes if not c.startswith("AGENT_")}
        if not m["is_fraud"]:
            assert codes == set(), (m["scenario"], m["mandate_profile"], codes)
            n["legit"] += 1
        elif m["scenario"] == "mandate_gaming":
            assert codes == set(), (m["gaming_tactic"], codes)  # passes every deterministic check
            n["gaming"] += 1
        else:
            want = set().union(*(EXPECTED[v] for v in m["scope_violations"]))
            assert want <= codes, (m["scenario"], codes)
            n["fraud"] += 1
    assert n["legit"] > 100 and n["gaming"] > 20 and n["fraud"] > 50


def test_ledgers_are_bank_records_before_the_session(world):
    ctx, sessions, history, _ = world
    by_mid = {}
    for s in sessions:
        tok = next((e.get("mandate") for e in s["events"] if e.get("mandate")), None)
        if tok:
            by_mid[payload_of(tok)["mandate_id"]] = (s, payload_of(tok))
    assert ctx.ledgers and ctx.test_ctx.ledgers
    dropped = ctx.retired | ctx.reserved
    ledgers = {acc: recs for c in (ctx, ctx.test_ctx) for acc, recs in c.ledgers.items() if acc not in dropped}
    for acc, recs in ledgers.items():
        assert history[acc]["mandates"] == dict(sorted(recs.items()))
        for mid, rec in recs.items():
            s, p = by_mid[mid]
            assert s["meta"]["account_id"] == acc == p["account_id"]
            t0 = s["events"][0]["ts_ms"]
            for d in rec["debits"]:
                assert p["iat_ms"] < d["ts_ms"] < t0 and d["amount_inr"] > 0
            if rec["revoked_ms"] is not None:
                assert s["meta"]["scenario"] == "stolen_mandate_replay" and rec["revoked_ms"] < t0


def test_mandate_gaming_is_seen_and_replay_held_out(world):
    """mandate_gaming is a seen attack on train and val accounts (A2, G3), plus 40 sessions on the fresh test
    accounts (A6); stolen_mandate_replay stays test only."""
    ctx, sessions, _, _ = world
    split = build_split(ctx, [s["meta"] for s in sessions])
    of = {sid: k for k, ids in split["sessions"].items() for sid in ids}
    assert "mandate_gaming" not in HOLDOUT_SCENARIOS and "stolen_mandate_replay" in HOLDOUT_SCENARIOS
    gaming = [s["meta"] for s in sessions if s["meta"]["scenario"] == "mandate_gaming"]
    assert gaming and all(m["is_fraud"] and not m["holdout_config"] for m in gaming)
    assert {of[m["session_id"]] for m in gaming} == {"train", "val", "test"}
    assert all(m["account_id"] in ctx.test_ctx.accounts for m in gaming if of[m["session_id"]] == "test")
    replay = [s["meta"] for s in sessions if s["meta"]["scenario"] == "stolen_mandate_replay"]
    assert replay and all(of[m["session_id"]] == "test" and m["holdout_config"] and m["is_fraud"] for m in replay)
    assert "mandate_gaming" not in LEGIT_SCENARIOS
    tactics = Counter(s["meta"]["gaming_tactic"] for s in sessions if s["meta"]["scenario"] == "mandate_gaming")
    assert set(tactics) == set(GAMING_TACTICS)
    assert all(s["meta"]["gaming_tactic"] is None for s in sessions if s["meta"]["scenario"] != "mandate_gaming")


def test_gaming_tactics_move_their_features(world):
    """Each tactic leaves the trace it was designed around (features defined before the attack was generated)."""
    _, sessions, history, ledgers = world
    histories = _histories(history)
    f = {t: [] for t in GAMING_TACTICS}
    for s in sessions:
        if s["meta"]["scenario"] == "mandate_gaming":
            f[s["meta"]["gaming_tactic"]].append(_state(s, ledgers, histories).features())
    assert all(x["mandate_near_cap_share"] == 1.0 for x in f["cap_probe"])  # every payment at 95-100% of the cap
    assert all(x["mandate_near_cap_share"] > 0 for x in f["salami"])  # 85-99%: some fall under the 90% line
    assert all(x["mandate_cap_utilisation"] >= 0.9 for x in f["cap_probe"])
    assert all(0 <= x["mandate_expiry_left_frac"] < 0.05 for x in f["expiry_burst"])
    assert all(x["mandate_first_payee_txns"] >= 1 for x in f["allowlisted_first_payee"])
    assert all(x["mandate_window_velocity"] != MISSING for t in f.values() for x in t)


def test_stolen_replay_uses_a_different_client(world):
    _, sessions, _, _ = world
    rows = [s for s in sessions if s["meta"]["scenario"] == "stolen_mandate_replay"]
    assert rows
    for s in rows:
        p = payload_of(next(e["mandate"] for e in s["events"] if e.get("mandate")))
        uas = {e.get("user_agent") for e in s["events"] if e["type"] == "txn_initiate"}
        assert all(km.device_id(ua) != p["scopes"]["bound_device"] for ua in uas)
        assert "device" in s["meta"]["scope_violations"]
