"""Generator: mandate tokens, keys, and agreement with kya/mandate.py on every generated mandate."""

import pytest

from generator.dataset import generate
from generator.keys import TEAM_PUBLIC_KEY_B64, TEAM_PUBLIC_KEY_HEX, forger_signing_key, team_signing_key
from generator.mandates import issue_local, payload_of, pick_issuer, tamper, verify_signature
from kya_fixtures import FIXTURE_SEED

SCOPES = {"max_amount_inr": 2500, "max_txn_count": 2, "allowed_payees": ["MER004"], "allowed_mccs": ["4900"],
          "allow_new_payee": False, "allowed_actions": ["merchant", "login"]}


def test_keys_are_fixed():
    assert TEAM_PUBLIC_KEY_HEX == bytes(team_signing_key().verify_key).hex()
    assert bytes(team_signing_key()) == bytes(team_signing_key())
    assert bytes(forger_signing_key()) != bytes(team_signing_key())


def test_local_token_roundtrip_and_attacks():
    tok = issue_local(team_signing_key(), "agt_x", "ACC0001", SCOPES, 5_000, issued_ms=1_000, mandate_id="m1")
    p = verify_signature(tok, TEAM_PUBLIC_KEY_HEX)
    assert p["account_id"] == "ACC0001" and p["scopes"]["max_amount_inr"] == 2500.0
    with pytest.raises(ValueError):
        verify_signature(issue_local(forger_signing_key(), "agt_x", "ACC0001", SCOPES, 5_000), TEAM_PUBLIC_KEY_HEX)
    bad = tamper(tok, dict(SCOPES, max_amount_inr=1e6))
    assert payload_of(bad)["scopes"]["max_amount_inr"] == 1e6
    with pytest.raises(ValueError):
        verify_signature(bad, TEAM_PUBLIC_KEY_HEX)


def test_local_writer_matches_kya_mandate():
    km = pytest.importorskip("kya.mandate")
    args = (team_signing_key(), "agt_x", "ACC0001", SCOPES, 5_000)
    kw = {"issued_ms": 1_000, "mandate_id": "m1"}
    assert issue_local(*args, **kw) == km.issue_mandate(*args, **kw)
    assert pick_issuer()[1] == "kya.mandate"


def test_generated_mandates_agree_with_verifier():
    km = pytest.importorskip("kya.mandate")
    expected = {"signature": {"MANDATE_BAD_SIGNATURE"}, "expired": {"MANDATE_EXPIRED"},
                "account": {"MANDATE_ACCOUNT_MISMATCH"}, "amount": {"SCOPE_AMOUNT_EXCEEDED"},
                "frequency": {"SCOPE_FREQUENCY_EXCEEDED"}, "payee": {"SCOPE_PAYEE_NOT_ALLOWED"},
                "merchant": {"SCOPE_MCC_NOT_ALLOWED"}, "device": {"MANDATE_DEVICE_MISMATCH"},
                # revocation needs the bank ledger, which this token-only check does not pass; see
                # tests/test_generator_profiles.py for the ledger-aware version
                "revoked": set()}
    checked = 0
    for s in generate(FIXTURE_SEED, 0.2, validate=False):
        m = s["meta"]
        codes, prior, total = set(), 0, 0.0
        for e in s["events"]:
            if e["type"] == "txn_initiate" and e.get("mandate"):
                codes |= set(km.evaluate(e["mandate"], TEAM_PUBLIC_KEY_B64, e, prior_txn_count=prior,
                                         prior_total_inr=total))
                prior, total = prior + 1, total + e["amount_inr"]
        if m["mandate_status"] == "none":
            continue
        checked += 1
        if not m["is_fraud"]:
            assert codes == set(), (m["scenario"], codes)
        else:
            want = set().union(*(expected[v] for v in m["scope_violations"]))
            assert want <= codes, (m["scenario"], codes)
    assert checked > 50
