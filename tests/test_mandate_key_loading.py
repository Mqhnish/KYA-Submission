"""The demo's mandate issuer key from the environment or a file. The default and the generated data keep the test key."""
import stat

import pytest
from fastapi.testclient import TestClient
from nacl.signing import SigningKey

from demo import scripted_agent
from generator import keys
from kya.api import create_app
from kya.mandate import MandateError, public_key_b64, verify
from mockbank.app import create_app as create_bank
from tests.kya_fixtures import small_model

SEED = "0b" * 32
NOW = 1_800_000_000_000


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in ("KYA_MANDATE_KEY", "KYA_MANDATE_KEY_FILE", "KYA_MANDATE_PUBKEY"):
        monkeypatch.delenv(name, raising=False)


def test_default_is_the_team_key():
    assert bytes(keys.mandate_signing_key()) == bytes(keys.team_signing_key())
    assert bytes(keys.mandate_signing_key({"KYA_MANDATE_KEY": " "})) == bytes(keys.team_signing_key())


def test_environment_and_file_give_the_same_key(tmp_path, monkeypatch):
    path = tmp_path / "issuer.key"
    path.write_text(SEED + "\n")
    assert bytes(keys.mandate_signing_key({"KYA_MANDATE_KEY": SEED})) == bytes.fromhex(SEED)
    assert bytes(keys.mandate_signing_key({"KYA_MANDATE_KEY_FILE": str(path)})) == bytes.fromhex(SEED)
    monkeypatch.setenv("KYA_MANDATE_KEY", SEED)
    token = scripted_agent.issue_demo_mandate("agt", "ACC0103", 2500.0, NOW)
    assert verify(token, SigningKey(bytes.fromhex(SEED)).verify_key)["account_id"] == "ACC0103"
    with pytest.raises(MandateError):
        verify(token, keys.team_verify_key())


def test_generated_data_ignores_the_setting(monkeypatch):
    before = bytes(keys.team_signing_key())
    monkeypatch.setenv("KYA_MANDATE_KEY", SEED)
    assert bytes(keys.team_signing_key()) == before


@pytest.mark.parametrize("env", [
    {"KYA_MANDATE_KEY": "secret-not-hex"}, {"KYA_MANDATE_KEY": "0c" * 31},
    {"KYA_MANDATE_KEY": SEED, "KYA_MANDATE_KEY_FILE": "x"}, {"KYA_MANDATE_KEY_FILE": "/no/such/key"}])
def test_a_bad_setting_stops_without_showing_the_key(env):
    with pytest.raises(keys.MandateKeyError) as err:
        keys.mandate_signing_key(env)
    assert env.get("KYA_MANDATE_KEY", "no key") not in str(err.value)


def test_new_key_file_is_private_and_never_overwritten(tmp_path, capsys):
    path = tmp_path / "issuer.key"
    keys.main(["--new", str(path)])
    out = capsys.readouterr().out
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    first = path.read_text()
    assert first.strip() not in out
    assert f"KYA_MANDATE_PUBKEY={public_key_b64(SigningKey(bytes.fromhex(first.strip())))}" in out
    with pytest.raises(SystemExit):
        keys.main(["--new", str(path)])
    assert path.read_text() == first


@pytest.mark.parametrize("trusted, status", [(True, "valid"), (False, "unverified")])
def test_scorer_accepts_the_new_issuer_only_when_told_to(tmp_path, monkeypatch, trusted, status):
    monkeypatch.setenv("KYA_MANDATE_KEY", SEED)
    if trusted:
        monkeypatch.setenv("KYA_MANDATE_PUBKEY", public_key_b64(SigningKey(bytes.fromhex(SEED))))
    log = tmp_path / "live.jsonl"
    bank = TestClient(create_bank(log))

    def request(method, path, body, headers):
        r = bank.request(method, path, json=body, headers=headers)
        return r.status_code, r.json()

    out = scripted_agent.run("legit", "ACC0103", 2500.0, request, pause=lambda s: None, log=lambda s: None)
    api = TestClient(create_app(small_model(), receipts=False, live_log=log))
    score = api.get(f"/live/score/{out['session_id']}").json()["score"]
    assert score["mandate_check"]["status"] == status
    if not trusted:
        assert score["action"] == "block"
