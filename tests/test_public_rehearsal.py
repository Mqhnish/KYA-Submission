"""Synthetic public rehearsal checks. No service or benchmark files required."""
import json
import sys

from fastapi.testclient import TestClient
from nacl.signing import SigningKey
import pytest

from demo import challenge, public
from kya.api import create_app
from kya.receipts import ReceiptLog
from tests.kya_fixtures import small_model


def test_public_scenarios_are_repeatable_and_disjoint():
    ids = set()
    for kind, count in challenge.COUNTS.items():
        for i in range(count):
            events = challenge.scenario(kind, i)
            ids.add(events[0]["session_id"])
            assert events == challenge.scenario(kind, i)
            assert all(e["account_id"].startswith("DEMO-") for e in events)
    assert len(ids) == 900
    assert challenge.COUNTS["redirect"] + challenge.COUNTS["mandate"] == 250


def test_public_bank_checks(tmp_path):
    path = tmp_path / "bank.jsonl"
    receipts = ReceiptLog(tmp_path / "receipts.jsonl", SigningKey.generate())
    with TestClient(create_app(small_model(), receipts=receipts, live_log=path)) as client:
        outcomes = challenge.bank_checks(client, path, small_model())
        assert outcomes["legit"] == {"executed": False, "recommendation": "step_up"}
        assert not outcomes["injected"]["executed"]
        assert outcomes["injected"]["recommendation"] in ("hold", "block")
        challenge.contracts(client)


def test_public_build_refuses_incomplete_or_changed_model(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="Incomplete"):
        public.prepare(tmp_path)
    record = dict(profile=public.PROFILE, sha256=public.digest(path), sessions=1)
    (tmp_path / "build.json").write_text(json.dumps(record))
    assert public.prepare(tmp_path) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        public.prepare(tmp_path)


@pytest.mark.parametrize("extra", [[], ["--sha256", "wrong"]])
def test_custom_model_requires_matching_digest(tmp_path, monkeypatch, extra):
    path = tmp_path / "dummy"
    path.write_bytes(b"no model")
    monkeypatch.setattr(sys, "argv", ["challenge", "--model", str(path), *extra])
    with pytest.raises(SystemExit) as exc:
        challenge.main()
    assert exc.value.code == 2
