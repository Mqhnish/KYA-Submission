"""Research round tests use only small synthetic fixtures."""
import json
from pathlib import Path

import pytest

from eval import dev_matched as study
from eval.dev_select import build_dev_dataset
from generator import matched_dev as gen
from kya.model import data_fingerprint


def fixture(path: Path):
    path.mkdir()
    sessions = {"train": ["first", "alias"], "val": ["second"]}
    accounts = {"train": ["ACC0010", "ACC0017"], "val": ["HUM017"]}
    manifest = dict(sessions=sessions, accounts=accounts, recorded_participants={"P17": "val"},
                    real_agent_split="account", mandate_public_key_b64=gen.TEAM_PUBLIC_KEY_B64)
    (path / "split.json").write_text(json.dumps(manifest))
    (path / "history.json").write_text("{}")
    (path / "registry.json").write_text("{}")
    with (path / "sessions.jsonl").open("w") as fh:
        for part in sessions:
            for sid, acc in zip(sessions[part], accounts[part]):
                m = dict(session_id=sid, account_id=acc, source="simulated_human", agent_class="human")
                if acc == "HUM017":
                    m.update(source="consented_human", participant="P17")
                event = dict(session_id=sid, account_id=acc, ts_ms=100, type="page_view", page=sid)
                fh.write(gen.dumps(dict(meta=m, events=[event])) + "\n")
    return manifest


def test_reproducible_groups_histories_and_mandates(tmp_path):
    src, a, b = (tmp_path / n for n in ("source", "a", "b"))
    fixture(src)
    before = data_fingerprint(src)
    targets = {"train": 151, "val": 61}
    for out in (a, b):
        counts = gen.build(src, out, targets)
        assert {part: c["total"] for part, c in counts.items()} == targets
        study.audit(out)
    assert data_fingerprint(src) == before
    assert data_fingerprint(a) == data_fingerprint(b)
    with pytest.raises(FileExistsError):
        gen.build(src, a, targets)
    manifest = gen.development_manifest(a)
    assert "alias" not in manifest["sessions"]["train"]
    assert "second" in manifest["sessions"]["val"]
    assert set(manifest["sessions"]) == {"train", "val"}
    _, metas, _, *_ = build_dev_dataset(a)
    groups = {}
    for m in metas:
        if m.get("matched_group"):
            groups.setdefault(m["matched_group"], []).append(m)
            if m["mandate_status"] == "valid":
                assert m["mandate_codes"] == (["SCOPE_PAYEE_NOT_ALLOWED"] if m["is_fraud"] else [])
    assert any(m.get("handoff") for m in metas)
    for group in groups.values():
        assert {m["agent_class"] for m in group} == set(gen.SOURCES)
        assert len({(m["account_id"], m["amount_inr"], m["is_fraud"]) for m in group}) == 1


@pytest.mark.parametrize("field", ["accounts", "sessions"])
@pytest.mark.parametrize("reserved", ["test", "challenge", "other"])
def test_refuse_unknown_splits_before_payload(tmp_path, field, reserved):
    src = tmp_path / "source"
    manifest = fixture(src)
    manifest[field][reserved] = ["reserved"]
    (src / "split.json").write_text(json.dumps(manifest))
    (src / "sessions.jsonl").write_text("must never decode")
    with pytest.raises(ValueError, match="train and val"):
        gen.build(src, tmp_path / "out")


def test_reject_unlisted_id_before_decoding(tmp_path):
    src = tmp_path / "source"
    manifest = fixture(src)
    (src / "sessions.jsonl").write_text('{"meta":{"session_id":"reserved"},"events":not-json}')
    with pytest.raises(ValueError, match="unexpected or duplicate"):
        list(gen.checked_rows(src, manifest))


def test_roles_signature_and_selection():
    record = dict(account_id="ACC2020")
    assert study.role("val", record) == "original"
    assert study.role("train", dict(record, matched_group="x")) == "train"
    with pytest.raises(ValueError):
        study.role("test", record)
    event = dict(ts_ms=10, type="login", page="login")
    assert study.signature([event]) == study.signature([dict(event, ts_ms=100, session_id="other")])

    def candidate(score, cost=10, approvals=2):
        row = dict(fraud_allowed=1, fraud_allowed_inr=2, fraud_loss_inr=4, per_1000_sessions_inr=cost,
                   step_up=1, severe=1, macro_f1=.8, real_agent=2, consented_human=approvals)
        return {"original": row, "matched": dict(row, macro_f1=score)}

    results = dict(A=candidate(.7), B=candidate(.9, cost=11), C=candidate(.99, approvals=1))
    assert study.select(results) == "A"
    results.update(B=candidate(.8), C=candidate(.8))
    assert study.select(results) == "B"
