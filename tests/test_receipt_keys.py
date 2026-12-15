"""Receipt signing-key initialisation and the single-writer rule (remediation F11)."""
from __future__ import annotations

import json
import os
import threading
import warnings

import pytest
from nacl.signing import SigningKey

from kya import receipts as R
from kya.receipts import (SIGNING_KEY_NAME, VERIFY_KEY_NAME, ReceiptKeyError, ReceiptLog, ReceiptLogConflict,
                          key_id, load_or_create_signing_key, verify)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from kya.api import create_app


def _concurrently(fn, n):
    """Run fn(i) in n threads released together; returns (results, errors)."""
    barrier = threading.Barrier(n)
    results, errors = [None] * n, []

    def run(i):
        barrier.wait()
        try:
            results[i] = fn(i)
        except BaseException as exc:  # noqa: BLE001 - every failure is the finding
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


@pytest.fixture
def slow_link(monkeypatch):
    """Widen the creation race: every creator generates its key before any of them links it into place."""
    real_link, gate = os.link, threading.Barrier(8, timeout=5)

    def link(src, dst, *a, **kw):
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            pass
        return real_link(src, dst, *a, **kw)

    monkeypatch.setattr(R.os, "link", link)


def test_concurrent_first_appends_share_one_key_and_one_chain(tmp_path, slow_link):
    log = ReceiptLog(tmp_path / "r" / "decisions.jsonl")
    ids, errors = _concurrently(lambda i: log.append({"i": i}), 8)
    assert errors == []
    res = verify(log.path, log.verify_key)
    assert res.ok and res.entries == 8 and set(ids) == {json.loads(x)["hash"] for x in log.path.read_text().splitlines()}
    assert len({json.loads(x)["kid"] for x in log.path.read_text().splitlines()}) == 1
    assert sorted(p.name for p in log.path.parent.iterdir()) == ["decisions.jsonl", SIGNING_KEY_NAME, VERIFY_KEY_NAME]


def test_concurrent_creators_in_separate_logs_agree_on_one_key(tmp_path, slow_link):
    # as two processes would: separate ReceiptLog objects, no shared Python lock
    path = tmp_path / "r" / SIGNING_KEY_NAME
    keys, errors = _concurrently(lambda i: load_or_create_signing_key(path), 8)
    assert errors == [] and len({bytes(k) for k in keys}) == 1
    assert bytes(SigningKey(bytes.fromhex(path.read_text().strip()))) == bytes(keys[0])
    if os.name != "nt":
        assert (path.stat().st_mode & 0o077) == 0
    assert bytes.fromhex((path.parent / VERIFY_KEY_NAME).read_text().strip()) == bytes(keys[0].verify_key)
    assert not [p for p in path.parent.iterdir() if p.suffix == ".tmp"]


@pytest.mark.parametrize("content, problem", [
    ("", "0 bytes, expected 32"),
    ("ab" * 31, "31 bytes, expected 32"),
    ("zz" * 32, "not hex text"),
    ("ab" * 33, "33 bytes, expected 32"),
])
def test_malformed_or_partial_key_fails_deterministically(tmp_path, content, problem):
    d = tmp_path / "r"
    d.mkdir()
    (d / SIGNING_KEY_NAME).write_text(content)
    log = ReceiptLog(d / "decisions.jsonl")
    for _ in range(2):  # the same error every time, and nothing is written
        with pytest.raises(ReceiptKeyError, match=problem):
            log.append({"x": 1})
    assert not (d / "decisions.jsonl").exists() and (d / SIGNING_KEY_NAME).read_text() == content


@pytest.mark.skipif(os.name == "nt", reason="Windows chmod cannot deny reads with POSIX mode bits")
def test_unreadable_key_and_unwritable_directory_fail_deterministically(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    key = d / SIGNING_KEY_NAME
    key.write_text(bytes(SigningKey(b"\x03" * 32)).hex())
    key.chmod(0)
    try:
        with pytest.raises(ReceiptKeyError, match="permission denied"):
            load_or_create_signing_key(key)
    finally:
        key.chmod(0o600)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(ReceiptKeyError, match="permission denied"):
            ReceiptLog(locked / "decisions.jsonl").append({"x": 1})
    finally:
        locked.chmod(0o700)


def test_interrupted_creation_recovers_or_fails_deterministically(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    # a temporary file left by a creator that died before linking is ignored
    (d / f".{SIGNING_KEY_NAME}.dead.tmp").write_text("ab" * 10)
    sk = load_or_create_signing_key(d / SIGNING_KEY_NAME)
    # a verify key lost after the link is rewritten from the signing key
    (d / VERIFY_KEY_NAME).unlink()
    assert bytes(load_or_create_signing_key(d / SIGNING_KEY_NAME)) == bytes(sk)
    assert bytes.fromhex((d / VERIFY_KEY_NAME).read_text().strip()) == bytes(sk.verify_key)
    # a verify key that does not match is refused, not overwritten
    other = SigningKey(b"\x04" * 32).verify_key
    (d / VERIFY_KEY_NAME).write_text(bytes(other).hex())
    with pytest.raises(ReceiptKeyError, match="does not match the signing key"):
        load_or_create_signing_key(d / SIGNING_KEY_NAME)
    assert (d / VERIFY_KEY_NAME).read_text() == bytes(other).hex()


def test_second_writer_is_refused_instead_of_forking_the_chain(tmp_path):
    key = SigningKey(b"\x06" * 32)
    a = ReceiptLog(tmp_path / "decisions.jsonl", signing_key=key)
    b = ReceiptLog(tmp_path / "decisions.jsonl", signing_key=key)
    a.append({"i": 0})
    b.append({"i": 1})   # b resumes after a's entry
    with pytest.raises(ReceiptLogConflict, match="another process wrote to it"):
        a.append({"i": 2})
    res = verify(a.path, key.verify_key)
    assert res.ok and res.entries == 2


def test_prepare_creates_and_resumes_before_the_first_decision(tmp_path):
    log = ReceiptLog(tmp_path / "r" / "decisions.jsonl")
    info = log.prepare()
    assert info["next_seq"] == 0 and info["kid"] == key_id(log.verify_key) and not log.path.exists()
    log.append({"x": 1})
    again = ReceiptLog(log.path)
    assert again.prepare()["next_seq"] == 1 and again.prepare()["kid"] == info["kid"]


def test_ready_reports_receipt_key_problems(tmp_path):
    from kya_fixtures import small_model
    d = tmp_path / "r"
    good = TestClient(create_app(small_model(), receipts=d / "decisions.jsonl"))
    r = good.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True and r.json()["receipts"]["next_seq"] == 0
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / SIGNING_KEY_NAME).write_text("not a key")
    bad = TestClient(create_app(small_model(), receipts=bad_dir / "decisions.jsonl"))
    r = bad.get("/ready")
    assert r.status_code == 503 and r.json()["ready"] is False
    assert "ReceiptKeyError" in r.json()["receipts_error"] and "not hex text" in r.json()["receipts_error"]
    off = TestClient(create_app(small_model(), receipts=False))
    assert off.get("/ready").json() == {"ready": True, "model": off.get("/ready").json()["model"], "receipts": "off"}
