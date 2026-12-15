from eval import freeze_check


def _write(path, lines):
    path.mkdir(parents=True, exist_ok=True)
    (path / "sessions.jsonl").write_text("".join(l + "\n" for l in lines), encoding="utf-8")


def test_dev_sessions_found_in_benchmark(tmp_path):
    _write(tmp_path / "bench", ['{"a":1}', '{"b":2}', '{"t":3}'])
    _write(tmp_path / "dev", ['{"a":1}', '{"b":2}'])
    r = freeze_check.dev_sessions_in_benchmark(tmp_path / "bench", tmp_path / "dev")
    assert r == {"checked": True, "dev_sessions": 2, "found_in_benchmark": 2, "all_found": True}


def test_dev_session_missing_from_benchmark(tmp_path):
    _write(tmp_path / "bench", ['{"a":1}'])
    _write(tmp_path / "dev", ['{"a":1}', '{"b":2}'])
    r = freeze_check.dev_sessions_in_benchmark(tmp_path / "bench", tmp_path / "dev")
    assert r["checked"] and not r["all_found"] and r["found_in_benchmark"] == 1


def test_crlf_lines_compare_equal(tmp_path):
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "sessions.jsonl").write_bytes(b'{"a":1}\r\n')
    _write(tmp_path / "dev", ['{"a":1}'])
    assert freeze_check.dev_sessions_in_benchmark(tmp_path / "bench", tmp_path / "dev")["all_found"]


def test_missing_bundle_is_not_checked(tmp_path):
    assert freeze_check.dev_sessions_in_benchmark(tmp_path / "x", tmp_path / "y") == {
        "checked": False, "reason": "a bundle is missing"}


def test_every_freeze_switch_is_reported():
    s = freeze_check.switches()
    for name in ("MIN_STEP_UP_P", "MAX_WAIVED_LOSS_INR", "MANDATE_GAMING_P_FLOOR", "ACCESSIBLE_FRICTION",
                 "MANDATE_COUNTER_SCOPE"):
        assert any(k.endswith("." + name) for k in s)


def test_gather_without_bundles(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze_check, "model_facts", lambda path: {"present": False})
    f = freeze_check.gather(bench_dir=tmp_path / "data", dev_dir=tmp_path / "data" / "dev")
    assert f["benchmark_fingerprint"] is None and f["development_fingerprint"] is None
    assert f["model_matches_benchmark"] is False
