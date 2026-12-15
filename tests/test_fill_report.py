"""Report filling uses only tiny temporary JSON fixtures, never benchmark data."""

import json
from pathlib import Path

import pytest

from report.fill_report import FORMAT_OVERRIDES, format_value, main, render


@pytest.mark.parametrize("path,value,expected", [
    ("reasons.share", 0.9567, "95.7%"),
    ("cost.legit_non_allow_rate", 0.0249, "2.5%"),
    ("class.macro_f1", 0.87654, "0.877"),
    ("class.human.recall", 1, "1.000"),
    ("fraud.roc_auc", 0.98765, "0.988"),
    ("fraud.pr_auc", 0.12345, "0.123"),
    ("latency.full.p95_ms", 12.345, "12.35"),
    ("cost.per_1000_sessions_inr", 1234567.89, "₹12,34,567.89"),
    ("cost.fraud_allowed_inr", -1234.5, "-₹1,234.50"),
    ("cost.fraud_allowed_inr", 0, "₹0.00"),
    ("dataset.coverage.real_agent_test", 12, "12"),
    ("dataset.coverage.consented_humans.train", 12, "12"),
    ("cost.fraud_allowed", 3, "3"),
    ("assistive.n", 0, "0"),
    ("settings.accessible_friction", True, "enabled"),
    ("settings.accessible_friction", False, "disabled"),
    ("model.risk_calibration", "platt_val", "platt_val"),
    ("rigour.bootstrap.all.intervals.legit_hold_block_per_1000.estimate", 2, "2.000"),
])
def test_formats(path, value, expected):
    assert format_value(path, value) == expected


def test_exact_override(monkeypatch):
    monkeypatch.setitem(FORMAT_OVERRIDES, "custom.total", "rupees")
    assert format_value("custom.total", 12345678) == "₹1,23,45,678.00"


def fixture_files(tmp_path, monkeypatch, source, results):
    monkeypatch.chdir(tmp_path)
    Path("report").mkdir()
    report = Path("report/REPORT.md")
    report.write_text(source, encoding="utf-8")
    saved = Path("fixture.json")
    saved.write_text(json.dumps(results), encoding="utf-8")
    return report, saved


def test_default_output_and_units(tmp_path, monkeypatch):
    source = "₹{{results.cost.total_inr}} / {{results.latency.p50_ms}} ms\n"
    report, saved = fixture_files(tmp_path, monkeypatch, source, {
        "cost": {"total_inr": 123456.7}, "latency": {"p50_ms": 1.234},
    })
    assert main(["--results", str(saved)]) == 0
    assert report.read_text(encoding="utf-8") == source
    assert Path("report/REPORT.filled.md").read_text(encoding="utf-8") == "₹1,23,456.70 / 1.23 ms\n"


def test_unresolved_occurrences_with_lines(tmp_path, monkeypatch, capsys):
    source = ("{{results.present}}\n{{results.absent}} {{results.null}}\n"
              "{{results.parent.child}}\n{{TODO: frozen status}}\n{{results.absent}}")
    report, saved = fixture_files(tmp_path, monkeypatch, source, {
        "present": 0, "null": None, "parent": None,
    })
    out = tmp_path / "filled.md"
    out.write_text("keep existing output")
    args = ["--results", str(saved), "--out", str(out)]
    assert main(args) == 1
    errors = capsys.readouterr().err
    assert "line 2: {{results.absent}} — missing" in errors
    assert "line 2: {{results.null}} — null" in errors
    assert "line 3: {{results.parent.child}} — missing" in errors
    assert "line 4: {{TODO: frozen status}}" in errors
    assert "line 5: {{results.absent}}" in errors
    assert out.read_text(encoding="utf-8") == "keep existing output"
    assert main(args + ["--allow-missing"]) == 0
    assert out.read_text(encoding="utf-8") == source.replace("{{results.present}}", "0")
    assert "line 4:" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == source


def test_check_lists_all_and_never_writes(tmp_path, monkeypatch, capsys):
    source = "{{results.flag}} {{results.null}} {{TODO: freeze}} {{results.absent}}"
    report, saved = fixture_files(tmp_path, monkeypatch, source, {"flag": False, "null": None})
    args = ["--results", str(saved), "--check", "--in-place"]
    assert main(args) == 1
    audit = capsys.readouterr().out
    assert len(audit.splitlines()) == 4
    assert "{{results.flag}} — present" in audit
    assert "{{results.null}} — null" in audit
    assert "{{results.absent}} — missing" in audit
    assert "{{TODO: freeze}}" in audit
    assert main(args + ["--allow-missing"]) == 0
    assert report.read_text(encoding="utf-8") == source
    assert not Path("report/REPORT.filled.md").exists()


def test_report_overwrite_requires_in_place(tmp_path, monkeypatch):
    report, saved = fixture_files(tmp_path, monkeypatch, "{{results.n}}", {"n": 5})
    with pytest.raises(SystemExit, match="2"):
        main(["--results", str(saved), "--out", str(report)])
    assert report.read_text(encoding="utf-8") == "{{results.n}}"
    assert main(["--results", str(saved), "--in-place"]) == 0
    assert report.read_text(encoding="utf-8") == "5"


def test_report_overwrite_through_symlink(tmp_path, monkeypatch):
    report, saved = fixture_files(tmp_path, monkeypatch, "{{results.n}}", {"n": 5})
    alias = tmp_path / "alias.md"
    try:
        alias.symlink_to(report.resolve())
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows requires symlink privileges or Developer Mode")
        raise
    with pytest.raises(SystemExit, match="2"):
        main(["--results", str(saved), "--out", str(alias)])


def test_custom_input_and_output(tmp_path, monkeypatch):
    _, saved = fixture_files(tmp_path, monkeypatch, "unchanged", {"n": 7})
    custom = tmp_path / "custom.md"
    custom.write_text("count {{results.n}}")
    out = tmp_path / "custom-filled.md"
    assert main(["--report", str(custom), "--results", str(saved), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "count 7"
    assert custom.read_text(encoding="utf-8") == "count {{results.n}}"


def test_bad_json_and_missing_file(tmp_path, monkeypatch, capsys):
    _, saved = fixture_files(tmp_path, monkeypatch, "{{results.n}}", {})
    saved.write_text("{")
    assert main(["--results", str(saved)]) == 1
    assert "fill_report:" in capsys.readouterr().err
    assert main(["--results", "not-here.json"]) == 1
    assert not Path("report/REPORT.filled.md").exists()


def test_report_rupee_prefix_is_not_doubled():
    filled, _, unresolved = render("₹{{results.a_inr}} {{results.b_inr}}", {"a_inr": -5, "b_inr": 5})
    assert filled == "₹-5.00 ₹5.00"
    assert unresolved == []


def test_invalid_values_and_unknown_placeholders_stay_visible():
    source = "{{results.recall}} {{results.object}} {{results.share}} {{other}}"
    filled, audit, unresolved = render(source, {"recall": "bad", "object": {}, "share": float("nan")})
    assert filled == source
    assert len(audit) == len(unresolved) == 4
    assert "invalid" in audit[0]
    assert "unknown placeholder" in audit[-1]


@pytest.mark.parametrize("path,value", [
    ("assistive.n", 2.5),
    ("dataset.coverage.real_agent_test", "12"),
    ("settings.accessible_friction", "false"),
])
def test_named_counts_and_boolean_reject_wrong_types(path, value):
    with pytest.raises(ValueError):
        format_value(path, value)
