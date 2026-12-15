"""Only the opt-in reference check reads a frozen aggregate results file."""
import json
from pathlib import Path

import pytest

from report.compare_rounds import MISSING, main


@pytest.mark.root_artifacts
def test_frozen_results_against_themselves(capsys):
    path = str(Path(__file__).resolve().parents[1] / "eval" / "results.json")
    args = ["--a", path, "--a-label", "13 Dec", "--b", path, "--b-label", "Round 2b"]
    main(args)
    lines = capsys.readouterr().out.splitlines()
    main(args + ["--json"])
    table = json.loads(capsys.readouterr().out)
    assert table["columns"] == ["Metric", "13 Dec", "Round 2b", "Rule baseline (from file a)", "Test set size (a / b)"]
    assert [line.strip("| ").split(" | ") for line in lines[2:]] == table["rows"]
    assert [row[1] for row in table["rows"]] == [
        "0.878", "0.831", "0.985", "0.989", "0.966", "₹30,336", "₹27,856", "13.5%", "51.2104",
        "1.76 ms", "2.29 ms", "100.0%", "23", "23 of 23", "18 of 23", "2 of 72", "0 of 9", "0 of 40",
    ]
    for _, a, b, _, sizes in table["rows"]:
        assert a == b
        left, right = sizes.split(" / ")
        assert left == right != MISSING


def test_missing_metric_and_different_baselines(tmp_path, capsys):
    a, b, out = (tmp_path / name for name in ("a.json", "b.json", "comparison.json"))
    r = {"policies": {"kya": {"all_test": {"class": {"macro_f1": 0.8}}},
                      "rule_policy": {"all_test": {"class": {"macro_f1": 0.5}}}},
         "dataset": {"test_slice_sizes": {"all_test": 100}}}
    a.write_text(json.dumps(r))
    del r["policies"]["kya"]["all_test"]["class"]["macro_f1"]
    r["policies"]["rule_policy"]["all_test"]["class"]["macro_f1"] = 0.7
    r["dataset"]["test_slice_sizes"]["all_test"] = 200
    b.write_text(json.dumps(r))
    args = ["--a", str(a), "--b", str(b), "--a-label", "A|B", "--b-label", "C"]
    main(args + ["--out", str(out), "--json"])
    assert not capsys.readouterr().out
    table = json.loads(out.read_text())
    assert table["rows"][0][1:] == ["0.800", MISSING, "0.500", "100 / 200"]
    main(args + ["--out", str(out)])
    assert r"A\|B" in out.read_text()
    assert "| 0.800 | not in this run | 0.500 | 100 / 200 |" in out.read_text()


def test_zero_and_missing_counts(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text('{"mandate_attacks":{"mandate_gaming":{"n":4,"allowed":0}}}')
    b.write_text('{"mandate_attacks":{"mandate_gaming":{"n":null,"allowed":0}}}')
    main(["--a", str(a), "--b", str(b), "--json"])
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert rows[-1][1:] == ["0 of 4", MISSING, MISSING, "4 / not in this run"]


def test_refuse_overwriting_input(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("{}")
    with pytest.raises(SystemExit):
        main(["--a", str(path), "--b", str(path), "--out", str(path)])
    assert path.read_text() == "{}"
