"""Round-specific CLI routing, using only fixture data."""
import json
from pathlib import Path

import pytest

from assembly_fixtures import assembled
from eval import bench, freeze_check
from eval import run as evaluation
from kya import model


def test_eval_defaults(monkeypatch):
    seen = {}
    monkeypatch.setattr(evaluation, "run", lambda **kwargs: seen.update(kwargs))
    evaluation.main([])
    assert seen == dict(data_dir=model.DATA_DIR, model_path=model.MODEL_PATH,
                        out_json=evaluation.RESULTS_JSON, out_md=evaluation.RESULTS_MD,
                        samples_path=evaluation.SAMPLES_JSON)


@pytest.mark.parametrize("samples", ["other/samples.json", "none"])
def test_eval_paths(monkeypatch, samples):
    seen = {}
    monkeypatch.setattr(evaluation, "run", lambda **kwargs: seen.update(kwargs))
    evaluation.main(["--data", "bundle", "--model", "model", "--out-json", "json",
                     "--out-md", "md", "--samples", samples])
    assert seen == dict(data_dir=Path("bundle"), model_path=Path("model"), out_json=Path("json"),
                        out_md=Path("md"), samples_path=None if samples == "none" else Path(samples))


def test_fixture_outputs_and_reuse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = assembled()
    artifact = tmp_path / "models" / "candidate.joblib"
    results = tmp_path / "eval" / "result.json"
    report = tmp_path / "report" / "result.md"
    samples = tmp_path / "dashboard" / "samples.json"
    args = ["--data", str(data), "--model", str(artifact), "--out-json", str(results),
            "--out-md", str(report), "--samples", str(samples)]
    # Keep CLI parsing, fitting and scoring real, omitting the expensive ablation sweep.
    run = evaluation.run
    monkeypatch.setattr(evaluation, "run", lambda **kw: run(**kw, ablations={}, latency_repeats=1))
    evaluation.main(args)
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == {artifact, results, report, samples}
    assert json.loads(samples.read_text())["sessions"]
    assert str(results) in report.read_text()
    assert json.loads(results.read_text())["dataset"]["fingerprint"] == model.data_fingerprint(data)
    copy = tmp_path / "rerender" / "copy.md"
    evaluation.main(["--render-only", "--out-json", str(results), "--out-md", str(copy)])
    assert copy.read_bytes() == report.read_bytes()

    freeze = tmp_path / "audit" / "freeze.json"
    monkeypatch.setattr(freeze_check, "_git", lambda *args: "")
    freeze_check.main(args[:4] + ["--out-json", str(freeze)])
    facts = json.loads(freeze.read_text())
    assert facts["model_matches_benchmark"]
    assert not facts["dev_in_benchmark"]["checked"]

    monkeypatch.setattr(model, "_DEFAULT", object())
    # One session is enough to exercise the explicit model through the incremental path.
    incremental = bench.bench_incremental
    monkeypatch.setattr(bench, "bench_incremental", lambda m, sessions: incremental(m, sessions[:1], warmup=0))
    bench.main(args[:4])
    monkeypatch.setattr(evaluation, "train", lambda *a, **kw: pytest.fail("model should be reused"))
    evaluation.main(args[:-1] + ["none"])
    assert not (tmp_path / "none").exists()


def test_freeze_and_bench_defaults(monkeypatch):
    class Stop(Exception):
        pass

    def gather(data, dev, artifact):
        assert (data, dev, artifact) == (model.DATA_DIR, freeze_check.DEV_DIR, model.MODEL_PATH)
        raise Stop

    monkeypatch.setattr(freeze_check, "gather", gather)
    with pytest.raises(Stop):
        freeze_check.main([])

    def default():
        raise Stop

    monkeypatch.setattr(model, "load_default", default)
    with pytest.raises(Stop):
        bench.main([])


@pytest.mark.parametrize("main,argv", [
    (evaluation.main, ["--data", "bundle"]),
    (evaluation.main, ["--data", "bundle", "--model", "candidate"]),
    (evaluation.main, ["--render-only", "--out-json", "other.json"]),
    (freeze_check.main, ["--data", "bundle", "--model", "candidate"]),
])
def test_partial_overrides_do_not_write_defaults(main, argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
