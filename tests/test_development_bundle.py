import json

import pytest

from generator import dataset
from generator.leakage import check_split


def test_development_bundle_avoids_holdout_sources(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("development build accessed holdout generation or real-agent inputs")

    monkeypatch.setattr(dataset, "test_specs", unexpected)
    monkeypatch.setattr(dataset, "load_real_runs", unexpected)
    from generator.real_agents import manifest

    monkeypatch.setattr(manifest, "load", unexpected)
    summary = dataset.write_dataset(tmp_path, seed=42, scale=0.05, development_only=True)
    split = json.loads((tmp_path / "split.json").read_text())
    metas = [meta for meta, _ in dataset.load_sessions(tmp_path / "sessions.jsonl")]
    assert split["mode"] == "development"
    assert split["test_seed"] is None
    assert not split["sessions"]["test"]
    assert not split["accounts"]["test"]
    assert summary["counts"]["train"]["total"] > 0
    assert summary["counts"]["val"]["total"] > 0
    assert not check_split(split, metas)
    assert all(not m["holdout_config"] for m in metas)


def test_development_bundle_protects_existing_benchmark(tmp_path):
    (tmp_path / "split.json").write_text('{"mode":"benchmark"}')
    with pytest.raises(ValueError, match="existing benchmark"):
        dataset.write_dataset(tmp_path, development_only=True)
    assert (tmp_path / "split.json").read_text() == '{"mode":"benchmark"}'


def test_rejects_heldout_recordings_before_opening_sessions(tmp_path):
    recordings = tmp_path / "recorded"
    recordings.mkdir()
    (recordings / "participants.json").write_text('{"P01":{"account_id":"HUM001"}}')
    assignments = tmp_path / "assignments.json"
    assignments.write_text('{"P01":{"split":"test","how":"assigned"}}')
    with pytest.raises(ValueError, match="only train and val participants"):
        dataset.write_dataset(tmp_path / "dev", seed=42, recorded_dir=recordings, assignments_path=assignments,
                              development_only=True)
