"""Data-dependent slices and "Not attempted" rows in eval/run.py: consented humans, frameworks absent from training
(real agent runs) and the agent registry. Synthetic metas only; no split is scored."""

from __future__ import annotations

import numpy as np

from eval import run as er


def meta(framework="human_desktop", agent_class="human", source="simulated_human", fraud=False, scenario="benign"):
    return {"framework": framework, "agent_class": agent_class, "source": source, "is_fraud": fraud,
            "scenario": scenario, "hard_mode": False, "assistive": False, "holdout_config": False}


TRAIN_FW = {"human_desktop", "playwright", "langchain"}


def test_slices_without_new_data_keep_their_shape():
    metas = [meta(), meta("playwright", "scripted_bot", "synthetic_bot", True, "ato_drain")]
    m = er.slices(metas, set(), set())
    assert "frameworks_absent_from_training" not in m and "registry_checked" not in m
    assert not m["consented_humans"].any()


def test_slices_mark_consented_humans_new_frameworks_and_registry_checks():
    metas = [meta(), meta(source="consented_human", framework="human_recorded"),
             meta("browser_use_real", "llm_agent", "real_agent", True, "prompt_injection"),
             meta("langchain", "llm_agent", "synthetic_agent")]
    m = er.slices(metas, set(), set(), train_frameworks=TRAIN_FW, provenance=np.array([-1, -1, 2, 0]))
    assert m["consented_humans"].tolist() == [False, True, False, False]
    assert m["frameworks_absent_from_training"].tolist() == [False, True, True, False]
    assert m["registry_checked"].tolist() == [False, False, True, True]


def test_real_agent_needs_the_real_agent_source():
    assert er.is_real_agent(meta("browser_use_real", "llm_agent", "real_agent"))
    assert not er.is_real_agent(meta("langchain", "llm_agent", "synthetic_agent"))
    assert not er.is_real_agent(meta(source="consented_human"))
    # an unknown or missing source is reported as unrecognised, never as real data
    odd = [meta("playwright_mcp", "scripted_bot", "recorded_run"), meta("x", "llm_agent", None)]
    assert not any(er.is_real_agent(m) for m in odd)
    assert {er.source_slice(m) for m in odd} == {"unrecognised_source"}


def _coverage(metas, split, prov):
    return er.data_coverage(metas, np.array(split), np.array(prov, dtype=float))


def test_coverage_and_rows_for_todays_data():
    metas = [meta(), meta(), meta("selenium", "scripted_bot", "synthetic_bot", True)]
    c = _coverage(metas, ["train", "val", "test"], [-1, -1, -1])
    assert c["consented_humans"] == {"train": 0, "val": 0, "test": 0} and c["real_agent_test"] == 0
    assert c["frameworks_absent_from_training"] == ["selenium"] and c["registry_checked_test"] == 0
    assert c["sources"]["test"] == {"simulated_humans": 0, "consented_humans": 0, "synthetic_agents": 1,
                                    "real_agents": 0, "unrecognised_source": 0}
    items = [i for i, _ in er.not_attempted_rows(c, "1%")]
    assert any(i.startswith("Agent registry") for i in items)
    assert "Real or consented human sessions" in items
    assert any(i.startswith("Real browser-automation") for i in items)
    assert er.human_source_note(c) == "all simulated"
    assert er.not_attempted_rows(None, "1%") == er.not_attempted_rows(c, "1%")  # older results files


def test_rows_drop_out_when_the_data_exists():
    metas = [meta(), meta(source="consented_human"), meta(source="consented_human"),
             meta("browser_use_real", "llm_agent", "real_agent", True), meta("langchain", "llm_agent", "synthetic_agent")]
    c = _coverage(metas, ["train", "train", "test", "test", "test"], [-1, -1, -1, 1, 0])
    assert c["consented_humans"] == {"train": 1, "val": 0, "test": 1}
    assert c["real_agent_test"] == 1 and c["registry_checked_test"] == 2
    assert c["frameworks_absent_from_training"] == ["browser_use_real", "langchain"]
    items = [i for i, _ in er.not_attempted_rows(c, "1%")]
    assert not any(i.startswith(("Agent registry", "Real or consented", "Real browser")) for i in items)
    assert items[0].startswith("GRU") and items[-1] == "Accessibility-safe friction cap"
    assert er.human_source_note(c) == "2 consented recordings, the rest simulated"


def test_consented_humans_only_in_development_are_said_so():
    metas = [meta(source="consented_human"), meta()]
    c = _coverage(metas, ["val", "test"], [-1, -1])
    rows = dict(er.not_attempted_rows(c, "1%"))
    assert rows["Real or consented human sessions"].startswith("none in test (1 consented")


def test_slice_note_names_only_the_slices_present():
    c = {"frameworks_absent_from_training": ["browser_use_real"], "real_agent_test": 3}
    assert er.data_slice_note(c, {"all_test": {}}) == ""
    note = er.data_slice_note(c, {"frameworks_absent_from_training": {}, "registry_checked": {}})
    assert "`browser_use_real`" in note and "real agent runs on test: 3" in note and "registry" in note
    assert "consented" not in note


def test_summarise_drops_empty_data_slices():
    metas = [meta(), meta("selenium", "scripted_bot", "synthetic_bot", True, "ato_drain")]
    masks = er.slices(metas, set(), set(), train_frameworks={"human_desktop", "selenium"},
                      provenance=np.array([-1.0, -1.0]))
    y_cls = [m["agent_class"] for m in metas]
    out = er.summarise("kya", y_cls, y_cls, np.array([0, 1]), np.array([0.01, 0.9]), ["allow", "block"],
                       np.array([500.0, 900.0]), masks)
    assert [k for k in er.DATA_SLICES if k in out] == ["simulated_humans", "synthetic_agents"]
    assert "all_test" in out


def test_registry_slices_split_clean_and_flagged():
    metas = [meta(), meta("langchain", "llm_agent", "synthetic_agent"), meta("langchain", "llm_agent", "synthetic_agent")]
    m = er.slices(metas, set(), set(), provenance=np.array([-1, 0, 2]))
    assert m["registry_clean"].tolist() == [False, True, False]
    assert m["registry_flagged"].tolist() == [False, False, True]


def test_registry_summary_and_section():
    metas = [meta(),
             meta("langchain", "llm_agent", "synthetic_agent", scenario="benign_agent"),
             meta("langchain", "llm_agent", "synthetic_agent", scenario="benign_agent"),
             meta("langchain", "llm_agent", "synthetic_agent", True, "revoked_agent"),
             meta("langchain", "llm_agent", "synthetic_agent", True, "unknown_agent")]
    for m_, a in zip(metas, (100.0, 200.0, 300.0, 4_000.0, 5_000.0)):
        m_["amount_inr"] = a
    prov = np.array([-1, 0, 0, 1, 1])
    rep = np.array([-1, 0.9, 0.7, 0.5, -1])
    acts = ["allow", "allow", "step_up", "block", "allow"]
    reg = er.registry_summary(metas, prov, rep, acts)
    assert reg["checked"]["n"] == 4 and reg["checked"]["n_fraud"] == 2
    assert reg["clean"]["actions"] == {"allow": 1, "step_up": 1, "hold": 0, "block": 0}
    assert reg["clean"]["legit_non_allow"] == 1 and abs(reg["clean"]["mean_reputation"] - 0.8) < 1e-12
    assert reg["flagged"]["fraud_allowed"] == 1 and reg["flagged"]["fraud_allowed_inr"] == 5_000.0
    assert reg["flagged"]["mean_reputation"] == 0.5  # -1 (no agent reputation) is left out
    assert set(reg["by_scenario"]) == {"benign_agent", "revoked_agent", "unknown_agent"}
    text = "\n".join(er.render_registry(reg))
    assert text.startswith("## Agent registry")
    assert "| flagged | 2 (2) | 1/0/0/1 | 1 | ₹5,000 | 0 | 0.50 |" in text
    assert "scenario `revoked_agent`" in text


def test_no_registry_section_without_checked_sessions():
    assert er.registry_summary([meta()], np.array([-1.0]), np.array([-1.0]), ["allow"]) is None
    assert er.render_registry(None) == []
