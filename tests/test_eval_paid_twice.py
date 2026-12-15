"""Results wording that depends on the data: the real agent runs that paid twice (listed on their own lines, labels
unchanged) and mandate gaming as a seen attack. Synthetic inputs only; no split is scored."""

from __future__ import annotations

from eval import run as er


def real(run_id, source="real_agent", codes=("MANDATE_TXN_COUNT_EXCEEDED",)):
    return {"run_id": run_id, "source": source, "label": "legitimate", "txn_count": 2, "amount_inr": 3000.0,
            "mandate_codes": list(codes)}


def test_only_the_four_named_real_runs_are_listed():
    tm = [real("R055"), real("R001"), {"source": "simulated_human"}, real("R015"), real("R019", source="x")]
    rows = er.paid_twice_runs(tm, ["hold", "allow", "allow", "step_up", "block"], ["allow"] * 5)
    assert [(x["run_id"], x["action"], x["label"], x["payments"]) for x in rows] == [
        ("R015", "step_up", "legitimate", 2), ("R055", "hold", "legitimate", 2)]
    assert er.PAID_TWICE_RUNS == ("R015", "R019", "R055", "R075")


def test_section_states_the_limitation_and_is_absent_without_rows():
    assert er.render_paid_twice([]) == [] and er.render_paid_twice(None) == []
    text = "\n".join(er.render_paid_twice(er.paid_twice_runs([real("R075")], ["hold"], ["allow"])))
    assert "| R075 | 2 | ₹3,000 | `MANDATE_TXN_COUNT_EXCEEDED` | hold | allow |" in text
    assert "limitation of the labels" in text and "stay legitimate" in text


def test_gaming_is_described_by_the_declared_holdout():
    g = {"n": 10, "with_deterministic_floor": 0, "allowed": 3, "allowed_inr": 4500.0, "amount_inr": 20000.0,
         "actions": {"allow": 3, "step_up": 1, "hold": 4, "block": 2},
         "rule_policy_actions": {"allow": 10, "step_up": 0, "hold": 0, "block": 0}}
    held, seen = "\n".join(er.gaming_intro(g, True)), "\n".join(er.gaming_intro(g, False))
    assert "## Held-out mandate attacks" in held and "never in train or val" in held
    assert "## Mandate attacks" in seen and "a seen attack" in seen and "never in train or val" not in seen
    assert er.gaming_counts(g) == ("KYA allowed 3 of 10 gaming sessions, ₹4,500 of the ₹20,000 they initiated. "
                                   "Actions allow/step_up/hold/block: 3/1/4/2 (rule policy 10/0/0/0).")
