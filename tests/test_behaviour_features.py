"""The opt-in session behaviour features: definitions, defaults and stream parity. Synthetic events only."""
import math

import pytest

from kya.features import BEHAVIOUR_NAMES, FEATURE_NAMES, MISSING, SessionState, describe, extract, feature_names


def ev(ts, typ, page="transfer", **kw):
    return {"session_id": "s", "account_id": "ACC0001", "ts_ms": ts, "type": typ, "page": page, **kw}


def length(ts, n, target="amount", **kw):
    return ev(ts, "input_change", target=target, value_len=n, **kw)


def behaviour(events):
    return {k: v for k, v in extract(events, behaviour=True).items() if k in BEHAVIOUR_NAMES}


def test_off_by_default_and_appended_after_the_existing_columns():
    events = [length(0, 3), length(10, 0), length(20, 3), ev(30, "form_submit")]
    off, on = extract(events), extract(events, behaviour=True)
    assert list(off) == feature_names() == list(FEATURE_NAMES)
    assert list(on) == feature_names(behaviour=True) == list(FEATURE_NAMES + BEHAVIOUR_NAMES)
    assert {k: on[k] for k in FEATURE_NAMES} == off
    assert all(describe(n) for n in BEHAVIOUR_NAMES)


def test_nothing_observed_is_missing():
    assert set(behaviour([ev(0, "page_view")]).values()) == {MISSING}


def test_refill_needs_a_filled_field_emptied_and_filled_again():
    assert behaviour([length(0, 0), length(5, 4)])["field_refill_rate"] == 0  # an empty field cleared before filling
    assert behaviour([length(0, 4), length(5, 0)])["field_refill_rate"] == 0  # emptied, never refilled
    refilled = [length(0, 4), length(5, 0), length(6, 1), length(7, 2), length(9, 5, target="payee")]
    assert behaviour(refilled)["field_refill_rate"] == 0.5
    assert behaviour([length(0, 4), length(5, 0, page="pay")])["field_refill_rate"] == 0  # same name, other page


@pytest.mark.parametrize("correction", [length(300, 2), ev(300, "key", key_class="backspace", key_phase="down")])
def test_correction_gap_is_relative_to_the_session_pace(correction):
    events = [length(0, 3), correction, ev(700, "form_submit")]
    typical = math.exp((math.log1p(300) + math.log1p(400)) / 2)
    assert behaviour(events)["correction_submit_gap"] == pytest.approx(401 / typical)


def test_submit_without_a_new_correction_is_not_counted():
    assert behaviour([length(0, 3), ev(50, "form_submit")])["correction_submit_gap"] == MISSING
    once = [length(0, 3), length(300, 2), ev(700, "form_submit")]
    assert behaviour(once + [ev(5000, "form_submit")])["correction_submit_gap"] == \
        behaviour(once)["correction_submit_gap"]
    assert behaviour([length(0, 3), ev(9, "key", key_class="backspace", key_phase="up"),
                      ev(20, "form_submit")])["correction_submit_gap"] == MISSING


def test_repeated_steps_merge_runs_and_ignore_names():
    steps = [ev(i, t, page=p) for i, (t, p) in enumerate(
        [("focus", "transfer"), ("key", "transfer"), ("key", "pay"), ("blur", "transfer")] * 2)]
    # merged steps: focus key blur focus key blur -> 4 windows, the last repeats the first
    assert behaviour(steps)["repeated_action_share"] == 0.25
    renamed = [dict(e, target=f"field{i}") for i, e in enumerate(steps)]
    assert behaviour(renamed) == behaviour(steps)


def test_event_by_event_matches_the_whole_session():
    events = [length(0, 4), length(90, 0), length(200, 3), ev(260, "form_submit"), ev(900, "page_view", "confirm")]
    st = SessionState(behaviour=True)
    for i, e in enumerate(events):
        st.update(e)
        assert st.features() == extract(events[:i + 1], behaviour=True)
