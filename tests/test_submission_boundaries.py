"""Public contract checks for retail transfers, risk guards and invalid inputs."""
import math

import pytest
from pydantic import ValidationError

from kya.policy import CostMatrix, DEFAULT_COSTS, expected_costs, guarded_action
from kya.schema import Event, MAX_AMOUNT_INR


@pytest.mark.parametrize("risk,amount,expected", [
    (0, MAX_AMOUNT_INR, "allow"),
    (.001, 25_000, "allow"),
    (.001, 200_000, "step_up"),
    (.9, None, "step_up"),
    (math.nextafter(.9, 0), MAX_AMOUNT_INR, "hold"),
    (.9, MAX_AMOUNT_INR, "block"),
    (1, 0, "step_up"),
    (1, MAX_AMOUNT_INR, "block"),
])
def test_policy_boundaries(risk, amount, expected):
    assert guarded_action(risk, amount)[0] == expected
    assert all(math.isfinite(x) and x >= 0 for x in expected_costs(risk, amount).values())


@pytest.mark.parametrize("amount,payee", [(False, "B"), (True, "B"), (1, ""), (1, "   "),
                                          (MAX_AMOUNT_INR + 1, "B"), (math.inf, "B")])
def test_invalid_transfer(amount, payee):
    with pytest.raises(ValidationError):
        Event(session_id="s", account_id="a", ts_ms=1, type="txn_initiate",
              page="payment", amount_inr=amount, payee_id=payee)


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_cost_matrix_requires_finite_values(value):
    with pytest.raises(ValueError):
        CostMatrix(legit={**DEFAULT_COSTS.legit, "hold": value})
