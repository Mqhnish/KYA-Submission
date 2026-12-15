"""Synthetic-only contract, risk fitting and safety regressions."""
import copy

from fastapi.testclient import TestClient
import numpy as np
import pytest

from demo.challenge import scenario
from eval.dev_direct import metrics, select
from eval.run import batch_actions, dataset_target_row
from kya.api import create_app
from kya.checkout import TransferRisk, fit_transfer_risk
from kya.features import AccountHistory
from kya.model import KYAModel
from tests.kya_fixtures import small_model


def transfer(account="local", new=False):
    return dict(account_id=account, session_id="s", page="transfer", source="server", ts_ms=100,
                type="txn_initiate", target="transfer", amount_inr=3000, payee_new=new,
                payee_id="P", txn_id="T")


def test_fit_requires_distinct_accounts_and_stops_on_prior_fraud():
    def pair(account, new=False, fraud=False):
        return (dict(account_id=account, is_fraud=fraud), [transfer(account, new)])

    train = [pair(str(i)) for i in range(99)] + [pair("fraud", True, True)]
    assert fit_transfer_risk(train + [pair("0")] * 50, [3000]) == {}
    train.append(pair("extra"))
    profile = fit_transfer_risk(train, [1000, 3000])
    assert set(profile) == {3000} and profile[3000].accounts == 100
    assert fit_transfer_risk(train + [pair("0", False, True)], [3000]) == {}


@pytest.fixture
def model():
    model = copy.copy(small_model())
    model.info = dict(model.info)
    model.histories = {"local": AccountHistory.from_transactions([3000], ["P"])}
    model.transfer_risk = TransferRisk(10000, 1000, .004)
    model.ledger_limit = 3000
    return model


def test_severe_decision_requires_corroboration(model):
    def probability(event, codes=()):
        state = model.new_state(event["account_id"])
        state.update(event)
        return model.checkout_probability(.99, event["amount_inr"], state.features(), codes, state.paid_transfer)

    t = transfer()
    assert probability(t) == .004
    for change in (dict(account_id="other"), dict(payee_new=None), dict(payee_new=True),
                   dict(payee_id="different"), dict(source="client"), dict(mcc="5999"),
                   dict(amount_inr=3001), dict(agent_id="agent"), dict(txn_id=None),
                   dict(user_agent="python-requests/2.31")):
        assert probability({**t, **change}) == .99
    assert probability(t, ["MANDATE_BAD_SIGNATURE"]) == .99


def test_bank_login_can_only_waive_step_up_without_history(model):
    t = transfer("unseen")
    state = model.new_state("unseen")
    state.update(dict(type="login", source="server", account_id="unseen", ts_ms=10))
    state.update(t)
    assert state.paid_transfer
    assert model.checkout_probability(.04, 3000, state.features(), [], state.paid_transfer) == .004
    assert model.checkout_probability(.99, 3000, state.features(), [], state.paid_transfer) == .99
    state.update(t)
    assert not state.paid_transfer


def test_full_stream_and_batch_match_after_reload(tmp_path, model):
    model = KYAModel.load(model.save(tmp_path / "optional.joblib"))
    t = transfer()
    response, info = model.score([t], details=True)
    stream = model.session().update(t)
    state = model.new_state("local")
    state.update(t)
    meta = dict(mandate_codes=[], decision_amount_inr=3000, paid_transfer=state.paid_transfer, bare_transfer=False)
    actions, probabilities, _ = batch_actions(model, np.asarray([state.vector()]), [meta])
    assert response.action == stream.action == actions[0] == "allow"
    assert response.reasons == stream.reasons
    assert probabilities[0] == pytest.approx(info["p_fraud"])


@pytest.mark.parametrize("kind,amount", [("sparse", 250), ("human", 6000)])
def test_unverified_severe_cases_stay_challenged(model, kind, amount):
    events = scenario(kind, 0)
    events[-1]["amount_inr"] = amount
    base = copy.copy(model)
    base.transfer_risk = None
    assert model.score(events).action == base.score(events).action


def test_reject_new_fraud_even_when_aggregate_is_unchanged():
    rows = [dict(is_fraud=True, amount_inr=10, agent_class="human", source="fixture") for _ in range(2)]
    old = ["allow", "block"]
    ref = metrics(old, old, rows)
    changed = metrics(old[::-1], old, rows)
    assert ref["fraud_allowed"] == changed["fraud_allowed"] and changed["new_fraud"] == 1
    assert select({0: {"original/full": ref}, 1: {"original/full": dict(changed, human=1)}}) == 0


def test_score_accepts_bare_arrays_and_checks_identity(model, tmp_path):
    with TestClient(create_app(model, receipts=False, live_log=tmp_path / "mock.jsonl")) as client:
        events = [transfer()]
        bare = client.post("/score", json=events).raise_for_status().json()
        wrapped = client.post("/score", json={"events": events}).raise_for_status().json()
        for result in (bare, wrapped):
            result.pop("latency_ms")
        assert bare == wrapped
        for invalid in ([], [{}], [transfer(), transfer("other")], [transfer(), dict(transfer(), session_id="x")]):
            assert client.post("/score", json=invalid).status_code == 422


@pytest.mark.parametrize("n,h,goal", [(1199, 60, "no"), (1200, 59, "no"), (1200, 60, "yes")])
def test_dataset_target_checks_both_totals(n, h, goal):
    report = dataset_target_row({"split_counts": {"train": {"sessions": n, "human": h}}})
    assert "all simulated" in report and report.endswith(f"| {goal} |")


def test_sparse_only_waives_step_up_for_verified_prior_transfer(model):
    model.bare_risk = TransferRisk(1000, 1000, .004)
    event = dict(transfer("unseen"), amount_inr=1000)

    def risk(p=.1, codes=(), **changes):
        state = model.new_state("unseen")
        txn = {**event, **changes}
        state.update(txn)
        return model.checkout_probability(p, txn["amount_inr"], state.features(), codes,
                                          state.paid_transfer, state.bare_transfer)

    assert risk() == .004
    assert risk(.99) == .99
    assert risk(codes=["MANDATE_BAD_SIGNATURE"]) == .1
    for change in (dict(amount_inr=1001), dict(payee_new=True), dict(payee_new=None),
                   dict(txn_id=None), dict(source="client"), dict(payee_id=None),
                   dict(agent_id="agent"), dict(mcc="5999"), dict(target="merchant")):
        assert risk(**change) == .1


def test_partial_transfer_requires_agreement_and_bank_evidence(model):
    class Estimate:
        def __init__(self, value):
            self.value = value

        def predict_proba(self, rows):
            return np.array([[1 - self.value, self.value] for _ in rows])

    model.partial_model = Estimate(.001)
    model.partial_limit = 10000
    model.ledger_limit = 0

    def check(p=.7, codes=(), **changes):
        event = {**transfer("unknown"), **changes}
        state = model.new_state("unknown")
        state.update(event)
        return model.checkout_probability(p, event["amount_inr"], state.features(), codes,
                                          state.paid_transfer, state.bare_transfer)

    assert check() == .7
    model.agreement_model = Estimate(.1)
    assert check() == .7
    model.agreement_model = Estimate(.002)
    assert check() == .002
    assert check(.9) == .9
    assert check(codes=["MANDATE_BAD_SIGNATURE"]) == .7
    for change in (dict(amount_inr=10001), dict(payee_new=True), dict(payee_new=None),
                   dict(txn_id=None), dict(source="client"), dict(agent_id="agent"),
                   dict(user_agent="python-requests/2.31"), dict(mcc="5999")):
        assert check(**change) == .7
