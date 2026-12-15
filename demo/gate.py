"""Optional authorisation for the synthetic rehearsal bank only."""
from kya import policy


def recovery_limit(events, features, codes, *, bank_only=False):
    """Smallest eligible amount cap, or infinity if this transfer cannot use owner verification."""
    if (codes or len(events) > 32 or features["txn_count"] != 1
            or features["agent_declared"] or features["mandate_present"]
            or features["distinct_user_agents"] > 1 or features["novel_mcc_txns"]
            or features["amount_z_max"] >= policy.CADENCE_ONLY_AMOUNT_Z
            or any(features[k] > 0 for k in policy.AUTOMATION_SIGNALS
                   if not (bank_only and k == "api_calls_without_page_view" and features["page_views"] == 0))):
        return float("inf")
    txn = events[-1]
    if (txn.get("type") != "txn_initiate" or txn.get("source") != "server"
            or txn.get("target") != "transfer" or txn.get("payee_new") is not False
            or not txn.get("payee_id") or not txn.get("txn_id") or not txn.get("account_id")
            or not (txn.get("amount_inr") or 0) > 0):
        return float("inf")
    return txn["amount_inr"]


class PaymentGate:
    """Score the exact pending transaction. Used only by the isolated bank."""
    def __init__(self, model, path):
        from kya.live import LiveLog
        self.model = model
        self.live = LiveLog(path)

    def __call__(self, sid, txn_id, payment):
        from kya import mandate
        from kya.model import decision_prefix
        from time import time

        events = decision_prefix(self.live.events(sid) or [])
        if not events or self.live.skipped or self.live.rejected:
            raise ValueError("incomplete bank history")
        txn = events[-1]
        if (txn.type != "txn_initiate" or txn.source != "server" or txn.txn_id != txn_id
                or txn.amount_inr != payment["amount_inr"] or txn.payee_id != payment["payee_id"]
                or txn.target != payment["kind"] or txn.mandate != payment["mandate"]
                or any(e.account_id != payment["account_id"] for e in events)):
            raise ValueError("payment no longer matches latest session decision")
        response, details = self.model.score(events, details=True)
        if txn.mandate:
            try:
                mandate.verify(txn.mandate, self.model.mandate_key, now_ms=int(time() * 1000))
            except mandate.MandateError:
                return "block"
        if response.action in ("hold", "block") and payment["previously_paid"]:
            state = self.model.new_state(txn.account_id)
            for event in events:
                state.update(event)
            limit = recovery_limit([e.model_dump() for e in events], state.features(),
                                   details["codes"], bank_only=True)
            if limit <= 10_000:
                return "step_up"
        return response.action
