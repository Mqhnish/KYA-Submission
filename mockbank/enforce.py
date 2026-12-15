"""Ask the running KYA service before a payment moves money. Used when the bank starts with KYA_GATE set.

    KYA_GATE=http://127.0.0.1:8000      (make stagebank)

The bank logs txn_initiate, then holds the payment as pending. On confirm, KYAGate reads the decision KYA gives for
that session from GET /live/score, the same call the dashboard makes, so the bank obeys the decision on screen. The
answer carries a signed receipt, printed in the bank's terminal. mockbank/app.py then pays on allow, asks for a one-time code on step_up, and moves nothing on
hold, block, or when KYA cannot answer. Both services must use the same KYA_LIVE_LOG.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Callable
from urllib.parse import quote

MAX_DECISION_AGE_MS = 300_000  # a payment left unconfirmed for longer must be started again
TIMEOUT_S = 5.0
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the service is on this machine or network


def fetch(url: str) -> dict[str, Any]:
    with NO_PROXY.open(url, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read())


class KYAGate:
    """gate(session_id, txn_id, payment) -> action. Raises when the answer is missing or is about another payment."""

    def __init__(self, api: str, get: Callable[[str], dict] = fetch, log: Callable[[str], None] | None = None):
        self.api = api.rstrip("/")
        self.get = get
        self.log = log or (lambda line: print(line, flush=True))

    def __call__(self, sid: str, txn_id: str, payment: dict[str, Any]) -> str:
        what = f"INR {payment['amount_inr']:,.2f} from {payment['account_id']} to {payment['payee_id']}"
        try:
            action, receipt = self.decision(sid, txn_id, payment)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.log(f"KYA gave no usable answer ({type(exc).__name__}) | {what} | not paid")
            raise ValueError("no usable KYA decision") from exc
        outcome = {"allow": "paying", "step_up": "asking for a code first"}.get(action, "not paid")
        self.log(f"KYA says {action} | {what} | {outcome} | receipt {receipt}")
        return action

    def decision(self, sid: str, txn_id: str, payment: dict[str, Any]) -> tuple[str, str | None]:
        body = self.get(f"{self.api}/live/score/{quote(sid, safe='')}")
        txn = [e for e in body["events"] if e["type"] == "txn_initiate"][-1:]
        expected = {"txn_id": txn_id, "account_id": payment["account_id"], "payee_id": payment["payee_id"],
                    "amount_inr": payment["amount_inr"], "target": payment["kind"], "mandate": payment["mandate"],
                    "source": "server"}
        if body["session_id"] != sid or not txn or any(txn[0].get(k) != v for k, v in expected.items()):
            raise ValueError("the decision is not about this payment")
        if time.time() * 1000 - txn[0]["ts_ms"] > MAX_DECISION_AGE_MS:
            raise ValueError("the decision is too old")
        return str(body["score"]["action"]), body["score"].get("receipt_id")
