"""Rehearse a consenting simulated owner with no browser telemetry in a temporary bank."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from demo.gate import PaymentGate
from demo.public import digest, prepare
from kya.model import KYAModel
from mockbank.app import create_app


def exercise(model, path):
    gate = PaymentGate(model, path)
    bank = create_app(path, recording=False, gate=gate)
    counts = Counter()
    with TestClient(bank) as client:
        for i in range(20):
            account = f"ACC{101 + i:04d}"
            payee = f"PAY{101 + i:04d}A"
            amount = (100, 500, 1500, 3000, 10000)[i % 5]
            headers = {"User-Agent": "Mozilla/5.0 (Linux; Android 14) Mobile" if i % 2 == 0
                       else "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
            owner = bank.state.accounts[account]
            before = owner["balance_inr"]
            login = client.post("/api/login", headers=headers, json={"account_id": account, "password": "demo"})
            sid = login.raise_for_status().json()["session_id"]
            headers["X-Session-Id"] = sid
            transfer = client.post("/api/transfer", headers=headers, json={"payee_id": payee, "amount_inr": amount})
            txn = transfer.raise_for_status().json()["txn_id"]
            raw = model.score(gate.live.events(sid)).action
            counts["raw_" + raw] += 1
            with redirect_stdout(StringIO()) as terminal:
                result = client.post("/api/confirm", headers=headers, json={"txn_id": txn})
            if result.status_code == 428:
                # The simulated owner checks the separate local terminal before approving.
                message = terminal.getvalue().strip()
                expected = f"Demo approval for {account} to {payee} INR {amount:.2f} ({txn}): "
                if not message.startswith(expected) or before != owner["balance_inr"]:
                    raise RuntimeError("mismatched verification request or premature debit")
                code = message[len(expected):]
                result = client.post("/api/confirm", headers=headers, json={"txn_id": txn, "approval_code": code})
                result.raise_for_status()
                counts["verified"] += 1
            elif result.status_code == 403:
                counts["declined"] += 1
            else:
                result.raise_for_status()
                counts["direct"] += 1
            executed = result.status_code == 200
            confirmations = [e for e in gate.live.events(sid) if e.type == "txn_confirm"]
            if (before - owner["balance_inr"] != amount * executed or len(confirmations) != int(executed)
                    or any(e.txn_id != txn or e.payee_id != payee or e.amount_inr != amount for e in confirmations)):
                raise RuntimeError("incorrect payment outcome")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--direct", action="store_true", help="use the synthetic ledger profile")
    args = parser.parse_args()
    if args.direct and args.model:
        parser.error("choose a custom model or --direct")
    if bool(args.model) != bool(args.sha256) or (args.model and digest(args.model) != args.sha256):
        parser.error("custom model requires matching SHA-256")
    with TemporaryDirectory() as folder:
        print(json.dumps(exercise(KYAModel.load(args.model or prepare(direct=args.direct)), Path(folder) / "bank.jsonl")))
