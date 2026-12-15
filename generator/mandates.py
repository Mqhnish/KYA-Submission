"""Mandate tokens for the generator.

Tokens are issued with kya.mandate.issue_mandate (the verifier's own code) whenever it is importable, with a
deterministic mandate_id and issue time so output stays byte-identical. The local fallback below writes the same
format, in case kya/mandate.py is missing or broken:

  base64url(canonical JSON payload) + "." + base64url(Ed25519 signature over those payload bytes), unpadded;
  payload = {v: 1, mandate_id, agent_id, account_id, iat_ms, exp_ms, scopes}.

Scope keys are kya.mandate's: max_amount_inr, max_total_inr, max_txn_count, allowed_payees (payee and merchant
ids), allow_new_payee, allowed_mccs, allowed_actions, and the profile keys profile, window_ms, window_max_inr,
window_max_txn, block_amount_inr, max_validity_ms, afa_threshold_inr, afa_threshold_by_mcc, bound_device. The
generator writes profile defaults explicitly (generator/profiles.py), so this writer needs no profile rules.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Callable

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

VERSION = 1


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def unb64u(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _normalise_scopes(scopes: dict) -> dict:
    out: dict[str, Any] = {}
    for k, v in scopes.items():
        if k in ("max_amount_inr", "max_total_inr", "window_max_inr", "block_amount_inr", "afa_threshold_inr"):
            out[k] = float(v)
        elif k in ("max_txn_count", "window_ms", "window_max_txn", "max_validity_ms"):
            out[k] = int(v)
        elif k in ("profile", "bound_device"):
            out[k] = str(v)
        elif k == "afa_threshold_by_mcc":
            out[k] = {str(m): float(x) for m, x in sorted(v.items())}
        elif k in ("allowed_payees", "allowed_mccs", "allowed_actions"):
            out[k] = sorted(str(x) for x in v)
        elif k == "allow_new_payee":
            out[k] = bool(v)
        else:
            raise ValueError(f"unknown scope key {k}")
    return out


def issue_local(signing_key: SigningKey, agent_id: str, account_id: str, scopes: dict, expires_ms: int, *,
                issued_ms: int = 0, mandate_id: str = "", agent_key: str | None = None) -> str:
    payload = {"v": VERSION, "mandate_id": mandate_id, "agent_id": agent_id, "account_id": account_id,
               "iat_ms": int(issued_ms), "exp_ms": int(expires_ms), "scopes": _normalise_scopes(scopes)}
    if agent_key is not None:  # base64url of the agent's Ed25519 public key, as kya.mandate writes it
        payload["agent_key"] = agent_key
    body = canonical(payload)
    return b64u(body) + "." + b64u(signing_key.sign(body).signature)


def _as_verify_key(public_key: Any) -> VerifyKey:
    if isinstance(public_key, VerifyKey):
        return public_key
    if isinstance(public_key, SigningKey):
        return public_key.verify_key
    if isinstance(public_key, str):
        return VerifyKey(bytes.fromhex(public_key))
    return VerifyKey(bytes(public_key))


def verify_signature(token: str, public_key: Any) -> dict:
    """Signature check only; returns the payload. Raises ValueError on a malformed token or bad signature."""
    try:
        body_b64, sig_b64 = token.split(".")
        body, sig = unb64u(body_b64), unb64u(sig_b64)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a malformed token
        raise ValueError("malformed mandate token") from exc
    try:
        _as_verify_key(public_key).verify(body, sig)
    except BadSignatureError as exc:
        raise ValueError("bad mandate signature") from exc
    return json.loads(body)


def payload_of(token: str) -> dict:
    """Decode the payload without checking the signature (for labels and tests)."""
    return json.loads(unb64u(token.split(".")[0]))


def tamper(token: str, scopes: dict) -> str:
    """Replace the payload's scopes but keep the original signature (a tampered token; signature check fails)."""
    body_b64, sig_b64 = token.split(".")
    payload = json.loads(unb64u(body_b64))
    payload["scopes"] = _normalise_scopes(scopes)
    return b64u(canonical(payload)) + "." + sig_b64


def pick_issuer() -> tuple[Callable[..., str], str]:
    """(issue function, name). The function takes (signing_key, agent_id, account_id, scopes, expires_ms, *,
    issued_ms, mandate_id)."""
    try:
        from kya import mandate as km

        from .keys import team_signing_key

        sk = team_signing_key()
        args = (sk, "agt_probe", "ACC0001", {"max_amount_inr": 100.0, "max_txn_count": 1}, 2_000)
        kw = {"issued_ms": 1_000, "mandate_id": "probe"}
        if km.issue_mandate(*args, **kw) == km.issue_mandate(*args, **kw):  # deterministic with these arguments
            return km.issue_mandate, "kya.mandate"
    except Exception:  # noqa: BLE001 - absent, broken or incompatible: use the local writer
        pass
    return issue_local, "generator.mandates"
