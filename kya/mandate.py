"""Ed25519-signed agent mandates and deterministic scope checks.

A mandate says: principal account A lets agent G do these things until time T. It is signed by a trusted mandate
issuer (in the mock world, the bank's consent service signing after the principal approves; the format is loosely
inspired by AP2 open mandates, with Ed25519 for simplicity, and is not AP2-compatible). The agent attaches the token to
its requests; KYA verifies it and checks every transaction against its scopes.

Token format: base64url(canonical JSON payload) + "." + base64url(Ed25519 signature over the payload bytes).
base64url is unpadded. The signature covers the exact payload bytes in the token, so verification never
re-serialises JSON.

Payload fields: v, mandate_id, agent_id, account_id, iat_ms, exp_ms, scopes, and optionally agent_key (base64url of
the agent's Ed25519 public key, so the registry can check that the agent presenting the mandate is the one it names).

Scopes (all optional; an absent scope does not constrain):
    max_amount_inr       float  per-transaction ceiling (for AUTOPAY: the maximum value of any debit)
    max_total_inr        float  ceiling on the sum of transactions checked under this mandate in one session
    max_txn_count        int    number of transactions allowed under this mandate in one session
    allowed_payees       list   payee/merchant ids the agent may pay
    allow_new_payee      bool   False forbids paying a payee the principal never paid before
    allowed_mccs         list   merchant category codes allowed for merchant payments
    allowed_actions      list   any of ACTIONS
  Added for the NPCI-modelled delegation profiles (all backward compatible: older tokens do not carry them):
    profile              str    CIRCLE, AUTOPAY or RESERVE_PAY (see PROFILES below)
    window_ms            int    length of a rolling window, counted back from each payment
    window_max_inr       float  cap on the debits under this mandate inside the rolling window (bank ledger + session)
    window_max_txn       int    cap on the number of debits under this mandate inside the rolling window
    block_amount_inr     float  amount blocked for one merchant; every debit under the mandate draws it down
    max_validity_ms      int    longest allowed exp_ms - iat_ms
    afa_threshold_inr    float  above this amount a debit needs an additional factor of authentication (AFA)
    afa_threshold_by_mcc dict   MCC -> threshold, overriding afa_threshold_inr for that merchant category
    bound_device         str    device_id() of the client the mandate was registered on

Profiles are modelled on NPCI UPI instruments (UPI Consolidated Circular v1.0, 18 Sep 2026, sections 14, 16 and 17;
BHIM UPI Circle press release, 25 Nov 2025). They are not an implementation of those rules and claim no compliance:
    CIRCLE       UPI Circle full delegation: a rolling 30-day spending cap of at most INR 15,000, validity of at most
                 5 years, and the agent (and optionally the device) bound to the mandate, checked on every payment.
    AUTOPAY      UPI AutoPay recurring mandate: a maximum per debit (required), validity of at most 30 years, an
                 optional frequency window, payee/MCC limits, and the no-AFA threshold of INR 15,000 or INR 1,00,000
                 depending on the merchant category (AFA_HIGH_MCCS is our assumption, configurable per mandate).
    RESERVE_PAY  UPI Reserve Pay: an amount blocked for exactly one merchant (P2M only), drawn down by each debit.

Revocation: the bank keeps a list of revoked mandate ids with the time of revocation. check_scope() takes the
revocation time of the mandate being checked (revoked_at_ms) and emits MANDATE_REVOKED for payments at or after it.

Unknown scope keys are rejected at issue time and reported as MANDATE_UNKNOWN_SCOPE at check time (a constraint the
verifier does not understand must not be silently ignored).

"Step-up" in KYA means requesting an additional factor of authentication, modelled on the RBI Authentication
Mechanisms for Digital Payment Transactions Directions, 2025 (RBI/2025-26/79). AFA_REQUIRED is the one code that
asks for it deterministically; kya.policy maps it to at least step_up.

Everything is deterministic and offline: time comes from the event's ts_ms, never from the wall clock.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import uuid
from typing import Any, Mapping

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

VERSION = 1

ACTIONS = ("transfer", "merchant", "add_payee", "view_balance", "confirm", "login", "logout")
SCOPE_KEYS = ("max_amount_inr", "max_total_inr", "max_txn_count", "allowed_payees", "allow_new_payee",
              "allowed_mccs", "allowed_actions",
              # NPCI-modelled delegation profiles (added; older tokens never carry them)
              "profile", "window_ms", "window_max_inr", "window_max_txn", "block_amount_inr", "max_validity_ms",
              "afa_threshold_inr", "afa_threshold_by_mcc", "bound_device")

DAY_MS = 86_400_000
YEAR_MS = 365 * DAY_MS
PROFILES = ("CIRCLE", "AUTOPAY", "RESERVE_PAY")
PROFILE_NAME = {"CIRCLE": "UPI Circle", "AUTOPAY": "UPI AutoPay", "RESERVE_PAY": "UPI Reserve Pay"}
# UPI Circle full delegation: "monthly spending limit up to Rs 15,000 and an expiry duration up to 5 years"
# (BHIM press release, 25 Nov 2025). A month is modelled as a rolling 30 days.
CIRCLE_WINDOW_MS = 30 * DAY_MS
CIRCLE_MAX_WINDOW_INR = 15_000.0
CIRCLE_MAX_VALIDITY_MS = 5 * YEAR_MS
# UPI AutoPay: validity at most 30 years (circular section 14.5); later debits below Rs 15,000, or Rs 1,00,000 for
# the merchant categories RBI names (mutual funds, insurance premiums, credit-card bills), need no AFA (14.11-14.13).
AUTOPAY_MAX_VALIDITY_MS = 30 * YEAR_MS
AFA_THRESHOLD_INR = 15_000.0
AFA_THRESHOLD_HIGH_INR = 100_000.0
# Our MCC mapping for the higher threshold (an assumption: the circular says "as per applicable MCC" without a list
# we could confirm). 6211 securities brokers / mutual funds, 6300 insurance. Override per mandate with
# afa_threshold_by_mcc.
AFA_HIGH_MCCS: dict[str, float] = {"6211": AFA_THRESHOLD_HIGH_INR, "6300": AFA_THRESHOLD_HIGH_INR}

# API path -> action, for checking api_call events against allowed_actions.
API_ACTIONS = {
    "/api/transfer": "transfer",
    "/api/pay": "merchant",
    "/api/payee": "add_payee",
    "/api/balance": "view_balance",
    "/api/confirm": "confirm",
    "/api/login": "login",
    "/api/logout": "logout",
}

# Reason codes in their fixed reporting order, with plain-language text.
REASON_TEXT: dict[str, str] = {
    "MANDATE_MISSING": "An agent acted without presenting a signed mandate from the account holder.",
    "MANDATE_MALFORMED": "The attached mandate token is not in a readable format.",
    "MANDATE_BAD_SIGNATURE": "The mandate's signature does not verify; it was forged or altered after signing.",
    "MANDATE_UNVERIFIABLE": "No trusted key was available to verify the mandate.",
    "MANDATE_EXPIRED": "The mandate had expired when the transaction was made.",
    "MANDATE_NOT_YET_VALID": "The mandate was used before its issue time.",
    "MANDATE_ACCOUNT_MISMATCH": "The mandate was issued for a different account than the one being used.",
    "MANDATE_AGENT_MISMATCH": "The agent presenting the mandate is not the agent the mandate was issued to.",
    "MANDATE_REVOKED": "The account holder revoked this mandate before this payment (modelled on the UPI AutoPay "
                       "right to revoke a mandate).",
    "MANDATE_DEVICE_MISMATCH": "The payment came from a device other than the one bound to the mandate (modelled on "
                               "UPI Circle, where the bank checks the registered device on every payment).",
    "MANDATE_VALIDITY_EXCEEDED": "The mandate is valid for longer than its type allows (modelled on UPI Circle, up "
                                 "to 5 years, and UPI AutoPay, up to 30 years).",
    "MANDATE_UNKNOWN_SCOPE": "The mandate carries a limit this bank does not recognise, so it cannot be honoured.",
    "SCOPE_ACTION_NOT_ALLOWED": "The mandate does not allow this kind of action.",
    "SCOPE_AMOUNT_EXCEEDED": "The amount is above the per-transaction limit in the mandate.",
    "SCOPE_TOTAL_EXCEEDED": "Together with earlier payments, this goes over the mandate's total spending limit.",
    "SCOPE_FREQUENCY_EXCEEDED": "The mandate allows fewer transactions than the agent has made.",
    "SCOPE_WINDOW_AMOUNT_EXCEEDED": "Spending under this mandate in its rolling window would go over the cap the "
                                    "account holder set (modelled on the UPI Circle monthly limit).",
    "SCOPE_WINDOW_FREQUENCY_EXCEEDED": "The agent has made more payments in the mandate's rolling window than it "
                                       "allows (modelled on the UPI AutoPay debit frequency).",
    "SCOPE_BLOCK_EXHAUSTED": "The amount blocked for this merchant is used up (modelled on UPI Reserve Pay, where "
                             "each debit draws down the block).",
    "SCOPE_PAYEE_NOT_ALLOWED": "The payee is not on the mandate's list of allowed payees.",
    "SCOPE_NEW_PAYEE_NOT_ALLOWED": "The mandate does not allow payments to a payee the account holder never paid before.",
    "SCOPE_MCC_NOT_ALLOWED": "The merchant category is not one the mandate allows.",
    # Not a violation: the payment is inside the mandate but needs an additional factor of authentication.
    "AFA_REQUIRED": "The amount is above the no-AFA threshold for this merchant category; additional factor of "
                    "authentication required (modelled on UPI AutoPay rules).",
}
CODE_ORDER = {code: i for i, code in enumerate(REASON_TEXT)}


class MandateError(ValueError):
    """Raised by verify(); `code` is one of the MANDATE_* reason codes."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


def explain(code: str) -> str:
    """Plain-language text for a reason code (the code itself if unknown)."""
    return REASON_TEXT.get(code, code)


def b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64d(text: str) -> bytes:
    if not isinstance(text, str) or not text or any(c not in _B64_CHARS for c in text):
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


_B64_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


def _signing_key(key: SigningKey | bytes) -> SigningKey:
    return key if isinstance(key, SigningKey) else SigningKey(bytes(key))


def _verify_key(key: VerifyKey | SigningKey | bytes | str) -> VerifyKey:
    if isinstance(key, VerifyKey):
        return key
    if isinstance(key, SigningKey):
        return key.verify_key
    if isinstance(key, str):
        return VerifyKey(b64d(key))
    return VerifyKey(bytes(key))


def public_key_b64(key: VerifyKey | SigningKey) -> str:
    """base64url of an Ed25519 public key (the form stored in agent_key and in the registry)."""
    return b64e(bytes(_verify_key(key)))


def _validate_scopes(scopes: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(scopes) - set(SCOPE_KEYS)
    if unknown:
        raise ValueError(f"unknown scope keys: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for k in ("max_amount_inr", "max_total_inr"):
        if k in scopes:
            v = float(scopes[k])
            if v < 0:
                raise ValueError(f"{k} must be >= 0")
            out[k] = v
    if "max_txn_count" in scopes:
        v = int(scopes["max_txn_count"])
        if v < 0:
            raise ValueError("max_txn_count must be >= 0")
        out["max_txn_count"] = v
    for k in ("allowed_payees", "allowed_mccs"):
        if k in scopes:
            out[k] = sorted(str(x) for x in scopes[k])
    if "allowed_actions" in scopes:
        acts = sorted(str(x) for x in scopes["allowed_actions"])
        bad = set(acts) - set(ACTIONS)
        if bad:
            raise ValueError(f"unknown actions: {sorted(bad)}")
        out["allowed_actions"] = acts
    if "allow_new_payee" in scopes:
        out["allow_new_payee"] = bool(scopes["allow_new_payee"])
    _validate_profile_scopes(scopes, out)
    return out


def _positive_int(scopes: Mapping[str, Any], k: str) -> int:
    v = int(scopes[k])
    if v <= 0:
        raise ValueError(f"{k} must be > 0")
    return v


def _validate_profile_scopes(scopes: Mapping[str, Any], out: dict[str, Any]) -> None:
    """The added scopes and the profile rules. Writes normalised values into `out`; raises ValueError."""
    for k in ("window_ms", "max_validity_ms"):
        if k in scopes:
            out[k] = _positive_int(scopes, k)
    for k in ("window_max_inr", "block_amount_inr", "afa_threshold_inr"):
        if k in scopes:
            v = float(scopes[k])
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{k} must be a finite number >= 0")
            out[k] = v
    if "window_max_txn" in scopes:
        v = int(scopes["window_max_txn"])
        if v < 0:
            raise ValueError("window_max_txn must be >= 0")
        out["window_max_txn"] = v
    if "afa_threshold_by_mcc" in scopes:
        table = {}
        for mcc, v in dict(scopes["afa_threshold_by_mcc"]).items():
            mcc, v = str(mcc), float(v)
            if len(mcc) != 4 or not mcc.isdigit() or not math.isfinite(v) or v < 0:
                raise ValueError("afa_threshold_by_mcc maps 4-digit MCCs to finite amounts >= 0")
            table[mcc] = v
        out["afa_threshold_by_mcc"] = dict(sorted(table.items()))
    if "bound_device" in scopes:
        dev = str(scopes["bound_device"])
        if not dev:
            raise ValueError("bound_device must be non-empty")
        out["bound_device"] = dev

    profile = scopes.get("profile")
    if profile is None:
        if ("window_max_inr" in out or "window_max_txn" in out) and "window_ms" not in out:
            raise ValueError("window_max_inr / window_max_txn need window_ms")
        return
    profile = str(profile)
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
    out["profile"] = profile
    payees = out.get("allowed_payees")
    if profile == "CIRCLE":
        out.setdefault("window_ms", CIRCLE_WINDOW_MS)
        out.setdefault("window_max_inr", CIRCLE_MAX_WINDOW_INR)
        out.setdefault("max_validity_ms", CIRCLE_MAX_VALIDITY_MS)
        if out["window_max_inr"] > CIRCLE_MAX_WINDOW_INR:
            raise ValueError(f"CIRCLE window_max_inr is at most {CIRCLE_MAX_WINDOW_INR:,.0f}")
        if out["max_validity_ms"] > CIRCLE_MAX_VALIDITY_MS:
            raise ValueError("CIRCLE validity is at most 5 years")
    elif profile == "AUTOPAY":
        if "max_amount_inr" not in out:
            raise ValueError("AUTOPAY needs max_amount_inr (the maximum value of any debit)")
        if not payees or len(payees) != 1:
            raise ValueError("AUTOPAY is a mandate to exactly one payee (allowed_payees of length 1)")
        out.setdefault("max_validity_ms", AUTOPAY_MAX_VALIDITY_MS)
        out.setdefault("afa_threshold_inr", AFA_THRESHOLD_INR)
        out.setdefault("afa_threshold_by_mcc", dict(sorted(AFA_HIGH_MCCS.items())))
        if out["max_validity_ms"] > AUTOPAY_MAX_VALIDITY_MS:
            raise ValueError("AUTOPAY validity is at most 30 years")
    else:  # RESERVE_PAY
        if "block_amount_inr" not in out:
            raise ValueError("RESERVE_PAY needs block_amount_inr")
        if not payees or len(payees) != 1:
            raise ValueError("RESERVE_PAY blocks funds for exactly one merchant (allowed_payees of length 1)")
        if "transfer" in out.get("allowed_actions", ()):
            raise ValueError("RESERVE_PAY is for merchant payments only (no transfer action)")
    if ("window_max_inr" in out or "window_max_txn" in out) and "window_ms" not in out:
        raise ValueError("window_max_inr / window_max_txn need window_ms")


def device_id(user_agent: str | None) -> str:
    """Stable device identifier for bound_device: the first 16 hex digits of SHA-256 over the client's User-Agent.

    The event schema has no hardware id; the User-Agent on server events is the only device attribute every request
    carries, so it stands in for the device identifier UPI Circle registers. Weak against a copied User-Agent."""
    return hashlib.sha256((user_agent or "").encode("utf-8")).hexdigest()[:16]


def effective_limits(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The limits a mandate imposes once its profile's caps are applied (a token claiming more than its profile
    allows is held to the profile cap, even if an issuer let it through)."""
    scopes = payload.get("scopes") or {}
    profile = scopes.get("profile")
    lim = {k: scopes[k] for k in ("window_ms", "window_max_inr", "window_max_txn", "block_amount_inr",
                                   "max_validity_ms", "afa_threshold_inr", "afa_threshold_by_mcc") if k in scopes}
    if profile == "CIRCLE":
        lim.setdefault("window_ms", CIRCLE_WINDOW_MS)
        lim["window_max_inr"] = min(float(lim.get("window_max_inr", CIRCLE_MAX_WINDOW_INR)), CIRCLE_MAX_WINDOW_INR)
        lim["max_validity_ms"] = min(int(lim.get("max_validity_ms", CIRCLE_MAX_VALIDITY_MS)), CIRCLE_MAX_VALIDITY_MS)
    elif profile == "AUTOPAY":
        lim["max_validity_ms"] = min(int(lim.get("max_validity_ms", AUTOPAY_MAX_VALIDITY_MS)),
                                     AUTOPAY_MAX_VALIDITY_MS)
        lim.setdefault("afa_threshold_inr", AFA_THRESHOLD_INR)
        lim.setdefault("afa_threshold_by_mcc", dict(AFA_HIGH_MCCS))
    if "window_ms" not in lim:
        lim.pop("window_max_inr", None)
        lim.pop("window_max_txn", None)
    return lim


def afa_threshold(limits: Mapping[str, Any], mcc: str | None) -> float | None:
    """No-AFA threshold for a payment in merchant category `mcc` (None if the mandate sets none)."""
    table = limits.get("afa_threshold_by_mcc") or {}
    if mcc is not None and mcc in table:
        return float(table[mcc])
    v = limits.get("afa_threshold_inr")
    return None if v is None else float(v)


def issue_mandate(signing_key: SigningKey | bytes, agent_id: str, account_id: str, scopes: Mapping[str, Any],
                  expires_ms: int, *, issued_ms: int = 0, mandate_id: str | None = None,
                  agent_key: VerifyKey | SigningKey | str | None = None) -> str:
    """Sign a mandate and return the token string.

    `signing_key` is the issuer's key (SigningKey or 32-byte seed). `expires_ms` is an absolute epoch-ms expiry.
    Pass `mandate_id` for byte-identical tokens across runs (otherwise a random id is used).
    """
    if not agent_id or not account_id:
        raise ValueError("agent_id and account_id are required")
    if int(expires_ms) <= int(issued_ms):
        raise ValueError("expires_ms must be after issued_ms")
    clean = _validate_scopes(scopes)
    if "max_validity_ms" in clean and int(expires_ms) - int(issued_ms) > clean["max_validity_ms"]:
        raise ValueError("expires_ms - issued_ms is longer than max_validity_ms")
    payload: dict[str, Any] = {
        "v": VERSION,
        "mandate_id": mandate_id or uuid.uuid4().hex,
        "agent_id": str(agent_id),
        "account_id": str(account_id),
        "iat_ms": int(issued_ms),
        "exp_ms": int(expires_ms),
        "scopes": clean,
    }
    if agent_key is not None:
        payload["agent_key"] = agent_key if isinstance(agent_key, str) else public_key_b64(agent_key)
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = _signing_key(signing_key).sign(body).signature
    return b64e(body) + "." + b64e(sig)


def verify(token: str, public_key: VerifyKey | SigningKey | bytes | str, *, now_ms: int | None = None) -> dict:
    """Check the token's signature and structure and return the payload.

    Raises MandateError with code MANDATE_MISSING, MANDATE_MALFORMED or MANDATE_BAD_SIGNATURE. If `now_ms` is given,
    also raises MANDATE_EXPIRED / MANDATE_NOT_YET_VALID. Account, agent and scope checks are in check_scope().
    """
    if not token:
        raise MandateError("MANDATE_MISSING")
    if not isinstance(token, str) or token.count(".") != 1:
        raise MandateError("MANDATE_MALFORMED", "expected payload.signature")
    p64, s64 = token.split(".")
    try:
        body, sig = b64d(p64), b64d(s64)
    except (ValueError, TypeError) as exc:
        raise MandateError("MANDATE_MALFORMED", "bad base64url") from exc
    if len(sig) != 64:
        raise MandateError("MANDATE_MALFORMED", "signature must be 64 bytes")
    try:
        vk = _verify_key(public_key)
    except Exception as exc:  # a key of the wrong size or type
        raise MandateError("MANDATE_UNVERIFIABLE", str(exc)) from exc
    try:
        vk.verify(body, sig)
    except BadSignatureError as exc:
        raise MandateError("MANDATE_BAD_SIGNATURE") from exc
    except Exception as exc:  # a key of the wrong size or type
        raise MandateError("MANDATE_UNVERIFIABLE", str(exc)) from exc
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise MandateError("MANDATE_MALFORMED", "payload is not JSON") from exc
    if (not isinstance(payload, dict) or payload.get("v") != VERSION
            or not isinstance(payload.get("scopes"), dict)
            or not all(isinstance(payload.get(k), str) and payload.get(k) for k in ("agent_id", "account_id"))
            or not all(isinstance(payload.get(k), int) for k in ("iat_ms", "exp_ms"))):
        raise MandateError("MANDATE_MALFORMED", "missing or bad payload fields")
    if now_ms is not None:
        if now_ms > payload["exp_ms"]:
            raise MandateError("MANDATE_EXPIRED")
        if now_ms < payload["iat_ms"]:
            raise MandateError("MANDATE_NOT_YET_VALID")
    return payload


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def action_of(event_or_txn: Any) -> str | None:
    """The mandate action an event or txn dict represents (an explicit `action` key wins)."""
    act = _field(event_or_txn, "action")
    if act:
        return str(act)
    typ, target = _field(event_or_txn, "type"), _field(event_or_txn, "target")
    if typ in ("txn_initiate", "txn_confirm") or (typ is None and _field(event_or_txn, "amount_inr") is not None):
        return target if target in ("transfer", "merchant") else "transfer"
    if typ == "api_call":
        return API_ACTIONS.get(target or "")
    return None


def sort_codes(codes) -> list[str]:
    """Deduplicate and order reason codes deterministically (fixed order, unknown codes last, alphabetically)."""
    return sorted(set(codes), key=lambda c: (CODE_ORDER.get(c, len(CODE_ORDER)), c))


def _inr(v: float) -> str:
    return f"\u20b9{v:,.0f}"


def _days(ms: int) -> str:
    d = ms / DAY_MS
    return f"{d:,.0f}" if d >= 1 else f"{d:.2f}"


def check_scope_detailed(payload: Mapping[str, Any] | None, event_or_txn: Any, *, prior_txn_count: int = 0,
                         prior_total_inr: float = 0.0, now_ms: int | None = None, window_prior_inr: float = 0.0,
                         window_prior_txn: int = 0, block_used_inr: float | None = None,
                         revoked_at_ms: int | None = None) -> list[tuple[str, str]]:
    """Like check_scope(), but each code comes with a plain-language sentence that quotes the numbers involved
    (falls back to REASON_TEXT when there is nothing to quote). Ordered like sort_codes()."""
    if not payload:
        return [("MANDATE_MISSING", REASON_TEXT["MANDATE_MISSING"])]
    found: dict[str, str] = {}

    def add(code: str, text: str | None = None) -> None:
        found.setdefault(code, text or REASON_TEXT.get(code, code))

    now = now_ms if now_ms is not None else _field(event_or_txn, "ts_ms")
    if now is not None:
        if now > payload.get("exp_ms", 0):
            add("MANDATE_EXPIRED")
        if now < payload.get("iat_ms", 0):
            add("MANDATE_NOT_YET_VALID")
        if revoked_at_ms is not None and now >= revoked_at_ms:
            add("MANDATE_REVOKED")
    acc = _field(event_or_txn, "account_id")
    if acc is not None and acc != payload.get("account_id"):
        add("MANDATE_ACCOUNT_MISMATCH")
    agent = _field(event_or_txn, "agent_id")
    if agent and agent != payload.get("agent_id"):
        add("MANDATE_AGENT_MISMATCH")

    scopes = payload.get("scopes") or {}
    unknown = sorted(set(scopes) - set(SCOPE_KEYS))
    if unknown:
        add("MANDATE_UNKNOWN_SCOPE")
    profile = scopes.get("profile")
    lim = effective_limits(payload)
    pname = PROFILE_NAME.get(profile)
    validity = int(payload.get("exp_ms", 0)) - int(payload.get("iat_ms", 0))
    if "max_validity_ms" in lim and validity > lim["max_validity_ms"]:
        add("MANDATE_VALIDITY_EXCEEDED",
            f"The mandate is valid for {_days(validity)} days, longer than the {_days(lim['max_validity_ms'])}-day "
            f"limit" + (f" modelled on {pname}" if pname else " it sets for itself"))

    action = action_of(event_or_txn)
    allowed_actions = scopes.get("allowed_actions")
    if allowed_actions is not None and action is not None and action not in allowed_actions:
        add("SCOPE_ACTION_NOT_ALLOWED")
    elif profile == "RESERVE_PAY" and action == "transfer":
        add("SCOPE_ACTION_NOT_ALLOWED", "The mandate is a block for one merchant and cannot pay a person "
                                        "(modelled on UPI Reserve Pay, which is for merchant payments only)")

    amount = _field(event_or_txn, "amount_inr")
    is_txn = amount is not None and action in ("transfer", "merchant")
    if is_txn:
        amount = float(amount)
        if "bound_device" in scopes and device_id(_field(event_or_txn, "user_agent")) != scopes["bound_device"]:
            add("MANDATE_DEVICE_MISMATCH")
        if "max_amount_inr" in scopes and amount > scopes["max_amount_inr"]:
            cap = scopes["max_amount_inr"]
            add("SCOPE_AMOUNT_EXCEEDED",
                f"{_inr(amount)} is above the {_inr(cap)} per-payment limit in the mandate"
                + (" (modelled on the UPI AutoPay maximum per debit)" if profile == "AUTOPAY" else ""))
        if "max_total_inr" in scopes and prior_total_inr + amount > scopes["max_total_inr"]:
            add("SCOPE_TOTAL_EXCEEDED")
        if "max_txn_count" in scopes and prior_txn_count + 1 > scopes["max_txn_count"]:
            add("SCOPE_FREQUENCY_EXCEEDED")
        if "window_ms" in lim:
            days = _days(lim["window_ms"])
            cap = lim.get("window_max_inr")
            if cap is not None and window_prior_inr + amount > cap:
                add("SCOPE_WINDOW_AMOUNT_EXCEEDED",
                    f"Rolling {days}-day spend under this mandate {_inr(window_prior_inr)} + this {_inr(amount)} = "
                    f"{_inr(window_prior_inr + amount)}, above the {_inr(cap)} cap"
                    + (" (modelled on the UPI Circle monthly limit of up to \u20b915,000)" if profile == "CIRCLE"
                       else ""))
            nmax = lim.get("window_max_txn")
            if nmax is not None and window_prior_txn + 1 > nmax:
                add("SCOPE_WINDOW_FREQUENCY_EXCEEDED",
                    f"This would be payment {window_prior_txn + 1} in {days} days under this mandate; it allows "
                    f"{nmax}" + (" (modelled on the UPI AutoPay debit frequency)" if profile == "AUTOPAY" else ""))
        block = lim.get("block_amount_inr")
        if block is not None:
            used = prior_total_inr if block_used_inr is None else block_used_inr
            if used + amount > block:
                add("SCOPE_BLOCK_EXHAUSTED",
                    f"Only {_inr(max(0.0, block - used))} of the {_inr(block)} blocked for this merchant is left "
                    f"and this debit is {_inr(amount)} (modelled on UPI Reserve Pay)")
        payee = _field(event_or_txn, "payee_id")
        if "allowed_payees" in scopes and payee is not None and payee not in scopes["allowed_payees"]:
            add("SCOPE_PAYEE_NOT_ALLOWED")
        if scopes.get("allow_new_payee") is False and _field(event_or_txn, "payee_new") is True:
            add("SCOPE_NEW_PAYEE_NOT_ALLOWED")
        mcc = _field(event_or_txn, "mcc")
        if "allowed_mccs" in scopes and mcc is not None and mcc not in scopes["allowed_mccs"]:
            add("SCOPE_MCC_NOT_ALLOWED")
        thr = afa_threshold(lim, mcc)
        if thr is not None and amount > thr:
            add("AFA_REQUIRED",
                f"{_inr(amount)} is above the {_inr(thr)} no-AFA threshold for this merchant category; additional "
                f"factor of authentication required"
                + (" (modelled on UPI AutoPay rules)" if profile == "AUTOPAY" else ""))
    return [(c, found[c]) for c in sort_codes(found)]


def check_scope(payload: Mapping[str, Any] | None, event_or_txn: Any, *, prior_txn_count: int = 0,
                prior_total_inr: float = 0.0, now_ms: int | None = None, window_prior_inr: float = 0.0,
                window_prior_txn: int = 0, block_used_inr: float | None = None,
                revoked_at_ms: int | None = None) -> list[str]:
    """Deterministic reason codes for one event/transaction under a verified mandate payload.

    `payload` is what verify() returned, or None if there is no (valid) mandate -> ["MANDATE_MISSING"].
    `event_or_txn` is an Event or a dict with any of: type, target, action, account_id, agent_id, ts_ms,
    amount_inr, payee_id, payee_new, mcc, user_agent. Missing fields skip the checks that need them (except
    bound_device: a payment without a User-Agent under a device-bound mandate is a mismatch).
    `prior_txn_count` / `prior_total_inr` are the transactions already made under this mandate in this session (for
    max_txn_count / max_total_inr). The bank-ledger counters cover earlier sessions too:
    `window_prior_inr` / `window_prior_txn` are the debits under this mandate inside the rolling window ending at
    this payment, `block_used_inr` is everything already debited under it (defaults to prior_total_inr), and
    `revoked_at_ms` is when the principal revoked it (None if never). `now_ms` defaults to the event's ts_ms.
    Returns [] when everything is in scope. AFA_REQUIRED is not a violation: the payment is in scope but needs an
    additional factor of authentication.
    """
    return [c for c, _ in check_scope_detailed(
        payload, event_or_txn, prior_txn_count=prior_txn_count, prior_total_inr=prior_total_inr, now_ms=now_ms,
        window_prior_inr=window_prior_inr, window_prior_txn=window_prior_txn, block_used_inr=block_used_inr,
        revoked_at_ms=revoked_at_ms)]


def evaluate(token: str | None, public_key: VerifyKey | SigningKey | bytes | str | None, event_or_txn: Any,
             **kwargs) -> list[str]:
    """verify() + check_scope() in one call; never raises. Returns ordered reason codes ([] = in scope)."""
    if not token:
        return ["MANDATE_MISSING"]
    if public_key is None:
        return ["MANDATE_UNVERIFIABLE"]
    try:
        payload = verify(token, public_key)
    except MandateError as exc:
        return [exc.code]
    return check_scope(payload, event_or_txn, **kwargs)


# ------------------------------------------------------------------------------ mandate slip (display only)
# Added response field `mandate_check` (docs/SCHEMA.md): the mandate's clauses, each marked from the reason codes the
# scorer already found. It changes no decision; it lets a reader see which clause passed or broke.
_ENVELOPE_CODES = {"MANDATE_MALFORMED", "MANDATE_BAD_SIGNATURE", "MANDATE_UNVERIFIABLE"}
ACTION_LABEL = {"transfer": "transfers to people", "merchant": "merchant payments", "add_payee": "adding beneficiaries"}


def _inr_indian(v: float) -> str:
    """₹ with Indian digit grouping (1,00,000), whole rupees."""
    s = f"{abs(round(float(v))):d}"
    head, tail = s[:-3], s[-3:]
    while len(head) > 2:
        tail = head[-2:] + "," + tail
        head = head[:-2]
    return "₹" + (head + "," + tail if head else tail)


def _span(ms: int) -> str:
    d = ms / DAY_MS
    return f"{d:,.0f} days" if d >= 2 else (f"{ms / 3_600_000:,.0f} hours" if d < 1 else "1 day")


def mandate_slip(payload: Mapping[str, Any] | None, codes, *, error: str | None = None, present: bool = False,
                 agent: bool = False, checked: bool = False) -> dict | None:
    """The mandate as a list of clauses for display, each marked pass / fail / step_up / pending.

    `payload` is the verified payload (None if absent or not verified), `codes` the reason codes the policy saw,
    `error` the verification error code, `present` whether a token arrived, `agent` whether an agent declared itself,
    `checked` whether at least one payment was checked against the mandate (scope clauses stay pending until then).
    Returns None when the session neither declared an agent nor sent a mandate (nothing to show)."""
    codes = set(codes or ())
    if payload is None and not present and not agent:
        return None
    if payload is None:
        status = "missing" if not present else "unverified"
        sig_code = error if error in _ENVELOPE_CODES else ("MANDATE_MISSING" if not present else error)
        label = ("No mandate presented" if not present
                 else "Signature does not verify against the bank's key" if error == "MANDATE_BAD_SIGNATURE"
                 else "Mandate could not be read" if error == "MANDATE_MALFORMED"
                 else "Mandate could not be verified")
        return {"status": status, "profile": None, "profile_name": None, "mandate_id": None,
                "clauses": [{"id": "signature", "label": label, "status": "fail", "codes": [c for c in (sig_code,) if c]}]}

    scopes = payload.get("scopes") or {}
    lim = effective_limits(payload)
    profile = scopes.get("profile")
    clauses: list[dict] = []

    def add(cid: str, label: str, clause_codes: tuple[str, ...], *, scope: bool = True, soft: bool = False) -> None:
        hit = sorted(c for c in clause_codes if c in codes)
        if hit:
            status = "step_up" if soft else "fail"
        elif scope and not checked:
            status = "pending"
        else:
            status = "pass"
        clauses.append({"id": cid, "label": label, "status": status, "codes": hit})

    add("signature", "Signed by the bank's consent service (Ed25519)", tuple(_ENVELOPE_CODES), scope=False)
    add("principal", f"Account {payload.get('account_id')}, agent {payload.get('agent_id')}",
        ("MANDATE_ACCOUNT_MISMATCH", "MANDATE_AGENT_MISMATCH"))
    validity = int(payload.get("exp_ms", 0)) - int(payload.get("iat_ms", 0))
    add("validity", f"In force for {_span(validity)}, not revoked",
        ("MANDATE_EXPIRED", "MANDATE_NOT_YET_VALID", "MANDATE_REVOKED", "MANDATE_VALIDITY_EXCEEDED",
         "MANDATE_UNKNOWN_SCOPE"))
    if "bound_device" in scopes:
        add("device", "Payments only from the registered device", ("MANDATE_DEVICE_MISMATCH",))
    if scopes.get("allowed_actions") is not None or profile == "RESERVE_PAY":
        acts = [ACTION_LABEL.get(a, a) for a in scopes.get("allowed_actions") or ("merchant",)
                if a in ("transfer", "merchant", "add_payee")]
        add("actions", ("Allowed: " + ", ".join(acts)) if acts else "No payments allowed", ("SCOPE_ACTION_NOT_ALLOWED",))
    if "max_amount_inr" in scopes:
        add("amount", f"Up to {_inr_indian(scopes['max_amount_inr'])} per payment", ("SCOPE_AMOUNT_EXCEEDED",))
    if "max_total_inr" in scopes:
        add("total", f"Up to {_inr_indian(scopes['max_total_inr'])} in one session", ("SCOPE_TOTAL_EXCEEDED",))
    if "max_txn_count" in scopes:
        n = int(scopes["max_txn_count"])
        add("count", f"At most {n} payment{'s' if n != 1 else ''} in one session", ("SCOPE_FREQUENCY_EXCEEDED",))
    if lim.get("window_ms") and lim.get("window_max_inr") is not None:
        add("window_amount", f"Up to {_inr_indian(lim['window_max_inr'])} per {_span(lim['window_ms'])}",
            ("SCOPE_WINDOW_AMOUNT_EXCEEDED",))
    if lim.get("window_ms") and lim.get("window_max_txn") is not None:
        n = int(lim["window_max_txn"])
        add("window_count", f"At most {n} debit{'s' if n != 1 else ''} per {_span(lim['window_ms'])}",
            ("SCOPE_WINDOW_FREQUENCY_EXCEEDED",))
    if lim.get("block_amount_inr") is not None:
        add("block", f"{_inr_indian(lim['block_amount_inr'])} blocked for one merchant", ("SCOPE_BLOCK_EXHAUSTED",))
    if "allowed_payees" in scopes:
        payees = list(scopes["allowed_payees"])
        shown = ", ".join(payees[:3]) + (f" and {len(payees) - 3} more" if len(payees) > 3 else "")
        add("payees", f"Payees: {shown}" if payees else "No payees allowed", ("SCOPE_PAYEE_NOT_ALLOWED",))
    if scopes.get("allow_new_payee") is False:
        add("new_payee", "No payee the account holder never paid", ("SCOPE_NEW_PAYEE_NOT_ALLOWED",))
    if "allowed_mccs" in scopes:
        add("mcc", "Merchant category " + ", ".join(scopes["allowed_mccs"]), ("SCOPE_MCC_NOT_ALLOWED",))
    thr = lim.get("afa_threshold_inr")
    if thr is not None:
        add("afa", f"Additional factor above {_inr_indian(thr)}", ("AFA_REQUIRED",), soft=True)

    failed = any(c["status"] == "fail" for c in clauses)
    return {"status": "violated" if failed else ("valid" if checked else "verified"),
            "profile": profile if profile in PROFILES else None,
            "profile_name": PROFILE_NAME.get(profile, "Custom mandate"),
            "mandate_id": str(payload.get("mandate_id") or "")[:8] or None,
            "clauses": clauses}
