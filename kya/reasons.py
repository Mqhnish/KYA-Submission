"""Plain-language reason codes for every decision.

Inputs:
  * ``contributions``: feature -> signed contribution to the risk score (for example a TreeSHAP value
    on the fraud / non-human output). Positive raises risk, negative lowers it.
  * ``descriptions``: feature -> text a bank operations analyst can read. Either one string (said when
    the feature raises risk) or a pair ``(raises_risk_text, lowers_risk_text)``. Strings may contain
    ``{value}``, filled from ``values[feature]``; without a value the generic topic phrase is used.
  * ``mandate_codes``: deterministic codes from ``kya/mandate.py`` / ``kya/registry.py``.
  * ``rule_reasons``: already-written strings from hard rules or policy.

Output: at most ``max_reasons`` (default 5) short strings, ranked:
  1. mandate / registry violations, in the order given;
  2. rule reasons;
  3. features that raised risk, largest contribution first;
  4. for an allow, a "no risk signals" line (only if nothing above applies), passed mandate checks,
     then features that lowered risk.
The list is never empty. Raw feature names are never shown: a feature without a description gets a
generic topic phrase, or is skipped.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

MAX_REASONS = 5
#: Contributions with absolute value below this are treated as noise and not reported.
MIN_IMPACT = 0.05

DEFAULT_ALLOW_REASON = "No risk signals above threshold; behaviour consistent with a human"
DEFAULT_ALLOW_REASON_AGENT = "No risk signals above threshold; agent behaviour within normal limits"
FALLBACK_RISK_REASON = "Overall risk score is high for a payment of this size"

MANDATE_TEXT: dict[str, str] = {
    "MANDATE_SIGNATURE_INVALID": "Mandate signature does not verify (token forged or altered)",
    "MANDATE_BAD_SIGNATURE": "Mandate signature does not verify (token forged or altered)",
    "MANDATE_SIGNATURE_BAD": "Mandate signature does not verify (token forged or altered)",
    "MANDATE_MALFORMED": "Mandate token is unreadable or incomplete",
    "MANDATE_AMOUNT_EXCEEDED": "Payment amount is above the limit the customer authorised for this agent",
    "MANDATE_PAYEE_NOT_ALLOWED": "Payee is not on the list the customer authorised for this agent",
    "MANDATE_MCC_NOT_ALLOWED": "Merchant type is not one the customer authorised for this agent",
    "MANDATE_FREQUENCY_EXCEEDED": "Agent has made more payments than the customer allowed in this period",
    "MANDATE_EXPIRED": "Customer's authorisation for this agent has expired",
    "MANDATE_NOT_YET_VALID": "Customer's authorisation for this agent is not active yet",
    "MANDATE_PRINCIPAL_MISMATCH": "Mandate was issued by a different customer than the one logged in",
    "MANDATE_AGENT_MISMATCH": "Mandate was issued to a different agent than the one acting",
    "MANDATE_REVOKED": "Customer has revoked this agent's authorisation",
    "MANDATE_MISSING": "Automated client acting without a signed customer mandate",
    "MANDATE_ABSENT": "Automated client acting without a signed customer mandate",
    "MANDATE_NOT_PRESENT": "Automated client acting without a signed customer mandate",
    "AGENT_REVOKED": "Agent is on the revoked list of the agent registry",
    "AGENT_UNKNOWN": "Agent is not registered with the bank",
}
#: Mandate codes that support an allow; listed after risk reasons, never before them.
MANDATE_OK_TEXT: dict[str, str] = {
    "MANDATE_OK": "Signed customer mandate verified; payment is within its limits",
    "MANDATE_VALID": "Signed customer mandate verified; payment is within its limits",
    "AGENT_REGISTERED": "Agent is registered with the bank in good standing",
}

#: Generic topic phrases for features with no description, matched on parts of the feature name.
_TOPICS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("webdriver", "automation", "headless"), "browser reports that it is automated"),
    (("key", "keystroke", "typing", "flight", "hold", "backspace"), "typing rhythm"),
    (("iat", "interval", "timing", "pause", "burst", "fano", "dt"), "timing between actions"),
    (("path", "nav", "revisit", "entropy", "page"), "way of moving through the site"),
    (("api", "ui_ratio", "dom", "latency", "lag"), "speed of reacting to the page"),
    (("ua", "user_agent", "viewport", "device", "modality", "pointer", "mouse"), "device and browser details"),
    (("amount",), "payment amount compared with this customer's history"),
    (("payee",), "payee pattern compared with this customer's history"),
    (("mcc", "merchant"), "merchant type compared with this customer's history"),
)


def _topic(feature: str) -> str | None:
    name = feature.lower()
    parts = set(name.replace("-", "_").split("_"))
    for keys, phrase in _TOPICS:
        if any(k in parts or (len(k) > 4 and k in name) for k in keys):
            return phrase
    return None


def _render(text: str, feature: str, values: Mapping[str, object] | None) -> str | None:
    if "{value}" not in text:
        return text
    if values is None or feature not in values:
        return None  # caller falls back to the generic topic phrase
    v = values[feature]
    shown = f"{v:.3g}" if isinstance(v, float) else str(v)
    return text.replace("{value}", shown)


def describe(
    feature: str,
    contribution: float,
    descriptions: Mapping[str, str | Sequence[str]] | None = None,
    values: Mapping[str, object] | None = None,
) -> str | None:
    """Plain-language text for one feature's contribution, or None if nothing readable exists."""
    desc = (descriptions or {}).get(feature)
    raises = contribution > 0
    if isinstance(desc, str):
        desc = (desc,)
    if desc is not None:
        texts = list(desc)
        text = texts[0] if raises else (texts[1] if len(texts) > 1 else None)
        if text is None:
            return None
        rendered = _render(text, feature, values)
        if rendered is not None:
            return rendered
    topic = _topic(feature)
    if topic is None:
        return None
    if topic.startswith("browser reports"):
        return "Browser reports that it is automated" if raises else None
    return f"Unusual {topic}" if raises else f"Normal {topic}"


def mandate_reason(code: str) -> str:
    """Plain text for a mandate / registry code; unknown codes are humanised, not shown raw."""
    if code in MANDATE_TEXT:
        return MANDATE_TEXT[code]
    if code in MANDATE_OK_TEXT:
        return MANDATE_OK_TEXT[code]
    words = code.lower().replace("_", " ").strip()
    if words.startswith("mandate "):
        words = words[len("mandate "):]
    return f"Mandate check failed: {words}"


def build_reasons(
    contributions: Mapping[str, float] | None = None,
    descriptions: Mapping[str, str | Sequence[str]] | None = None,
    mandate_codes: Iterable[str] = (),
    rule_reasons: Iterable[str] = (),
    action: str | None = None,
    agent_class: str | None = None,
    values: Mapping[str, object] | None = None,
    max_reasons: int = MAX_REASONS,
    min_impact: float = MIN_IMPACT,
) -> list[str]:
    """Ranked plain-language reasons, highest impact first, at most ``max_reasons``, never empty."""
    if max_reasons < 1:
        raise ValueError("max_reasons must be >= 1")
    contributions = contributions or {}
    out: list[str] = []

    def add(text: str | None) -> None:
        if text and text not in out:
            out.append(text)

    codes = [c for c in dict.fromkeys(mandate_codes) if c]
    ok_codes = [c for c in codes if c in MANDATE_OK_TEXT]
    for code in codes:
        if code not in MANDATE_OK_TEXT:
            add(mandate_reason(code))
    for text in rule_reasons:
        add(text.strip() if text else None)

    ranked = sorted(contributions.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    risk = [(f, c) for f, c in ranked if c >= min_impact]
    safe = [(f, c) for f, c in ranked if c <= -min_impact]
    for f, c in risk:
        add(describe(f, c, descriptions, values))

    if action == "allow" or (action is None and not out):
        if not out:
            add(DEFAULT_ALLOW_REASON if agent_class in (None, "human") else DEFAULT_ALLOW_REASON_AGENT)
        for code in ok_codes:
            add(mandate_reason(code))
        for f, c in safe:
            add(describe(f, c, descriptions, values))
    else:
        for code in ok_codes:
            add(mandate_reason(code))

    if not out:  # a non-allow action with nothing readable to say
        add(FALLBACK_RISK_REASON)
    return out[:max_reasons]
