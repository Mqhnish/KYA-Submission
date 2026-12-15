"""Stage 3: cost-optimal action, hard-rule overrides, baselines and the trust-score mapping.

Cost matrix (brief, section "Default cost matrix"):

    Actual \\ Action       allow          step_up       hold          block
    legitimate            INR 0          INR 20        INR 150       INR 500
    fraudulent            100% amount    30% amount    10% amount    INR 0

Expected cost of an action a, given calibrated p = P(fraudulent) and amount A (INR):

    E[a] = (1 - p) * legit_cost[a] + p * fraud_share[a] * A

With the default matrix:
    E[allow]   = p * A
    E[step_up] = (1 - p) * 20  + 0.3 * p * A
    E[hold]    = (1 - p) * 150 + 0.1 * p * A
    E[block]   = (1 - p) * 500

The policy picks the action with the lowest expected cost, so the thresholds on p move with the amount
instead of being hand-tuned. Ties go to the least severe action (allow < step_up < hold < block), which
is the "prefer friction over loss when unsure" rule from the abstract.

Two guards then adjust the model-only action (``guards=True``, the default):
  * low confidence prefers friction over a block (abstract, Figure 1): when ``p < BLOCK_MIN_P`` the model alone
    may not block; the cheapest of allow / step_up / hold is taken instead;
  * a likely-fraudulent session with no money at stake (``A == 0`` and ``p >= NO_AMOUNT_STEP_UP_P``) is stepped up
    rather than allowed. Under the matrix it costs nothing either way, but a reconnaissance or credential-testing
    session should not walk through unchallenged.

Hard rules then raise the action (never lower it):
  * a bad mandate signature forces ``block``;
  * any other deterministic mandate violation forces at least ``hold``;
  * a payment inside its mandate but above the mandate's no-AFA threshold (``AFA_REQUIRED``) forces at least
    ``step_up``.

Accessibility-safe friction (``accessible_friction=True``; module default ``ACCESSIBLE_FRICTION``): when the only
evidence against a session is how it was operated (``cadence_only``: no mandate risk, no transaction risk, no client
automation signal), a ``hold`` or ``block`` is lowered to ``step_up`` and the step-up is a non-timed in-app
confirmation. It never lowers a step-up to allow. Rule and adoption criteria: report/DEV-SELECTION.md.
``review_queue`` is true for every hold and for a block not forced by a bad mandate signature.

"Step-up" means requesting an additional factor of authentication (AFA) before the payment is released, modelled on
the RBI Authentication Mechanisms for Digital Payment Transactions Directions, 2025 (RBI/2025-26/79: at least two
factors, one of them dynamic for payments that are not card-present; issuers may add checks based on behavioural and
contextual risk). The cost matrix charges it INR 20 for a legitimate customer and 30% of the amount if fraudulent.
Mandate reason codes come from ``kya/mandate.py`` as plain strings (see BLOCK_CODES, NON_VIOLATION_CODES).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

ACTIONS: tuple[str, ...] = ("allow", "step_up", "hold", "block")  # least to most severe
SEVERITY: dict[str, int] = {a: i for i, a in enumerate(ACTIONS)}


@dataclass(frozen=True)
class CostMatrix:
    """Costs in INR. ``legit`` is a fixed cost per action when the session is legitimate;
    ``fraud_share`` is the fraction of the transaction amount lost per action when it is fraudulent."""

    legit: Mapping[str, float] = field(
        default_factory=lambda: {"allow": 0.0, "step_up": 20.0, "hold": 150.0, "block": 500.0}
    )
    fraud_share: Mapping[str, float] = field(
        default_factory=lambda: {"allow": 1.0, "step_up": 0.30, "hold": 0.10, "block": 0.0}
    )

    def __post_init__(self) -> None:
        for name, table in (("legit", self.legit), ("fraud_share", self.fraud_share)):
            if set(table) != set(ACTIONS):
                raise ValueError(f"{name} must have exactly the actions {ACTIONS}")
            if any(not math.isfinite(v) or v < 0 for v in table.values()):
                raise ValueError(f"{name} costs must be non-negative and finite")

    def cost(self, action: str, fraudulent: bool, amount_inr: float) -> float:
        """Realised cost of taking ``action`` when the truth is ``fraudulent``."""
        if fraudulent:
            return self.fraud_share[action] * max(float(amount_inr or 0.0), 0.0)
        return self.legit[action]


DEFAULT_COSTS = CostMatrix()


def _check_p(p_fraud: float) -> float:
    p = float(p_fraud)
    if math.isnan(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"p_fraud must be in [0, 1], got {p_fraud!r}")
    return p


def _check_amount(amount_inr: float | None) -> float:
    amount = float(amount_inr or 0.0)
    if not math.isfinite(amount):
        raise ValueError(f"amount_inr must be finite, got {amount_inr!r}")
    return max(amount, 0.0)


def expected_costs(p_fraud: float, amount_inr: float | None, costs: CostMatrix = DEFAULT_COSTS) -> dict[str, float]:
    """Expected cost in INR of every action. ``amount_inr`` None (no transaction) counts as 0; NaN or infinite
    amounts are rejected."""
    p = _check_p(p_fraud)
    amount = _check_amount(amount_inr)
    return {
        a: (1.0 - p) * costs.legit[a] + p * costs.fraud_share[a] * amount for a in ACTIONS
    }


def cost_optimal_action(p_fraud: float, amount_inr: float | None, costs: CostMatrix = DEFAULT_COSTS,
                        actions: Iterable[str] = ACTIONS) -> str:
    """Action with the lowest expected cost among ``actions``; ties go to the less severe action."""
    ec = expected_costs(p_fraud, amount_inr, costs)
    return min(actions, key=lambda a: (round(ec[a], 9), SEVERITY[a]))


#: Below this calibrated p_fraud the model alone never blocks (low confidence prefers friction over a block).
BLOCK_MIN_P = 0.9
#: At or above this p_fraud a session with nothing at stake is stepped up instead of allowed.
NO_AMOUNT_STEP_UP_P = 0.9


def guarded_action(p_fraud: float, amount_inr: float | None, costs: CostMatrix = DEFAULT_COSTS) -> tuple[str, str]:
    """Model action after the two guards, and which guard changed it ('' if none)."""
    p, amount = _check_p(p_fraud), _check_amount(amount_inr)
    best = cost_optimal_action(p, amount, costs)
    if best == "block" and p < BLOCK_MIN_P:
        return cost_optimal_action(p, amount, costs, actions=("allow", "step_up", "hold")), "LOW_CONFIDENCE_NO_BLOCK"
    if best == "allow" and amount <= 0.0 and p >= NO_AMOUNT_STEP_UP_P:
        return "step_up", "RISKY_SESSION_NO_AMOUNT"
    return best, ""


# --- hard rules -------------------------------------------------------------------------------------------

#: Codes meaning the token's signature does not verify (forged or tampered): force block.
BLOCK_CODES: frozenset[str] = frozenset(
    {"MANDATE_SIGNATURE_INVALID", "MANDATE_BAD_SIGNATURE", "MANDATE_SIGNATURE_BAD"}
)
#: Codes that are informational, not violations. A missing mandate is normal for a human session,
#: so it is left to the model rather than forcing a hold.
NON_VIOLATION_CODES: frozenset[str] = frozenset(
    {"MANDATE_OK", "MANDATE_VALID", "MANDATE_MISSING", "MANDATE_ABSENT", "MANDATE_NOT_PRESENT"}
)
#: Codes for a payment that is inside its mandate but needs an additional factor of authentication: at least step_up.
STEP_UP_CODES: frozenset[str] = frozenset({"AFA_REQUIRED"})


def hard_rule_floor(
    mandate_codes: Iterable[str] = (),
    block_codes: Iterable[str] = BLOCK_CODES,
    non_violation_codes: Iterable[str] = NON_VIOLATION_CODES,
    step_up_codes: Iterable[str] = STEP_UP_CODES,
) -> tuple[str, list[str]]:
    """Minimum action required by the mandate codes, and the codes that triggered it.

    Any code starting with ``MANDATE_`` or ``SCOPE_`` that is neither a block code nor informational counts as a
    deterministic violation (fail safe: an unknown mandate code holds rather than allows). A code in
    ``step_up_codes`` (``AFA_REQUIRED``) asks for at least a step-up.
    """
    block_codes, non_violation_codes = set(block_codes), set(non_violation_codes)
    step_up_codes = set(step_up_codes)
    codes = [c for c in dict.fromkeys(mandate_codes) if c]
    blocking = [c for c in codes if c in block_codes]
    if blocking:
        return "block", blocking
    # kya/mandate.py reports scope breaches as SCOPE_* (for example SCOPE_AMOUNT_EXCEEDED); they are
    # deterministic violations too.
    violations = [c for c in codes if c.startswith(("MANDATE_", "SCOPE_")) and c not in non_violation_codes]
    if violations:
        return "hold", violations
    afa = [c for c in codes if c in step_up_codes]
    if afa:
        return "step_up", afa
    return "allow", []


def max_action(*actions: str) -> str:
    return max(actions, key=lambda a: SEVERITY[a])


# --- accessibility-safe friction -------------------------------------------------------------------------

#: Flag for the accessibility-safe friction rule (report/DEV-SELECTION.md, "Accessibility-safe friction").
ACCESSIBLE_FRICTION = False

#: Step-up waiver (G1, report/DEV-SELECTION.md): a model step-up below MIN_STEP_UP_P becomes allow, but only while
#: the expected fraud loss it accepts, p_fraud x amount, is at most MAX_WAIVED_LOSS_INR (None: no cap). Off by
#: default (0.0) until the final development data confirms it before the freeze.
MIN_STEP_UP_P = 0.0
MAX_WAIVED_LOSS_INR: float | None = None
#: An amount at or above this z-score against the account's own history counts as transaction risk.
CADENCE_ONLY_AMOUNT_Z = 2.0
#: Client signals that are automation evidence, not interaction cadence: any value above 0 rules cadence-only out.
AUTOMATION_SIGNALS: tuple[str, ...] = (
    "webdriver_flag", "script_user_agent", "ua_hints_mismatch", "ua_client_server_mismatch", "viewport_anomaly",
    "headless_hints", "untrusted_event_ratio", "api_calls_without_page_view",
)
#: G9 re-registration (report/DEV-SELECTION.md, "2026-12-04 — G9 re-registration"): when True, a session is
#: cadence-only only if its principal is a human acting directly (no declared agent, no attached mandate) and the
#: four mandate-use window features are missing (-1). Off by default, so the served ``cadence_only`` field keeps
#: the first registration's definition. Development harnesses switch it here and nowhere else.
CADENCE_ONLY_HUMAN_PRINCIPALS = False
#: Mandate-use window features the re-registered rule requires to be missing (each is -1 when it does not apply).
MANDATE_USE_WINDOW_FEATURES: tuple[str, ...] = (
    "mandate_cap_utilisation", "mandate_near_cap_share", "mandate_window_velocity", "mandate_expiry_left_frac",
)

# --- probability floor under gamed mandates (G3) ----------------------------------------------------------

#: G3 (report/DEV-SELECTION.md, "2026-12-04 — G3 pre-registration"): under a valid mandate whose use looks like
#: gaming, the policy acts on max(p_fraud, MANDATE_GAMING_P_FLOOR). 0 is off (the default). Pre-registered
#: candidates: 0.05 and 0.10. Development harnesses switch it here, or per call through ``decide(gaming_floor=)``.
MANDATE_GAMING_P_FLOOR = 0.0
#: Share of a mandate money cap at or above which a payment counts as probing the cap (from docs/finals/ROADMAP.md).
GAMING_CAP_UTILISATION = 0.95


def mandate_gaming_signal(features: Mapping[str, float] | None) -> str:
    """Why a valid mandate's use looks like gaming ('' if it does not): ``cap`` when the payment takes a mandate money
    cap to GAMING_CAP_UTILISATION or more, ``first_payee`` for a mandate payment to an allow-listed payee the account
    has never paid. Only sessions with a valid mandate (``mandate_valid`` 1) qualify."""
    if not features:
        return ""
    f = lambda name: float(features.get(name, 0.0))  # noqa: E731
    if f("mandate_valid") < 0.5:
        return ""
    if f("mandate_cap_utilisation") >= GAMING_CAP_UTILISATION:
        return "cap"
    if f("mandate_first_payee_txns") > 0:
        return "first_payee"
    return ""


def policy_probability(p_fraud: float, features: Mapping[str, float] | None,
                       gaming_floor: float | None = None) -> tuple[float, str]:
    """The fraud probability the policy acts on and the gaming signal that raised it ('' if none): p_fraud itself,
    or the floor when a gaming signal fires and p_fraud is below it."""
    floor = _check_p(MANDATE_GAMING_P_FLOOR if gaming_floor is None else gaming_floor)
    if floor > 0 and p_fraud < floor:
        why = mandate_gaming_signal(features)
        if why:
            return floor, why
    return p_fraud, ""


def cadence_only(features: Mapping[str, float], mandate_codes: Iterable[str] = ()) -> bool:
    """True when nothing but interaction cadence (timing, typing, navigation, pointer) speaks against the session:
    no mandate risk, no transaction risk and no client automation evidence. ``features`` maps feature names of
    ``kya.features.feature_names()`` to values at the decision point.

    With ``CADENCE_ONLY_HUMAN_PRINCIPALS`` on, a session with a declared agent or an attached mandate is never
    cadence-only, and each of ``MANDATE_USE_WINDOW_FEATURES`` must be missing (-1; a feature absent from
    ``features`` counts as missing)."""
    f = lambda name: float(features.get(name, 0.0))  # noqa: E731
    if hard_rule_floor(mandate_codes)[0] != "allow":
        return False
    if CADENCE_ONLY_HUMAN_PRINCIPALS:
        if f("mandate_present") >= 0.5 or f("agent_declared") >= 0.5:
            return False
        if any(float(features.get(name, -1.0)) >= 0 for name in MANDATE_USE_WINDOW_FEATURES):
            return False
    if f("mandate_scope_violations") > 0 or f("agent_provenance_issues") > 0 or f("mandate_first_payee_txns") > 0:
        return False
    if (f("mandate_present") >= 0.5 or f("agent_declared") >= 0.5) and f("mandate_valid") < 0.5:
        return False
    if f("new_payee_txns") > 0 or f("novel_mcc_txns") > 0 or f("amount_z_max") >= CADENCE_ONLY_AMOUNT_Z:
        return False
    if f("txn_count") > 0 and f("has_history") < 0.5:
        return False
    if any(f(name) > 0 for name in AUTOMATION_SIGNALS) or f("distinct_user_agents") > 1:
        return False
    return True


def review_queue(action: str, mandate_codes: Iterable[str] = (), block_codes: Iterable[str] = BLOCK_CODES) -> bool:
    """Whether the decision goes to the human-review queue: every hold, and a block unless a bad mandate signature
    forced it."""
    if action == "hold":
        return True
    if action == "block":
        return not (set(mandate_codes) & set(block_codes))
    return False


@dataclass(frozen=True)
class Decision:
    action: str  # final action after guards and overrides
    model_action: str  # model action (cost-optimal, then guards) before the mandate overrides
    expected_costs: dict[str, float]
    overridden_by: list[str]  # mandate codes that raised the action (empty if none)
    cost_optimal: str = ""  # pure argmin of expected cost, before guards
    guard: str = ""  # guard that changed the cost-optimal action ('' if none)
    cadence_only: bool = False  # only interaction cadence spoke against the session (see cadence_only())
    friction_capped: bool = False  # the accessibility rule lowered a hold or block to step_up
    review_queue: bool = False  # the decision goes to the human-review queue
    p_policy: float | None = None  # fraud probability the policy acted on (p_fraud unless the G3 floor raised it)
    gaming_signal: str = ""  # G3 signal that raised p_fraud to the floor ('' if none)

    @property
    def overridden(self) -> bool:
        return self.action != self.model_action

    @property
    def chosen_by(self) -> str:
        """What set the final action: ``accessible_friction`` (the cap lowered it), ``mandate_override`` (a hard
        mandate rule raised it), ``guard`` (a guard changed the cost-optimal action) or ``cost_optimal``."""
        if self.friction_capped:
            return "accessible_friction"
        if self.overridden_by:
            return "mandate_override"
        if self.guard:
            return "guard"
        return "cost_optimal"



def waiver_settings(min_step_up_p: float | None = None,
                    max_waived_loss_inr: float | None = None) -> tuple[float, float | None]:
    """The step-up waiver's (threshold, cap): the arguments, or the module settings MIN_STEP_UP_P and
    MAX_WAIVED_LOSS_INR where they are None. Validates both."""
    threshold = _check_p(MIN_STEP_UP_P if min_step_up_p is None else min_step_up_p)
    cap = MAX_WAIVED_LOSS_INR if max_waived_loss_inr is None else max_waived_loss_inr
    if cap is not None and not (math.isfinite(cap) and cap >= 0):
        raise ValueError("max_waived_loss_inr must be a finite number >= 0 or None")
    return threshold, (None if cap is None else float(cap))


def model_action_of(p_fraud: float, amount_inr: float | None, costs: CostMatrix = DEFAULT_COSTS, *,
                    guards: bool = True, min_step_up_p: float | None = None,
                    max_waived_loss_inr: float | None = None) -> tuple[str, str]:
    """Model action before the mandate floors, and what changed it from the cost-optimal action ('' if nothing).

    The cost-optimal action, then the guards (if ``guards``), then the step-up waiver (G1, report/DEV-SELECTION.md):
    a model step-up with p_fraud below the threshold becomes allow while p_fraud x amount is at most the cap (no cap
    when None). Equality with the threshold keeps the step-up; equality with the cap waives it."""
    threshold, cap = waiver_settings(min_step_up_p, max_waived_loss_inr)
    action, guard = (guarded_action(p_fraud, amount_inr, costs) if guards
                     else (cost_optimal_action(p_fraud, amount_inr, costs), ""))
    if action == "step_up" and p_fraud < threshold and (cap is None or p_fraud * _check_amount(amount_inr) <= cap):
        return "allow", "MIN_STEP_UP_PROBABILITY"
    return action, guard


def decide(
    p_fraud: float,
    amount_inr: float | None,
    mandate_codes: Iterable[str] = (),
    costs: CostMatrix = DEFAULT_COSTS,
    guards: bool = True,
    features: Mapping[str, float] | None = None,
    accessible_friction: bool | None = None,
    min_step_up_p: float | None = None,
    max_waived_loss_inr: float | None = None,
    gaming_floor: float | None = None,
) -> Decision:
    """Cost-optimal action, adjusted by the guards (if ``guards``), then raised by the hard mandate rules.

    With ``features`` (feature name -> value) and the accessibility rule on (``accessible_friction``, default
    ``ACCESSIBLE_FRICTION``), a cadence-only session is never held or blocked: the action is capped at step_up.
    The step-up waiver (see ``model_action_of``) is switched with the module settings MIN_STEP_UP_P and
    MAX_WAIVED_LOSS_INR, which every scoring path reads (``POST /score``, the evaluation's batch path, its
    counterfactual check and the development scripts). ``min_step_up_p`` and ``max_waived_loss_inr`` override them
    for one call. Saved profiles pass their own limits. None uses the module settings.

    With ``features``, a valid mandate whose use looks like gaming (``mandate_gaming_signal``) cannot pull p_fraud
    below ``gaming_floor`` (default MANDATE_GAMING_P_FLOOR, 0 = off): everything below acts on the floored value,
    recorded as ``p_policy``."""
    p_fraud, gaming = policy_probability(_check_p(p_fraud), features, gaming_floor)
    mandate_codes = list(mandate_codes)
    ec = expected_costs(p_fraud, amount_inr, costs)
    best = cost_optimal_action(p_fraud, amount_inr, costs)
    model_action, guard = model_action_of(p_fraud, amount_inr, costs, guards=guards, min_step_up_p=min_step_up_p,
                                          max_waived_loss_inr=max_waived_loss_inr)
    floor, triggers = hard_rule_floor(mandate_codes)
    action = max_action(model_action, floor)
    only_cadence = features is not None and cadence_only(features, mandate_codes)
    on = ACCESSIBLE_FRICTION if accessible_friction is None else accessible_friction
    capped = bool(on and only_cadence and SEVERITY[action] > SEVERITY["step_up"])
    if capped:
        action = "step_up"  # cadence-only means the hard-rule floor is allow, so no mandate rule is undercut
    return Decision(
        action=action,
        model_action=model_action,
        expected_costs=ec,
        overridden_by=triggers if action != model_action and not capped else [],
        cost_optimal=best,
        guard=guard,
        cadence_only=only_cadence,
        friction_capped=capped,
        review_queue=review_queue(action, mandate_codes),
        p_policy=p_fraud,
        gaming_signal=gaming,
    )


# --- decision receipts: amount counterfactual ------------------------------------------------------------

CHOSEN_BY: tuple[str, ...] = ("cost_optimal", "guard", "mandate_override", "accessible_friction")


def allow_max_amount(p_fraud: float, costs: CostMatrix = DEFAULT_COSTS) -> float | None:
    """Largest amount A (INR) at which ``allow`` is the cost-optimal action at this p_fraud, in closed form.

    From E[a] = (1 - p) * legit[a] + p * fraud_share[a] * A, allow is no costlier than action a exactly when

        p * (fraud_share[allow] - fraud_share[a]) * A <= (1 - p) * (legit[a] - legit[allow])

    so A <= (1 - p) * (legit[a] - legit[allow]) / (p * (fraud_share[allow] - fraud_share[a])) for every a whose
    fraud share is lower than allow's. Ties go to allow, so the bound is inclusive. Returns ``math.inf`` when no amount
    makes another action cheaper (p == 0), and None when allow is never cost-optimal at any amount >= 0.
    """
    p = _check_p(p_fraud)
    bound = math.inf
    for a in ACTIONS:
        if a == "allow":
            continue
        d_share = costs.fraud_share["allow"] - costs.fraud_share[a]
        d_legit = costs.legit[a] - costs.legit["allow"]
        if p == 0.0 or d_share <= 0.0:
            if d_legit < 0.0:
                return None  # a is cheaper than allow whatever the amount
            continue
        bound = min(bound, (1.0 - p) * d_legit / (p * d_share))
    return None if bound < 0.0 else bound



def waived_allow_max_amount(p_fraud: float, costs: CostMatrix = DEFAULT_COSTS, *,
                            min_step_up_p: float | None = None,
                            max_waived_loss_inr: float | None = None) -> float | None:
    """Largest amount at which the model action (guards and step-up waiver, before the mandate floors) is allow.

    Without the waiver, or above its threshold, this is ``allow_max_amount``. Below the threshold the waiver turns the
    step-up band just above that amount into allow, up to the end of the band or the amount where p_fraud x amount
    reaches the cap, whichever comes first. Above the result the model action is step_up (the cap binds) or the next
    action of the cost rule."""
    p = _check_p(p_fraud)
    threshold, cap = waiver_settings(min_step_up_p, max_waived_loss_inr)
    xmax = allow_max_amount(p, costs)
    if not 0.0 < p < threshold or xmax is None or not math.isfinite(xmax):
        return xmax
    def stepped_up(a: float) -> bool:
        return guarded_action(p, a, costs)[0] == "step_up"
    lo = xmax * (1.0 + 1e-9) + 1e-6
    if not stepped_up(lo):
        return xmax  # no step-up band above the allow threshold: nothing to waive
    hi = max(2.0 * lo, 1.0)
    while stepped_up(hi):
        if hi > 1e15:
            return math.inf if cap is None else max(xmax, cap / p)  # the band never ends
        hi *= 2.0
    for _ in range(200):  # lo is in the step-up band, hi above it
        mid = 0.5 * (lo + hi)
        if stepped_up(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-9 * hi:
            break
    band_end = lo
    return max(xmax, band_end if cap is None else min(band_end, cap / p))


#: How to say "if this mandate finding were absent", by code.
_WHAT_IF: tuple[tuple[tuple[str, ...], str], ...] = (
    (("SCOPE_PAYEE_NOT_ALLOWED", "SCOPE_NEW_PAYEE_NOT_ALLOWED"), "if the payee were in the mandate"),
    (("SCOPE_MCC_NOT_ALLOWED",), "if the merchant category were in the mandate"),
    (("SCOPE_ACTION_NOT_ALLOWED",), "if the mandate allowed this kind of action"),
    (("SCOPE_AMOUNT_EXCEEDED", "SCOPE_TOTAL_EXCEEDED", "SCOPE_WINDOW_AMOUNT_EXCEEDED", "SCOPE_BLOCK_EXHAUSTED"),
     "if the amount were inside the mandate's limits"),
    (("SCOPE_FREQUENCY_EXCEEDED", "SCOPE_WINDOW_FREQUENCY_EXCEEDED"),
     "if the payment count were inside the mandate's limits"),
    (("AFA_REQUIRED",), "if the amount were at or below the mandate's no-AFA threshold"),
    (("MANDATE_DEVICE_MISMATCH",), "if the payment came from the device bound to the mandate"),
)


GUARD_TEXT: dict[str, str] = {
    "LOW_CONFIDENCE_NO_BLOCK": "low-confidence guard (no block on the model alone below p_fraud 0.9)",
    "RISKY_SESSION_NO_AMOUNT": "no-amount guard (a likely fraudulent session with nothing at stake is stepped up)",
    "MIN_STEP_UP_PROBABILITY": "step-up waiver (a low-risk step-up whose expected loss is within the cap is allowed)",
}


def _what_if(codes: Iterable[str]) -> str:
    codes = list(codes)
    for group, text in _WHAT_IF:
        if codes and all(c in group for c in codes):
            return text
    return "without the mandate finding" + ("s " if len(codes) > 1 else " ") + ", ".join(codes)


def _rupees(v: float) -> str:
    return f"₹{math.floor(v + 1e-9):,}"


def counterfactual(decision: Decision, p_fraud: float, amount_inr: float | None,
                   mandate_codes: Iterable[str] = (), costs: CostMatrix = DEFAULT_COSTS, *,
                   min_step_up_p: float | None = None,
                   max_waived_loss_inr: float | None = None) -> dict[str, Any]:
    """Analyst-only counterfactual for one decision, holding the fraud estimate fixed.

    * Mandate floor above allow (hard rule): what the action would be if the finding were absent (for example "if the
      payee were in the mandate"), with the amount threshold for allow when the model action is not allow.
    * Otherwise: the largest amount at which the payment would be allowed (``waived_allow_max_amount``: the cost rule,
      the guards and the step-up waiver as ``decide`` applies them), with the mandate checks also held fixed.

    Returns ``{"audience": "analyst", "text": str, "allow_max_amount_inr": float | None}``. The threshold is for a risk
    analyst reading the receipt and is not meant for the customer's app, since a customer or agent could split a payment
    to fit under it. The API returns it to any caller; keeping it from customers is the bank front end's job.
    """
    p, amount = _check_p(p_fraud), _check_amount(amount_inr)
    waiver = dict(min_step_up_p=min_step_up_p, max_waived_loss_inr=max_waived_loss_inr)
    xmax = waived_allow_max_amount(p, costs, **waiver)
    cost_xmax = allow_max_amount(p, costs)
    basis = "on cost alone" if xmax == cost_xmax else "under the cost rule and the step-up waiver"
    finite = xmax is not None and math.isfinite(xmax)
    floor, triggers = hard_rule_floor(mandate_codes)
    est = f"fraud estimate {100 * p:.1f}%"
    if floor != "allow" and SEVERITY[floor] < SEVERITY[decision.model_action]:
        # the mandate floor is not what set the action, but it still rules allow out
        if finite and xmax >= 1.0:
            text = (f"Would be allowed only if the amount were {_rupees(xmax)} or less (now ₹{amount:,.0f}) and "
                    f"{_what_if(triggers).removeprefix('if ')}, at this {est}")
        else:
            text = f"No amount of ₹1 or more would be allowed at this {est}"
        return {"audience": "analyst", "text": text, "allow_max_amount_inr": None}
    if floor != "allow":
        head = _what_if(triggers)
        head = head[0].upper() + head[1:]
        if decision.model_action == "allow":
            text = f"{head}, the payment would be allowed ({est}, amount ₹{amount:,.0f})"
        else:
            text = f"{head}, the action would be {decision.model_action}"
            if finite and xmax >= 1.0:
                text += f"; it would be allowed only if the amount were also {_rupees(xmax)} or less ({est})"
            else:
                text += f"; no amount of ₹1 or more would be allowed at this {est}"
        return {"audience": "analyst", "text": text, "allow_max_amount_inr": None}
    if xmax is None or (finite and xmax < 1.0):
        return {"audience": "analyst", "allow_max_amount_inr": None if xmax is None else float(xmax),
                "text": f"No amount of ₹1 or more would be allowed at this {est}"}
    if not finite:
        return {"audience": "analyst", "allow_max_amount_inr": None,
                "text": f"Allowed at any amount at this {est}"}
    above = model_action_of(p, xmax * (1.0 + 1e-6) + 1.0, costs, **waiver)[0]
    if decision.action == "allow" and decision.guard == "MIN_STEP_UP_PROBABILITY":
        threshold, cap = waiver_settings(**waiver)
        limit = "" if cap is None else f", within the {_rupees(cap)} limit"
        text = (f"Allowed without a step-up because the {est} is below {100 * threshold:g}% and the expected loss "
                f"is ₹{p * amount:,.0f}{limit}; stays allowed up to {_rupees(xmax)}, above that the action is "
                f"{above} (amount now ₹{amount:,.0f})")
    elif decision.action == "allow":
        text = (f"Stays allowed up to {_rupees(xmax)} at this {est}; above that the action is {above} "
                f"(amount now ₹{amount:,.0f})")
    elif amount <= xmax:
        why = GUARD_TEXT.get(decision.guard, decision.chosen_by.replace("_", " ") + " rule")
        text = (f"The {why} chose {decision.action}; {basis} a payment of up to {_rupees(xmax)} would be "
                f"allowed at this {est}")
    else:
        text = (f"Would be allowed if the amount were {_rupees(xmax)} or less (now ₹{amount:,.0f}), holding the "
                f"{est} and the mandate checks fixed")
    return {"audience": "analyst", "text": text, "allow_max_amount_inr": float(xmax)}


def clamp_to_mandate(cf: dict[str, Any], action: str, p_fraud: float, amount_inr: float | None,
                     headroom: tuple[float, float, str] | None) -> dict[str, Any]:
    """Cap the counterfactual's amount threshold at the tightest remaining limit of a valid mandate.

    ``headroom`` is (amount of the last mandate payment, the largest amount that payment could have had without
    breaking a mandate limit, which limit that is), from kya.features.SessionState. Above that ceiling the payment
    would break the mandate and be held, so the cost threshold alone would overstate what stays allowed. When the
    mandate binds, ``allow_max_amount_inr`` becomes the mandate's ceiling and ``cost_only_max_amount_inr`` keeps the
    cost threshold. Display text only: the decision is unchanged."""
    x = cf.get("allow_max_amount_inr")
    if headroom is None or x is None:
        return cf
    amount = _check_amount(amount_inr)
    last, head, label = headroom
    ceiling = max(0.0, amount - float(last) + float(head))
    if ceiling >= x:
        return cf
    est = f"fraud estimate {100 * _check_p(p_fraud):.1f}%"
    if action == "allow":
        text = (f"Stays allowed up to {_rupees(ceiling)}, {label}; on fraud cost alone the threshold would be "
                f"{_rupees(x)} at this {est} (amount now ₹{amount:,.0f})")
    else:
        text = cf["text"] + f"; the mandate also caps the amount at {_rupees(ceiling)} ({label})"
    return {**cf, "text": text, "allow_max_amount_inr": float(ceiling), "cost_only_max_amount_inr": float(x)}


# --- baselines --------------------------------------------------------------------------------------------


def allow_all(*_args: Any, **_kwargs: Any) -> str:
    """Baseline: allow everything."""
    return "allow"


#: Rule-policy amount threshold in INR (an assumption; see report/ASSUMPTIONS.md).
RULE_AMOUNT_THRESHOLD_INR = 10_000.0


def rule_policy(features: Mapping[str, Any], amount_threshold: float = RULE_AMOUNT_THRESHOLD_INR) -> str:
    """Baseline rule policy (abstract: "new payee AND amount > threshold").

    ``features`` keys used: ``webdriver_flag`` (bool), ``payee_new`` (bool), ``amount_inr`` (float).
      * block if the browser reports automation (navigator.webdriver);
      * step_up if the payee is new and the amount is above the threshold;
      * otherwise allow.
    """
    if features.get("webdriver_flag"):
        return "block"
    amount = float(features.get("amount_inr") or 0.0)
    if features.get("payee_new") and amount > amount_threshold:
        return "step_up"
    return "allow"


def rule_features(events: Iterable[Any]) -> dict[str, Any]:
    """Pull the three rule-policy inputs out of a session's events (``kya.schema.Event`` or dicts).

    ``webdriver_flag`` is true if any event reports it; ``amount_inr``/``payee_new`` come from the
    largest ``txn_initiate`` in the session.
    """
    out: dict[str, Any] = {"webdriver_flag": False, "payee_new": False, "amount_inr": 0.0}
    for ev in events:
        get = ev.get if isinstance(ev, Mapping) else (lambda k, e=ev: getattr(e, k, None))
        if get("webdriver_flag"):
            out["webdriver_flag"] = True
        if get("type") == "txn_initiate":
            amount = float(get("amount_inr") or 0.0)
            if amount >= out["amount_inr"]:
                out["amount_inr"] = amount
                out["payee_new"] = bool(get("payee_new"))
    return out


# --- trust score ------------------------------------------------------------------------------------------

#: Maximum share of the trust score that class uncertainty can remove.
UNCERTAINTY_WEIGHT = 0.2
#: Trust caps applied whenever the action is one of these, so the score never contradicts the action.
HARD_RULE_TRUST_CAP: dict[str, float] = {"block": 10.0, "hold": 40.0, "step_up": 70.0}
ACTION_TRUST_CAP = HARD_RULE_TRUST_CAP


def trust_score(
    p_fraud: float,
    class_confidence: float = 1.0,
    n_classes: int = 3,
    uncertainty_weight: float = UNCERTAINTY_WEIGHT,
    cap: float | None = None,
) -> float:
    """Agent Trust Score, 0-100, higher is safer.

        c     = (class_confidence - 1/n) / (1 - 1/n), clipped to [0, 1]   (0 = uniform guess, 1 = certain)
        trust = 100 * (1 - p_fraud) * (1 - uncertainty_weight * (1 - c))

    ``class_confidence`` is the top class probability from the stage-1 classifier. The mapping is
    non-increasing in ``p_fraud`` and non-decreasing in ``class_confidence``: uncertainty about what the
    client is can only lower trust, by at most ``uncertainty_weight`` (default 20%). ``cap`` (for example
    ``HARD_RULE_TRUST_CAP[action]`` after an override) is an upper bound. Rounded to 0.1.
    """
    p = _check_p(p_fraud)
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    if not 0.0 <= uncertainty_weight <= 1.0:
        raise ValueError("uncertainty_weight must be in [0, 1]")
    floor = 1.0 / n_classes
    c = min(max((float(class_confidence) - floor) / (1.0 - floor), 0.0), 1.0)
    score = 100.0 * (1.0 - p) * (1.0 - uncertainty_weight * (1.0 - c))
    if cap is not None:
        score = min(score, float(cap))
    return round(min(max(score, 0.0), 100.0), 1)
