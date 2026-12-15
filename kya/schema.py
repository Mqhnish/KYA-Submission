"""Event schema for KYA sessions and the POST /score output contract.

A session is a time-ordered list of Event objects that share one session_id and one account_id.
Every field is documented in docs/SCHEMA.md (with fields beyond the brief marked).

Privacy: events never carry typed text, key identities, page content or real identities. Only counts,
lengths, timings, coarse key classes and synthetic ids.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EVENT_TYPES = (
    "page_view",
    "click",
    "key",
    "input_change",
    "focus",
    "blur",
    "scroll",
    "paste",
    "api_call",
    "form_submit",
    "login",
    "logout",
    "txn_initiate",
    "txn_confirm",
    "mandate_present",
)
EventType = Literal[
    "page_view",
    "click",
    "key",
    "input_change",
    "focus",
    "blur",
    "scroll",
    "paste",
    "api_call",
    "form_submit",
    "login",
    "logout",
    "txn_initiate",
    "txn_confirm",
    "mandate_present",
]

AGENT_CLASSES = ("human", "scripted_bot", "llm_agent")
ACTIONS = ("allow", "step_up", "hold", "block")
MAX_SAFE_INTEGER = 2**53 - 1  # Browser JSON integers must round-trip exactly.
MAX_AMOUNT_INR = 1e10  # INR 1,000 crore: far above any single retail payment; larger values are input errors
AgentClass = Literal["human", "scripted_bot", "llm_agent"]
Action = Literal["allow", "step_up", "hold", "block"]


class Pointer(BaseModel):
    """Pointer position in CSS pixels, relative to the viewport."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    x: float
    y: float


class KeyTiming(BaseModel):
    """Totals for the keys pressed in one field, each release paired with its own press. No key identities."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    presses: int = Field(ge=1)
    hold_mean_ms: float = Field(ge=0)
    overlaps: int = Field(ge=0, description="presses that began while another key was held")

    @model_validator(mode="after")
    def _counts(self) -> "KeyTiming":
        if self.overlaps > self.presses:
            raise ValueError("overlaps cannot exceed presses")
        return self


class Event(BaseModel):
    """One interaction event. Unknown fields are rejected; put experiments in `meta`. Floats must be finite."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # required
    session_id: str = Field(min_length=1, max_length=128)
    account_id: str = Field(min_length=1, max_length=64)
    ts_ms: int = Field(ge=0, le=MAX_SAFE_INTEGER, description="Unix epoch time in milliseconds")
    type: EventType
    page: str = Field(min_length=1, max_length=64)
    target: str | None = Field(default=None, max_length=128)

    # keystroke / input (counts and timings only, never content)
    key_interval_ms: int | None = Field(default=None, ge=0, le=MAX_SAFE_INTEGER)
    key_phase: Literal["down", "up"] | None = None
    key_class: Literal["char", "backspace", "enter", "tab", "nav", "other"] | None = None
    value_len: int | None = Field(default=None, ge=0, le=MAX_SAFE_INTEGER)
    key_timing: KeyTiming | None = None  # opt-in logger totals; no feature reads them

    # transaction
    amount_inr: float | None = Field(default=None, ge=0, le=MAX_AMOUNT_INR, allow_inf_nan=False)
    payee_id: str | None = Field(default=None, max_length=64)
    payee_new: bool | None = None
    mcc: str | None = Field(default=None, pattern=r"^\d{4}$")
    txn_id: str | None = Field(default=None, max_length=64)

    # device / client
    user_agent: str | None = Field(default=None, max_length=512)
    client_hints: dict[str, Any] | None = None
    webdriver_flag: bool | None = None
    headless_hints: dict[str, Any] | None = None
    viewport: dict[str, int] | None = None
    pointer: Pointer | None = None
    trusted: bool | None = None
    source: Literal["client", "server"] | None = None

    # delegation
    mandate: str | None = Field(default=None, max_length=8192)
    agent_id: str | None = Field(default=None, max_length=128)

    # delivery (live path only; the generator does not set them and no feature reads them)
    event_id: str | None = Field(default=None, min_length=1, max_length=96,
                                 description="unique per event; a resent event keeps its id, so readers drop repeats")
    seq: int | None = Field(default=None, ge=0, le=MAX_SAFE_INTEGER, description="emitter's per-session counter; orders same-ms events")

    # escape hatch for experimental attributes; features must not rely on it without a schema change
    meta: dict[str, Any] | None = None

    @field_validator("meta", "client_hints", "headless_hints", mode="before")
    @classmethod
    def validate_nested_json(cls, value):
        # Pydantic's JSON serialization may turn non-finite floats into null.
        # Validate before coercion so a receipt describes exactly what was accepted.
        if value is not None:
            try:
                json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("expected finite, UTF-8 JSON values") from exc
        return value

    @field_validator("session_id", "account_id", "event_id", "page")
    @classmethod
    def reject_blank_identifier(cls, value):
        if value is not None and not value.strip():
            raise ValueError("expected a nonblank identifier")
        return value

    @field_validator("amount_inr", "ts_ms", "seq", "key_interval_ms", "value_len", mode="before")
    @classmethod
    def reject_boolean_number(cls, value):
        if isinstance(value, bool):
            raise ValueError("expected a number, received a boolean")
        return value

    @model_validator(mode="after")
    def _type_specific(self) -> "Event":
        if self.type == "txn_initiate" and (self.amount_inr is None or not (self.payee_id or "").strip()):
            raise ValueError("txn_initiate requires amount_inr and payee_id")
        if self.type == "mandate_present" and not self.mandate:
            raise ValueError("mandate_present requires mandate")
        if self.type != "key" and (self.key_phase is not None or self.key_class is not None):
            raise ValueError("key_phase/key_class are only allowed on key events")
        if self.key_timing is not None and self.type not in ("blur", "form_submit"):
            raise ValueError("key_timing is only allowed on blur and form_submit events")
        return self


class Session(BaseModel):
    """A time-ordered event list for one session of one account."""

    model_config = ConfigDict(extra="forbid")
    events: list[Event] = Field(min_length=1)

    @model_validator(mode="after")
    def _ordered_and_consistent(self) -> "Session":
        first = self.events[0]
        prev = -1
        for e in self.events:
            if e.session_id != first.session_id:
                raise ValueError("all events in a session must share session_id")
            if e.account_id != first.account_id:
                raise ValueError("all events in a session must share account_id")
            if e.ts_ms < prev:
                raise ValueError("events must be time-ordered (non-decreasing ts_ms)")
            prev = e.ts_ms
        return self

    @property
    def session_id(self) -> str:
        return self.events[0].session_id

    @property
    def account_id(self) -> str:
        return self.events[0].account_id


# Event types only the bank writes (mockbank/app.py). The browser's POST /events may not send them, and live readers
# drop any that are not marked source="server". So client telemetry cannot claim a login or a payment.
SERVER_EVENT_TYPES = frozenset({"api_call", "login", "logout", "txn_initiate", "txn_confirm", "mandate_present"})
# Fields only the bank sets. Client telemetry carrying any of them is refused.
BANK_ONLY_FIELDS = ("amount_inr", "payee_id", "payee_new", "mcc", "txn_id", "mandate", "agent_id")


def order_key(e: Event) -> tuple[int, int]:
    """Time order: ts_ms, then the emitter's seq (events without seq first, in their original order)."""
    return (e.ts_ms, -1 if e.seq is None else e.seq)


def sort_events(events: list[Event]) -> list[Event]:
    """Stable sort by ts_ms, then seq (client and server events are written to the log separately).

    Events without seq (all generated data) sort by ts_ms alone, in their original order."""
    return sorted(events, key=order_key)


def dedupe_events(events: list[Event]) -> list[Event]:
    """Drop repeats of an event_id, keeping the first. Events without an event_id are all kept."""
    seen: set[str] = set()
    out = []
    for e in events:
        if e.event_id is not None:
            if e.event_id in seen:
                continue
            seen.add(e.event_id)
        out.append(e)
    return out


def read_sessions(path: str) -> dict[str, Session]:
    """Read a JSONL event log (one event per line), group by session_id, sort by ts_ms, validate."""
    import json

    groups: dict[str, list[Event]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ev = Event.model_validate(json.loads(line))
                groups.setdefault(ev.session_id, []).append(ev)
    return {sid: Session(events=sort_events(dedupe_events(evs))) for sid, evs in groups.items()}


class Counterfactual(BaseModel):
    """Added (docs/SCHEMA.md): analyst-only what-if for one decision, holding the fraud estimate fixed."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    audience: Literal["analyst"] = "analyst"
    text: str = Field(min_length=1)
    allow_max_amount_inr: float | None = Field(default=None, ge=0)
    cost_only_max_amount_inr: float | None = Field(
        default=None, ge=0, description="set only when a valid mandate's limit is tighter than the cost threshold: "
                                        "the threshold on fraud cost alone; allow_max_amount_inr is then the mandate's")


ChosenBy = Literal["cost_optimal", "guard", "mandate_override", "accessible_friction"]


class MandateClause(BaseModel):
    """Added (docs/SCHEMA.md): one clause of the mandate and whether this session's payment met it."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    status: Literal["pass", "fail", "step_up", "pending"]
    codes: list[str] = Field(default_factory=list)


class MandateCheck(BaseModel):
    """Added (docs/SCHEMA.md): the mandate as a list of clauses, marked from the reason codes the policy saw.
    Display only; null when the session neither declared an agent nor sent a mandate."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["missing", "unverified", "verified", "valid", "violated"]
    profile: Literal["CIRCLE", "AUTOPAY", "RESERVE_PAY"] | None = None
    profile_name: str | None = None
    mandate_id: str | None = None
    clauses: list[MandateClause] = Field(default_factory=list)


class ScoreResponse(BaseModel):
    """Output contract of POST /score (brief section 'Input and Output Specification')."""

    model_config = ConfigDict(extra="forbid")
    agent_class: AgentClass
    trust_score: float = Field(ge=0, le=100, description="0-100, higher is safer")
    action: Action
    reasons: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1, description="ranked, most important first, plain language"
    )
    latency_ms: float = Field(ge=0)
    # added field (docs/SCHEMA.md): the decision goes to the human-review queue (every hold; a block unless a bad
    # mandate signature forced it)
    review_queue: bool = Field(default=False, description="added: routed to the human-review queue")
    # added fields (docs/SCHEMA.md, "Decision receipts"); all optional, so a client of the brief's five fields can
    # ignore them
    expected_costs_inr: dict[Action, Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = Field(
        default=None, description="added: expected cost in INR of each action under the cost matrix")
    chosen_by: ChosenBy | None = Field(default=None, description="added: what set the final action")
    analyst_counterfactual: Counterfactual | None = Field(
        default=None, description="added: what-if meant for the bank's analysts, not the customer's app")
    receipt_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$",
                                   description="added: hash of this decision's entry in the signed receipt log")
    class_confidence: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False,
        description="added: calibrated probability of agent_class (stage 1), for display")
    mandate_check: MandateCheck | None = Field(
        default=None, description="added: the mandate's clauses marked pass / fail / step_up / pending (display only)")
