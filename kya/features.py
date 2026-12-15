"""Incremental per-session features for KYA.

    st = SessionState(mandate_key=issuer_verify_key, registry=registry, history=account_history,
                      ledger=mandate_ledger)
    for ev in events:            # Event objects or plain dicts in the kya.schema format
        st.update(ev)            # O(1) per event
    x = st.features()            # dict name -> float, keys in feature_names() order
    st.reason_codes()            # deterministic mandate / provenance codes seen so far
    st.reason_details()          # code -> plain-language sentence quoting the numbers (mandate codes only)

Every feature is engineered from counts, timings, lengths, coarse key classes, pointer coordinates and client
attributes. Nothing reads typed text or page content.

Conventions:
- MISSING (-1.0) marks "not observed yet" for features that are otherwise >= 0 (described in each feature's text).
  Signed features (burstiness, amount z-score) use 0.0 when undefined.
- Events may arrive out of order or with missing optional fields. A negative interval is dropped from timing
  statistics (and counted in `out_of_order`); sequence features use arrival order. Callers that can sort by ts_ms
  should (kya.schema.sort_events).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from kya import mandate as mandate_mod
from kya.registry import REASON_TEXT as REGISTRY_TEXT

MISSING = -1.0

# Tunable constants (assumptions, not measured; see report/ASSUMPTIONS.md).
FANO_BIN_MS = 1000          # window for the event-count Fano factor
LONG_PAUSE_MS = 1500        # a "long pause" between consecutive events
BURST_GAP_MS = 50           # an interval this short is part of a burst
BURST_LEN = 3               # this many consecutive burst intervals after a long pause count as one pause-then-burst
MAX_FLIGHT_MS = 2000        # keydown-to-keydown intervals above this are field changes, not typing
MAX_HOLD_MS = 1000          # keyup intervals above this are ignored
PASTE_WINDOW_MS = 1000      # an input_change this soon after a paste on the same field is the paste, not a fill
MIN_HISTORY_STD = 0.25      # floor on the std of log amounts in the account history
NEAR_CAP_FRACTION = 0.9     # a mandate payment at or above this share of max_amount_inr is "near the cap"
VELOCITY_HORIZON_MS = 86_400_000  # trailing horizon of mandate_window_velocity (capped at the window length)

# Which payments count toward a mandate's per-session limits (max_total_inr, max_txn_count), remediation F06.
#   "session"  every mandate payment in the session, whichever token it came under (the original behaviour)
#   "mandate"  only earlier payments under the same mandate. A token's mandate is its signed mandate_id; a payload
#              without a usable mandate_id is its own mandate, keyed by a hash of the token. Two tokens with the same
#              mandate_id share one allowance, each checked against its own signed scopes. The default since the
#              8 Dec integration decision (report/ASSUMPTIONS.md); it changes no train/val feature row.
# Rolling-window and merchant-block limits are keyed by mandate_id in both settings.
MANDATE_COUNTER_SCOPES = ("session", "mandate")
MANDATE_COUNTER_SCOPE = "mandate"

UI_TYPES = frozenset({"page_view", "click", "key", "input_change", "focus", "blur", "scroll", "paste", "form_submit"})
EDIT_TYPES = frozenset({"key", "input_change", "paste"})
ACTION_TYPES = frozenset({"click", "key", "focus", "input_change", "paste", "scroll"})
NON_BROWSING_PAGES = frozenset({"login", "transfer", "pay", "confirm", "api"})

SCRIPT_UA = re.compile(
    r"python-requests|python-urllib|aiohttp|httpx|curl/|wget/|go-http-client|node-fetch|axios/|okhttp|"
    r"java/|libwww-perl|postmanruntime|insomnia|scrapy|httpclient", re.I)

# (name, description). The order here is the stable feature order. Descriptions are plain language and are
# meant for reason strings ("<description> was unusually high").
FEATURES: tuple[tuple[str, str], ...] = (
    # timing
    ("n_events", "number of events in the session so far"),
    ("duration_s", "session length in seconds from first to last event"),
    ("iat_log_mean", "average of log(1 + gap between events in ms)"),
    ("iat_log_std", "spread of log(1 + gap between events in ms)"),
    ("iat_cv", "variability of the gaps between events (std / mean; -1 if fewer than 2 gaps)"),
    ("burstiness", "burstiness of event timing (-1 perfectly regular, 0 random, near 1 bursty; 0 if undefined)"),
    ("fano_factor", "variance-to-mean ratio of events per second (-1 if under 2 seconds of events)"),
    ("longest_pause_ratio", "longest gap between events as a share of the session length (-1 if undefined)"),
    ("pause_then_burst_count", "times a long pause was followed straight away by a rapid burst of actions"),
    ("key_flight_mean_ms", "average time between key presses in ms (-1 if no typing)"),
    ("key_flight_cv", "variability of the time between key presses (std / mean; -1 if under 2 intervals)"),
    ("key_hold_mean_ms", "average time a key was held down in ms (-1 if no key releases)"),
    ("key_hold_cv", "variability of how long keys were held (std / mean; -1 if under 2 releases)"),
    ("think_time_before_submit_ms", "average pause between the last edit and submitting a form in ms (-1 if no submit)"),
    # input style
    ("keystrokes_per_field", "typed characters per filled form field (-1 if no field was filled)"),
    ("paste_ratio", "share of filled fields that received a paste (-1 if no field was filled)"),
    ("whole_field_fill_ratio", "share of filled fields whose value appeared in one go without typing or paste (-1 if none)"),
    ("correction_rate", "share of key presses that were backspace or delete (-1 if no typing)"),
    ("input_without_keys_ratio", "share of field changes that had no key press before them (-1 if no field changes)"),
    # navigation
    ("page_views", "number of page views"),
    ("distinct_pages", "number of different pages viewed"),
    ("revisit_ratio", "share of page views that returned to an already-visited page (-1 if no page views)"),
    ("path_entropy", "entropy in bits of the page-to-page transitions (0 for a single fixed path)"),
    ("page_views_before_txn", "page views before the first transaction (-1 if no transaction yet)"),
    ("direct_to_txn", "1 if the first transaction came without visiting any page other than login and payment pages (-1 if no transaction)"),
    ("api_calls", "number of bank API calls"),
    ("api_calls_without_page_view", "API calls made from a page the session never loaded in a browser"),
    ("api_to_ui_ratio", "bank API calls per browser interface event"),
    ("dom_to_action_ms", "average time from a page loading to the first interaction on it in ms (-1 if none)"),
    # pointer
    ("clicks", "number of clicks"),
    ("pointer_moves", "number of times the pointer position changed between pointer events"),
    ("pointer_straightness", "how straight the pointer path was (1 = perfectly straight; -1 if under 3 positions)"),
    ("zero_pointer_clicks", "clicks with no pointer position or at screen position (0, 0)"),
    ("zero_pointer_click_ratio", "share of clicks with no pointer position or at (0, 0) (-1 if no clicks)"),
    # client consistency
    ("webdriver_flag", "1 if the browser reported it is controlled by automation (navigator.webdriver)"),
    ("headless_hints", "number of headless-browser signs seen (no plugins, no languages, zero window, HeadlessChrome, missing chrome object)"),
    ("ua_hints_mismatch", "1 if the user-agent string disagrees with the browser's client hints"),
    ("ua_client_server_mismatch", "1 if the browser's user agent differs from the one sent to the bank's API"),
    ("script_user_agent", "1 if API calls came from an HTTP library rather than a browser"),
    ("distinct_user_agents", "number of different user-agent strings in the session"),
    ("viewport_anomaly", "1 if the window size was zero or larger than the screen"),
    ("untrusted_event_ratio", "share of interface events that were synthesised by a script rather than the user (-1 if unknown)"),
    # transaction semantics
    ("txn_count", "number of transactions started"),
    ("txn_amount_max_log", "log(1 + largest transaction amount in INR)"),
    ("new_payee_txns", "transactions to a payee the account never paid before"),
    ("distinct_payees", "number of different payees paid in the session"),
    ("time_to_first_txn_s", "seconds from session start to the first transaction (-1 if no transaction)"),
    ("confirm_lag_ms", "average time from starting a transaction to confirming it in ms (-1 if none confirmed)"),
    ("has_history", "1 if the account's past transaction history was available"),
    ("amount_z_max", "how far the largest amount is above this account's usual amounts (z-score; 0 without history)"),
    ("novel_mcc_txns", "merchant payments in a category this account never used before (0 without history)"),
    # mandate and agent
    ("mandate_present", "1 if the agent attached a mandate"),
    ("mandate_valid", "1 if the mandate verified and every transaction was inside its validity window and account"),
    ("mandate_scope_violations", "number of mandate limits broken by transactions (amount, payee, category, action, count)"),
    ("agent_declared", "1 if the session declared an agent identity"),
    ("agent_provenance_issues", "number of agent registry problems (unknown, revoked, unapproved operator, wrong key; -1 if not checked)"),
    ("agent_reputation", "the declared agent's reputation from past outcomes, 0 to 1 (-1 if no agent declared)"),
    # mandate use (defined in report/DEV-SELECTION.md before the mandate-gaming attack was generated)
    ("mandate_cap_utilisation", "largest share of a mandate money cap (rolling window, merchant block or session "
                                "total) used up including the payment (-1 if no capped mandate payment)"),
    ("mandate_near_cap_share", "share of mandate payments at 90% or more of the per-payment limit (-1 if no "
                               "per-payment limit)"),
    ("mandate_window_velocity", "rupees debited under the mandate in the trailing day relative to the even pace of "
                                "its rolling-window cap (-1 if no window cap)"),
    ("mandate_expiry_left_frac", "share of the mandate's validity left at the last mandate payment, 0 to 1 (-1 if "
                                 "no mandate payment)"),
    ("mandate_first_payee_txns", "mandate payments to an allow-listed payee the account has never paid before"),
)
FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _ in FEATURES)

# Development candidates, off by default: SessionState(behaviour=True) computes them and feature_names(behaviour=True)
# appends them after FEATURES, so saved models keep their column order. Definitions and the rejection rule are in
# report/DEV-SELECTION.md ("Session behaviour features").
BEHAVIOUR_FEATURES: tuple[tuple[str, str], ...] = (
    ("field_refill_rate", "times a field was emptied and filled again, per filled form field (-1 if no field was "
                          "filled)"),
    ("correction_submit_gap", "average wait from the last correction to submitting a form, relative to the session's "
                              "usual gap between events (-1 if no form was submitted after a correction)"),
    ("repeated_action_share", "share of three-step action patterns that had already happened in the session (-1 if "
                              "under three steps)"),
)
BEHAVIOUR_NAMES: tuple[str, ...] = tuple(n for n, _ in BEHAVIOUR_FEATURES)
PAGE_CATEGORY = {"login": "login", "transfer": "payment", "pay": "payment", "payee": "payment", "confirm": "confirm",
                 "api": "api"}  # every other page is "other"
FEATURE_DESCRIPTIONS: dict[str, str] = dict(FEATURES + BEHAVIOUR_FEATURES)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "timing": FEATURE_NAMES[0:14],
    "input": FEATURE_NAMES[14:19],
    "navigation": FEATURE_NAMES[19:29],
    "pointer": FEATURE_NAMES[29:34],
    "client": FEATURE_NAMES[34:42],
    "transaction": FEATURE_NAMES[42:51],
    "mandate": FEATURE_NAMES[51:62],
}


def feature_names(behaviour: bool = False) -> list[str]:
    """Stable feature order (the column order for models). ``behaviour`` appends the development candidates."""
    return list(FEATURE_NAMES + BEHAVIOUR_NAMES if behaviour else FEATURE_NAMES)


def describe(name: str) -> str:
    """Plain-language description of a feature."""
    return FEATURE_DESCRIPTIONS[name]


@dataclass(frozen=True)
class AccountHistory:
    """The principal's past behaviour (placeholder until the generator produces 90-day histories)."""

    mean_log_amount: float = 0.0
    std_log_amount: float = 1.0
    known_payees: frozenset = field(default_factory=frozenset)
    known_mccs: frozenset = field(default_factory=frozenset)
    paid_payees: frozenset = field(default_factory=frozenset)  # payees with a completed payment (subset of known)

    @classmethod
    def from_transactions(cls, amounts: Iterable[float], payees: Iterable[str] = (),
                          mccs: Iterable[str] = (), paid_payees: Iterable[str] | None = None) -> "AccountHistory":
        logs = [math.log1p(max(0.0, float(a))) for a in amounts]
        if logs:
            m = sum(logs) / len(logs)
            s = math.sqrt(sum((x - m) ** 2 for x in logs) / len(logs))
        else:
            m, s = 0.0, 1.0
        payees = frozenset(payees)
        return cls(m, s, payees, frozenset(mccs), payees if paid_payees is None else frozenset(paid_payees))


@dataclass(frozen=True)
class MandateLedger:
    """The bank's record for one account: debits already executed under each mandate before this session, and
    revoked mandates. Comes from the bank's books (data/history.json, key `mandates`), never from the agent.

    debits:  mandate_id -> ((ts_ms, amount_inr, payee_id), ...) in time order
    revoked: mandate_id -> ts_ms of revocation
    """

    debits: Mapping[str, tuple] = field(default_factory=dict)
    revoked: Mapping[str, int] = field(default_factory=dict)
    paid_payees: frozenset = field(default_factory=frozenset)

    @classmethod
    def from_records(cls, mandates: Mapping[str, Mapping[str, Any]] | None) -> "MandateLedger":
        """From {mandate_id: {"debits": [{"ts_ms", "amount_inr", "payee_id"}, ...], "revoked_ms": int | None}}."""
        debits, revoked, payees = {}, {}, set()
        for mid, rec in (mandates or {}).items():
            rows = sorted((int(d["ts_ms"]), float(d.get("amount_inr") or 0.0), d.get("payee_id"))
                          for d in rec.get("debits") or ())
            debits[str(mid)] = tuple(rows)
            payees.update(r[2] for r in rows if r[2])
            if rec.get("revoked_ms") is not None:
                revoked[str(mid)] = int(rec["revoked_ms"])
        return cls(debits, revoked, frozenset(payees))

    def total(self, mandate_id: str | None) -> float:
        return sum(r[1] for r in self.debits.get(mandate_id or "", ()))

    def window(self, mandate_id: str | None, now_ms: int, length_ms: int) -> tuple[float, int]:
        """(rupees, count) of ledger debits under the mandate with now - length < ts <= now."""
        rows = [r for r in self.debits.get(mandate_id or "", ()) if now_ms - length_ms < r[0] <= now_ms]
        return sum(r[1] for r in rows), len(rows)


class _Stat:
    """Welford running mean / variance."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def add_zeros(self, k: int) -> None:
        """Add k zeros at once (Chan's parallel merge), O(1)."""
        if k <= 0:
            return
        n = self.n + k
        d = -self.mean
        self.m2 += d * d * self.n * k / n
        self.mean += d * k / n
        self.n = n

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.n) if self.n else 0.0

    def cv(self, min_n: int = 2) -> float:
        if self.n < min_n or self.mean <= 0:
            return MISSING
        return self.std / self.mean


def _platform_of_ua(ua: str) -> str | None:
    if "Android" in ua:
        return "android"
    if "iPhone" in ua or "iPad" in ua:
        return "ios"
    if "CrOS" in ua:
        return "chromeos"
    if "Windows" in ua:
        return "windows"
    if "Macintosh" in ua or "Mac OS X" in ua:
        return "macos"
    if "Linux" in ua or "X11" in ua:
        return "linux"
    return None


def ua_hints_mismatch(ua: str | None, hints: Mapping[str, Any] | None) -> bool:
    """True if a user-agent string and client hints (navigator.userAgentData or sec-ch-ua* headers) disagree."""
    if not ua or not hints:
        return False
    brands = hints.get("brands", hints.get("sec-ch-ua", ""))
    brands = " ".join(map(str, brands)) if isinstance(brands, (list, tuple)) else str(brands or "")
    chromium_ua = "Chrome/" in ua or "Chromium/" in ua or "Edg/" in ua
    if brands and not chromium_ua:
        return True  # only Chromium browsers send UA client hints
    if brands and chromium_ua and "chrom" not in brands.lower() and "edge" not in brands.lower():
        return True
    plat = hints.get("platform", hints.get("sec-ch-ua-platform"))
    if plat:
        p = str(plat).strip('"').lower().replace(" ", "")
        u = _platform_of_ua(ua)
        if u and p and p != u:
            return True
    mob = hints.get("mobile", hints.get("sec-ch-ua-mobile"))
    if mob is not None:
        m = mob if isinstance(mob, bool) else str(mob).strip() == "?1"
        if m != ("Mobile" in ua):
            return True
    return False


def _headless_count(ua: str | None, hh: Mapping[str, Any] | None) -> int:
    n = 1 if ua and "Headless" in ua else 0
    if hh:
        if hh.get("plugins") == 0:
            n += 1
        if hh.get("languages") == 0:
            n += 1
        if hh.get("outer_zero") is True:
            n += 1
        if ua and "Chrome/" in ua and hh.get("has_chrome_obj") is False:
            n += 1
    return n


def _xy(p: Any) -> tuple[float, float] | None:
    if p is None:
        return None
    if isinstance(p, Mapping):
        x, y = p.get("x"), p.get("y")
    else:
        x, y = getattr(p, "x", None), getattr(p, "y", None)
    if x is None or y is None:
        return None
    try:
        return float(x), float(y)
    except (TypeError, ValueError):
        return None


def mandate_ref(payload: Mapping, token: str) -> str:
    """Counter key of a verified mandate: its signed mandate_id, or a hash of the token when the payload carries no
    usable mandate_id (a non-empty string), so such a token counts only its own payments."""
    mid = payload.get("mandate_id")
    if isinstance(mid, str) and mid:
        return mid
    return "token:" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _mandate_headroom(scopes: Mapping, lim: Mapping, mcc: str | None, amt: float, prior_total: float,
                      window_prior: float, block_used: float) -> tuple[float, float, str] | None:
    """The tightest mandate limit on one payment, given what was already spent: (amount, headroom, label)."""
    caps: list[tuple[float, str]] = []
    if scopes.get("max_amount_inr") is not None:
        caps.append((float(scopes["max_amount_inr"]), "the mandate's per-payment cap"))
    if scopes.get("max_total_inr") is not None:
        caps.append((float(scopes["max_total_inr"]) - prior_total, "what is left of the mandate's per-session limit"))
    if lim.get("window_ms") and lim.get("window_max_inr") is not None:
        caps.append((float(lim["window_max_inr"]) - window_prior, "what is left of the mandate's rolling cap"))
    if lim.get("block_amount_inr") is not None:
        caps.append((float(lim["block_amount_inr"]) - block_used, "what is left of the merchant block"))
    thr = mandate_mod.afa_threshold(lim, mcc)
    if thr is not None:
        caps.append((thr, "the mandate's no-AFA threshold"))
    if not caps:
        return None
    head, label = min(caps, key=lambda c: c[0])
    return (float(amt), max(0.0, head), label)


class _Behaviour:
    """Running state of BEHAVIOUR_FEATURES. Keeps field names and page categories in memory, never contents."""

    def __init__(self):
        self.lengths: dict[tuple[str, str], int] = {}
        self.filled: set[tuple[str, str]] = set()
        self.cleared: set[tuple[str, str]] = set()
        self.refills = 0
        self.corrected_ts: int | None = None
        self.submit_gap = _Stat()
        self.steps: tuple = ()  # the last three (type, page category) steps, runs of one step merged
        self.seen: set[tuple] = set()
        self.windows = 0
        self.repeats = 0

    def update(self, typ: str | None, d: Mapping, ts: int, typical_gap_ms: float) -> None:
        page = d.get("page") or "?"
        if typ == "input_change" and d.get("value_len") is not None:
            name, length = (page, d.get("target") or "?"), d["value_len"]
            before = self.lengths.get(name, 0)
            self.lengths[name] = length
            if length < before:
                self.corrected_ts = ts
                if length == 0:
                    self.cleared.add(name)
            if length > 0:
                self.filled.add(name)
                if name in self.cleared:
                    self.cleared.discard(name)
                    self.refills += 1
        elif typ == "key" and d.get("key_class") == "backspace" and (d.get("key_phase") or "down") == "down":
            self.corrected_ts = ts
        elif typ == "form_submit" and self.corrected_ts is not None:
            self.submit_gap.add((1 + max(0, ts - self.corrected_ts)) / typical_gap_ms)
            self.corrected_ts = None

        step = (typ, PAGE_CATEGORY.get(page, "other"))
        if self.steps and self.steps[-1] == step:
            return
        self.steps = (self.steps + (step,))[-3:]
        if len(self.steps) == 3:
            self.windows += 1
            if self.steps in self.seen:
                self.repeats += 1
            self.seen.add(self.steps)

    def features(self) -> dict[str, float]:
        return {"field_refill_rate": self.refills / len(self.filled) if self.filled else MISSING,
                "correction_submit_gap": self.submit_gap.mean if self.submit_gap.n else MISSING,
                "repeated_action_share": self.repeats / self.windows if self.windows else MISSING}


class SessionState:
    """Running feature state for one session. update() is O(1); features() is O(number of features)."""

    def __init__(self, *, mandate_key: Any = None, registry: Any = None, history: AccountHistory | None = None,
                 ledger: MandateLedger | None = None, counter_scope: str | None = None,
                 behaviour: bool = False):
        self.behaviour = _Behaviour() if behaviour else None  # development candidates, see BEHAVIOUR_FEATURES
        self.counter_scope = MANDATE_COUNTER_SCOPE if counter_scope is None else counter_scope
        if self.counter_scope not in MANDATE_COUNTER_SCOPES:
            raise ValueError(f"counter_scope must be one of {MANDATE_COUNTER_SCOPES}, not {self.counter_scope!r}")
        self.mandate_key = mandate_key  # trusted mandate issuer public key (VerifyKey / bytes / base64url)
        self.registry = registry        # kya.registry.AgentRegistry or None
        self.history = history
        self.ledger = ledger            # MandateLedger (bank record of earlier debits and revocations) or None
        self.out_of_order = 0

        # timing
        self.n = 0
        self.first_ts: int | None = None
        self.last_ts: int | None = None
        self.iat = _Stat()
        self.iat_log = _Stat()
        self.max_iat = 0
        self.bins = _Stat()
        self.cur_bin: int | None = None
        self.cur_bin_count = 0
        self.pause_armed = False
        self.burst_run = 0
        self.pause_bursts = 0
        self.flight = _Stat()
        self.hold = _Stat()
        self.last_keydown: dict[str, int] = {}  # page -> ts of last keydown
        self.last_edit_ts: int | None = None
        self.think = _Stat()

        # input style
        self.n_keydown = 0
        self.n_char = 0
        self.n_backspace = 0
        self.field_len: dict[str, int] = {}
        self.filled: set[str] = set()
        self.pasted: set[str] = set()
        self.whole_fill: set[str] = set()
        self.last_paste: tuple[str | None, int] = (None, -10**12)
        self.n_input_change = 0
        self.n_input_no_key = 0
        self.keyed_since_input: set[str] = set()  # targets with a keydown since their last input_change

        # navigation
        self.page_views = 0
        self.pages: set[str] = set()
        self.revisits = 0
        self.last_page: str | None = None
        self.trans_counts: dict[tuple[str, str], int] = {}
        self.trans_n = 0
        self.trans_clogc = 0.0
        self.pv_before_txn = MISSING
        self.direct_to_txn = MISSING
        self.api_calls = 0
        self.api_no_pv = 0
        self.ui_events = 0
        self.pv_ts: int | None = None
        self.awaiting_action = False
        self.dom_action = _Stat()

        # pointer
        self.clicks = 0
        self.zero_clicks = 0
        self.pointer_moves = 0
        self.pointer_points = 0
        self.first_pt: tuple[float, float] | None = None
        self.last_pt: tuple[float, float] | None = None
        self.path_len = 0.0

        # client
        self.webdriver = 0.0
        self.headless = 0
        self.ua_mismatch = 0.0
        self.client_uas: set[str] = set()
        self.server_uas: set[str] = set()
        self.script_ua = 0.0
        self.viewport_anomaly = 0.0
        self.trusted_known = 0
        self.untrusted = 0

        # transactions
        self.txn_count = 0
        # Bank context for optional risk models. Never infer familiarity from an absent flag.
        self.bank_login = None
        self.paid_transfer = False
        self.bare_transfer = False
        self.amount_max = 0.0
        self.new_payee_txns = 0
        self.payees: set[str] = set()
        self.first_txn_ts: int | None = None
        self.pending: dict[str, int] = {}
        self.confirm_lag = _Stat()
        self.amount_z_max = 0.0
        self.novel_mcc = 0

        # mandate / agent
        self._verified: dict[str, tuple[dict | None, str | None]] = {}
        self.mandate_seen = False
        self.payload: dict | None = None
        self.mandate_error: str | None = None
        self.mandate_txns = 0           # every mandate payment checked in the session
        self.mandate_total = 0.0
        self.mandate_ref: str | None = None  # counter key of the current valid token (see MANDATE_COUNTER_SCOPE)
        self.m_txns: dict[str, int] = {}     # counter key -> payments checked under that mandate
        self.m_totals: dict[str, float] = {}
        self.code_sources: dict[str, list[str]] = {}  # SCOPE_/MANDATE_ code -> counter keys of the mandates raising it
        self.scope_violations = 0
        self.mandate_codes: set[str] = set()
        self.mandate_details: dict[str, str] = {}
        self.m_debits: dict[str, list[tuple[int, float, str | None]]] = {}  # this session's mandate payments
        self.m_paid: set[str] = set()
        self.cap_util = MISSING
        self.n_capped = 0
        self.n_near_cap = 0
        self.velocity = MISSING
        self.expiry_left = MISSING
        self.first_payee_txns = 0
        # (amount, headroom, label) of the last payment checked under the mandate: the largest amount that payment
        # could have had without breaking a mandate limit. Display only (analyst counterfactual); not a feature.
        self.mandate_headroom: tuple[float, float, str] | None = None
        self.agent_ids: set[str] = set()
        self.agent_codes: set[str] = set()
        self._checked_agents: set[tuple[str, str | None]] = set()

        self._dispatch = {
            "key": self._on_key,
            "input_change": self._on_input,
            "paste": self._on_paste,
            "form_submit": self._on_submit,
            "page_view": self._on_page_view,
            "api_call": self._on_api,
            "click": self._on_click,
            "txn_initiate": self._on_txn,
            "txn_confirm": self._on_confirm,
            "mandate_present": self._on_mandate,
        }

    # ------------------------------------------------------------------ update
    def update(self, event: Any) -> None:
        """Fold one event (an Event or a dict in the schema format) into the state."""
        d = event if isinstance(event, Mapping) else getattr(event, "__dict__", None)
        if not d:
            return
        typ = d.get("type")
        ts = d.get("ts_ms")
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            ts = self.last_ts if self.last_ts is not None else 0
        ts = int(ts)
        self._timing(ts)
        if typ in ("login", "logout") and d.get("source") == "server":
            self.bank_login = d.get("account_id") if typ == "login" else None

        if typ in UI_TYPES:
            self.ui_events += 1
            tr = d.get("trusted")
            if tr is not None:
                self.trusted_known += 1
                if tr is False:
                    self.untrusted += 1
            if self.awaiting_action and typ in ACTION_TYPES and self.pv_ts is not None:
                self.dom_action.add(max(0, ts - self.pv_ts))
                self.awaiting_action = False
        if typ in EDIT_TYPES and not (typ == "key" and d.get("key_class") == "enter"):
            self.last_edit_ts = ts

        p = _xy(d.get("pointer"))
        if p is not None:
            self._pointer(p)

        agent = d.get("agent_id")
        if agent:
            self._agent(agent, None)

        ua = d.get("user_agent")
        if ua and d.get("source") == "server" and ua not in self.server_uas:
            self.server_uas.add(ua)
            if SCRIPT_UA.search(ua):
                self.script_ua = 1.0
            if ua_hints_mismatch(ua, d.get("client_hints")):
                self.ua_mismatch = 1.0

        handler = self._dispatch.get(typ)
        if handler is not None:
            handler(d, ts)
        if self.behaviour is not None:
            self.behaviour.update(typ, d, ts, math.exp(self.iat_log.mean))

    def _timing(self, ts: int) -> None:
        self.n += 1
        if self.first_ts is None:
            self.first_ts = self.last_ts = ts
            self.cur_bin = ts // FANO_BIN_MS
            self.cur_bin_count = 1
            return
        gap = ts - self.last_ts
        if gap < 0:
            self.out_of_order += 1
            self.cur_bin_count += 1
            if ts < self.first_ts:
                self.first_ts = ts
            return
        self.last_ts = ts
        self.iat.add(gap)
        self.iat_log.add(math.log1p(gap))
        if gap > self.max_iat:
            self.max_iat = gap
        b = ts // FANO_BIN_MS
        if b == self.cur_bin:
            self.cur_bin_count += 1
        else:
            self.bins.add(self.cur_bin_count)
            self.bins.add_zeros(b - self.cur_bin - 1)
            self.cur_bin = b
            self.cur_bin_count = 1
        if gap >= LONG_PAUSE_MS:
            self.pause_armed, self.burst_run = True, 0
        elif self.pause_armed:
            if gap <= BURST_GAP_MS:
                self.burst_run += 1
                if self.burst_run >= BURST_LEN:
                    self.pause_bursts += 1
                    self.pause_armed = False
            else:
                self.pause_armed = False

    def _on_key(self, d: Mapping, ts: int) -> None:
        phase = d.get("key_phase") or "down"
        iv = d.get("key_interval_ms")
        page = d.get("page") or ""
        if phase == "down":
            self.n_keydown += 1
            kc = d.get("key_class")
            if kc == "backspace":
                self.n_backspace += 1
            elif kc == "char" or kc is None:
                self.n_char += 1
            if iv is None and page in self.last_keydown:
                iv = ts - self.last_keydown[page]
            if iv is not None and 0 <= iv <= MAX_FLIGHT_MS:
                self.flight.add(float(iv))
            self.last_keydown[page] = ts
            tgt = d.get("target")
            if tgt:
                self.keyed_since_input.add(tgt)
        else:
            if iv is None and page in self.last_keydown:
                iv = ts - self.last_keydown[page]
            if iv is not None and 0 <= iv <= MAX_HOLD_MS:
                self.hold.add(float(iv))

    def _on_input(self, d: Mapping, ts: int) -> None:
        self.n_input_change += 1
        tgt = d.get("target") or "?"
        if tgt in self.keyed_since_input:
            self.keyed_since_input.discard(tgt)
        else:
            self.n_input_no_key += 1
        vl = d.get("value_len")
        if vl is None:
            return
        prev = self.field_len.get(tgt, 0)
        self.field_len[tgt] = vl
        if vl > 0:
            self.filled.add(tgt)
        just_pasted = self.last_paste[0] == tgt and ts - self.last_paste[1] <= PASTE_WINDOW_MS
        if vl - prev >= 2 and not just_pasted:
            self.whole_fill.add(tgt)

    def _on_paste(self, d: Mapping, ts: int) -> None:
        tgt = d.get("target") or "?"
        self.pasted.add(tgt)
        self.last_paste = (tgt, ts)

    def _on_submit(self, d: Mapping, ts: int) -> None:
        if self.last_edit_ts is not None:
            self.think.add(max(0, ts - self.last_edit_ts))

    def _on_page_view(self, d: Mapping, ts: int) -> None:
        page = d.get("page") or "?"
        self.page_views += 1
        if page in self.pages:
            self.revisits += 1
        else:
            self.pages.add(page)
        if self.last_page is not None:
            key = (self.last_page, page)
            c = self.trans_counts.get(key, 0)
            self.trans_counts[key] = c + 1
            self.trans_clogc += (c + 1) * math.log(c + 1) - (c * math.log(c) if c else 0.0)
            self.trans_n += 1
        self.last_page = page
        self.pv_ts = ts
        self.awaiting_action = True

        ua = d.get("user_agent")
        if ua:
            self.client_uas.add(ua)
        if d.get("webdriver_flag") is True:
            self.webdriver = 1.0
        h = _headless_count(ua, d.get("headless_hints"))
        if h > self.headless:
            self.headless = h
        if ua_hints_mismatch(ua, d.get("client_hints")):
            self.ua_mismatch = 1.0
        vp = d.get("viewport")
        if isinstance(vp, Mapping):
            w, h_ = vp.get("w"), vp.get("h")
            sw, sh = vp.get("screen_w"), vp.get("screen_h")
            if (w is not None and w <= 0) or (h_ is not None and h_ <= 0) or \
                    (w and sw and w > sw) or (h_ and sh and h_ > sh):
                self.viewport_anomaly = 1.0

    def _on_api(self, d: Mapping, ts: int) -> None:
        self.api_calls += 1
        if (d.get("page") or "api") not in self.pages:
            self.api_no_pv += 1
        if self.payload is not None and mandate_mod.action_of(d) == "add_payee":
            codes = mandate_mod.check_scope(self.payload, d)
            self._add_mandate_codes(codes, self.mandate_ref)

    def _on_click(self, d: Mapping, ts: int) -> None:
        self.clicks += 1
        p = _xy(d.get("pointer"))
        if p is None or (p[0] == 0.0 and p[1] == 0.0):
            self.zero_clicks += 1

    def _pointer(self, p: tuple[float, float]) -> None:
        self.pointer_points += 1
        if self.first_pt is None:
            self.first_pt = p
        elif p != self.last_pt:
            self.pointer_moves += 1
            self.path_len += math.hypot(p[0] - self.last_pt[0], p[1] - self.last_pt[1])
        self.last_pt = p

    def _on_txn(self, d: Mapping, ts: int) -> None:
        self.txn_count += 1
        payee = d.get("payee_id")
        known = self.history is not None and payee in getattr(self.history, "paid_payees", ())
        prior_payment = bool(
            self.txn_count == 1 and d.get("source") == "server" and d.get("payee_new") is False
            and payee and d.get("account_id") and d.get("txn_id") and not d.get("mcc")
            and (d.get("target") == "transfer" or (not d.get("target") and d.get("page") == "transfer"))
        )
        self.paid_transfer = prior_payment and (known or (self.history is None and self.bank_login == d["account_id"]))
        self.bare_transfer = prior_payment and self.history is None and self.n == 1
        amt = d.get("amount_inr")
        amt = float(amt) if isinstance(amt, (int, float)) and amt >= 0 else 0.0
        if amt > self.amount_max:
            self.amount_max = amt
        if d.get("payee_new") is True:
            self.new_payee_txns += 1
        if payee:
            self.payees.add(payee)
        if self.first_txn_ts is None:
            self.first_txn_ts = ts
            self.pv_before_txn = float(self.page_views)
            self.direct_to_txn = 0.0 if self.pages - NON_BROWSING_PAGES else 1.0
        tid = d.get("txn_id")
        if tid:
            self.pending[tid] = ts
        hist = self.history
        if hist is not None:
            z = (math.log1p(amt) - hist.mean_log_amount) / max(hist.std_log_amount, MIN_HISTORY_STD)
            if self.txn_count == 1 or z > self.amount_z_max:
                self.amount_z_max = z
            mcc = d.get("mcc")
            if mcc and mcc not in hist.known_mccs:
                self.novel_mcc += 1

        # mandate checks
        token = d.get("mandate")
        if token:
            self._on_mandate(d, ts)
        if self.payload is not None:
            self._mandate_txn(d, ts, amt)
        elif self.mandate_error is not None:
            self.mandate_codes.add(self.mandate_error)
        elif self.agent_ids:
            self.mandate_codes.add("MANDATE_MISSING")

    def _mandate_txn(self, d: Mapping, ts: int, amt: float) -> None:
        """Scope checks with the bank-ledger counters, then the mandate-use features (see report/DEV-SELECTION.md)."""
        payload = self.payload
        mid = payload.get("mandate_id")
        scopes = payload.get("scopes") or {}
        lim = mandate_mod.effective_limits(payload)
        ledger = self.ledger
        ref = self.mandate_ref
        if self.counter_scope == "mandate":
            prior_n, prior_total = self.m_txns.get(ref, 0), self.m_totals.get(ref, 0.0)
            session = self.m_debits.setdefault(ref, [])
        else:
            prior_n, prior_total = self.mandate_txns, self.mandate_total
            session = self.m_debits.setdefault(mid, [])
        win_ms = lim.get("window_ms")
        if win_ms:
            w_inr, w_n = ledger.window(mid, ts, win_ms) if ledger is not None else (0.0, 0)
            rows = [r for r in session if ts - win_ms < r[0] <= ts]
            w_inr += sum(r[1] for r in rows)
            w_n += len(rows)
        else:
            w_inr, w_n = 0.0, 0
        used = (ledger.total(mid) if ledger is not None else 0.0) + sum(r[1] for r in session)
        revoked_at = ledger.revoked.get(mid) if ledger is not None else None
        detailed = mandate_mod.check_scope_detailed(
            payload, d, prior_txn_count=prior_n, prior_total_inr=prior_total,
            window_prior_inr=w_inr, window_prior_txn=w_n, block_used_inr=used, revoked_at_ms=revoked_at)
        for code, text in detailed:
            self.mandate_details.setdefault(code, text)
        self._add_mandate_codes([c for c, _ in detailed], ref)
        self.mandate_headroom = _mandate_headroom(scopes, lim, d.get("mcc"), amt, prior_total, w_inr, used)

        # mandate_cap_utilisation
        shares = []
        if lim.get("window_max_inr"):
            shares.append((w_inr + amt) / lim["window_max_inr"])
        if lim.get("block_amount_inr"):
            shares.append((used + amt) / lim["block_amount_inr"])
        if scopes.get("max_total_inr"):
            shares.append((prior_total + amt) / scopes["max_total_inr"])
        if shares:
            self.cap_util = max(self.cap_util, max(shares))
        # mandate_near_cap_share
        cap = scopes.get("max_amount_inr")
        if cap:
            self.n_capped += 1
            if amt >= NEAR_CAP_FRACTION * cap:
                self.n_near_cap += 1
        # mandate_window_velocity
        if win_ms and lim.get("window_max_inr"):
            h = min(VELOCITY_HORIZON_MS, win_ms)
            recent = (ledger.window(mid, ts, h)[0] if ledger is not None else 0.0) + amt + sum(
                r[1] for r in session if ts - h < r[0] <= ts)
            self.velocity = max(self.velocity, recent / (lim["window_max_inr"] * h / win_ms))
        # mandate_expiry_left_frac (at the last mandate payment)
        life = payload.get("exp_ms", 0) - payload.get("iat_ms", 0)
        if life > 0:
            self.expiry_left = min(1.0, max(0.0, (payload["exp_ms"] - ts) / life))
        # mandate_first_payee_txns
        payee = d.get("payee_id")
        if payee and payee in (scopes.get("allowed_payees") or ()):
            known = payee in self.m_paid
            if self.history is not None:
                # histories pickled before paid_payees existed fall back to known payees
                known = known or payee in getattr(self.history, "paid_payees", self.history.known_payees)
            if ledger is not None:
                known = known or payee in ledger.paid_payees
            if d.get("payee_new") is True or not known:
                self.first_payee_txns += 1
        if payee:
            self.m_paid.add(payee)
        session.append((ts, amt, payee))
        self.mandate_txns += 1
        self.mandate_total += amt
        self.m_txns[ref] = self.m_txns.get(ref, 0) + 1
        self.m_totals[ref] = self.m_totals.get(ref, 0.0) + amt

    def _on_confirm(self, d: Mapping, ts: int) -> None:
        start = self.pending.pop(d.get("txn_id") or "", None)
        if start is not None:
            self.confirm_lag.add(max(0, ts - start))

    def _on_mandate(self, d: Mapping, ts: int) -> None:
        token = d.get("mandate")
        if not token:
            return
        self.mandate_seen = True
        cached = self._verified.get(token)
        if cached is None:
            if self.mandate_key is None:
                cached = (None, "MANDATE_UNVERIFIABLE")
            else:
                try:
                    cached = (mandate_mod.verify(token, self.mandate_key), None)
                except mandate_mod.MandateError as exc:
                    cached = (None, exc.code)
            self._verified[token] = cached
        payload, err = cached
        if payload is not None:
            self.payload, self.mandate_error = payload, None
            self.mandate_ref = mandate_ref(payload, token)
            self._agent(payload.get("agent_id"), payload.get("agent_key"))
        else:
            self.payload, self.mandate_error, self.mandate_ref = None, err, None
            self.mandate_codes.add(err)

    def _add_mandate_codes(self, codes: list[str], ref: str | None = None) -> None:
        for c in codes:
            self.mandate_codes.add(c)
            if ref is not None:
                src = self.code_sources.setdefault(c, [])
                if ref not in src:
                    src.append(ref)
            if c.startswith("SCOPE_"):
                self.scope_violations += 1

    def _agent(self, agent_id: str | None, key: str | None) -> None:
        if not agent_id:
            return
        self.agent_ids.add(agent_id)
        if self.registry is None or (agent_id, key) in self._checked_agents:
            return
        self._checked_agents.add((agent_id, key))
        self.agent_codes.update(self.registry.check_provenance(agent_id, key))

    # ------------------------------------------------------------------ outputs
    def features(self) -> dict[str, float]:
        dur = (self.last_ts - self.first_ts) if self.n else 0
        iat = self.iat
        if iat.n >= 2 and iat.mean + iat.std > 0:
            burst = (iat.std - iat.mean) / (iat.std + iat.mean)
        else:
            burst = 0.0
        # Fano factor over closed bins plus the current one (copied so state is untouched)
        fano = MISSING
        if self.n:
            b = _Stat()
            b.n, b.mean, b.m2 = self.bins.n, self.bins.mean, self.bins.m2
            b.add(self.cur_bin_count)
            if b.n >= 2 and b.mean > 0:
                fano = (b.m2 / b.n) / b.mean
        filled = len(self.filled)
        keys = self.n_char + self.n_backspace
        straight = MISSING
        if self.pointer_points >= 3 and self.path_len > 0:
            disp = math.hypot(self.last_pt[0] - self.first_pt[0], self.last_pt[1] - self.first_pt[1])
            straight = disp / self.path_len
        if self.trans_n:
            ent = (math.log(self.trans_n) - self.trans_clogc / self.trans_n) / math.log(2)
        else:
            ent = 0.0
        all_uas = self.client_uas | self.server_uas
        cs_mismatch = 1.0 if self.client_uas and self.server_uas and not (self.client_uas & self.server_uas) else 0.0
        mandate_valid = 1.0 if (self.payload is not None and not any(
            c.startswith("MANDATE_") for c in self.mandate_codes)) else 0.0
        if self.agent_ids and self.registry is not None:
            prov = float(len(self.agent_codes - {"AGENT_UNDECLARED"}))
            rep = min(self.registry.reputation(a) for a in self.agent_ids)
        else:
            prov = MISSING
            rep = MISSING if not self.agent_ids else 0.5
        f = {
            "n_events": float(self.n),
            "duration_s": dur / 1000.0,
            "iat_log_mean": self.iat_log.mean,
            "iat_log_std": self.iat_log.std,
            "iat_cv": iat.cv(),
            "burstiness": burst,
            "fano_factor": fano,
            "longest_pause_ratio": self.max_iat / dur if dur > 0 else MISSING,
            "pause_then_burst_count": float(self.pause_bursts),
            "key_flight_mean_ms": self.flight.mean if self.flight.n else MISSING,
            "key_flight_cv": self.flight.cv(),
            "key_hold_mean_ms": self.hold.mean if self.hold.n else MISSING,
            "key_hold_cv": self.hold.cv(),
            "think_time_before_submit_ms": self.think.mean if self.think.n else MISSING,
            "keystrokes_per_field": self.n_char / filled if filled else MISSING,
            "paste_ratio": len(self.pasted & self.filled) / filled if filled else MISSING,
            "whole_field_fill_ratio": len(self.whole_fill & self.filled) / filled if filled else MISSING,
            "correction_rate": self.n_backspace / keys if keys else MISSING,
            "input_without_keys_ratio": (self.n_input_no_key / self.n_input_change
                                         if self.n_input_change else MISSING),
            "page_views": float(self.page_views),
            "distinct_pages": float(len(self.pages)),
            "revisit_ratio": self.revisits / self.page_views if self.page_views else MISSING,
            "path_entropy": max(0.0, ent),
            "page_views_before_txn": self.pv_before_txn,
            "direct_to_txn": self.direct_to_txn,
            "api_calls": float(self.api_calls),
            "api_calls_without_page_view": float(self.api_no_pv),
            "api_to_ui_ratio": self.api_calls / max(1, self.ui_events),
            "dom_to_action_ms": self.dom_action.mean if self.dom_action.n else MISSING,
            "clicks": float(self.clicks),
            "pointer_moves": float(self.pointer_moves),
            "pointer_straightness": straight,
            "zero_pointer_clicks": float(self.zero_clicks),
            "zero_pointer_click_ratio": self.zero_clicks / self.clicks if self.clicks else MISSING,
            "webdriver_flag": self.webdriver,
            "headless_hints": float(self.headless),
            "ua_hints_mismatch": self.ua_mismatch,
            "ua_client_server_mismatch": cs_mismatch,
            "script_user_agent": self.script_ua,
            "distinct_user_agents": float(len(all_uas)),
            "viewport_anomaly": self.viewport_anomaly,
            "untrusted_event_ratio": self.untrusted / self.trusted_known if self.trusted_known else MISSING,
            "txn_count": float(self.txn_count),
            "txn_amount_max_log": math.log1p(self.amount_max),
            "new_payee_txns": float(self.new_payee_txns),
            "distinct_payees": float(len(self.payees)),
            "time_to_first_txn_s": ((self.first_txn_ts - self.first_ts) / 1000.0
                                    if self.first_txn_ts is not None else MISSING),
            "confirm_lag_ms": self.confirm_lag.mean if self.confirm_lag.n else MISSING,
            "has_history": 1.0 if self.history is not None else 0.0,
            "amount_z_max": float(self.amount_z_max),
            "novel_mcc_txns": float(self.novel_mcc),
            "mandate_present": 1.0 if self.mandate_seen else 0.0,
            "mandate_valid": mandate_valid,
            "mandate_scope_violations": float(self.scope_violations),
            "agent_declared": 1.0 if self.agent_ids else 0.0,
            "agent_provenance_issues": prov,
            "agent_reputation": rep,
            "mandate_cap_utilisation": self.cap_util,
            "mandate_near_cap_share": self.n_near_cap / self.n_capped if self.n_capped else MISSING,
            "mandate_window_velocity": self.velocity,
            "mandate_expiry_left_frac": self.expiry_left,
            "mandate_first_payee_txns": float(self.first_payee_txns),
        }
        if self.behaviour is not None:
            f.update(self.behaviour.features())
        return {k: float(f[k]) for k in feature_names(self.behaviour is not None)}

    def vector(self) -> list[float]:
        """features() as a list in feature_names() order."""
        return list(self.features().values())

    def reason_codes(self) -> list[str]:
        """Deterministic mandate codes then agent-registry codes seen in the session so far."""
        order = {c: i for i, c in enumerate(REGISTRY_TEXT)}
        agent = sorted(self.agent_codes - {"AGENT_UNDECLARED"}, key=lambda c: (order.get(c, 99), c))
        return mandate_mod.sort_codes(self.mandate_codes) + agent

    def reason_details(self) -> dict[str, str]:
        """Mandate code -> sentence quoting the numbers of the first payment that raised it (scope checks only;
        envelope codes such as MANDATE_BAD_SIGNATURE have no entry and use kya.mandate.explain)."""
        return dict(self.mandate_details)

    def reason_sources(self) -> dict[str, list[str]]:
        """Mandate code -> the mandates (counter keys, in order seen) whose payments or actions raised it. Audit
        only; the decision does not read it. Codes raised without a valid token (envelope errors, MANDATE_MISSING)
        have no entry."""
        return {c: list(v) for c, v in self.code_sources.items()}


def extract(events: Iterable[Any], **kwargs) -> dict[str, float]:
    """Features of a whole event list (convenience for batch use)."""
    st = SessionState(**kwargs)
    for ev in events:
        st.update(ev)
    return st.features()
