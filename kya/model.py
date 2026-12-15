"""Stage 1 (agent class) and stage 2 (legitimate vs fraudulent) models, and the scorer behind POST /score.

    python -m kya.model                    # train on data/ (train split), tune + calibrate on val, save models/
    m = KYAModel.load()                    # or load_default()
    m.score(events)                        # -> kya.schema.ScoreResponse, latency measured in-process
    s = m.session(); s.update(ev)          # incremental: O(1) feature update + one model pass per event

Pipeline (abstract, section 3):
  features   kya.features.SessionState (incremental, engineered features only), with the principal's history
             and the bank's mandate ledger (earlier debits, revocations) from data/history.json and the mandate
             issuer key from data/split.json.
  stage 1    HistGradientBoostingClassifier, human / scripted_bot / llm_agent. Isotonic one-vs-rest calibration
             on the val split, renormalised.
  stage 2    HistGradientBoostingClassifier, legitimate vs fraudulent, on the features plus stage-1 class
             probabilities (out-of-fold on train, grouped by account, so stage 2 never sees leaked probabilities).
             Beta calibration of the raw score (BetaLogit), fitted on the val split plus account-grouped out-of-fold
             scores of the train split ("beta_pooled", selected on development data in report/DEV-SELECTION.md),
             so p_fraud moves smoothly and the low- and high-risk tails get separate slopes. The earlier default,
             Platt scaling fitted on val ("platt_val"), is kept as an option and is the reference in the
             development harnesses.
  stage 3    kya.policy.decide: cost-optimal action under the brief's matrix, the low-confidence and no-amount
             guards, then raised by deterministic mandate rules.
  reasons    TreeSHAP (shap.TreeExplainer) contributions of the stage-2 model, plus the stage-1 explanation of
             the class, plus mandate codes, turned into plain language by kya.reasons.build_reasons.

Why not LightGBM: it imports only with a DYLD workaround that exists under `make` and not under plain python, so
results would depend on how the code was started. scikit-learn's histogram GBM has no such problem and is the same
model family (see report/ASSUMPTIONS.md).

Decision point: one decision per session, taken on the events up to and including the last txn_initiate (all
events if the session has no transaction). That is the last moment the bank can still stop money moving. Training
features are taken at the same point, and score() / IncrementalScorer apply the same cut, so POST /score on a
complete log gives the decision the evaluation measured; events after the last txn_initiate are ignored.

Single-row speed: HistGradientBoosting.predict_proba pays an OpenMP start-up cost of about 10 ms per call on this
laptop. TreeSHAP returns contributions that sum exactly to the raw margin (checked in tests/test_model.py), so the
single-row path takes the margin from the SHAP output and never calls predict_proba. Without shap it falls back to
predict_proba under a one-thread limit and gives no feature contributions (reasons then come from mandate codes,
the class and the fallback line only).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from kya import mandate as mandate_mod
from kya import policy, reasons
from kya.features import FEATURE_GROUPS, MISSING, AccountHistory, MandateLedger, SessionState, feature_names
from kya.registry import AgentRegistry
from kya.schema import AGENT_CLASSES, ScoreResponse

try:  # optional: TreeSHAP attributions
    import shap  # type: ignore

    HAVE_SHAP = True
except Exception:  # pragma: no cover - shap is in requirements.txt
    shap = None
    HAVE_SHAP = False

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "kya_model.joblib"
A5_MODEL_PATH = MODEL_PATH.with_name("kya_a5_cap100.joblib")
CLASSES: tuple[str, ...] = AGENT_CLASSES  # stage-1 label order
PROB_COLS: tuple[str, ...] = tuple(f"p_{c}" for c in CLASSES)
SEED = 0

# Small hyperparameter grid, chosen on val log-loss (never on test).
GRID: tuple[dict, ...] = (
    dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=10, l2_regularization=0.0),
    dict(max_iter=500, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=1.0),
)
OOF_FOLDS = 5
P_FLOOR = 1e-3  # calibrated p_fraud is clipped to [P_FLOOR, 1 - P_FLOOR]

CLASS_NAME = {"human": "a human", "scripted_bot": "a scripted bot", "llm_agent": "an LLM agent"}
# What a step-up asks for, said on every step-up decision (modelled on the RBI Authentication Mechanisms for Digital
# Payment Transactions Directions, 2025).
STEP_UP_MARK = "additional factor of authentication"
STEP_UP_TEXT = ("Step-up: request an additional factor of authentication before the payment is released (modelled "
                "on RBI's 2025 directions on authentication for digital payments)")
#: Step-up text when the accessibility rule is on and only interaction cadence spoke against the session.
ACCESSIBLE_STEP_UP_TEXT = ("Step-up: confirm in the app, with no time limit, using a screen reader or switch access if "
                           "needed, instead of a 30-second OTP; this is the additional factor of authentication "
                           "(modelled on RBI's 2025 directions on authentication for digital payments)")


# ----------------------------------------------------------------------------------------------- data helpers
def load_histories(path: str | Path = DATA_DIR / "history.json") -> dict[str, AccountHistory]:
    """account_id -> AccountHistory from the generator's 90-day history file ({} if missing)."""
    path = Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for acc, h in raw.items():
        txns = h.get("transactions") or []
        if not txns:
            continue  # no history: score with history=None, as docs/DATA.md asks
        out[acc] = AccountHistory.from_transactions(
            [t.get("amount_inr", 0.0) for t in txns],
            list(h.get("saved_payees") or []) + [t["payee_id"] for t in txns if t.get("payee_id")],
            [t["mcc"] for t in txns if t.get("mcc")],
            paid_payees=[t["payee_id"] for t in txns if t.get("payee_id")],
        )
    return out


def load_ledgers(path: str | Path = DATA_DIR / "history.json") -> dict[str, MandateLedger]:
    """account_id -> MandateLedger (the bank's record of debits under each mandate and of revocations) from the
    `mandates` key of history.json. Accounts without mandate records are left out ({} if the file is missing)."""
    path = Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {acc: MandateLedger.from_records(h["mandates"]) for acc, h in raw.items() if h.get("mandates")}


def load_registry(path: str | Path = DATA_DIR / "registry.json") -> AgentRegistry | None:
    """The bank's agent registry from the generator's registry.json (task A3), or None if the file is missing.
    Without it, provenance is not checked: `agent_provenance_issues` is -1 and `agent_reputation` 0.5."""
    path = Path(path)
    return AgentRegistry.load(str(path)) if path.exists() else None


def load_mandate_key(split_path: str | Path = DATA_DIR / "split.json") -> str | None:
    """The trusted mandate issuer's public key (base64url) from split.json."""
    p = Path(split_path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("mandate_public_key_b64")


def _get(ev: Any, key: str) -> Any:
    return ev.get(key) if isinstance(ev, Mapping) else getattr(ev, key, None)


def decision_prefix(events: Sequence[Any]) -> list:
    """Events up to and including the last txn_initiate, or all events if there is none."""
    last = -1
    for i, ev in enumerate(events):
        if _get(ev, "type") == "txn_initiate":
            last = i
    return list(events) if last < 0 else list(events[: last + 1])


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_fingerprint(data_dir: str | Path = DATA_DIR) -> str:
    """SHA-1 over the dataset files, stored with a model so a stale model can be detected.

    registry.json counts only when it exists, so data written before the registry keeps its old fingerprint."""
    d = Path(data_dir)
    h = hashlib.sha1()
    for name in ("sessions.jsonl", "split.json", "history.json", "registry.json"):
        p = d / name
        if name == "registry.json" and not p.exists():
            continue
        h.update(name.encode())
        h.update(_file_sha1(p).encode() if p.exists() else b"-")
    return h.hexdigest()


def build_dataset(data_dir: str | Path = DATA_DIR, histories: Mapping[str, AccountHistory] | None = None,
                  mandate_key: str | None = None, ledgers: Mapping[str, MandateLedger] | None = None,
                  registry: AgentRegistry | None = None):
    """Features at each session's decision point, with labels. Returns (X, metas, split_of).

    X is an (n, n_features) float array in feature_names() order; metas are the generator's label dicts (the
    answer key, never a model input) with 'decision_amount_inr' added.
    """
    from generator import load_sessions, load_split

    d = Path(data_dir)
    histories = load_histories(d / "history.json") if histories is None else histories
    mandate_key = load_mandate_key(d / "split.json") if mandate_key is None else mandate_key
    ledgers = load_ledgers(d / "history.json") if ledgers is None else ledgers
    registry = load_registry(d / "registry.json") if registry is None else registry
    split_of = load_split(d / "split.json")
    names = feature_names()
    rows, metas = [], []
    for meta, events in load_sessions(d / "sessions.jsonl"):
        prefix = decision_prefix(events)
        st = SessionState(mandate_key=mandate_key, history=histories.get(meta["account_id"]),
                          ledger=ledgers.get(meta["account_id"]), registry=registry)
        amount = 0.0
        for ev in prefix:
            st.update(ev)
            if ev.get("type") == "txn_initiate":
                amount += float(ev.get("amount_inr") or 0.0)
        f = st.features()
        rows.append([f[n] for n in names])
        m = dict(meta)
        m["decision_amount_inr"] = amount
        m["mandate_codes"] = st.reason_codes()
        m["paid_transfer"] = st.paid_transfer
        m["bare_transfer"] = st.bare_transfer
        metas.append(m)
    return np.asarray(rows, dtype=float), metas, split_of


# ----------------------------------------------------------------------------------------------- reason text
def _fmt(kind: str, v: float) -> str:
    if kind == "ms":
        return f"{v:,.0f} ms"
    if kind == "s":
        return f"{v:,.1f} s"
    if kind == "pct":
        return f"{100 * v:.0f}%"
    if kind == "count":
        return f"{v:,.0f}"
    if kind == "inr":
        return f"₹{math.expm1(v):,.0f}"
    return f"{v:.2f}"


# feature -> (plain label, unit kind). Flags (kind 'flag') have fixed text in FLAG_TEXT.
FEATURE_TEXT: dict[str, tuple[str, str]] = {
    "n_events": ("Number of events", "count"),
    "duration_s": ("Session length", "s"),
    "iat_log_mean": ("Typical gap between actions (log scale)", "num"),
    "iat_log_std": ("Spread of gaps between actions (log scale)", "num"),
    "iat_cv": ("Variability of the gaps between actions", "num"),
    "burstiness": ("Burstiness of action timing", "num"),
    "fano_factor": ("Clumping of actions in time (Fano factor)", "num"),
    "longest_pause_ratio": ("Longest pause as a share of the session", "pct"),
    "pause_then_burst_count": ("Long pauses followed by a rapid burst of actions", "count"),
    "key_flight_mean_ms": ("Average time between key presses", "ms"),
    "key_flight_cv": ("Variability of time between key presses", "num"),
    "key_hold_mean_ms": ("Average key hold time", "ms"),
    "key_hold_cv": ("Variability of key hold time", "num"),
    "think_time_before_submit_ms": ("Pause before submitting a form", "ms"),
    "keystrokes_per_field": ("Typed characters per filled field", "num"),
    "paste_ratio": ("Share of fields filled by paste", "pct"),
    "whole_field_fill_ratio": ("Share of fields filled in one go without typing", "pct"),
    "correction_rate": ("Share of key presses that were corrections", "pct"),
    "input_without_keys_ratio": ("Share of field changes with no key press", "pct"),
    "page_views": ("Pages viewed", "count"),
    "distinct_pages": ("Different pages viewed", "count"),
    "revisit_ratio": ("Share of page views that went back to a page", "pct"),
    "path_entropy": ("Variety of the path through the site", "num"),
    "page_views_before_txn": ("Pages viewed before the first payment", "count"),
    "direct_to_txn": ("Went straight to the payment page", "flag"),
    "api_calls": ("Bank API calls", "count"),
    "api_calls_without_page_view": ("API calls from pages never loaded in a browser", "count"),
    "api_to_ui_ratio": ("API calls per browser interface event", "num"),
    "dom_to_action_ms": ("Time from a page loading to the first action on it", "ms"),
    "clicks": ("Clicks", "count"),
    "pointer_moves": ("Pointer position changes", "count"),
    "pointer_straightness": ("Straightness of the pointer path", "num"),
    "zero_pointer_clicks": ("Clicks with no pointer position", "count"),
    "zero_pointer_click_ratio": ("Share of clicks with no pointer position", "pct"),
    "webdriver_flag": ("", "flag"),
    "headless_hints": ("Signs of a headless browser", "count"),
    "ua_hints_mismatch": ("", "flag"),
    "ua_client_server_mismatch": ("", "flag"),
    "script_user_agent": ("", "flag"),
    "distinct_user_agents": ("Different user-agent strings", "count"),
    "viewport_anomaly": ("", "flag"),
    "untrusted_event_ratio": ("Share of interface events synthesised by a script", "pct"),
    "txn_count": ("Payments started", "count"),
    "txn_amount_max_log": ("Largest payment", "inr"),
    "new_payee_txns": ("Payments to a never-paid payee", "count"),
    "distinct_payees": ("Different payees paid", "count"),
    "time_to_first_txn_s": ("Time from session start to the first payment", "s"),
    "confirm_lag_ms": ("Time from starting a payment to confirming it", "ms"),
    "has_history": ("", "flag"),
    "amount_z_max": ("Largest amount compared with this customer's history (z-score)", "num"),
    "novel_mcc_txns": ("Payments in a merchant category this customer never used", "count"),
    "mandate_present": ("", "flag"),
    "mandate_valid": ("", "flag"),
    "mandate_scope_violations": ("Mandate limits broken", "count"),
    "agent_declared": ("", "flag"),
    "agent_provenance_issues": ("Agent registry problems", "count"),
    "agent_reputation": ("Agent reputation", "num"),
    "mandate_cap_utilisation": ("Share of the mandate's spending cap used, including this payment", "pct"),
    "mandate_near_cap_share": ("Share of mandate payments at 90% or more of the per-payment limit", "pct"),
    "mandate_window_velocity": ("Mandate spending in the last day against the even pace of its cap", "num"),
    "mandate_expiry_left_frac": ("Share of the mandate's validity left at the payment", "pct"),
    "mandate_first_payee_txns": ("Mandate payments to a listed payee never paid before", "count"),
}

# flag feature -> (text when the flag is 1, text when it is 0)
FLAG_TEXT: dict[str, tuple[str, str]] = {
    "direct_to_txn": ("Went straight to the payment page without looking around",
                      "Looked around the site before paying"),
    "webdriver_flag": ("Browser reports it is controlled by automation software",
                       "Browser does not report automation"),
    "ua_hints_mismatch": ("Browser identity is inconsistent (user agent disagrees with client hints)",
                          "Browser identity is consistent"),
    "ua_client_server_mismatch": ("The browser and the API calls came from different software",
                                  "The browser and the API calls came from the same software"),
    "script_user_agent": ("API calls came from an HTTP library, not a browser",
                          "API calls came from a browser"),
    "viewport_anomaly": ("Window size is impossible for a real screen",
                         "Window size is normal"),
    "has_history": ("Customer history is available", "No past history for this account (new or unknown account)"),
    "mandate_present": ("A signed mandate was presented", "No signed mandate was presented"),
    "mandate_valid": ("Signed mandate verified", "No valid signed mandate"),
    "agent_declared": ("The client declared itself as an agent", "The client did not declare an agent identity"),
}

PROB_TEXT: dict[str, str] = {
    "p_human": "Behaviour pattern of a human session",
    "p_scripted_bot": "Behaviour pattern of a scripted bot",
    "p_llm_agent": "Behaviour pattern of an LLM agent",
}


def feature_phrase(name: str, value: float, human_median: float | None, raises: bool) -> str:
    """Plain-language sentence for one feature value, compared with the typical human training session."""
    if name in PROB_TEXT:
        return f"{PROB_TEXT[name]} ({100 * value:.0f}% likely)"
    label, kind = FEATURE_TEXT.get(name, (name.replace("_", " ").capitalize(), "num"))
    if kind == "flag":
        on, off = FLAG_TEXT.get(name, (f"{label}: yes", f"{label}: no"))
        return on if value >= 0.5 else off
    if value == MISSING and name not in ("burstiness", "amount_z_max"):
        shown = "not observed"
    else:
        shown = _fmt(kind, value)
    if human_median is None:
        return f"{label}: {shown}"
    med = "not observed" if human_median == MISSING and name not in ("burstiness", "amount_z_max") \
        else _fmt(kind, human_median)
    return f"{label}: {shown} (typical human session: {med})"


def no_signal(name: str, value: float, human_median: float | None) -> bool:
    """True when a feature's reason text would say nothing: the value was not observed, or it shows the same as the
    typical human session (for example "Mandate limits broken: 0 (typical human session: 0)"). Such features are left
    out of the reasons; the remaining reasons keep their order."""
    if name in PROB_TEXT:
        return False
    label, kind = FEATURE_TEXT.get(name, ("", "num"))
    if kind == "flag":
        return False
    if value == MISSING and name not in ("burstiness", "amount_z_max"):
        return True
    return human_median is not None and human_median != MISSING and _fmt(kind, value) == _fmt(kind, human_median)


# ----------------------------------------------------------------------------------------------- model
def _hgb(params: Mapping[str, Any]):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(random_state=SEED, early_stopping=False, **params)


def _fit_tree(params, X, y, weights):
    tree = _hgb(params)
    if weights is None:
        return tree.fit(X, y)
    return tree.fit(X, y, sample_weight=weights)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import log_loss

    p = np.clip(p, 1e-6, 1.0)
    return float(log_loss(y, p / p.sum(axis=1, keepdims=True), labels=list(range(p.shape[1]))))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p, eps: float = 1e-9):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


class PlattLogit:
    """Platt scaling on the logit of the raw stage-2 score: p = sigmoid(a * logit(raw) + b), fitted on val.

    Plain isotonic regression on a nearly separable validation set has only a few flat steps (three on an earlier
    val split), so p_fraud jumped from about 0 straight to 0.67 and the action from allow to block. A centred
    isotonic variant was tried next; its interpolation between sparse steps lifted most legitimate sessions from the
    floor to about 1%, enough to step up a quarter of them. Platt scaling has two parameters, is the usual choice for
    a calibration set this small (770 sessions), is smooth and strictly monotone (a > 0), and had the lowest
    cross-validated log-loss of the calibrators compared on val (report/ASSUMPTIONS.md).
    """

    def fit(self, raw: np.ndarray, y: np.ndarray, sample_weight=None) -> "PlattLogit":
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(y, dtype=float)
        self.a_, self.b_ = 1.0, 0.0
        if 0.0 < y.mean() < 1.0:
            lr = LogisticRegression(C=1.0).fit(_logit(raw)[:, None], y.astype(int), sample_weight=sample_weight)
            a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
            if a > 0.0:  # keep the map increasing; otherwise fall back to the raw score
                self.a_, self.b_ = a, b
        return self

    def predict(self, raw) -> np.ndarray:
        return _sigmoid(self.a_ * _logit(raw) + self.b_)


class BetaLogit:
    """Beta calibration (Kull, Silva Filho and Flach, 2017): p = sigmoid(a * ln(raw) - b * ln(1 - raw) + c).

    It has one parameter more than Platt scaling, so the low-risk and high-risk tails can bend separately. Both slopes
    must be positive (the map stays increasing); otherwise it falls back to Platt scaling on the same data.
    Selected on train/val as the `beta_pooled` candidate (report/DEV-SELECTION.md) and the default stage-2 map since
    commit 4b833e6; PlattLogit remains the reference (`platt_val`).
    """

    def fit(self, raw: np.ndarray, y: np.ndarray, sample_weight=None) -> "BetaLogit":
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(y, dtype=float)
        self.a_, self.b_, self.c_, self.platt_ = 1.0, 1.0, 0.0, None
        if 0.0 < y.mean() < 1.0:
            lr = LogisticRegression(C=1.0).fit(self._design(raw), y.astype(int), sample_weight=sample_weight)
            a, b = float(lr.coef_[0, 0]), float(lr.coef_[0, 1])
            if a > 0.0 and b > 0.0:
                self.a_, self.b_, self.c_ = a, b, float(lr.intercept_[0])
            else:
                self.platt_ = PlattLogit().fit(raw, y, sample_weight)
        return self

    @staticmethod
    def _design(raw) -> np.ndarray:
        s = np.clip(np.asarray(raw, dtype=float), 1e-9, 1.0 - 1e-9)
        return np.column_stack([np.log(s), -np.log1p(-s)])

    def predict(self, raw) -> np.ndarray:
        if self.platt_ is not None:
            return self.platt_.predict(raw)
        z = self._design(raw) @ np.array([self.a_, self.b_]) + self.c_
        return _sigmoid(z)


#: Stage-2 calibration options (report/DEV-SELECTION.md): "pooled" fits on val plus account-grouped out-of-fold
#: stage-2 scores of the train split, so the sparse low-risk region has about five times as many sessions behind it.
#: The default, beta_pooled, was selected on train/val by the Priority 1 rule (committed together with its results,
#: see report/ASSUMPTIONS.md) and frozen before the final test comparison. REFERENCE_RISK_CALIBRATION (Platt scaling fitted on val) is the earlier scorer, which the
#: development harnesses (eval/dev_select.py, eval/dev_folds.py) keep as their reference.
RISK_CALIBRATIONS: tuple[str, ...] = ("platt_val", "platt_pooled", "beta_val", "beta_pooled")
DEFAULT_RISK_CALIBRATION = "beta_pooled"
REFERENCE_RISK_CALIBRATION = "platt_val"
RISK_CALIBRATION_TEXT = {
    "platt_val": "Platt scaling on the logit, fitted on val",
    "platt_pooled": "Platt scaling on the logit, fitted on val plus account-grouped out-of-fold train scores",
    "beta_val": "beta calibration, fitted on val",
    "beta_pooled": "beta calibration, fitted on val plus account-grouped out-of-fold train scores",
}


def fit_risk_calibrator(kind: str, raw: np.ndarray, y: np.ndarray, sample_weight=None):
    """Fit the stage-2 calibrator family named by ``kind`` (its data source is the caller's choice)."""
    if kind not in RISK_CALIBRATIONS:
        raise ValueError(f"unknown risk calibration {kind!r}; choose from {RISK_CALIBRATIONS}")
    return (BetaLogit() if kind.startswith("beta") else PlattLogit()).fit(raw, y, sample_weight)


#: Stage-1 (class) options. "reference" is the default scorer. The others are development candidates aimed at
#: unseen-framework generalisation (report/DEV-SELECTION.md, Priority 2; definitions fixed in report/ASSUMPTIONS.md):
#:   regularised  feature subsampling, coarser input bins, larger leaves and more L2 in the stage-1 grid;
#:   fw_prune     also exclude the FW_PRUNE_K features that identify the framework within a class far more than
#:                they separate the classes (computed on the training split only);
#:   rule_blend   mix the calibrated class probabilities with the rule classifier's vote (weight RULE_BLEND_WEIGHT);
#:                stage 2 still receives the unmixed probabilities, so p_fraud and the action do not change.
CLASS_METHODS: tuple[str, ...] = ("reference", "regularised", "fw_prune", "rule_blend", "no_mandate_use", "rule_signals")
DEFAULT_CLASS_METHOD = "reference"
#: feature groups the class trees never split on (client fingerprints and transaction columns)
CLASS_EXCLUDED_GROUPS: tuple[str, ...] = ("client", "transaction")
REGULARISED_GRID: tuple[dict, ...] = (
    dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
         max_features=0.5, max_bins=32),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0,
         max_features=0.5, max_bins=32),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=1.0,
         max_features=0.5, max_bins=32),
    dict(max_iter=500, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=5.0,
         max_features=0.5, max_bins=32),
)
FW_PRUNE_K = 8
RULE_BLEND_WEIGHT = 0.25
_RULE_FEATURES = ("webdriver_flag", "script_user_agent", "agent_declared")


def rule_class_onehot(X_all: np.ndarray) -> np.ndarray:
    """The rule classifier as one-hot rows in CLASSES order, for rows in feature_names() order: automation flag or
    HTTP-library user agent -> scripted_bot, declared agent -> llm_agent, else human (same as eval.run.rule_class)."""
    X_all = np.atleast_2d(np.asarray(X_all, dtype=float))
    names = feature_names()
    wd, ua, ag = (X_all[:, names.index(n)] for n in _RULE_FEATURES)
    bot = (wd >= 0.5) | (ua >= 0.5)
    agent = ~bot & (ag >= 0.5)
    out = np.zeros((len(X_all), len(CLASSES)))
    out[:, CLASSES.index("scripted_bot")] = bot
    out[:, CLASSES.index("llm_agent")] = agent
    out[:, CLASSES.index("human")] = ~bot & ~agent
    return out


def blend_with_rule(probs: np.ndarray, X_all: np.ndarray, weight: float) -> np.ndarray:
    """(1 - weight) * probs + weight * rule vote; rows still sum to 1."""
    if not weight:
        return probs
    return (1.0 - weight) * probs + weight * rule_class_onehot(X_all)


def calibrate_classes(cal1: Sequence, raw: np.ndarray) -> np.ndarray:
    """One-vs-rest isotonic maps applied to raw class probabilities, floored and renormalised."""
    if not cal1:
        return raw
    cal = np.column_stack([c.predict(raw[:, k]) for k, c in enumerate(cal1)])
    cal = np.clip(cal, 1e-4, None)
    return cal / cal.sum(axis=1, keepdims=True)


def _rank_eta2(x: np.ndarray, g: np.ndarray) -> float:
    """Share of the variance of rank(x) explained by the groups g (one-way ANOVA on ranks)."""
    from scipy.stats import rankdata

    if len(x) < 2:
        return 0.0
    r = rankdata(x)
    mu = r.mean()
    sst = float(((r - mu) ** 2).sum())
    if sst <= 0.0:
        return 0.0
    ssb = sum(float((g == v).sum()) * (float(r[g == v].mean()) - mu) ** 2 for v in np.unique(g))
    return ssb / sst


def framework_identifying_features(X: np.ndarray, feats: Sequence[str], eligible: Sequence[str], y1: np.ndarray,
                                   frameworks: np.ndarray, k: int = FW_PRUNE_K) -> list[str]:
    """The k eligible features with the highest ratio of within-class framework eta-squared (the larger of the
    scripted-bot and LLM-agent classes) to class eta-squared. Rows must be training rows only."""
    scores = []
    for f in eligible:
        x = X[:, list(feats).index(f)]
        class_e = _rank_eta2(x, y1)
        fw_e = max(_rank_eta2(x[y1 == CLASSES.index(c)], frameworks[y1 == CLASSES.index(c)])
                   for c in ("scripted_bot", "llm_agent"))
        if fw_e <= 0.0:
            continue
        scores.append((fw_e / max(class_e, 1e-6), f))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return [f for _, f in scores[:k]]


def fit_stage1(Xf: np.ndarray, feats: Sequence[str], y1: np.ndarray, groups: np.ndarray, tr: np.ndarray,
               va: np.ndarray, *, method: str = DEFAULT_CLASS_METHOD, grid: Sequence[dict] = GRID,
               frameworks: np.ndarray | None = None, oof: bool = True, log=print,
               train_weights: np.ndarray | None = None) -> dict:
    """Stage 1 as kya.model.train fits it: grid chosen on ``va`` log-loss, isotonic calibration on ``va`` and, when
    ``oof``, account-grouped out-of-fold probabilities on ``tr`` for stage 2. ``method`` is one of CLASS_METHODS
    (rule_blend fits exactly the reference trees; the mixing happens at prediction time)."""
    from sklearn.model_selection import GroupKFold

    if method not in CLASS_METHODS:
        raise ValueError(f"unknown class method {method!r}; choose from {CLASS_METHODS}")
    excluded = {f for g in CLASS_EXCLUDED_GROUPS for f in FEATURE_GROUPS[g]}
    pruned: list[str] = []
    if method == "no_mandate_use":
        pruned = ["mandate_cap_utilisation", "mandate_near_cap_share", "mandate_window_velocity",
                  "mandate_expiry_left_frac", "mandate_first_payee_txns"]
        excluded.update(pruned)
    elif method == "rule_signals":
        excluded.difference_update(("webdriver_flag", "script_user_agent"))
    if method == "fw_prune":
        if frameworks is None:
            raise ValueError("fw_prune needs the training sessions' frameworks")
        eligible = [f for f in feats if f not in excluded]
        pruned = framework_identifying_features(Xf[tr], feats, eligible, y1[tr], np.asarray(frameworks)[tr])
        excluded |= set(pruned)
    # Constant columns cannot produce tree splits. Preserve the feature layout for
    # SHAP and keep the original transaction and client inputs available to stage 2.
    class_x = Xf.copy()
    class_x[:, [i for i, f in enumerate(feats) if f in excluded]] = 0
    grid1 = REGULARISED_GRID[:len(grid)] if method == "regularised" else grid
    best = None
    for params in grid1:
        m1 = _fit_tree(params, class_x[tr], y1[tr], train_weights)
        ll = _logloss(y1[va], m1.predict_proba(Xf[va]))
        if best is None or ll < best[0]:
            best = (ll, params, m1)
    ll1, params1, stage1 = best
    log(f"stage 1: val log-loss {ll1:.4f} with {params1}")
    raw1_va = stage1.predict_proba(Xf[va])
    cal1 = [_fit_isotonic(raw1_va[:, k], (y1[va] == k).astype(float)) for k in range(len(CLASSES))]
    out = {"stage1": stage1, "params": params1, "logloss": ll1, "cal1": cal1, "raw1_va": raw1_va,
           "pruned": pruned, "class_x": class_x, "oof": None, "folds": None}
    if oof:
        # out-of-fold stage-1 probabilities on train (grouped by account), so stage 2 trains on honest inputs
        n_groups = len(set(groups[tr]))
        gkf = GroupKFold(n_splits=min(OOF_FOLDS, n_groups))
        Xtr, ytr, gtr = Xf[tr], y1[tr], groups[tr]
        folds = list(gkf.split(Xtr, ytr, gtr))
        probs = np.zeros((tr.sum(), len(CLASSES)))
        for a, b in folds:
            weights = None if train_weights is None else train_weights[a]
            m = _fit_tree(params1, class_x[tr][a], ytr[a], weights)
            p = m.predict_proba(Xtr[b])
            full = np.zeros((len(b), len(CLASSES)))
            full[:, m.classes_] = p
            probs[b] = full
        out["oof"], out["folds"] = probs, folds
    return out


class KYAModel:
    """Trained two-stage model plus everything the scorer needs (histories, mandate key, reason text)."""

    def __init__(self, features: Sequence[str], stage1, cal1: list, stage2, cal2, human_medians: dict,
                 *, mandate_key: str | None, histories: Mapping[str, AccountHistory] | None = None,
                 use_mandate_rules: bool = True, info: dict | None = None,
                 costs: policy.CostMatrix = policy.DEFAULT_COSTS, class_blend: float = 0.0,
                 ledgers: Mapping[str, MandateLedger] | None = None, registry: AgentRegistry | None = None):
        self.features = list(features)
        self.stage1, self.cal1, self.stage2, self.cal2 = stage1, cal1, stage2, cal2
        self.human_medians = dict(human_medians)
        self.mandate_key = mandate_key
        self.histories = dict(histories or {})
        self.ledgers = dict(ledgers or {})
        self.registry = registry
        self.use_mandate_rules = use_mandate_rules
        self.info = dict(info or {})
        self.costs = costs
        if class_blend:  # only candidate models carry it, so the reference artefact pickles as before
            self.class_blend = float(class_blend)
        self._all = feature_names()
        self._idx = np.array([self._all.index(f) for f in self.features], dtype=int)
        self._explainers = None

    # -- persistence (explainers are rebuilt on load; they do not pickle reliably)
    def __getstate__(self):
        s = dict(self.__dict__)
        s["_explainers"] = None
        s.pop("dev_scores", None)  # development diagnostics are never saved with the artefact
        return s

    def save(self, path: str | Path = MODEL_PATH) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: str | Path = MODEL_PATH) -> "KYAModel":
        import joblib

        m = joblib.load(Path(path))
        if not isinstance(m, KYAModel):
            raise TypeError(f"{path} does not hold a KYAModel")
        return m

    def explainers(self):
        if self._explainers is None and HAVE_SHAP:
            self._explainers = (shap.TreeExplainer(self.stage1), shap.TreeExplainer(self.stage2))
        return self._explainers

    # -- calibration
    def _calibrate1(self, raw: np.ndarray) -> np.ndarray:
        return calibrate_classes(self.cal1, raw)

    def _class_probs(self, raw1: np.ndarray, X_all: np.ndarray) -> np.ndarray:
        """Calibrated class probabilities, mixed with the rule vote for the rule_blend candidate."""
        return blend_with_rule(self._calibrate1(raw1), X_all, getattr(self, "class_blend", 0.0))

    def _calibrate2(self, raw: np.ndarray) -> np.ndarray:
        # 770 val sessions cannot support probabilities closer to 0 or 1 than about 1 in 1,000
        p = raw if self.cal2 is None else self.cal2.predict(raw)
        return np.clip(p, self.info.get("risk_floor", P_FLOOR), 1.0 - P_FLOOR)

    # -- batch prediction (training, evaluation, ablations)
    def predict_batch(self, X_all: np.ndarray, raw: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated class probabilities (n, 3) and p_fraud (n,) for rows in feature_names() order.
        raw=True returns the uncalibrated stage-2 probability instead of the calibrated p_fraud."""
        X = X_all[:, self._idx]
        raw1 = self.stage1.predict_proba(X)
        p2 = self.stage2.predict_proba(np.hstack([X, raw1]))[:, 1]
        return self._class_probs(raw1, X_all), (p2 if raw else self._calibrate2(p2))

    # -- single-row prediction with contributions (the scoring path)
    def predict_one(self, x_all: np.ndarray) -> dict:
        x = x_all[self._idx][None, :]
        ex = self.explainers()
        if ex is not None:
            sv1 = np.asarray(ex[0].shap_values(x))[0]          # (n_features, 3)
            raw1 = _softmax(np.asarray(ex[0].expected_value, dtype=float) + sv1.sum(axis=0))
            x2 = np.hstack([x, raw1[None, :]])
            sv2 = np.asarray(ex[1].shap_values(x2))[0]          # (n_features + 3,)
            if sv2.ndim == 2:                                    # some shap versions return both classes
                sv2 = sv2[:, -1]
            ev2 = np.asarray(ex[1].expected_value, dtype=float).ravel()[-1]
            p2_raw = float(_sigmoid(ev2 + sv2.sum()))
        else:
            from threadpoolctl import threadpool_limits

            with threadpool_limits(1):
                raw1 = self.stage1.predict_proba(x)[0]
                x2 = np.hstack([x, raw1[None, :]])
                p2_raw = float(self.stage2.predict_proba(x2)[0, 1])
            sv1 = sv2 = None
        probs = self._class_probs(raw1[None, :], x_all[None, :])[0]
        p_fraud = float(self._calibrate2(np.array([p2_raw]))[0])
        return {"probs": probs, "raw_probs": raw1, "p_fraud": p_fraud, "p_fraud_raw": p2_raw, "x2": x2[0],
                "shap1": sv1, "shap2": sv2}

    # -- decision
    @property
    def waiver(self) -> dict[str, float]:
        """Legacy models follow the module defaults. A saved profile travels with its model."""
        return self.info.get("step_up_waiver", {})

    def checkout_probability(self, p, amount, features, codes, paid_transfer, bare_transfer=False):
        profile = getattr(self, "transfer_risk", None)
        partial = getattr(self, "partial_model", None)
        second = getattr(self, "agreement_model", None) if bare_transfer and p >= .60 else None
        if (profile is not None and partial is not None and (paid_transfer or bare_transfer)
                and p < (policy.BLOCK_MIN_P if second is not None else .60)
                and amount is not None and amount <= self.partial_limit
                and profile.estimate(amount, features, codes) is not None
                and policy.model_action_of(p, amount, self.costs, **self.waiver)[0] in ("step_up", "hold")):
            vector = [features[name] for name in self._all]
            risk = float(partial.predict_proba([vector])[0, 1])
            if second is not None:
                risk = max(risk, float(second.predict_proba([vector])[0, 1]))
            if risk < p and policy.cost_optimal_action(risk, amount, self.costs) == "allow":
                return risk
        if bare_transfer:
            profile = getattr(self, "bare_risk", None)
        if profile is None or not (paid_transfer or bare_transfer):
            return p
        estimate = profile.estimate(amount, features, codes)
        if estimate is None or estimate >= p:
            return p
        if policy.cost_optimal_action(estimate, amount, self.costs) != "allow":
            return p
        action = policy.model_action_of(p, amount, self.costs, **self.waiver)[0]
        # paid_transfer with history requires the bank ledger to confirm a past payment.
        corroborated = (paid_transfer and features["has_history"] and features["amount_z_max"] <= 1
                        and amount <= getattr(self, "ledger_limit", 0))
        if action == "allow" or (action != "step_up" and not corroborated):
            return p
        return estimate

    def decide(self, x_all: np.ndarray, amount_inr: float, codes: Sequence[str],
               details: Mapping[str, str] | None = None, *, paid_transfer=False, bare_transfer=False) -> dict:
        """Everything the scorer returns, plus diagnostics (p_fraud, class probabilities, expected costs).

        ``details`` maps a mandate code to a sentence quoting the numbers (SessionState.reason_details()); codes
        without one use the fixed text of kya.mandate / kya.reasons."""
        details = details or {}
        pr = self.predict_one(x_all)
        features = dict(zip(self._all, map(float, x_all)))
        probs = pr["probs"]
        p_fraud = self.checkout_probability(pr["p_fraud"], amount_inr, features, codes, paid_transfer, bare_transfer)
        bank_estimate = p_fraud != pr["p_fraud"]
        k = int(np.argmax(probs))
        agent_class = CLASSES[k]
        codes = list(codes) if self.use_mandate_rules else []
        violations = [c for c in codes if c not in policy.NON_VIOLATION_CODES or c == "MANDATE_MISSING"]
        accessible = getattr(self, "accessible_friction", None)  # None: policy.ACCESSIBLE_FRICTION
        accessible = policy.ACCESSIBLE_FRICTION if accessible is None else bool(accessible)
        d = policy.decide(p_fraud, amount_inr, codes if self.use_mandate_rules else [], self.costs,
                          features=features, accessible_friction=accessible,
                          **self.waiver)
        cap = policy.ACTION_TRUST_CAP.get(d.action)  # the trust score never contradicts the action
        trust = policy.trust_score(p_fraud, float(probs[k]), n_classes=len(CLASSES), cap=cap)

        # reasons
        rule_reasons = [details.get(c) or (mandate_mod.explain(c) if c in mandate_mod.REASON_TEXT
                                           else reasons.mandate_reason(c)) for c in violations]
        if bank_estimate:
            if getattr(self, "partial_model", None) is not None:
                rule_reasons.append(f"The bank reports a prior payment to this beneficiary. "
                                    f"With the available transfer evidence, estimated risk is {p_fraud:.2%}.")
            else:
                profile = self.bare_risk if bare_transfer else self.transfer_risk
                rule_reasons.append(f"The bank confirms a previously paid beneficiary. For this single transfer "
                                    f"within ₹{profile.cap:,}, the account-based risk estimate is {p_fraud:.2%}.")
        if agent_class != "human":
            rule_reasons.append(self._class_reason(agent_class, float(probs[k]), x_all, pr["shap1"], k))
        if d.guard == "LOW_CONFIDENCE_NO_BLOCK" and not d.overridden:
            rule_reasons.append(f"Fraud risk is elevated ({100 * p_fraud:.0f}%) but not certain enough to block on "
                                f"the model alone, so the payment of ₹{amount_inr:,.0f} needs "
                                + ("review before release" if d.action == "hold"
                                   else "an additional factor of authentication"))
        if d.friction_capped:
            rule_reasons.append(f"Fraud risk is {100 * p_fraud:.0f}%, but the only evidence is how the session was "
                                "operated (timing, typing, navigation, pointer) and no payee, amount, mandate or "
                                "automation concern was found, so the payment is confirmed with the customer instead "
                                "of being " + ("blocked" if d.model_action == "block" else "held"))
        if d.gaming_signal:
            what = (f"takes a mandate money cap to "
                    f"{100 * x_all[self._all.index('mandate_cap_utilisation')]:.0f}% of its limit"
                    if d.gaming_signal == "cap" else "pays an allow-listed payee this account has never paid")
            rule_reasons.append(f"The mandate is valid, but this payment {what}, so the decision treats the fraud "
                                f"risk as at least {100 * d.p_policy:.0f}% (model estimate {100 * p_fraud:.1f}%)")
        if d.guard == "MIN_STEP_UP_PROBABILITY" and not d.overridden:
            cap = policy.waiver_settings(**self.waiver)[1]
            rule_reasons.append(f"Fraud risk is low ({100 * p_fraud:.1f}%) and the expected loss on this ₹"
                                f"{amount_inr:,.0f} payment is ₹{p_fraud * amount_inr:,.0f}"
                                + ("" if cap is None else f", within the ₹{cap:,.0f} limit for skipping a step-up")
                                + ", so no additional factor of authentication is asked for")
        if d.guard == "RISKY_SESSION_NO_AMOUNT" and not d.overridden:
            rule_reasons.append("No payment is at stake yet, but the session looks fraudulent, so an additional "
                                "factor of authentication is required before it continues")
        risky_allow = d.action == "allow" and p_fraud >= 0.5
        if risky_allow:
            rule_reasons.append("Risk signals are present, but no payment is at stake yet" if amount_inr <= 0 else
                                f"Risk signals are present, but at ₹{amount_inr:,.0f} asking for an additional "
                                "factor of authentication would cost more than the expected loss")
        # mandate fields say nothing about a session that neither declared an agent nor sent a mandate
        quiet_mandate = (x_all[self._all.index("agent_declared")] < 0.5
                         and x_all[self._all.index("mandate_present")] < 0.5)
        ok = ["MANDATE_VALID"] if (self.use_mandate_rules and x_all[self._all.index("mandate_valid")] >= 0.5
                                   and not violations) else []
        contributions, descriptions = {}, {}
        if not bank_estimate and pr["shap2"] is not None:
            names2 = self.features + list(PROB_COLS)
            values2 = np.array(pr["x2"], dtype=float)
            # stage 2 was fed the raw class probabilities; the text shows the calibrated ones that decided the
            # class, so a reason never names a different majority class than agent_class
            values2[len(self.features):] = probs
            for j, name in enumerate(names2):
                c = float(pr["shap2"][j])
                if name in PROB_COLS and agent_class != "human":
                    continue  # the class reason already says this
                if (quiet_mandate and name in FEATURE_GROUPS["mandate"]) or (ok and name == "mandate_valid"):
                    continue
                if d.action == "allow" and not risky_allow and c > 0:
                    continue  # a confident allow is explained by what lowered risk
                med = self.human_medians.get(name)
                if no_signal(name, float(values2[j]), med):
                    continue  # "not observed", or the same as the typical session: nothing to say
                text = (feature_phrase(name, float(values2[j]), med, True),
                        feature_phrase(name, float(values2[j]), med, False))
                if any(text[0] in rr for rr in rule_reasons):
                    continue  # already said inside the class reason
                contributions[name] = c
                descriptions[name] = text
        texts = reasons.build_reasons(contributions, descriptions, mandate_codes=ok, rule_reasons=rule_reasons,
                                      action=d.action, agent_class=agent_class)
        if d.action == "step_up" and accessible and d.cadence_only:
            # name the non-timed modality: append when there is room, otherwise in place of the lowest-ranked reason
            texts = [t for t in texts if t != STEP_UP_TEXT][:reasons.MAX_REASONS - 1] + [ACCESSIBLE_STEP_UP_TEXT]
        elif d.action == "step_up" and not any(STEP_UP_MARK in t for t in texts):
            # say what the step-up is: append when there is room, otherwise in place of the lowest-ranked reason
            texts = texts[:reasons.MAX_REASONS - 1] + [STEP_UP_TEXT]
        return {
            "agent_class": agent_class,
            "trust_score": trust,
            "action": d.action,
            "reasons": texts,
            "review_queue": d.review_queue,
            "cadence_only": d.cadence_only,
            "friction_capped": d.friction_capped,
            "p_fraud": p_fraud,
            "p_fraud_raw": pr["p_fraud_raw"],
            "class_probs": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
            "model_action": d.model_action,
            "cost_optimal_action": d.cost_optimal,
            "guard": d.guard,
            "overridden_by": list(d.overridden_by),
            "expected_costs": d.expected_costs,
            "chosen_by": d.chosen_by,
            "p_policy": d.p_policy,
            "analyst_counterfactual": policy.counterfactual(d, d.p_policy, amount_inr,
                                                            codes, self.costs, **self.waiver),
            "amount_inr": float(amount_inr),
            "codes": codes,
        }

    def _class_reason(self, cls: str, conf: float, x_all: np.ndarray, shap1, k: int) -> str:
        head = f"Classified as {CLASS_NAME[cls]} ({100 * conf:.0f}% confidence)"
        if shap1 is None:
            return head
        col = shap1[:, k]
        top = [j for j in np.argsort(-col) if col[j] > 0
               and not no_signal(self.features[j], float(x_all[self._idx[j]]),
                                 self.human_medians.get(self.features[j]))][:2]
        if not top:
            return head
        parts = []
        for j in top:
            name = self.features[j]
            parts.append(feature_phrase(name, float(x_all[self._idx[j]]), self.human_medians.get(name), True))
        return head + "; strongest signs: " + "; ".join(parts)

    # -- public scoring API
    def history_for(self, account_id: str | None) -> AccountHistory | None:
        return self.histories.get(account_id) if account_id else None

    def ledger_for(self, account_id: str | None) -> MandateLedger | None:
        # artefacts pickled before the mandate ledger existed have no `ledgers` attribute
        return getattr(self, "ledgers", {}).get(account_id) if account_id else None

    def new_state(self, account_id: str | None = None) -> SessionState:
        # artefacts pickled before the registry was wired in have no `registry` attribute
        return SessionState(mandate_key=self.mandate_key, history=self.history_for(account_id),
                            ledger=self.ledger_for(account_id), registry=getattr(self, "registry", None))

    def score(self, events: Iterable[Any], *, details: bool = False):
        """Score one session's time-ordered events. Returns a ScoreResponse (or (ScoreResponse, details)).

        The decision is taken at decision_prefix(events): events after the last txn_initiate are ignored."""
        t0 = time.perf_counter()
        events = list(events)
        if not events:
            raise ValueError("score() needs at least one event")
        events = decision_prefix(events)
        st = self.new_state(_get(events[0], "account_id"))
        amount = 0.0
        for ev in events:
            st.update(ev)
            if _get(ev, "type") == "txn_initiate":
                amount += float(_get(ev, "amount_inr") or 0.0)
        out = self.decide(np.asarray(st.vector(), dtype=float), amount, st.reason_codes(), st.reason_details(),
                          paid_transfer=st.paid_transfer, bare_transfer=st.bare_transfer)
        out["mandate_check"] = mandate_check(st, out)
        _clamp_counterfactual(st, out)
        resp = _response(out, t0)
        return (resp, out) if details else resp

    def session(self, account_id: str | None = None) -> "IncrementalScorer":
        return IncrementalScorer(self, account_id)


def mandate_check(st: SessionState, out: Mapping[str, Any]) -> dict | None:
    """Added response field (docs/SCHEMA.md): the mandate's clauses marked from the codes the policy saw. Display
    only; it is built after the decision and changes nothing in it."""
    return mandate_mod.mandate_slip(st.payload, out.get("codes") or [], error=st.mandate_error,
                                    present=st.mandate_seen, agent=bool(st.agent_ids), checked=st.mandate_txns > 0)


def _clamp_counterfactual(st: SessionState, out: dict) -> None:
    """Analyst counterfactual capped at the valid mandate's remaining limit (kya.policy.clamp_to_mandate)."""
    if not st.mandate_headroom or out.get("analyst_counterfactual") is None:
        return
    slip = out.get("mandate_check") or {}
    if slip.get("status") not in ("valid", "verified"):
        return
    out["analyst_counterfactual"] = policy.clamp_to_mandate(out["analyst_counterfactual"], out["action"],
                                                            out["p_fraud"],
                                                            out["amount_inr"], st.mandate_headroom)


def _response(out: dict, t0: float) -> ScoreResponse:
    # the brief's five fields, then the documented additions (docs/SCHEMA.md); receipt_id is set by whoever appends
    # the decision to a receipt log (kya.api), so a bare score() call returns None
    return ScoreResponse(agent_class=out["agent_class"], trust_score=out["trust_score"], action=out["action"],
                         reasons=out["reasons"], review_queue=out["review_queue"],
                         expected_costs_inr={a: round(float(v), 2) for a, v in out["expected_costs"].items()},
                         chosen_by=out["chosen_by"], analyst_counterfactual=out["analyst_counterfactual"],
                         receipt_id=out.get("receipt_id"), mandate_check=out.get("mandate_check"),
                         class_confidence=round(float(out["class_probs"][out["agent_class"]]), 4),
                         latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))


class IncrementalScorer:
    """Re-score after every event: the feature state is updated in O(1), then one model pass runs.

    Same decision point as score(): once a txn_initiate has been seen, later events are held in `pending` and the
    last decision is returned unchanged; they are applied when the next txn_initiate arrives. So after any prefix
    of a session, the answer equals score() on that prefix.
    """

    def __init__(self, model: KYAModel, account_id: str | None = None):
        self.model = model
        self.account_id = account_id
        self.state: SessionState | None = None if account_id is None else model.new_state(account_id)
        self.amount = 0.0
        self.n = 0
        self.last: dict | None = None
        self.pending: list = []
        self.seen_txn = False

    def update(self, event: Any, *, details: bool = False):
        t0 = time.perf_counter()
        if self.state is None:
            self.account_id = _get(event, "account_id")
            self.state = self.model.new_state(self.account_id)
        self.n += 1
        is_txn = _get(event, "type") == "txn_initiate"
        if self.seen_txn and not is_txn and self.last is not None:
            self.pending.append(event)  # after the decision point: held until the next txn_initiate
            resp = _response(self.last, t0)
            return (resp, self.last) if details else resp
        for ev in self.pending:
            self.state.update(ev)
        self.pending.clear()
        self.state.update(event)
        if is_txn:
            self.seen_txn = True
            self.amount += float(_get(event, "amount_inr") or 0.0)
        out = self.model.decide(np.asarray(self.state.vector(), dtype=float), self.amount,
                                self.state.reason_codes(), self.state.reason_details(),
                                paid_transfer=self.state.paid_transfer, bare_transfer=self.state.bare_transfer)
        out["mandate_check"] = mandate_check(self.state, out)
        _clamp_counterfactual(self.state, out)
        self.last = out
        resp = _response(out, t0)
        return (resp, out) if details else resp


# ----------------------------------------------------------------------------------------------- training
def _fit_isotonic(raw: np.ndarray, y: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y)


def stage2_train_oof(X2_tr: np.ndarray, y2_tr: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]],
                     params2: Mapping[str, Any], train_weights: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold raw stage-2 scores on train, using the same account-grouped folds as the stage-1 OOF step.

    X2_tr already holds out-of-fold stage-1 probabilities, so each held-out fold's stage-1 inputs came from a model
    that did not see that fold. Used only by the pooled calibration candidates and the development diagnosis."""
    out = np.zeros(len(y2_tr))
    for a, b in folds:
        weights = None if train_weights is None else train_weights[a]
        m = _fit_tree(params2, X2_tr[a], y2_tr[a], weights)
        out[b] = m.predict_proba(X2_tr[b])[:, 1]
    return out

def exposure_weights(amounts):
    """Bound the influence of large, decision-time payments regardless of fraud label."""
    values = np.asarray(amounts, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("expected finite nonnegative decision amounts")
    return np.minimum(5.0, np.sqrt(1.0 + values / 1000.0))


def balanced_calibration_weights(sources: np.ndarray) -> np.ndarray:
    """Equalise recorded and simulated human mass in the pooled calibration sample."""
    recorded = sources == "consented_human"
    simulated = sources == "simulated_human"
    if not recorded.any() or not simulated.any():
        raise ValueError("balanced calibration needs both human sources")
    return np.where(recorded, simulated.sum() / recorded.sum(), 1.0)


def train(X: np.ndarray, metas: Sequence[Mapping], split_of: Mapping[str, str], *,
          drop: Iterable[str] = (), use_mandate_rules: bool = True, mandate_key: str | None = None,
          histories: Mapping[str, AccountHistory] | None = None, grid: Sequence[dict] = GRID,
          ledgers: Mapping[str, MandateLedger] | None = None, registry: AgentRegistry | None = None,
          risk_calibration: str = DEFAULT_RISK_CALIBRATION, keep_dev_scores: bool = False,
          class_method: str = DEFAULT_CLASS_METHOD, log=print, recorded_weight: float = 1.0,
          weight_exposure: bool = False, balance_calibration: bool = False, fixed_spec: Mapping | None = None) -> KYAModel:
    """Fit both stages on train, choose hyperparameters and calibrate on val. Test rows are never touched.

    recorded_weight applies to both stages and their grouped fits on train only. balance_calibration
    reweights only the pooled fraud calibrator. fixed_spec pins stage parameters and the risk floor
    to an existing results model record. None of these options adds source information to inference.

    ``risk_calibration`` picks the stage-2 calibrator (RISK_CALIBRATIONS; DEFAULT_RISK_CALIBRATION is the scorer
    selected on development data, REFERENCE_RISK_CALIBRATION the earlier one).
    ``class_method`` picks the stage-1 variant (CLASS_METHODS; the default is the reference scorer).
    ``keep_dev_scores`` attaches train/val raw scores to the returned model as ``dev_scores`` (not saved) for
    eval/dev_select.py."""
    if risk_calibration not in RISK_CALIBRATIONS:
        raise ValueError(f"unknown risk calibration {risk_calibration!r}; choose from {RISK_CALIBRATIONS}")
    if class_method not in CLASS_METHODS:
        raise ValueError(f"unknown class method {class_method!r}; choose from {CLASS_METHODS}")
    names = feature_names()
    drop = set(drop)
    unknown = drop - set(names)
    if unknown:
        raise ValueError(f"unknown features to drop: {sorted(unknown)}")
    feats = [f for f in names if f not in drop]
    idx = [names.index(f) for f in feats]
    split = np.array([split_of[m["session_id"]] for m in metas])
    tr, va = split == "train", split == "val"
    if not tr.any() or not va.any():
        raise ValueError("need train and val sessions")
    Xf = X[:, idx]
    y1 = np.array([CLASSES.index(m["agent_class"]) for m in metas])
    y2 = np.array([1 if m["is_fraud"] else 0 for m in metas])
    groups = np.array([m["account_id"] for m in metas])
    frameworks = np.array([m.get("framework", "") for m in metas])

    if not np.isfinite(recorded_weight) or recorded_weight <= 0:
        raise ValueError("recorded_weight must be finite and positive")
    weights = None
    if recorded_weight != 1 or balance_calibration:
        sources = np.array([m.get("source", "") for m in metas])
    if recorded_weight != 1:
        weights = np.where(np.isin(sources[tr], ["consented_human", "real_agent"]), recorded_weight, 1.0)
    if balance_calibration and not risk_calibration.endswith("_pooled"):
        raise ValueError("balanced calibration requires pooled calibration")
    grid1 = grid if fixed_spec is None else (fixed_spec["stage1_params"],)
    grid2 = grid if fixed_spec is None else (fixed_spec["stage2_params"],)

    # stage 1: grid on val, isotonic on val, out-of-fold probabilities on train (kya.model.fit_stage1)
    s1 = fit_stage1(Xf, feats, y1, groups, tr, va, method=class_method, grid=grid1,
                    frameworks=frameworks, log=log, train_weights=weights)
    stage1, params1, ll1, cal1 = s1["stage1"], s1["params"], s1["logloss"], s1["cal1"]
    oof, folds, raw1_va = s1["oof"], s1["folds"], s1["raw1_va"]
    Xtr = Xf[tr]
    X2_tr = np.hstack([Xtr, oof])
    X2_va = np.hstack([Xf[va], raw1_va])

    # Only the fraud estimator sees payment weights, including its inner grouped fits.
    risk_weights = weights
    if weight_exposure:
        exposure = exposure_weights([metas[i]["decision_amount_inr"] for i in np.flatnonzero(tr)])
        risk_weights = exposure if weights is None else weights * exposure
    best = None
    for params in grid2:
        m2 = _fit_tree(params, X2_tr, y2[tr], risk_weights)
        ll = _logloss(y2[va], m2.predict_proba(X2_va))
        if best is None or ll < best[0]:
            best = (ll, params, m2)
    ll2, params2, stage2 = best
    log(f"stage 2: val log-loss {ll2:.4f} with {params2}")

    # calibration: isotonic on val for the class probabilities (fit_stage1); p_fraud per risk_calibration, on val
    # or on val plus out-of-fold train scores (never test)
    raw2_va = stage2.predict_proba(X2_va)[:, 1]
    raw2_oof = (stage2_train_oof(X2_tr, y2[tr], folds, params2, risk_weights)
                if keep_dev_scores or risk_calibration.endswith("_pooled") else None)
    if risk_calibration.endswith("_pooled"):
        cal_weights = (balanced_calibration_weights(np.concatenate([sources[va], sources[tr]]))
                       if balance_calibration else None)
        cal2 = fit_risk_calibrator(risk_calibration, np.concatenate([raw2_va, raw2_oof]),
                                   np.concatenate([y2[va], y2[tr]]).astype(float), cal_weights)
    else:
        cal2 = fit_risk_calibrator(risk_calibration, raw2_va, y2[va].astype(float))

    # Lower floors qualify only when validation loses neither cost nor fraud containment.
    val_meta = [m for m, keep in zip(metas, va) if keep]
    probabilities = cal2.predict(raw2_va)
    def operating_point(floor):
        cost = allowed = friction = 0
        for m, probability in zip(val_meta, np.clip(probabilities, floor, 1 - P_FLOOR)):
            codes = m["mandate_codes"] if use_mandate_rules else []
            # chosen under the reference policy (no step-up waiver), so switching the waiver never changes training
            action = policy.decide(probability, m["decision_amount_inr"], codes, min_step_up_p=0.0).action
            cost += policy.DEFAULT_COSTS.cost(action, m["is_fraud"], m["amount_inr"])
            allowed += m["is_fraud"] and action == "allow"
            friction += not m["is_fraud"] and action == "step_up"
        return cost, allowed, friction

    if fixed_spec is not None:
        risk_floor = fixed_spec["risk_floor"]
    else:
        baseline = operating_point(P_FLOOR)
        options = [(baseline, P_FLOOR)]
        for floor in (0.0003, 0.0001):
            point = operating_point(floor)
            if all(a <= b for a, b in zip(point, baseline)):
                options.append((point, floor))
        _, risk_floor = min(options, key=lambda pair: (pair[0][2], pair[0][0], -pair[1]))

    # typical values of human training sessions, for reason text ("typical human session: ...")
    hum = tr & (y1 == CLASSES.index("human"))
    medians = {f: float(np.median(Xf[hum, j])) for j, f in enumerate(feats)} if hum.any() else {}
    oof_h = oof[(y1[tr] == CLASSES.index("human"))]
    for k, c in enumerate(PROB_COLS):
        medians[c] = float(np.median(oof_h[:, k])) if len(oof_h) else None

    info = {
        "trained_utc": None,  # left empty so the artefact is reproducible byte-for-byte in content
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "features": feats, "dropped": sorted(drop),
        "risk_floor": risk_floor, "stage1_params": params1, "stage2_params": params2,
        "stage1_val_logloss": ll1, "stage2_val_logloss": ll2,
        "model": "sklearn.ensemble.HistGradientBoostingClassifier",
        "calibration": "isotonic on val (stage 1 one-vs-rest, renormalised); stage 2 "
                       f"{RISK_CALIBRATION_TEXT[risk_calibration]}",
        "risk_calibration": risk_calibration,
        "explainer": "shap.TreeExplainer" if HAVE_SHAP else "none (shap missing)",
        "use_mandate_rules": use_mandate_rules,
    }
    if recorded_weight != 1:
        info["recorded_weight"] = recorded_weight
    if weight_exposure:
        info["weight_exposure"] = True
    if balance_calibration:
        info["balance_calibration"] = True
    blend = RULE_BLEND_WEIGHT if class_method == "rule_blend" else 0.0
    if class_method != DEFAULT_CLASS_METHOD:
        info["class_method"] = class_method
        info["class_excluded_extra"] = list(s1["pruned"])
        info["class_blend"] = blend
    model = KYAModel(feats, stage1, cal1, stage2, cal2, medians, mandate_key=mandate_key, histories=histories,
                     use_mandate_rules=use_mandate_rules, info=info, class_blend=blend, ledgers=ledgers,
                     registry=registry)
    if keep_dev_scores:
        model.dev_scores = {
            "val_index": np.flatnonzero(va), "val_raw": raw2_va,
            "train_index": np.flatnonzero(tr), "train_oof_raw": raw2_oof,
        }
    return model


def train_from_data(data_dir: str | Path = DATA_DIR, out_path: str | Path | None = MODEL_PATH, log=print,
                    dataset=None, risk_calibration: str = DEFAULT_RISK_CALIBRATION,
                    class_method: str = DEFAULT_CLASS_METHOD, *, a5_cap100: bool = False) -> KYAModel:
    """Build features from data_dir, train, and save to out_path (None: do not save)."""
    d = Path(data_dir)
    options = {}
    if a5_cap100:
        if out_path is not None and Path(out_path).resolve() == MODEL_PATH.resolve():
            raise ValueError("use a separate output for A5-cap100")
        if risk_calibration != "beta_pooled" or class_method != "reference":
            raise ValueError("A5-cap100 requires beta_pooled and reference classification")
        manifest = json.loads((d / "split.json").read_text())
        if manifest["sessions"].get("test") or manifest["accounts"].get("test"):
            raise ValueError("A5-cap100 requires a development-only export")
        # Use the same pinned trees and risk floor as the account-held study.
        spec = json.loads((ROOT / "eval/fit-spec.json").read_text())["model"]
        options = dict(recorded_weight=5, fixed_spec=spec)
    histories = load_histories(d / "history.json")
    ledgers = load_ledgers(d / "history.json")
    registry = load_registry(d / "registry.json")
    key = load_mandate_key(d / "split.json")
    t = time.perf_counter()
    if dataset is None:
        # The training entry point must never featurise held-out sessions.
        from eval.dev_select import build_dev_dataset
        X, metas, split_of, _, _ = build_dev_dataset(d)
    else:
        X, metas, split_of = dataset
    if a5_cap100:
        sources = {m.get("source") for m in metas if split_of[m["session_id"]] == "train"}
        if not {"consented_human", "real_agent"} <= sources:
            raise ValueError("A5-cap100 needs consented humans and real agents in train")
    log(f"features: {X.shape[0]} sessions x {X.shape[1]} features in {time.perf_counter() - t:.1f} s")
    t = time.perf_counter()
    model = train(X, metas, split_of, mandate_key=key, histories=histories, ledgers=ledgers, registry=registry,
                  log=log, risk_calibration=risk_calibration, class_method=class_method, **options)
    if a5_cap100:
        model.info["profile"] = "A5-cap100"
        model.info["step_up_waiver"] = dict(min_step_up_p=0.01, max_waived_loss_inr=100.0)
    model.info["data_fingerprint"] = data_fingerprint(d)
    log(f"trained in {time.perf_counter() - t:.1f} s")
    if out_path is not None:
        p = model.save(out_path)
        log(f"saved {p} ({p.stat().st_size / 1024:.0f} KiB)")
    return model


_DEFAULT: KYAModel | None = None


def load_default(path: str | Path | None = None) -> KYAModel:
    """The model at KYA_MODEL or models/kya_model.joblib (cached)."""
    global _DEFAULT
    if _DEFAULT is None:
        p = Path(path or os.environ.get("KYA_MODEL") or MODEL_PATH)
        if not p.exists():
            raise FileNotFoundError(f"no trained model at {p}; run `make train`")
        _DEFAULT = KYAModel.load(p)
    return _DEFAULT


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m kya.model", description="train the KYA stage-1/stage-2 models")
    ap.add_argument("--data", help="bundle directory (data/dev for A5-cap100, otherwise data)")
    ap.add_argument("--out", help="model file (defaults to a separate file for A5-cap100)")
    ap.add_argument("--a5-cap100", action="store_true",
                    help="train the development profile with fivefold recording weight and bounded waiver")
    ap.add_argument("--risk-calibration", choices=RISK_CALIBRATIONS, default=DEFAULT_RISK_CALIBRATION,
                    help="stage-2 calibrator (default: the scorer selected on development data)")
    ap.add_argument("--class-method", choices=CLASS_METHODS, default=DEFAULT_CLASS_METHOD,
                    help="stage-1 variant; anything but the default is a development candidate")
    args = ap.parse_args(argv)
    out = args.out or (A5_MODEL_PATH if args.a5_cap100 else MODEL_PATH)
    data = args.data or (DATA_DIR / "dev" if args.a5_cap100 else DATA_DIR)
    train_from_data(data, out, risk_calibration=args.risk_calibration, class_method=args.class_method,
                    a5_cap100=args.a5_cap100)


if __name__ == "__main__":
    # Under `python -m kya.model` this file is __main__; train through the importable module so the pickled
    # artefact refers to kya.model.KYAModel, not __main__.KYAModel.
    from kya.model import main as _main

    _main()
