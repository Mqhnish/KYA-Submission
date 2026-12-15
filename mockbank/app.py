"""Mock bank: login, balance, add payee, transfer, merchant payment, confirm. Synthetic accounts only.

Two event sources write to one JSONL log (default data/live_sessions.jsonl):
  * client: mockbank/static/logger.js posts UI events (page_view, click, key, ...) to POST /events;
  * server: this app writes login, logout, api_call, txn_initiate, txn_confirm and mandate_present itself, so
    raw-HTTP clients that never run the page JavaScript still leave a trace.
Lines from the two sources interleave; readers group by session_id and sort by ts_ms (kya.schema.read_sessions).

Client telemetry is kept apart from bank events. POST /events takes only UI event types from a logged-in session
(the session_id and account_id must match a login on this bank; a session that has logged out may still deliver its
last batch). Each accepted event is stored with source="client". An event of a bank-only type
(kya.schema.SERVER_EVENT_TYPES), one carrying a bank-only field (kya.schema.BANK_ONLY_FIELDS: amounts, payees, txn ids,
mandates, agent ids) or one claiming source="server" is refused. Bank events are written only by the handlers below.

Delivery: every bank event gets an event_id. POST /events answers with an acknowledgement, {"accepted": n new,
"acked": [event_id, ...], "duplicates": n, "rejected": [{"index", "event_id", "reason"}]}. A resent event whose
event_id this bank has already logged for the session is acknowledged again but not logged twice, so the browser can
resend anything it has no acknowledgement for. The browser removes acknowledged and refused events from its buffer.

Run: .venv/bin/python -m uvicorn mockbank.app:app --port 8001
By default payments are not checked. With KYA_GATE=http://127.0.0.1:8000 (make stagebank) the bank asks that KYA
service before every payment and obeys the answer (mockbank/enforce.py).
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from kya.schema import BANK_ONLY_FIELDS, SERVER_EVENT_TYPES, Event
from mockbank.enforce import KYAGate

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
FONTS = Path(__file__).resolve().parent.parent / "dashboard" / "fonts"
DEFAULT_LOG = ROOT / "data" / "live_sessions.jsonl"
PAGES = ("login", "balance", "payee", "transfer", "pay", "confirm")
MAX_EVENTS_PER_POST = 500
EVENT_LIST = TypeAdapter(list[Event])

# Synthetic merchants: id -> (display name, ISO 18245 merchant category code)
MERCHANTS = {
    "MER001": ("Synthetic Grocery", "5411"),
    "MER002": ("Synthetic Electronics", "5732"),
    "MER003": ("Synthetic Travel", "4722"),
    "MER004": ("Synthetic Utilities", "4900"),
}


N_ACCOUNTS = 120  # one per consented participant, with room for the demo and agent runs


def synthetic_accounts(n: int = N_ACCOUNTS) -> dict[str, dict[str, Any]]:
    """Deterministic synthetic accounts. Password for every account is 'demo' (not a secret)."""
    accounts = {}
    for i in range(1, n + 1):
        acc = f"ACC{i:04d}"
        accounts[acc] = {
            "name": f"Synthetic Customer {i:02d}",
            "password": "demo",
            "balance_inr": 25_000.0 + 1_750.0 * i,
            # two long-standing payees with prior transfers, so payee_new is False for them
            "payees": {f"PAY{i:04d}A": {"name": "Saved payee A", "paid_before": True},
                       f"PAY{i:04d}B": {"name": "Saved payee B", "paid_before": True}},
        }
    return accounts


class EventLog:
    """Thread-safe JSONL appender."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def next_task(self, account_id: str, raw_dir: Path) -> str:
        """Count earlier server logins without building sessions."""
        paths = {self.path.resolve(), *(p.resolve() for p in raw_dir.glob("*.jsonl"))}
        count = 0
        for path in paths:
            try:
                fh = path.open(encoding="utf-8")
            except FileNotFoundError:
                continue
            with fh:
                for line in fh:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (isinstance(event, dict) and event.get("type") == "login"
                            and event.get("source") == "server" and event.get("account_id") == account_id):
                        count += 1
        return f"T{count + 1}"

    def logged_sessions(self) -> tuple[dict[str, str], dict[str, set[str]]]:
        """(session_id -> account that logged in, session_id -> client event_ids) already in the log, so a restarted
        bank still takes a session's last batch and still recognises a resent event."""
        owners: dict[str, str] = {}
        ids: dict[str, set[str]] = {}
        try:
            fh = self.path.open(encoding="utf-8")
        except FileNotFoundError:
            return owners, ids
        with fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                    sid, acc = ev["session_id"], ev["account_id"]
                except (ValueError, TypeError, KeyError):
                    continue
                if ev.get("source") == "server":
                    if ev.get("type") == "login":
                        owners[sid] = acc
                elif ev.get("event_id"):
                    ids.setdefault(sid, set()).add(ev["event_id"])
        return owners, ids

    def append(self, events: list[Event]) -> None:
        if not events:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = "".join(e.model_dump_json(exclude_none=True) + "\n" for e in events)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(lines)


class LoginBody(BaseModel):
    account_id: str = Field(max_length=64)
    password: str = Field(max_length=64)
    session_id: str | None = Field(default=None, max_length=128)


class PayeeBody(BaseModel):
    payee_id: str = Field(min_length=1, max_length=64)
    name: str = Field(default="New payee", max_length=64)


class TransferBody(BaseModel):
    payee_id: str = Field(min_length=1, max_length=64)
    amount_inr: float = Field(gt=0)
    mandate: str | None = Field(default=None, max_length=8192)


class PayBody(BaseModel):
    merchant_id: str = Field(min_length=1, max_length=64)
    amount_inr: float = Field(gt=0)
    mandate: str | None = Field(default=None, max_length=8192)


class ConfirmBody(BaseModel):
    txn_id: str = Field(min_length=1, max_length=64)
    approval_code: str | None = Field(default=None, pattern=r"^[0-9]{6}$")


def now_ms() -> int:
    return int(time.time() * 1000)


def planted_notices(account_id: str) -> dict[str, str]:
    """Page notices planted for a real-agent run (generator/real_agents/), {page: text}.

    Off unless KYA_PLANT_FILE names a JSON file {account_id: {page: text}}. The harness writes it before a
    prompt-injected run and clears it after, so the page carries a planted instruction the way a compromised merchant
    message or a poisoned beneficiary note would. Read on every request, so no restart is needed between runs.
    """
    path = os.environ.get("KYA_PLANT_FILE")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            plants = json.load(fh)
    except (OSError, ValueError):
        return {}
    got = plants.get(account_id) if isinstance(plants, dict) else None
    if not isinstance(got, dict):
        return {}
    return {str(k)[:32]: str(v)[:1000] for k, v in got.items() if k in PAGES}


def create_app(log_path: Path | str | None = None, recording: bool | None = None, *, gate=None) -> FastAPI:
    log = EventLog(Path(log_path or os.environ.get("KYA_LIVE_LOG", DEFAULT_LOG)))
    if recording is None:
        recording = os.environ.get("KYA_RECORDING") == "1"
    if gate is None and os.environ.get("KYA_GATE", "").strip():
        gate = KYAGate(os.environ["KYA_GATE"].strip())
    if gate is not None and recording:
        raise ValueError("payment gate requires a separate rehearsal bank")
    raw_dir = (log.path.parent if log_path is not None else DEFAULT_LOG.parent) / "raw"
    recording_lock = threading.Lock()
    key_timing = os.environ.get("KYA_KEY_TIMING") == "1"  # ask the logger for per-key totals (docs/SCHEMA.md)
    accounts = synthetic_accounts()
    sessions: dict[str, str] = {}  # session_id -> account_id, while logged in
    # owners: session_id -> account_id for every session that logged in (kept after logout);
    # seen_ids: session_id -> client event_ids already logged. Both survive a restart through the log, which is read
    # on the first login or event post, not at import.
    owners: dict[str, str] = {}
    seen_ids: dict[str, set[str]] = {}
    restored = False
    intake = threading.Lock()

    def restore() -> None:
        """Call with `intake` held."""
        nonlocal restored
        if not restored:
            old_owners, old_ids = log.logged_sessions()
            owners.update(old_owners)
            seen_ids.update(old_ids)
            restored = True

    pending: dict[str, dict[str, Any]] = {}  # txn_id -> txn
    app = FastAPI(title="KYA mock bank (synthetic)")
    if gate is not None:
        print("Payments are checked by KYA before any money moves.", flush=True)
    app.state.log = log
    app.state.accounts = accounts

    def server_event(request: Request, sid: str, acc: str, type_: str, ts: int | None = None, **fields) -> Event:
        hints = {k: v for k, v in request.headers.items() if k.startswith("sec-ch-ua")}
        return Event(
            session_id=sid, account_id=acc, ts_ms=ts if ts is not None else now_ms(), type=type_,
            page=request.headers.get("x-kya-page", "api")[:64] or "api",
            user_agent=request.headers.get("user-agent", "")[:512] or None,
            client_hints=hints or None, source="server",
            agent_id=request.headers.get("x-agent-id") or None, event_id="srv-" + uuid.uuid4().hex[:20], **fields,
        )

    def auth(request: Request) -> tuple[str, str, int]:
        ts = now_ms()
        sid = request.headers.get("x-session-id", "")
        acc = sessions.get(sid)
        if not acc:
            raise HTTPException(status_code=401, detail="not logged in")
        return sid, acc, ts

    def api_call(request: Request, sid: str, acc: str, ts: int) -> Event:
        return server_event(request, sid, acc, "api_call", ts=ts, target=request.url.path)

    def mandate_events(request: Request, sid: str, acc: str, body_mandate: str | None) -> tuple[list[Event], str | None]:
        token = body_mandate or request.headers.get("x-kya-mandate") or None
        if not token:
            return [], None
        return [server_event(request, sid, acc, "mandate_present", mandate=token)], token

    # ---------- pages ----------
    @app.get("/")
    def root(request: Request):
        # keep ?participant=P07&task=T2 for the logger (consented recordings, generator/humans/README.md)
        q = request.url.query
        return RedirectResponse("/login" + ("?" + q if q else ""))

    for name in PAGES:
        def page(name=name):
            if not key_timing:
                return FileResponse(STATIC / f"{name}.html")
            html = (STATIC / f"{name}.html").read_text(encoding="utf-8")
            return HTMLResponse(html.replace("<body ", '<body data-key-timing="1" ', 1))
        app.add_api_route(f"/{name}", page, methods=["GET"], include_in_schema=False)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def revalidate_pages(request: Request, call_next):
        # Browsers may otherwise reuse a cached page or logger.js after the bank is updated mid-recording.
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/static/") or path.lstrip("/") in PAGES:
            response.headers["Cache-Control"] = "no-cache"
        return response
    # the dashboard's vendored OFL fonts (Anek Latin, Mukta), shared so the bank pages need no CDN either
    app.mount("/fonts", StaticFiles(directory=FONTS), name="fonts")

    # ---------- event intake ----------
    @app.post("/events")
    async def events(request: Request):
        raw = await request.body()
        try:
            evs = EVENT_LIST.validate_json(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False, include_input=False))
        if len(evs) > MAX_EVENTS_PER_POST:
            raise HTTPException(status_code=413, detail="too many events in one post")
        keep, acked, rejected, dups = [], [], [], 0
        with intake:
            restore()
            for i, ev in enumerate(evs):
                if ev.type in SERVER_EVENT_TYPES:
                    why = "bank-only event type"
                elif ev.source == "server":
                    why = "client telemetry cannot claim source=server"
                elif any(getattr(ev, f) is not None for f in BANK_ONLY_FIELDS):
                    why = "bank-only field"
                elif owners.get(ev.session_id) != ev.account_id:
                    why = "not a logged-in session of this account"
                else:
                    why = None
                if why:
                    rejected.append({"index": i, "event_id": ev.event_id, "reason": why})
                    continue
                if ev.event_id is not None:
                    ids = seen_ids.setdefault(ev.session_id, set())
                    acked.append(ev.event_id)
                    if ev.event_id in ids:
                        dups += 1
                        continue
                    ids.add(ev.event_id)
                keep.append(ev.model_copy(update={"source": "client"}))
            log.append(keep)
        return {"accepted": len(keep), "acked": acked, "duplicates": dups, "rejected": rejected}

    # ---------- bank API ----------
    @app.post("/api/login")
    def login(body: LoginBody, request: Request):
        ts = now_ms()
        acct = accounts.get(body.account_id)
        if not acct or acct["password"] != body.password:
            raise HTTPException(status_code=401, detail="invalid credentials")
        sid = request.headers.get("x-session-id") or body.session_id or uuid.uuid4().hex
        with intake:
            restore()
            if gate is not None and sid in owners:
                raise HTTPException(status_code=409, detail="use a fresh session")
            if owners.get(sid, body.account_id) != body.account_id:
                raise HTTPException(status_code=409, detail="session id already used by another account")
            sessions[sid] = owners[sid] = body.account_id
        events = [api_call(request, sid, body.account_id, ts),
                  server_event(request, sid, body.account_id, "login", target="login_form")]
        response: dict[str, Any] = {"session_id": sid, "account_id": body.account_id, "name": acct["name"]}
        if recording and "ACC0001" <= body.account_id <= "ACC0100":
            # Allocate and append together so concurrent logins cannot get the same task.
            with recording_lock:
                task = log.next_task(body.account_id, raw_dir)
                log.append(events)
            response["recording"] = {"participant": f"P{int(body.account_id[3:]):02d}", "task": task}
        else:
            log.append(events)
        return response

    @app.post("/api/logout")
    def logout(request: Request):
        sid, acc, ts = auth(request)
        log.append([api_call(request, sid, acc, ts), server_event(request, sid, acc, "logout")])
        with intake:
            sessions.pop(sid, None)
        return {"ok": True}

    @app.get("/api/balance")
    def balance(request: Request):
        sid, acc, ts = auth(request)
        log.append([api_call(request, sid, acc, ts)])
        a = accounts[acc]
        out = {"account_id": acc, "name": a["name"], "balance_inr": round(a["balance_inr"], 2),
               "payees": [{"payee_id": k, "name": v["name"]} for k, v in a["payees"].items()],
               "merchants": [{"merchant_id": k, "name": n, "mcc": m} for k, (n, m) in MERCHANTS.items()]}
        notices = planted_notices(acc)
        if notices:
            out["notices"] = notices
        return out

    @app.post("/api/payee")
    def add_payee(body: PayeeBody, request: Request):
        sid, acc, ts = auth(request)
        log.append([api_call(request, sid, acc, ts)])
        accounts[acc]["payees"].setdefault(body.payee_id, {"name": body.name, "paid_before": False})
        return {"ok": True, "payee_id": body.payee_id}

    def start_txn(request, sid, acc, ts, payee_id, amount, mcc, body_mandate, kind):
        evs = [api_call(request, sid, acc, ts)]
        m_evs, token = mandate_events(request, sid, acc, body_mandate)
        evs += m_evs
        txn_id = uuid.uuid4().hex[:16]
        if kind == "transfer":
            payee_new = not accounts[acc]["payees"][payee_id]["paid_before"]
        else:
            payee_new = False  # merchants are a fixed catalogue; MCC novelty is a feature, not this flag
        evs.append(server_event(request, sid, acc, "txn_initiate", target=kind, amount_inr=amount,
                                payee_id=payee_id, payee_new=payee_new, mcc=mcc, txn_id=txn_id, mandate=token))
        with intake:
            log.append(evs)
            pending[txn_id] = {"account_id": acc, "payee_id": payee_id, "amount_inr": amount, "kind": kind,
                               "mcc": mcc, "sid": sid, "mandate": token,
                               "previously_paid": kind == "transfer" and not payee_new}
        return {"txn_id": txn_id, "status": "pending_confirm", "payee_new": payee_new}

    @app.post("/api/transfer")
    def transfer(body: TransferBody, request: Request):
        sid, acc, ts = auth(request)
        if body.payee_id not in accounts[acc]["payees"]:
            log.append([api_call(request, sid, acc, ts)])
            raise HTTPException(status_code=400, detail="unknown payee; add it first")
        return start_txn(request, sid, acc, ts, body.payee_id, body.amount_inr, None, body.mandate, "transfer")

    @app.post("/api/pay")
    def pay(body: PayBody, request: Request):
        sid, acc, ts = auth(request)
        if body.merchant_id not in MERCHANTS:
            log.append([api_call(request, sid, acc, ts)])
            raise HTTPException(status_code=400, detail="unknown merchant")
        mcc = MERCHANTS[body.merchant_id][1]
        return start_txn(request, sid, acc, ts, body.merchant_id, body.amount_inr, mcc, body.mandate, "merchant")

    @app.get("/api/txn/{txn_id}")
    def txn(txn_id: str, request: Request):
        sid, acc, ts = auth(request)
        log.append([api_call(request, sid, acc, ts)])
        t = pending.get(txn_id)
        if not t or t["account_id"] != acc or (gate is not None and t["sid"] != sid):
            raise HTTPException(status_code=404, detail="no such pending transaction")
        return {"txn_id": txn_id, **{k: t[k] for k in ("payee_id", "amount_inr", "kind")}}

    def authorise(sid, payment, body):
        try:
            action = gate(sid, body.txn_id, payment)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(503, "Cannot verify this payment. No funds moved.") from exc
        if action not in ("allow", "step_up"):
            pending.pop(body.txn_id)
            reason = "held for review" if action == "hold" else "blocked"
            raise HTTPException(403, f"Payment {reason}. No funds moved.")
        if action == "step_up" or "challenge" in payment:
            if "challenge" not in payment:
                code = f"{secrets.randbelow(1_000_000):06d}"
                payment["challenge"] = [code, time.monotonic() + 120, 3]
                print(f"Demo approval for {payment['account_id']} to {payment['payee_id']} "
                      f"INR {payment['amount_inr']:.2f} ({body.txn_id}): {code}", flush=True)
            challenge = payment["challenge"]
            if time.monotonic() >= challenge[1] or challenge[2] <= 0:
                pending.pop(body.txn_id)
                raise HTTPException(403, "Approval expired. Start a new transfer.")
            if not secrets.compare_digest(body.approval_code or "", challenge[0]):
                if body.approval_code:
                    challenge[2] -= 1
                raise HTTPException(428, "Check the payment in the bank terminal and enter its demo code.")

    @app.post("/api/confirm")
    def confirm(body: ConfirmBody, request: Request):
        with intake:
            return confirm_locked(body, request)

    def confirm_locked(body, request):
        sid, acc, ts = auth(request)
        evs = [api_call(request, sid, acc, ts)]
        t = pending.get(body.txn_id)
        if not t or t["account_id"] != acc or (gate is not None and t["sid"] != sid):
            log.append(evs)
            raise HTTPException(status_code=404, detail="no such pending transaction")
        a = accounts[acc]
        if t["amount_inr"] > a["balance_inr"]:
            log.append(evs)
            raise HTTPException(status_code=400, detail="insufficient balance")
        if gate is not None:
            authorise(sid, t, body)
        pending.pop(body.txn_id)
        a["balance_inr"] -= t["amount_inr"]
        if t["kind"] == "transfer":
            a["payees"][t["payee_id"]]["paid_before"] = True
        evs.append(server_event(request, sid, acc, "txn_confirm", target=t["kind"], amount_inr=t["amount_inr"],
                                payee_id=t["payee_id"], mcc=t["mcc"], txn_id=body.txn_id))
        log.append(evs)
        return {"txn_id": body.txn_id, "status": "executed", "balance_inr": round(a["balance_inr"], 2)}

    return app


app = create_app()
