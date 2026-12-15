"""KYA scoring service.

    make demo                       # local bank and scoring API on 127.0.0.1:8000
    POST /score                     {"events": [...]}  -> {agent_class, trust_score, action, reasons, latency_ms,
                                                           + documented additions: review_queue, expected_costs_inr,
                                                           chosen_by, analyst_counterfactual, receipt_id}
    POST /score/stream              {"session_id": ..., "events": [new events], "reset": false}
                                    incremental re-scoring: the server keeps the session's feature state
    POST /score/batch               {"sessions": [event lists or {"events": [...]}, ...]}
    GET  /dashboard                 live replay of sample test sessions (dashboard/index.html); ?live=1 shows the
                                    sessions happening now on the mock bank instead
    GET  /live/sessions             the most recently active sessions in the mock bank's log (KYA_LIVE_LOG)
    GET  /live/score/{session_id}   that session's events so far (time order) and POST /score on them
    GET  /dashboard/samples.json    the sample sessions (written by `make eval`)
    GET  /dashboard/fonts/...       the dashboard's vendored OFL fonts (dashboard/fonts/; no CDN at runtime)
    GET  /health
    GET  /ready                      200 when the model loads and the receipt log can sign; 503 names what failed

/score validates every event against kya.schema.Event (422 on invalid input, including NaN or infinite numbers; the
error body never echoes the input), sorts by timestamp and sequence, requires one session_id and account_id, and
returns exactly kya.schema.ScoreResponse: the brief's five fields plus the documented additions (docs/SCHEMA.md).
latency_ms is measured in-process by the scorer: features, both models, policy and reasons; it excludes HTTP, JSON
parsing and the receipt append.

Decision receipts (kya/receipts.py): every decision either endpoint computes is appended to a hash-chained JSONL log
signed with Ed25519, and the response's receipt_id is that entry's hash. The log is KYA_RECEIPTS (a file path) or
data/receipts/decisions.jsonl; KYA_RECEIPTS=off turns it off (receipt_id is then null). `make verify-receipts` checks
the chain. A /score/stream response for an event held back after the decision point repeats the last decision and its
receipt_id; no new entry is written for it.

Decision point: the decision is taken on the events up to and including the last txn_initiate (all events if there
is none), the same cut the models were trained and evaluated on (kya.model.decision_prefix). Events after the last
txn_initiate (the confirm page, logout) are accepted and ignored, so a caller may send the complete log.
/score/stream applies the same cut: after a txn_initiate, later events are held back and the last decision is
returned until the next txn_initiate arrives.

Event identity, order and retries (live path): events may carry event_id and seq (kya.schema). /score/stream ignores
an event whose event_id it has already applied in that session, so a client can resend a batch it has no answer for.
An event that sorts before one already applied (a late arrival) is merged in and the session is re-scored from its
first event, so the answer still equals /score on the same events; that decision gets a new receipt. The response
headers acknowledge delivery: X-KYA-Accepted (new events applied), X-KYA-Duplicates (ignored repeats) and
X-KYA-Revision (distinct events applied in this stream so far).

Live scores are cached by the log's revision for the session (kya.live), not by the event count, so a late event or a
resent one cannot be mistaken for a change or for no change. GET /live/score returns the revision with the events and
the score computed from exactly those events, and the dashboard keeps whichever response has the highest revision.

The model is loaded from KYA_MODEL or models/kya_model.joblib (`make train`).

Analyst counterfactual: the exact amount that would still be allowed is what a cap-probing agent wants, so
analyst_counterfactual is returned only to callers that send `X-KYA-Role: analyst` (the dashboard does). Every other
caller gets null. The header is a convention, not authentication; a bank would put this behind its own access control.
The receipt records the decision either way.

Trusted mandate issuer: the model carries the public key that signed the synthetic data (derived from a public seed
in generator/keys.py, so the data reproduces). KYA_MANDATE_PUBKEY (base64url Ed25519 public key) replaces it at
start-up, so a deployment trusts the bank's own issuer, whose private key never enters the repository.
"""

from __future__ import annotations

import copy
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from kya.live import LiveLog
from kya.model import IncrementalScorer, KYAModel, load_default
from kya.receipts import DEFAULT_LOG, InputDigest, ReceiptKeyError, ReceiptLog, decision_body
from kya.schema import Event, ScoreResponse, Session, dedupe_events, order_key, sort_events

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = ROOT / "dashboard"
MAX_STREAMS = 256  # incremental sessions kept in memory (least recently used are dropped)
MAX_LIVE_CACHE = 64  # live scores kept, one per session at its latest revision
ANALYST_HEADER = "x-kya-role"
MAX_BATCH_EVENTS = 25_000


def is_analyst(request: Request) -> bool:
    return request.headers.get(ANALYST_HEADER, "").strip().lower() == "analyst"


def for_caller(resp: ScoreResponse, request: Request) -> ScoreResponse:
    """Drop the analyst counterfactual unless the caller asked as an analyst."""
    if resp.analyst_counterfactual is None or is_analyst(request):
        return resp
    return resp.model_copy(update={"analyst_counterfactual": None})


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: list[Event] = Field(min_length=1)


score_input = TypeAdapter(ScoreRequest | list[Event])


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Validate items separately so one invalid session doesn't reject its neighbours.
    sessions: list[Any] = Field(min_length=1, max_length=50)


class BatchResult(BaseModel):
    index: int
    status: int
    score: ScoreResponse | None = None
    detail: str | list[dict] | None = None


class StreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)
    events: list[Event] = Field(min_length=1)
    reset: bool = False


class _Stream:
    """One /score/stream session: the scorer, every distinct event applied (time order) and their ids."""

    def __init__(self, scorer: IncrementalScorer):
        self.sc = scorer
        self.digest = InputDigest()
        self.events: list[Event] = []
        self.ids: set[str] = set()
        self.resp: ScoreResponse | None = None


def resolve_receipts(receipts: "ReceiptLog | str | Path | bool | None" = None) -> ReceiptLog | None:
    """A ReceiptLog, a path, False (off) or None (KYA_RECEIPTS, else data/receipts/decisions.jsonl; 'off' disables)."""
    if isinstance(receipts, ReceiptLog):
        return receipts
    if receipts is False:
        return None
    if receipts is None or receipts is True:
        env = os.environ.get("KYA_RECEIPTS")
        if env is not None and env.strip().lower() in ("", "0", "off", "false", "no"):
            return None
        receipts = env or DEFAULT_LOG
    return ReceiptLog(receipts)


def create_app(model: KYAModel | None = None, receipts: "ReceiptLog | str | Path | bool | None" = None,
               live_log: "LiveLog | str | Path | None" = None) -> FastAPI:
    app = FastAPI(title="Know Your Agent", version="1.0")
    state = {"model": model}
    live = live_log if isinstance(live_log, LiveLog) else LiveLog(live_log)
    live_cache: OrderedDict[str, tuple[int, ScoreResponse]] = OrderedDict()  # session_id -> (revision, response)
    app.state.live = live
    receipt_log = resolve_receipts(receipts)
    app.state.receipts = receipt_log

    def receipt(out: dict, resp: ScoreResponse, events: list[Event], digest: InputDigest, endpoint: str,
                m: KYAModel) -> ScoreResponse:
        if receipt_log is None:
            return resp
        rid = receipt_log.append(decision_body(out, resp, session_id=events[0].session_id,
                                               account_id=events[0].account_id, input_sha256=digest.hexdigest(),
                                               n_events=digest.n, model_info=m.info, endpoint=endpoint))
        out["receipt_id"] = rid  # a held-back stream event repeats this decision and its receipt
        return resp.model_copy(update={"receipt_id": rid})
    streams: OrderedDict[str, _Stream] = OrderedDict()
    lock = threading.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the input, which fails to encode for NaN / Infinity (500 instead of 422)
        detail = [{"type": e.get("type"), "loc": list(e.get("loc", ())), "msg": e.get("msg")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    def get_model() -> KYAModel:
        if state["model"] is None:
            try:
                state["model"] = load_default()
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        if not state.get("key_checked"):
            key = os.environ.get("KYA_MANDATE_PUBKEY", "").strip()
            if key:  # trust the bank's own issuer instead of the synthetic data's key (a copy: the caller's model is kept)
                state["model"] = copy.copy(state["model"])
                state["model"].mandate_key = key
            state["key_checked"] = True
        return state["model"]

    def check_session(events: list[Event]) -> list[Event]:
        events = sort_events(events)
        try:
            Session(events=events)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False, include_input=False))
        return events

    @app.get("/health")
    def health() -> dict:
        m = get_model()
        return {"ok": True, "features": len(m.features), "model": m.info.get("model")}

    @app.get("/ready")
    def ready() -> JSONResponse:
        """Readiness: the model loads and the receipt log can sign (key loaded or created, chain resumed). 503 names
        the failing part, so a bad key or log shows here before /score requests fail on it (remediation F11)."""
        out: dict = {"ready": True}
        try:
            out["model"] = get_model().info.get("model")
        except HTTPException as exc:
            out.update(ready=False, model_error=str(exc.detail))
        if receipt_log is None:
            out["receipts"] = "off"
        else:
            try:
                out["receipts"] = receipt_log.prepare()
            except (ReceiptKeyError, OSError, ValueError, KeyError) as exc:
                out.update(ready=False, receipts_error=f"{type(exc).__name__}: {exc}")
        return JSONResponse(status_code=200 if out["ready"] else 503, content=out)

    def score_session(req: ScoreRequest | list[Event], request: Request, endpoint: str) -> ScoreResponse:
        events = check_session(req if isinstance(req, list) else req.events)
        seen = {}
        for event in events:
            if event.event_id is None:
                continue
            previous = seen.setdefault(event.event_id, event)
            if previous != event:
                raise HTTPException(status_code=422, detail="Conflicting events share an event_id")
        events = dedupe_events(events)
        try:
            digest = InputDigest(events)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=422, detail="Events must contain finite, UTF-8 JSON values") from exc
        m = get_model()
        resp, out = m.score(events, details=True)
        return for_caller(receipt(out, resp, events, digest, endpoint, m), request)

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest | list[Event], request: Request) -> ScoreResponse:
        return score_session(req, request, "/score")

    @app.post("/score/batch", response_model=list[BatchResult])
    def score_batch(req: BatchRequest, request: Request) -> list[BatchResult]:
        event_lists = (item.get("events") if isinstance(item, dict) else item for item in req.sessions)
        if sum(len(events) for events in event_lists if isinstance(events, list)) > MAX_BATCH_EVENTS:
            raise HTTPException(status_code=422, detail=f"A batch may contain at most {MAX_BATCH_EVENTS} events")
        results = []
        for index, item in enumerate(req.sessions):
            try:
                session = score_input.validate_python(item)
                result = score_session(session, request, "/score/batch")
            except ValidationError as exc:
                detail = exc.errors(include_url=False, include_context=False, include_input=False)
                results.append(BatchResult(index=index, status=422, detail=detail))
            except HTTPException as exc:
                if exc.status_code != 422:
                    raise
                results.append(BatchResult(index=index, status=422, detail=exc.detail))
            else:
                results.append(BatchResult(index=index, status=200, score=result))
        return results

    @app.post("/score/stream", response_model=ScoreResponse)
    def score_stream(req: StreamRequest, request: Request, response: Response) -> ScoreResponse:
        events = check_session(req.events)
        if any(e.session_id != req.session_id for e in events):
            raise HTTPException(status_code=422, detail="events must belong to session_id")
        m = get_model()
        with lock:
            st = None if req.reset else streams.get(req.session_id)
            if st is None:
                st = _Stream(m.session(events[0].account_id))
            if st.sc.account_id != events[0].account_id:
                raise HTTPException(status_code=422, detail="account_id changed within the session")
            fresh = [e for e in dedupe_events(events) if e.event_id is None or e.event_id not in st.ids]
            streams[req.session_id] = st
            streams.move_to_end(req.session_id)
            while len(streams) > MAX_STREAMS:
                streams.popitem(last=False)
            late = bool(fresh and st.events and order_key(fresh[0]) < order_key(st.events[-1]))
            if late:  # merge in time order and re-score from the first event; one receipt for the new decision
                merged = sort_events(st.events + fresh)
                st.sc, st.digest = m.session(events[0].account_id), InputDigest()
                for ev in merged:
                    resp, out = st.sc.update(ev, details=True)
                    st.digest.add(ev)
                st.resp = receipt(out, resp, merged, st.digest, "/score/stream", m)
                st.events = merged
            else:
                for ev in fresh:
                    before = st.sc.last
                    resp, out = st.sc.update(ev, details=True)
                    st.digest.add(ev)
                    if out is not before:  # a new decision (not a held-back event repeating the last one)
                        resp = receipt(out, resp, events, st.digest, "/score/stream", m)
                    st.resp = resp
                st.events.extend(fresh)
            st.ids.update(e.event_id for e in fresh if e.event_id is not None)
            response.headers["X-KYA-Accepted"] = str(len(fresh))
            response.headers["X-KYA-Duplicates"] = str(len(events) - len(fresh))
            response.headers["X-KYA-Revision"] = str(len(st.events))
            resp = st.resp
        return for_caller(resp, request)

    @app.get("/live/sessions")
    def live_sessions(limit: int = 3) -> dict:
        return {"log": str(live.path), "sessions": live.recent(min(max(limit, 1), 12)), "skipped_lines": live.skipped}

    @app.get("/live/score/{session_id}")
    def live_score(session_id: str, request: Request) -> dict:
        snap = live.snapshot(session_id)
        if not snap:
            raise HTTPException(status_code=404, detail="no such session in the live log")
        revision, events = snap
        try:
            Session(events=events)
        except ValidationError:
            raise HTTPException(status_code=422, detail="the session's events in the live log are inconsistent")
        m = get_model()
        with lock:
            cached = live_cache.get(session_id)
            if cached and cached[0] == revision:
                resp = cached[1]  # same event set: same decision, no new receipt
            else:
                resp, out = m.score(events, details=True)
                resp = receipt(out, resp, events, InputDigest(events), "/live/score", m)
                live_cache[session_id] = (revision, resp)
            live_cache.move_to_end(session_id)
            while len(live_cache) > MAX_LIVE_CACHE:
                live_cache.popitem(last=False)
        return {"session_id": session_id, "revision": revision, "n_events": len(events),
                "events": [e.model_dump(exclude_none=True) for e in events],
                "score": for_caller(resp, request).model_dump()}

    @app.get("/dashboard", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(DASHBOARD_DIR / "index.html", media_type="text/html")

    @app.get("/dashboard/samples.json", include_in_schema=False)
    def samples() -> FileResponse:
        p = DASHBOARD_DIR / "samples.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="Replay samples unavailable. Open /dashboard for live sessions.")
        return FileResponse(p, media_type="application/json")

    # vendored fonts (Anek Latin, Mukta; OFL) so the dashboard needs no CDN; StaticFiles refuses paths outside the dir
    app.mount("/dashboard/fonts", StaticFiles(directory=DASHBOARD_DIR / "fonts"), name="dashboard-fonts")

    return app


app = create_app()
