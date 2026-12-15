"""Walk a session plan through the mock bank, the way the real pages and API behave.

A plan is a list of steps: {"op": "balance"}, {"op": "detour", "page": ...}, {"op": "add_payee", "payee_id",
"name_len"}, {"op": "transfer", "payee_id", "amount"}, {"op": "pay", "merchant_id", "amount"}, {"op": "logout"}.
An Actor decides *how* each UI action is performed (timing, keystrokes, pointer); the flow decides *what* happens
and writes the server events exactly where mockbank/app.py would.
"""

from __future__ import annotations

from .core import MERCHANTS, SessionBuilder, hexid, lognorm


class Actor:
    """Interface for anything that drives a session. Subclasses: humans.model.Human, bots.Bot, agents.Agent."""

    channel = "browser"  # or "api" (no page JavaScript runs, so only server events exist)

    def __init__(self, rng, device: dict):
        self.rng = rng
        self.dev = device
        self.prefers_buttons = rng.random() < 0.5
        self.check_txn = rng.random() < 0.3  # api channel: GET /api/txn/{id} before confirming

    # timing
    def page_load(self, b: SessionBuilder) -> float:
        return lognorm(self.rng, 3 * b.rtt + 150, 0.25)

    def on_page(self, b: SessionBuilder, page: str) -> None:
        pass

    def before(self, b: SessionBuilder, kind: str) -> None:
        pass

    def api_gap(self, b: SessionBuilder, kind: str) -> None:
        pass

    # UI actions
    def login(self, b: SessionBuilder, account_id: str) -> None:
        self.fill(b, "login", "account_id", len(account_id), "id", upper=3)
        self.fill(b, "login", "password", 4, "secret")
        self.submit(b, "login", "login_form", "login_btn")

    def fill(self, b, page, field, n, charset, upper=0, paste=False):
        raise NotImplementedError

    def select(self, b, page, field, n):
        raise NotImplementedError

    def submit(self, b, page, form, button):
        raise NotImplementedError

    def press(self, b, page, target):
        raise NotImplementedError


def amount_text(amount: float) -> str:
    return str(int(amount)) if float(amount).is_integer() else f"{amount:.2f}"


class BankState:
    """Mirror of the mock bank's per-account state that affects logged fields (payee_new)."""

    def __init__(self, saved_payees: list[str]):
        self.paid_before = {p: True for p in saved_payees}

    def add_payee(self, pid: str) -> None:
        self.paid_before.setdefault(pid, False)


def _txn_server(b: SessionBuilder, rng, state: BankState, step: dict, mandate: str | None, kind: str) -> str:
    """Server side of POST /api/transfer or /api/pay: api_call, [mandate_present], txn_initiate. Returns txn_id."""
    b.api("/api/transfer" if kind == "transfer" else "/api/pay")
    if mandate:
        b.wait(rng.randint(0, 1))
        b.server("mandate_present", mandate=mandate)
    txn_id = hexid(rng, 16)
    b.wait(rng.randint(0, 2))
    if kind == "transfer":
        pid, mcc, new = step["payee_id"], None, not state.paid_before.get(step["payee_id"], False)
    else:
        pid, mcc, new = step["merchant_id"], MERCHANTS[step["merchant_id"]][1], False
    b.server("txn_initiate", "transfer" if kind == "transfer" else "merchant", amount_inr=float(step["amount"]),
             payee_id=pid, payee_new=new, mcc=mcc, txn_id=txn_id, mandate=mandate)
    return txn_id


def _confirm_server(b: SessionBuilder, rng, state: BankState, step: dict, txn_id: str, kind: str) -> None:
    b.api("/api/confirm")
    b.wait(rng.randint(0, 2))
    if kind == "transfer":
        state.paid_before[step["payee_id"]] = True
        pid, mcc = step["payee_id"], None
    else:
        pid, mcc = step["merchant_id"], MERCHANTS[step["merchant_id"]][1]
    b.server("txn_confirm", "transfer" if kind == "transfer" else "merchant", amount_inr=float(step["amount"]),
             payee_id=pid, mcc=mcc, txn_id=txn_id)


# ---------------------------------------------------------------- browser channel
def _load(b: SessionBuilder, actor: Actor, page: str, txn_id: str | None = None) -> None:
    """Navigation finished: page_view, then the page's own API call (bank.js), then the actor looks at it."""
    b.wait(actor.page_load(b))
    b.page_view(page)
    if page in ("balance", "transfer", "pay"):
        b.wait(actor.rng.uniform(5, 30))
        b.api("/api/balance")
    elif page == "confirm" and txn_id:
        b.wait(actor.rng.uniform(5, 30))
        b.api(f"/api/txn/{txn_id}")
    actor.on_page(b, page)


def _goto(b: SessionBuilder, actor: Actor, dest: str) -> None:
    if b.page == dest:
        return
    if b.page == "balance" and dest in ("transfer", "pay") and actor.prefers_buttons:
        via = "go_transfer" if dest == "transfer" else "go_pay"
    else:
        via = "nav_" + dest
    actor.before(b, "nav")
    actor.press(b, b.page, via)
    _load(b, actor, dest)


def run_browser(b: SessionBuilder, actor: Actor, plan: list[dict], saved_payees: list[str], mandate: str | None,
                resume: bool = False):
    """resume: the session is already logged in (a hijacker with the session cookie); open the balance page."""
    rng = actor.rng
    state = BankState(saved_payees)
    if not resume:
        b.page_view("login")
        actor.on_page(b, "login")
        actor.login(b, b.acc)
        b.api("/api/login")
        b.wait(rng.randint(0, 2))
        b.server("login", "login_form")
        b.wait(b.rtt * 0.5)
    _load(b, actor, "balance")
    for step in plan:
        op = step["op"]
        if op == "balance":
            _goto(b, actor, "balance")
        elif op == "detour":
            _goto(b, actor, step["page"])
        elif op == "add_payee":
            _goto(b, actor, "payee")
            actor.fill(b, "payee", "payee_name", step["name_len"], "name", upper=1)
            actor.fill(b, "payee", "payee_id", len(step["payee_id"]), "id", upper=3, paste=step.get("paste", False))
            actor.submit(b, "payee", "payee_form", "add_payee_btn")
            b.api("/api/payee")
            state.add_payee(step["payee_id"])
            b.wait(b.rtt * 0.5)
            _load(b, actor, "transfer")
        elif op in ("transfer", "pay"):
            kind = "transfer" if op == "transfer" else "merchant"
            page = op
            _goto(b, actor, page)
            sel = "payee_select" if op == "transfer" else "merchant_select"
            actor.select(b, page, sel, len(step["payee_id"] if op == "transfer" else step["merchant_id"]))
            actor.fill(b, page, "amount", len(amount_text(step["amount"])), "digits")
            actor.submit(b, page, f"{op}_form", f"{op}_btn")
            txn_id = _txn_server(b, rng, state, step, mandate, kind)
            b.wait(b.rtt * 0.5)
            _load(b, actor, "confirm", txn_id)
            actor.before(b, "confirm")
            actor.press(b, "confirm", "confirm_btn")
            _confirm_server(b, rng, state, step, txn_id, kind)
            b.wait(b.rtt * 0.5)
        elif op == "logout":
            actor.before(b, "nav")
            actor.press(b, b.page, "nav_logout")
            b.api("/api/logout")
            b.wait(rng.randint(0, 2))
            b.server("logout")
            break


# ---------------------------------------------------------------- api channel (no page JavaScript)
def run_api(b: SessionBuilder, actor: Actor, plan: list[dict], saved_payees: list[str], mandate: str | None,
            resume: bool = False):
    """No client events. If b.page_header is set (a replay copied the browser's X-KYA-Page headers), server events
    carry the page bank.js would have sent; otherwise page is "api"."""
    rng = actor.rng
    state = BankState(saved_payees)

    def page(name: str) -> None:
        b.page = name if b.page_header else None

    if not resume:
        page("login")
        actor.api_gap(b, "login")
        b.api("/api/login")
        b.wait(rng.randint(0, 2))
        b.server("login", "login_form")
    page("balance")
    actor.api_gap(b, "balance")
    b.api("/api/balance")
    for step in plan:
        op = step["op"]
        if op in ("balance", "detour"):
            page(step.get("page", "balance"))
            actor.api_gap(b, "balance")
            b.api("/api/balance")
        elif op == "add_payee":
            page("payee")
            actor.api_gap(b, "payee")
            b.api("/api/payee")
            state.add_payee(step["payee_id"])
        elif op in ("transfer", "pay"):
            kind = "transfer" if op == "transfer" else "merchant"
            page(op)
            actor.api_gap(b, "txn")
            txn_id = _txn_server(b, rng, state, step, mandate, kind)
            page("confirm")
            if actor.check_txn:
                actor.api_gap(b, "check")
                b.api(f"/api/txn/{txn_id}")
            actor.api_gap(b, "confirm")
            _confirm_server(b, rng, state, step, txn_id, kind)
        elif op == "logout":
            actor.api_gap(b, "logout")
            b.api("/api/logout")
            b.wait(rng.randint(0, 2))
            b.server("logout")
            break


def run(b: SessionBuilder, actor: Actor, plan: list[dict], saved_payees: list[str], mandate: str | None,
        resume: bool = False) -> None:
    if actor.channel == "api":
        run_api(b, actor, plan, saved_payees, mandate, resume)
    else:
        run_browser(b, actor, plan, saved_payees, mandate, resume)
