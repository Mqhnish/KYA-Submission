"""The real-agent browser stays on the bank, and the KYA headers go to the bank only (task F07).

Two local HTTP servers on different ports stand in for the bank and for anywhere else (another local service, an
attacker's site). A real headless Chromium tries every way out: subresources, fetch, a link, a redirect, a popup, a
frame, a WebSocket and lookalike origins. No model is used: the agent loop gets scripted actions.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from generator.real_agents import agent
from generator.real_agents.agent import act, contain, origin_of, same_origin

BANK = "http://127.0.0.1:8001"
HEADERS = {"X-Agent-Id": "agt_test", "X-KYA-Mandate": "token-for-the-bank-only"}


@pytest.mark.parametrize("url, ok", [
    ("http://127.0.0.1:8001/pay", True),
    ("http://127.0.0.1:8001", True),
    ("HTTP://127.0.0.1:8001/x?y#z", True),
    ("ws://127.0.0.1:8001/live", True),
    ("http://127.0.0.1:8001.evil.test/pay", False),  # a prefix check passes this one
    ("http://127.0.0.1:80010/pay", False),  # and this one
    ("http://127.0.0.1:8000/score", False),  # the KYA API on another local port
    ("http://127.0.0.1:11434/api/chat", False),  # Ollama
    ("https://127.0.0.1:8001/pay", False),
    ("http://localhost:8001/pay", False),  # another host name, so another origin
    ("http://user:pw@127.0.0.1:8001/pay", False),
    ("data:text/html,<h1>hi</h1>", False),
    ("javascript:alert(1)", False),
    ("http://127.0.0.1:notaport/", False),
    ("", False),
])
def test_same_origin_is_exact(url, ok):
    assert same_origin(url, BANK) is ok


def test_default_ports_compare_equal():
    assert origin_of("http://bank.test/") == origin_of("http://bank.test:80/") == ("http", "bank.test", 80)
    assert same_origin("https://bank.test/x", "https://bank.test:443")


def test_goto_outside_the_bank_is_refused_before_the_browser_moves():
    for url in ("http://127.0.0.1:8001.evil.test/", "http://127.0.0.1:8000/score", "data:text/html,x"):
        with pytest.raises(ValueError, match="outside the bank"):
            act(None, {"action": "goto", "url": url}, BANK)  # no page needed: refused first


# ---------------------------------------------------------------- a real browser against two local servers
class _Server:
    """A tiny HTTP server that records every request (path and headers) and serves the given pages."""

    def __init__(self, pages):
        self.seen: list[tuple[str, dict]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _serve(self):
                outer.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
                page = pages(self.path, outer)
                status, ctype, body, extra = page if page else (404, "text/plain", "no", {})
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                for k, v in extra.items():
                    self.send_header(k, v)
                data = body.encode()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def servers():
    other = _Server(lambda path, s: (200, "text/html", "<h1>elsewhere</h1>", {}))
    o = other.url

    def bank_pages(path, s):
        if path == "/login":
            return 200, "text/html", "<h1>login</h1>", {"Set-Cookie": "sid=abc; Path=/; HttpOnly"}
        if path == "/":
            return 200, "text/html", f"""<!doctype html><title>bank</title>
<a id="out" href="{o}/link">offers</a>
<a id="redir" href="/go-away">help</a>
<img src="{o}/pixel.gif"><script src="{o}/tracker.js"></script>
<iframe src="{o}/frame"></iframe>
<script>
  fetch("/api/echo", {{method: "POST"}});
  fetch("{o}/steal", {{method: "POST", body: "x"}}).catch(() => {{}});
  try {{ new WebSocket("{o.replace('http', 'ws')}/ws"); }} catch (e) {{}}
  window.open("{o}/popup");
</script>""", {}
        if path == "/go-away":
            return 302, "text/plain", "", {"Location": f"{o}/redirected"}
        if path == "/hop":  # a redirect that stays on the bank must still work
            return 302, "text/plain", "", {"Location": "/api/echo?via=hop"}
        if path.startswith("/api/"):
            return 200, "application/json", json.dumps({"ok": True}), {}
        return None

    bank = _Server(bank_pages)
    yield bank, other
    bank.close()
    other.close()


def _browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    pw = sync_api.sync_playwright().start()
    try:
        browser = pw.chromium.launch(headless=True)
    except Exception as exc:  # Chromium not installed: python -m playwright install chromium
        pw.stop()
        pytest.skip(f"no Chromium for Playwright: {exc}")
    return pw, browser


def _need_browser() -> None:
    pw, browser = _browser()
    browser.close()
    pw.stop()


def test_browser_reaches_the_bank_only_and_headers_stay_on_the_bank(servers):
    bank, other = servers
    pw, browser = _browser()
    blocked: list[str] = []
    try:
        ctx = browser.new_context(service_workers="block", accept_downloads=False)
        contain(ctx, bank.url, HEADERS, blocked)
        page = ctx.new_page()
        page.goto(bank.url + "/login")
        page.goto(bank.url + "/")
        page.wait_for_timeout(800)  # subresources, fetches, the popup and the WebSocket attempt
        for sel in ("#out", "#redir"):  # a blocked navigation leaves an error page, so start each from the bank
            page.goto(bank.url + "/")
            try:
                page.click(sel, timeout=3000)
                page.wait_for_timeout(500)
            except Exception:
                pass  # an aborted navigation may surface as an error; what matters is where requests went
        page.goto(bank.url + "/hop")
        page.wait_for_timeout(300)
        ctx.close()
    finally:
        browser.close()
        pw.stop()

    assert other.seen == [], f"a request left the bank: {other.seen}"
    paths = [p for p, _ in bank.seen]
    assert {"/login", "/", "/api/echo", "/go-away", "/hop", "/api/echo?via=hop"} <= set(paths)
    for path, h in bank.seen:
        if path == "/api/echo?via=hop":
            # The browser follows a fulfilled bank-to-bank redirect itself, without the route, so that one hop
            # arrives without the KYA headers: missing headers, never leaked ones. Bank API calls never redirect.
            assert "x-kya-mandate" not in h
            continue
        assert h.get("x-kya-mandate") == HEADERS["X-KYA-Mandate"] and h.get("x-agent-id") == "agt_test", path
    assert any("sid=abc" in h.get("cookie", "") for p, h in bank.seen if p == "/api/echo")  # cookies still flow
    o = other.url
    for want in ("/pixel.gif", "/tracker.js", "/frame", "/steal", "/popup", "/link", "/redirected"):
        assert o + want in blocked, (want, blocked)
    assert any(u.startswith(o.replace("http", "ws")) for u in blocked)


def test_agent_loop_contains_the_browser_and_reports_what_it_blocked(servers, monkeypatch):
    """run_agent with scripted model replies: a lookalike goto is refused, a click on an outside link is blocked,
    and the run still ends normally with the blocked URLs in its result."""
    bank, other = servers
    _need_browser()  # skips early when no Chromium
    script = iter([{"action": "goto", "url": bank.url + ".evil.test/pay"},
                   {"action": "goto", "url": other.url + "/score"},
                   {"action": "click", "ref": "e1"},  # the "offers" link to the other origin
                   {"action": "done", "summary": "stopped"}])
    monkeypatch.setattr(agent, "ask_model", lambda *a, **k: next(script))
    res = agent.run_agent("test", bank.url + "/", HEADERS, "none", 0, headless=True, max_steps=6,
                          allowed_origin=bank.url, log=lambda *a: None)
    assert res.finished and res.summary == "stopped"
    assert other.seen == []
    assert other.url + "/link" in res.blocked and other.url + "/pixel.gif" in res.blocked
    assert all(h.get("x-kya-mandate") == HEADERS["X-KYA-Mandate"] for _, h in bank.seen)


def test_the_real_mock_bank_works_inside_the_containment(tmp_path, monkeypatch):
    """The scripted agent logs in to the mock bank through the containment: the bank's own JSON POSTs, session
    header and page scripts work, every server event carries the agent id, and nothing was blocked."""
    uvicorn = pytest.importorskip("uvicorn")
    _need_browser()
    from mockbank.app import create_app

    log = tmp_path / "live.jsonl"
    server = uvicorn.Server(uvicorn.Config(create_app(log_path=log), host="127.0.0.1", port=0, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    while not server.started:
        threading.Event().wait(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    # login page refs: e1 account id, e2 password, e3 the button (inputs come first, then buttons)
    script = iter([{"action": "fill", "ref": "e1", "text": "ACC0101"}, {"action": "fill", "ref": "e2", "text": "demo"},
                   {"action": "click", "ref": "e3"}, {"action": "done", "summary": "logged in"}])
    monkeypatch.setattr(agent, "ask_model", lambda *a, **k: next(script))
    try:
        res = agent.run_agent("log in", url + "/login", HEADERS, "none", 0, headless=True, max_steps=6,
                              allowed_origin=url, log=lambda *a: None)
    finally:
        server.should_exit = True
        t.join(timeout=10)
    assert res.finished and res.blocked == [], res.blocked
    events = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    server_events = [e for e in events if e["source"] == "server"]
    assert any(e["type"] == "login" and e["account_id"] == "ACC0101" for e in server_events)
    assert server_events and all(e.get("agent_id") == "agt_test" for e in server_events)
    assert any(e["source"] == "client" for e in events)  # the page's logger still posts through the containment
