"""Stage-day demo checks against an already running API and synthetic mock bank.

This exercises saved replay inputs, not the held-out evaluation pipeline. Live
checks attempt two synthetic payments; use separate rehearsal accounts. The bank
must obey KYA (make stagebank): the redirected payment has to be refused.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.scripted_agent import DEMO_ACCOUNTS, run as run_agent

# method, absolute URL, JSON body, headers -> status, decoded JSON or HTML
Requester = Callable[[str, str, dict | None, dict], tuple[int, Any]]


def http_request(method: str, url: str, body: dict | None, headers: dict, *,
                 timeout: float = 2.0) -> tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **headers})
    try:
        response = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        text = response.read().decode("utf-8")
        if "json" in response.headers.get("Content-Type", ""):
            return response.code, json.loads(text)
        return response.code, text


class Headings(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []
        self.current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.current = []

    def handle_data(self, data: str) -> None:
        if self.current is not None:
            self.current.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self.current is not None:
            self.texts.append("".join(self.current).strip().casefold())
            self.current = None


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def reasons(score: dict) -> None:
    values = score.get("reasons")
    require(isinstance(values, list) and bool(values)
            and all(isinstance(r, str) and bool(r.strip()) for r in values),
            "response has no non-empty reasons")


def run(api: str = "http://127.0.0.1:8000", bank: str = "http://127.0.0.1:8001",
        accounts: tuple[str, str] = ("ACC0119", "ACC0120"), *,
        request: Requester | None = None, log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        pause: Callable[[float], None] = time.sleep) -> int:
    """Print every check and return 1 on any failure; injected transport enables in-process tests."""
    deadline = clock() + 55.0
    request_deadline = deadline
    failed = False
    api, bank = api.rstrip("/"), bank.rstrip("/")

    def send(method: str, url: str, body: dict | None = None,
             headers: dict | None = None) -> tuple[int, Any]:
        remaining = request_deadline - clock()
        if remaining <= 0:
            raise TimeoutError("preflight request budget exhausted")
        if request is not None:
            return request(method, url, body, headers or {})
        return http_request(method, url, body, headers or {}, timeout=min(2.0, remaining))

    def get(path: str) -> Any:
        status, body = send("GET", api + path)
        require(status == 200, f"GET {path}: HTTP {status}")
        return body

    def check(name: str, action: Callable[[], str]) -> None:
        nonlocal failed
        try:
            detail = action()
        except Exception as exc:
            failed = True
            log(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            log(f"PASS {name}: {detail}")

    def health(path: str, field: str) -> str:
        body = get(path)
        require(body.get(field) is True, f"{field} is not true")
        return "HTTP 200"

    check("health", lambda: health("/health", "ok"))
    check("ready", lambda: health("/ready", "ready"))
    samples: dict[str, dict] = {}

    def load_samples() -> str:
        for sample in get("/dashboard/samples.json")["sessions"]:
            if sample["key"] in ("human", "legit_agent", "malicious_agent"):
                samples[sample["key"]] = sample
        require(set(samples) == {"human", "legit_agent", "malicious_agent"}, "missing replay samples")
        return "human, legit_agent, malicious_agent loaded from API dashboard"

    check("replay inputs", load_samples)

    def score(key: str) -> dict:
        require(key in samples, f"{key} sample unavailable")
        status, body = send("POST", api + "/score", {"events": samples[key]["events"]})
        require(status == 200, f"POST /score: HTTP {status}")
        reasons(body)
        return body

    check("warm-up human", lambda: f"decision={score('human')['action']}; reasons present")

    def replay(key: str, expected: str) -> str:
        result = score(key)
        require(result["action"] == expected, f"decision={result['action']}; expected {expected}")
        return f"decision={result['action']}; reasons present"

    for key, expected in (("human", "allow"), ("legit_agent", "allow"), ("malicious_agent", "block")):
        check(f"replay {key}", lambda key=key, expected=expected: replay(key, expected))

    def latency() -> str:
        times = []
        for _ in range(20):
            start = clock()
            score("human")
            times.append((clock() - start) * 1000)
        times.sort()
        p50 = (times[9] + times[10]) / 2
        p95 = times[math.ceil(0.95 * len(times)) - 1]
        detail = f"20 HTTP round trips; p50={p50:.2f} ms, p95={p95:.2f} ms (nearest rank); budget <100 ms"
        require(p95 < 100, detail)
        return detail

    check("warm latency", latency)

    def dashboard() -> str:
        headings = Headings()
        headings.feed(get("/dashboard"))
        for title in ("scenario note", "cost matrix"):
            require(any(h.startswith(title) for h in headings.texts), f"missing {title} heading")
        return "scenario note and cost matrix headings present"

    check("dashboard", dashboard)
    live: dict[str, dict] = {}

    def drive(case: str, account: str) -> str:
        require(len(accounts) == 2 and len(set(accounts)) == 2
                and all(a in DEMO_ACCOUNTS for a in accounts), "provide two distinct demo accounts ACC0101–ACC0120")
        result = run_agent(case, account, 2500.0,
                           lambda method, path, body, headers: send(method, bank + path, body, headers),
                           pace_s=0, log=lambda _: None)
        live[case] = result
        moved = round(result["balance_before"] - result["balance_after"], 2)
        if case == "injected":
            require(not result["confirmed"] and moved == 0,
                    "the bank paid a redirected payment; start it with make stagebank")
            require(result["bank_status"] == 403, f"the bank answered HTTP {result['bank_status']}, expected a refusal")
            return f"bank refused, balance unchanged; session={result['session_id']}"
        if result["bank_status"] == 428:
            require(moved == 0, "money moved before the code was entered")
            return f"bank asked for a code, balance unchanged; session={result['session_id']}"
        require(result["confirmed"] and moved == 2500, f"the bank answered HTTP {result['bank_status']}")
        return f"synthetic payment confirmed; session={result['session_id']}"

    for case, account in zip(("legit", "injected"), accounts):
        check(f"live {case} drive", lambda case=case, account=account: drive(case, account))
    poll_deadline = min(deadline, clock() + 15.0)
    request_deadline = poll_deadline

    decisions: dict[str, dict] = {}
    poll_error = "session not listed"
    pending = set(live)
    while pending and clock() < poll_deadline:
        try:
            rows = get("/live/sessions?limit=12")["sessions"]
            listed = {row["session_id"] for row in rows}
            for case in sorted(pending):
                sid = live[case]["session_id"]
                if sid not in listed:
                    continue
                if clock() >= poll_deadline:
                    break
                status, body = send("GET", api + "/live/score/" + sid)
                if status == 200:
                    decisions[case] = body
                    pending.remove(case)
                else:
                    poll_error = f"score HTTP {status}"
        except Exception as exc:
            poll_error = f"{type(exc).__name__}: {exc}"
        if pending:
            pause(min(0.2, max(0, poll_deadline - clock())))

    def live_score(case: str) -> str:
        require(case in live, "live drive failed; no session to score")
        sid = live[case]["session_id"]
        if case not in decisions:
            raise TimeoutError(f"live session {sid} not scored within shared 15 s poll budget: {poll_error}")
        body = decisions[case]
        require(body["session_id"] == sid, "live score session mismatch")
        result = body["score"]
        reasons(result)
        allowed = ("allow", "step_up") if case == "legit" else ("block", "hold")
        require(result["action"] in allowed,
                f"decision={result['action']}; expected {' or '.join(allowed)}")
        return f"session={sid}; decision={result['action']}; reasons present"

    for case in ("legit", "injected"):
        check(f"live {case} decision", lambda case=case: live_score(case))
    return int(failed)


def main(argv: list[str] | None = None, *, request: Requester | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--bank", default="http://127.0.0.1:8001")
    parser.add_argument("--accounts", default="ACC0119,ACC0120", help="two distinct demo accounts, comma-separated")
    args = parser.parse_args(argv)
    accounts = tuple(a.strip() for a in args.accounts.split(","))
    if len(accounts) != 2 or len(set(accounts)) != 2 or not all(a in DEMO_ACCOUNTS for a in accounts):
        parser.error("--accounts must name two distinct demo accounts ACC0101–ACC0120")
    return run(args.api, args.bank, accounts, request=request)


if __name__ == "__main__":
    sys.exit(main())
