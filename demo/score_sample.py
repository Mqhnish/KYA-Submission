"""POST one dashboard sample session to a running KYA API and print the response (standard library only).

    make serve                                   # in another terminal
    python3 demo/score_sample.py malicious_agent # or human, legit_agent, bot; --all for every sample

The events are sent exactly as they are stored in dashboard/samples.json (synthetic held-out test sessions), so the
answer can be compared with the dashboard's final panel. Use --url for a server on another port.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "dashboard" / "samples.json"


def score(url: str, events: list[dict]) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/score", data=json.dumps({"events": events}).encode(),
                                 headers={"Content-Type": "application/json", "X-KYA-Role": "analyst"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("key", nargs="?", help="sample key: human, bot, legit_agent or malicious_agent")
    ap.add_argument("--all", action="store_true", help="score every sample")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args(argv)
    sessions = json.loads(SAMPLES.read_text())["sessions"]
    keys = [s["key"] for s in sessions]
    if not args.all and args.key not in keys:
        ap.error(f"choose one of {', '.join(keys)} or --all")
    for s in sessions:
        if args.all or s["key"] == args.key:
            print(f"# {s['key']} (synthetic test session {s['session_id']}, {len(s['events'])} events)")
            print(json.dumps(score(args.url, s["events"]), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
