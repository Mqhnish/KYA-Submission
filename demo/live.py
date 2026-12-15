"""One loopback server for the public demo, including the gated synthetic bank."""
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
import uvicorn

from demo import public, scripted_agent
from demo.gate import PaymentGate
from kya.model import KYAModel
from mockbank.app import create_app as create_bank

URL = "http://127.0.0.1:8000"


def create_app(model, folder):
    from kya.api import create_app as create_scorer

    log = folder / "bank.jsonl"
    app = create_scorer(model, receipts=folder / "receipts" / "decisions.jsonl", live_log=log)
    bank = create_bank(log_path=log, recording=False, gate=PaymentGate(model, log))
    lock = Lock()
    results = {}

    @app.get("/demo")
    def console():
        return FileResponse(Path(__file__).with_name("live.html"), headers={"Cache-Control": "no-store"})

    @app.get("/demo/results")
    def previous():
        return results.copy()

    @app.post("/demo/run/{case}")
    def run(case: Literal["legit", "injected"], request: Request):
        if request.headers.get("origin") != URL or request.headers.get("x-demo") != "live":
            raise HTTPException(403, "Use the local demo page.")
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Another payment is running.")
        try:
            if case not in results:
                account = "ACC0103" if case == "legit" else "ACC0104"
                results[case] = scripted_agent.run(case, account, 2500, scripted_agent.http_requester(URL))
            return results[case]
        finally:
            lock.release()

    app.mount("/", bank)
    return app


def main():
    path = public.prepare()
    folder = Path(mkdtemp(prefix="live-", dir=path.parent))
    app = create_app(KYAModel.load(path), folder)
    print(f"Open {URL}/demo once the server starts. Keep this terminal open for verification codes.")
    print(f"Session files: {folder}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
