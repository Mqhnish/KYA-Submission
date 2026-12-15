"""Decision receipts: an append-only, hash-chained JSONL log of KYA decisions, each entry signed with Ed25519.

    make verify-receipts KID=<key id>          # verify data/receipts/decisions.jsonl against a pinned key id
    python -m kya.receipts verify --log L [--key K] [--expect-kid KID] [--expect-head HASH]
    python -m kya.receipts kid [--key K]       # print the key id to record somewhere outside the log directory

Every decision returned by POST /score and POST /score/stream is appended as one JSON line (kya/api.py):

    {"v": 1, "seq": n, "ts": "2026-11-29T10:00:00.123Z", "prev": <hash of entry n-1, or 64 zeros>,
     "kid": <first 16 hex of SHA-256 of the verify key>, "body": {...decision...},
     "hash": <SHA-256 of the canonical JSON of v, seq, ts, prev, kid, body>, "sig": <Ed25519 over the hash, base64>}

The response's ``receipt_id`` is that entry's ``hash``. ``body`` holds the decision (the brief's five fields,
review_queue, p_fraud, amount, expected cost of every action, what chose the action, mandate codes, the analyst
counterfactual), the model identity and a SHA-256 digest of the submitted events. It never holds the events
themselves: the digest binds the receipt to the exact input, which the bank keeps in its own event log.

What a verifier catches (``verify``): an edited field (hash mismatch), a forged entry (bad signature), an entry
signed with another key (kid or signature mismatch), a deleted, inserted or reordered entry (seq or prev link
broken), and a malformed line. A cut at the end of the file leaves a valid shorter chain; that is caught only against
a head hash recorded elsewhere (``--expect-head``). Anyone holding the signing key can rewrite the whole chain, so
the key must live apart from the log in a real deployment.

Pinning: by default the verify key is read from the log's own directory. Anyone who can write that directory can
rewrite every entry, re-sign the chain with a new key of their own and replace the verify key file, and an unpinned
check would still pass. So "forged" above means "signed with a key other than the pinned one": pass ``--expect-kid``
(or ``KYA_RECEIPTS_KID``) with a key id recorded outside the log directory, or ``--key`` pointing at a verify key kept
elsewhere. Without a pin the verifier still runs but prints a warning and says so in its summary.

The framing is modelled on, not compliant with: AP2's signed mandates and receipts (a non-repudiable record of what
was authorised and decided), the RBI Authentication Directions 2025 (RBI/2025-26/79, para 9: the issuer bears the
loss unless it can show the directions were followed, so it needs evidence of each decision) and the DPDP Rules 2025
(Rule 6(1)(e) as reported in secondary copies: keep logs for one year). Retention and deletion are the bank's policy;
this module only appends and verifies.

Keys: the signing key is read from ``KYA_RECEIPT_KEY`` or ``<log dir>/receipt_signing_key.hex`` and created on first
use (mode 0600) with its verify key beside it (``receipt_verify_key.hex``). Both live under data/, which git ignores.
Creation is atomic: the seed is written to a temporary file and hard-linked into place, so concurrent first uses (in
threads or processes) all end up with the one key that won, and no reader ever sees a partly written key. An
unreadable, malformed or wrong-length key, or a verify key file that does not match the signing key, raises
ReceiptKeyError with the path and the problem; a verify key missing after an interrupted creation is rewritten from
the signing key it derives from.

Writers: one writer process per log (uvicorn with one worker, as `make serve` runs it), any number of threads in it.
Each append checks, under an exclusive file lock where the platform has one, that the file is the size this writer
left it; if another process has written to it, the append raises ReceiptLogConflict instead of forking the chain.
``ReceiptLog.prepare()`` loads or creates the key and resumes the chain ahead of the first decision; the API's
``GET /ready`` calls it, so a key or log problem shows up as not-ready rather than as failing /score requests.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

try:  # POSIX advisory lock around each append (see "Writers" above); without it the size check still runs
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "data" / "receipts" / "decisions.jsonl"
SIGNING_KEY_NAME = "receipt_signing_key.hex"
VERIFY_KEY_NAME = "receipt_verify_key.hex"
GENESIS = "0" * 64
VERSION = 1
ENTRY_KEYS = ("v", "seq", "ts", "prev", "kid", "body", "hash", "sig")


def canonical(obj: Any) -> bytes:
    """Canonical JSON: sorted keys, no spaces, UTF-8, finite numbers only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def entry_hash(entry: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical({k: entry[k] for k in ("v", "seq", "ts", "prev", "kid", "body")})).hexdigest()


def key_id(verify_key: VerifyKey) -> str:
    return hashlib.sha256(bytes(verify_key)).hexdigest()[:16]


def _event_dict(ev: Any) -> dict:
    if hasattr(ev, "model_dump"):
        return ev.model_dump(exclude_none=True, mode="json")
    return {k: v for k, v in dict(ev).items() if v is not None}


def event_line(ev: Any) -> bytes:
    """One event as a canonical JSON line (None fields dropped), the unit of the input digest."""
    return canonical(_event_dict(ev)) + b"\n"


class InputDigest:
    """Running SHA-256 over the canonical JSON lines of the events seen so far (same value for /score on a list and
    for /score/stream fed the same events one by one)."""

    def __init__(self, events: Iterable[Any] = ()):
        self._h = hashlib.sha256()
        self.n = 0
        for ev in events:
            self.add(ev)

    def add(self, ev: Any) -> None:
        self._h.update(event_line(ev))
        self.n += 1

    def hexdigest(self) -> str:
        return self._h.hexdigest()


class ReceiptKeyError(RuntimeError):
    """The receipt signing key cannot be used: unreadable, malformed, or inconsistent with its verify key file."""


class ReceiptLogConflict(RuntimeError):
    """The log was written by someone other than this ReceiptLog (a second writer process)."""


def _read_hex_key(path: Path, what: str) -> bytes:
    try:
        text = path.read_text(encoding="ascii")
    except PermissionError as exc:
        raise ReceiptKeyError(f"{what} {path}: permission denied") from exc
    except UnicodeDecodeError as exc:
        raise ReceiptKeyError(f"{what} {path}: not hex text") from exc
    except OSError as exc:
        raise ReceiptKeyError(f"{what} {path}: cannot be read ({exc.strerror or exc})") from exc
    try:
        raw = bytes.fromhex(text.strip())
    except ValueError as exc:
        raise ReceiptKeyError(f"{what} {path}: not hex text") from exc
    if len(raw) != 32:
        raise ReceiptKeyError(f"{what} {path}: {len(raw)} bytes, expected 32 (64 hex characters)")
    return raw


def _write_new(path: Path, text: str, mode: int = 0o600) -> bool:
    """Write ``text`` to ``path`` (mode ``mode``) only if ``path`` does not exist, never exposing a partial file.
    Returns False if another writer created ``path`` first."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError as exc:  # a filesystem without hard links
            raise ReceiptKeyError(f"cannot create {path}: the filesystem does not support atomic creation by hard "
                                  f"link ({exc.strerror or exc}); set KYA_RECEIPT_KEY to a key file kept on one "
                                  f"that does") from exc
        return True
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _check_verify_key_file(path: Path, sk: SigningKey) -> None:
    """The verify key beside the signing key must match it; one lost to an interrupted creation is rewritten."""
    expected = bytes(sk.verify_key)
    if not path.exists():
        _write_new(path, expected.hex() + "\n", 0o644)  # public; derived from the signing key, so any writer writes the same bytes
        return
    if _read_hex_key(path, "receipt verify key") != expected:
        raise ReceiptKeyError(f"receipt verify key {path} does not match the signing key (key id "
                              f"{key_id(sk.verify_key)}); one of them was replaced")


def load_or_create_signing_key(path: str | Path) -> SigningKey:
    """Read a hex Ed25519 seed from ``path``, or create one (mode 0600) with the verify key written beside it.

    Safe under concurrent first use: exactly one creator wins and every caller returns that key. Raises
    ReceiptKeyError for an unreadable, malformed or wrong-length key or a mismatched verify key file."""
    path = Path(path)
    created = None
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ReceiptKeyError(f"cannot create {path.parent} ({exc.strerror or exc})") from exc
        candidate = SigningKey.generate()
        try:
            won = _write_new(path, bytes(candidate).hex() + "\n")
        except PermissionError as exc:
            raise ReceiptKeyError(f"cannot create receipt signing key {path}: permission denied") from exc
        created = candidate if won else None
    sk = SigningKey(_read_hex_key(path, "receipt signing key"))
    _check_verify_key_file(path.parent / VERIFY_KEY_NAME, sk)
    if created is not None:
        print(f"new receipt signing key, key id {key_id(sk.verify_key)}; record it outside {path.parent} and verify "
              f"with `make verify-receipts KID={key_id(sk.verify_key)}`", file=sys.stderr)
    return sk


def load_verify_key(path: str | Path) -> VerifyKey:
    return VerifyKey(bytes.fromhex(Path(path).read_text(encoding="utf-8").strip()))


def _last_line(path: Path, chunk: int = 65536) -> str | None:
    """Last non-empty line of a file, reading only its tail."""
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        end = fh.tell()
        buf = b""
        pos = end
        while pos > 0:
            step = min(chunk, pos)
            pos -= step
            fh.seek(pos)
            buf = fh.read(step) + buf
            lines = [ln for ln in buf.split(b"\n") if ln.strip()]
            if len(lines) >= 2 or (lines and pos == 0):
                return lines[-1].decode("utf-8")
    return None


class ReceiptLog:
    """Append-only signed hash chain in one JSONL file. Thread-safe within one process; one writer process per log
    (uvicorn with one worker, as `make serve` runs it), enforced by ReceiptLogConflict. Files are created on the first
    append, or by prepare()."""

    def __init__(self, path: str | Path = DEFAULT_LOG, signing_key: SigningKey | str | Path | None = None,
                 fsync: bool = False):
        self.path = Path(path)
        self._key_src = signing_key
        self._sk: SigningKey | None = signing_key if isinstance(signing_key, SigningKey) else None
        self.fsync = fsync
        self._lock = threading.Lock()
        self._seq: int | None = None
        self._prev = GENESIS
        self._size = 0  # bytes in the file after this writer's last resume or append

    def _key(self) -> SigningKey:
        """The signing key, loaded or created on first use. Callers hold self._lock."""
        if self._sk is None:
            src = self._key_src or os.environ.get("KYA_RECEIPT_KEY") or (self.path.parent / SIGNING_KEY_NAME)
            self._sk = load_or_create_signing_key(src)
        return self._sk

    @property
    def signing_key(self) -> SigningKey:
        with self._lock:
            return self._key()

    def prepare(self) -> dict[str, Any]:
        """Load or create the key and resume the chain now rather than at the first append. Raises ReceiptKeyError
        (or the error reading the log) so a service can report not-ready before accepting decisions."""
        with self._lock:
            sk = self._key()
            if self._seq is None:
                self._resume()
            return {"path": str(self.path), "kid": key_id(sk.verify_key), "next_seq": self._seq, "head": self._prev}

    @property
    def verify_key(self) -> VerifyKey:
        return self.signing_key.verify_key

    def _resume(self) -> None:
        """Continue the chain of an existing file from its last entry."""
        self._seq, self._prev, self._size = 0, GENESIS, 0
        if self.path.exists() and self.path.stat().st_size > 0:
            self._size = self.path.stat().st_size
            last = _last_line(self.path)
            if last:
                e = json.loads(last)
                self._seq, self._prev = int(e["seq"]) + 1, str(e["hash"])

    def append(self, body: Mapping[str, Any]) -> str:
        """Append one decision; returns the entry hash (the receipt id)."""
        with self._lock:
            sk = self._key()
            if self._seq is None:
                self._resume()
            ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            entry: dict[str, Any] = {"v": VERSION, "seq": self._seq, "ts": ts, "prev": self._prev,
                                     "kid": key_id(sk.verify_key), "body": dict(body)}
            h = entry_hash(entry)
            entry["hash"] = h
            entry["sig"] = base64.b64encode(sk.sign(bytes.fromhex(h)).signature).decode("ascii")
            line = canonical(entry) + b"\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as fh:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)  # released when the file closes
                found = os.fstat(fh.fileno()).st_size
                if found != self._size:
                    raise ReceiptLogConflict(
                        f"{self.path} is {found} bytes, but this writer left it at {self._size}: another process "
                        f"wrote to it. Run one writer process per receipt log.")
                fh.write(line)
                fh.flush()
                if self.fsync:
                    os.fsync(fh.fileno())
            self._size += len(line)
            self._seq += 1
            self._prev = h
            return h


def decision_body(out: Mapping[str, Any], response: Any, *, session_id: str | None, account_id: str | None,
                  input_sha256: str, n_events: int, model_info: Mapping[str, Any] | None = None,
                  endpoint: str = "/score") -> dict:
    """The receipt body for one scorer output (``KYAModel.score(..., details=True)``) and its response."""
    info = dict(model_info or {})
    r = response.model_dump(mode="json") if hasattr(response, "model_dump") else dict(response)
    return {
        "endpoint": endpoint,
        "session_id": session_id,
        "account_id": account_id,
        "input": {"sha256": input_sha256, "n_events": int(n_events)},
        "model": {"data_fingerprint": info.get("data_fingerprint"), "risk_calibration": info.get("risk_calibration"),
                  "model": info.get("model"),
                  **{k: info[k] for k in ("profile", "recorded_weight", "step_up_waiver") if k in info}},
        "decision": {k: r.get(k) for k in ("agent_class", "trust_score", "action", "reasons", "review_queue",
                                           "latency_ms")},
        "p_fraud": round(float(out["p_fraud"]), 6),
        "amount_inr": float(out["amount_inr"]),
        "expected_costs_inr": {a: round(float(v), 2) for a, v in out["expected_costs"].items()},
        "chosen_by": out.get("chosen_by"),
        "cost_optimal_action": out.get("cost_optimal_action"),
        "model_action": out.get("model_action"),
        "guard": out.get("guard") or None,
        "mandate_codes": list(out.get("codes") or []),
        # as returned to the caller (the response model fills its optional keys), so receipt and response match
        "analyst_counterfactual": r["analyst_counterfactual"] if "analyst_counterfactual" in r
        else out.get("analyst_counterfactual"),
    }


# --------------------------------------------------------------------------------------------- verification
@dataclass
class VerifyResult:
    ok: bool
    entries: int
    head: str
    problems: list[tuple[int, str]] = field(default_factory=list)  # (1-based line number, problem)
    pinned: bool = True  # False when the verify key came from the log's directory with no key id pinned

    def summary(self) -> str:
        if self.ok:
            tail = "" if self.pinned else " (key not pinned: this proves consistency, not who signed)"
            return f"OK: {self.entries} entries, chain intact, every signature valid; head {self.head}{tail}"
        lines = [f"TAMPERED or invalid: {len(self.problems)} problem(s) in {self.entries} entries"]
        lines += [f"  line {n}: {msg}" for n, msg in self.problems[:20]]
        if len(self.problems) > 20:
            lines.append(f"  ... and {len(self.problems) - 20} more")
        return "\n".join(lines)


def verify(path: str | Path, verify_key: VerifyKey, expect_head: str | None = None) -> VerifyResult:
    """Check every entry of a receipt log: format, seq, prev link, hash, key id and signature."""
    kid = key_id(verify_key)
    problems: list[tuple[int, str]] = []
    prev, expected_seq, n, head = GENESIS, 0, 0, GENESIS
    hashes: set[str] = set()
    with open(path, "rb") as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            n += 1
            try:
                e = json.loads(raw)
                if not isinstance(e, dict) or set(e) != set(ENTRY_KEYS):
                    raise ValueError("unexpected keys")
            except ValueError as exc:
                problems.append((lineno, f"malformed entry ({exc})"))
                continue
            if e["v"] != VERSION:
                problems.append((lineno, f"unknown version {e['v']!r}"))
            if e["seq"] != expected_seq:
                problems.append((lineno, f"seq {e['seq']} where {expected_seq} was expected (entry deleted, "
                                         "inserted or reordered)"))
            if e["prev"] != prev:
                problems.append((lineno, "prev does not match the hash of the entry before it (chain broken)"))
            try:
                recomputed = entry_hash(e)
            except (KeyError, TypeError, ValueError) as exc:
                problems.append((lineno, f"cannot hash entry ({exc})"))
                recomputed = ""
            if recomputed != e["hash"]:
                problems.append((lineno, "hash does not match the content (entry edited)"))
            if e["kid"] != kid:
                problems.append((lineno, f"signed under key id {e['kid']}, not {kid}"))
            try:
                verify_key.verify(bytes.fromhex(str(e["hash"])), base64.b64decode(str(e["sig"]), validate=True))
            except (BadSignatureError, ValueError, TypeError):
                problems.append((lineno, "signature does not verify"))
            prev = str(e["hash"])
            head = prev
            hashes.add(prev)
            expected_seq = (e["seq"] + 1) if isinstance(e["seq"], int) else expected_seq + 1
    if expect_head and expect_head not in hashes:
        problems.append((0, f"expected head {expect_head} is not in the log (truncated or replaced)"))
    return VerifyResult(ok=not problems, entries=n, head=head, problems=problems)


UNPINNED_WARNING = ("WARNING: the verify key was read from the log's own directory and no key id is pinned. Anyone "
                    "who can write that directory can re-sign the whole log with a new key. Record the key id "
                    "(`python -m kya.receipts kid`) somewhere else and pass --expect-kid (make verify-receipts KID=...).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kya.receipts", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="verify a receipt log")
    v.add_argument("--log", default=os.environ.get("KYA_RECEIPTS") or str(DEFAULT_LOG))
    v.add_argument("--key", default=None, help=f"verify key (hex); default <log dir>/{VERIFY_KEY_NAME}")
    v.add_argument("--expect-kid", default=os.environ.get("KYA_RECEIPTS_KID") or None,
                   help="key id recorded outside the log directory; fails if the verify key has another id")
    v.add_argument("--expect-head", default=None, help="a head hash recorded earlier; fails if it is missing")
    k = sub.add_parser("kid", help="print the key id of a verify key")
    k.add_argument("--key", default=None, help=f"verify key (hex); default <log dir>/{VERIFY_KEY_NAME}")
    k.add_argument("--log", default=os.environ.get("KYA_RECEIPTS") or str(DEFAULT_LOG))
    args = ap.parse_args(argv)
    log = Path(args.log)
    key = Path(args.key) if args.key else log.parent / VERIFY_KEY_NAME
    if not key.exists():
        print(f"no verify key at {key}", file=sys.stderr)
        return 2
    vk = load_verify_key(key)
    if args.cmd == "kid":
        print(key_id(vk))
        return 0
    if not log.exists():
        print(f"no receipt log at {log} (run `make serve` and score a session first)", file=sys.stderr)
        return 2
    if args.expect_kid and key_id(vk) != args.expect_kid.strip():
        print(f"TAMPERED or invalid: the verify key at {key} has key id {key_id(vk)}, not the pinned "
              f"{args.expect_kid.strip()} (key replaced?)")
        return 1
    adjacent = key.resolve().parent == log.resolve().parent
    pinned = bool(args.expect_kid) or not adjacent
    res = verify(log, vk, expect_head=args.expect_head)
    res.pinned = pinned
    if not pinned:
        print(UNPINNED_WARNING, file=sys.stderr)
    print(res.summary())
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
