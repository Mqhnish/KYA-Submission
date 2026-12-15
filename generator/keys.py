"""Deterministic Ed25519 keys for synthetic mandate tokens.

Both keys are derived from fixed, public seed strings, so anyone can rebuild them. They are test keys for synthetic
data and must never protect anything real.

- team key: the issuer that signs every genuine mandate in the dataset (stands in for the bank / principal);
- forger key: signs the forged mandates of the "forged_mandate" attack, so their signatures fail under the team key.

The demo can sign with another issuer key instead (mandate_signing_key): KYA_MANDATE_KEY holds the 32-byte seed as 64
hex characters, or KYA_MANDATE_KEY_FILE names a file that does. The generated data always uses the team key, so it
reproduces. The scorer must be told to trust the matching public key through KYA_MANDATE_PUBKEY.

    python -m generator.keys --new ~/kya-issuer.key   # write a new private key file (never overwrites)
    python -m generator.keys                          # print the public key of the configured issuer
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import secrets
from pathlib import Path
from typing import Mapping

from nacl.signing import SigningKey, VerifyKey

TEAM_SEED_LABEL = "tokenisers-kya/synthetic-mandate-issuer/v1"
FORGER_SEED_LABEL = "tokenisers-kya/synthetic-forger/v1"


def _derive(label: str) -> SigningKey:
    return SigningKey(hashlib.sha256(label.encode("utf-8")).digest())


def team_signing_key() -> SigningKey:
    return _derive(TEAM_SEED_LABEL)


def team_verify_key() -> VerifyKey:
    return team_signing_key().verify_key


def forger_signing_key() -> SigningKey:
    return _derive(FORGER_SEED_LABEL)


TEAM_PUBLIC_KEY_HEX = bytes(team_verify_key()).hex()
TEAM_PUBLIC_KEY_B64 = base64.urlsafe_b64encode(bytes(team_verify_key())).rstrip(b"=").decode("ascii")


class MandateKeyError(RuntimeError):
    """The configured issuer key cannot be used. Messages never contain the key."""


def mandate_signing_key(env: Mapping[str, str] = os.environ) -> SigningKey:
    """The issuer key for demo mandates: KYA_MANDATE_KEY, or the file KYA_MANDATE_KEY_FILE, else the public team key.
    A setting that is present but unusable is an error, never a silent return to the team key."""
    value, path = env.get("KYA_MANDATE_KEY", "").strip(), env.get("KYA_MANDATE_KEY_FILE", "").strip()
    if not value and not path:
        return team_signing_key()
    if value and path:
        raise MandateKeyError("set KYA_MANDATE_KEY or KYA_MANDATE_KEY_FILE, not both")
    source = "KYA_MANDATE_KEY"
    if path:
        source = f"KYA_MANDATE_KEY_FILE {path}"
        try:
            value = Path(path).expanduser().read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise MandateKeyError(f"{source}: cannot be read ({type(exc).__name__})") from None
    try:
        seed = bytes.fromhex(value)
    except ValueError:
        raise MandateKeyError(f"{source}: not hex text") from None
    if len(seed) != 32:
        raise MandateKeyError(f"{source}: {len(seed)} bytes, expected 32 (64 hex characters)")
    return SigningKey(seed)


def write_new_key(path: Path) -> None:
    """A random issuer key in a new file only its owner can read. Fails if the file exists."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(secrets.token_hex(32) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m generator.keys", description="Mandate issuer key for the demo")
    ap.add_argument("--new", type=Path, metavar="FILE", help="write a new random private key to FILE")
    args = ap.parse_args(argv)
    env = dict(os.environ)
    if args.new:
        path = args.new.expanduser()
        try:
            write_new_key(path)
        except OSError as exc:
            ap.error(f"cannot create {path}: {exc.strerror}")
        env = {"KYA_MANDATE_KEY_FILE": str(path)}
        print(f"KYA_MANDATE_KEY_FILE={path}")
    try:
        public = mandate_signing_key(env).verify_key
    except MandateKeyError as exc:
        ap.error(str(exc))
    print("KYA_MANDATE_PUBKEY=" + base64.urlsafe_b64encode(bytes(public)).rstrip(b"=").decode("ascii"))


if __name__ == "__main__":
    main()
