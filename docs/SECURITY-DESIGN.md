# Security design: issuer key and device binding

Status on 15 Dec 2026: a design for a real deployment. Only the key-loading option in part 1 is built. The prototype
is for local use only.

## What the prototype does today

| Item | Today | Weakness |
|---|---|---|
| Mandate signing key | Derived from a public seed in `generator/keys.py`, so the data reproduces | Anyone can sign a mandate the default scorer accepts |
| Trusted public key | Stored with the model. `KYA_MANDATE_PUBKEY` replaces it at start-up | One key at a time, so no rotation |
| Device binding | `bound_device` is a hash of the User-Agent (`kya.mandate.device_id`) | Anyone who copies the User-Agent passes |
| Agent key | A mandate can name the agent's public key, and the registry compares it | The agent never proves it holds the private key |

The scorer only ever needs the public key. The private key belongs to the bank's consent service.

## 1. Mandate signing key

### Built now: load the demo key from outside the repository

```sh
.venv/bin/python -m generator.keys --new ~/kya-issuer.key
```

It writes a random key to a file only its owner can read, then prints `KYA_MANDATE_KEY_FILE` and
`KYA_MANDATE_PUBKEY`. Set the first in the terminal that runs `demo/scripted_agent.py`. Set the second in the
terminal that runs the scoring API. `.env.example` lists both.

- With nothing set, the demo uses the test key, as before. The generated data always does.
- If only one side is set, the mandate fails its signature check and the payment is blocked.
- An unreadable or malformed key stops the demo. It never falls back to the test key, and errors never show the key.

This keeps a demo key out of Git. It does not protect a key on a laptop that someone else controls.

### For a bank: keep the key in a hardware security module

1. **Create the key inside the module** and mark it non-exportable. Ed25519 is in FIPS 186-5 and PKCS#11 v3.0, but
   not every module supports it. Check first. If it is missing, use ECDSA P-256 and add an algorithm field to the token.
2. **Only the consent service may ask for a signature**, after the customer approves the mandate. It sends the exact
   payload bytes. The scorer, the bank app and the agents have no access to the module.
3. **Check the request before signing.** The service enforces the profile limits (caps, validity, payees) itself, so a
   bug elsewhere cannot get an unlimited mandate signed.
4. **Log every signature** with the mandate id, account, approval reference and key id, in a store the consent service
   cannot edit. Alert when the number signed and the number approved differ.
5. **Two people** approve creating, rotating or destroying a key.

### Rotation and compromise

The token needs a signed `kid` (key id) and the scorer needs a list of trusted keys, each with a start and end time.

- **Planned rotation:** publish the new public key, start signing with it, and keep the old one for checking until its
  last mandate expires or is re-issued.
- **Suspected theft:** remove the key from the list at once. Every mandate under it stops working, so the bank needs a
  way to ask customers to approve again. Do not accept old tokens by their `iat_ms`, since a thief can backdate it.
- A token with an unknown or missing `kid` fails. Adding the field changes the token format, so it needs a version bump
  and must not touch the frozen data.

## 2. Device-bound key

### The gap

A stolen mandate replayed from another device is caught today only if the thief's User-Agent differs. The held-out
replay attacks did differ. A thief who copies the User-Agent string passes this check, and the remaining defence is
the mandate's own limits plus the fraud model.

### Design

**Registering.** When the customer approves a mandate, the device creates a key pair in its secure hardware and sends
the public key. The consent service puts a hash of that public key into the signed mandate as `bound_key`. It replaces
`bound_device`.

**Paying.**

1. The client asks the bank to pay. The bank creates the transaction and returns a random 32-byte challenge, stored
   with the transaction and valid for 60 seconds.
2. The device signs one message: a fixed label, the challenge, transaction id, mandate id, payee and amount.
3. The bank checks the signature against `bound_key`, checks every field against its own record, and marks the
   challenge used, whatever the result.
4. The bank tells the scorer the outcome on the server-side payment event: `verified`, `failed` or `absent`. The scorer
   never takes this from client telemetry.
5. `failed` or `absent` under a mandate that requires a key is a mandate violation, like today's device mismatch.

Signing the payee and amount matters. A signature over the challenge alone could be moved to a different payment.

| Client | Key store |
|---|---|
| Phone app | Secure Enclave or Android Keystore, with hardware attestation checked at registration |
| Browser | A passkey (WebAuthn). The challenge it signs is a hash of the message above |
| Server-side agent | A key in the operator's own hardware module or cloud key service, matched to `agent_key` |

### What it would not stop

- Malware or a person using the real, unlocked device.
- A prompt-injected agent. It holds the right key and signs the wrong payment. The payee list is the defence there.
- A customer tricked into approving a mandate for the thief's device at registration.

A lost device needs a recovery path, and that path becomes the weak point. Treat it as a new mandate with full
authentication, never as a key swap.

### Why it is not built here

The mock bank's clients have no secure key store. A software key in the browser or in the demo script could be copied
like the User-Agent, while the screen would say "device verified". It would also add a field to the event schema and a
feature the frozen model never saw.

Conditions for building it: off by default, the same decisions as now when off, full-session and stream scoring
agree, and tests for a reused challenge, an expired one, a changed payee or amount, a wrong key and a missing
signature.

## Order of work for a pilot

1. Issuer key in a hardware module, with `kid` and a trusted key list.
2. Access control on the analyst view and review queue. `X-KYA-Role` is a display convention, not a login.
3. Device-bound keys on one phone platform.
4. Receipt signing key in the same module as the issuer key, under a separate role.
