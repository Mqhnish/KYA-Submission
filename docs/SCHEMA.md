# KYA event schema

Code: `kya/schema.py` (pydantic v2). The brief requires a time-ordered JSON list of events per session with "session ID,
timestamp (ms), event type (page view, click, keystroke, form submit, API call, transaction), device and client
attributes, and for transactions the amount, payee, new-payee flag, merchant category and any attached agent mandate",
and says "Teams may add fields but must document their schema". This file is that documentation.

Column **Origin**: `brief` = named in the brief; `brief (category)` = the brief asks for "device and client attributes"
and this is our concrete choice; `added` = our addition beyond the brief.

## Session

A session is a JSON list of `Event` objects. `Session` validates that the list is non-empty, every event has the same
`session_id` and `account_id`, and `ts_ms` is non-decreasing. `kya.schema.read_sessions(path)` reads a JSONL log (one
event per line, any order), groups by `session_id`, sorts by `ts_ms` and validates.

Unknown fields are rejected (`extra="forbid"`), so producers and consumers cannot drift apart silently. Experimental
attributes go in `meta` until they are promoted to a real field.

## Scoring endpoints

Send JSON to `POST /score` as either a raw event list or `{"events": [...]}`. To score several independent sessions in one request, send either form for each item in `POST /score/batch`:

```json
{
  "sessions": [
    [{"session_id":"web-1","account_id":"A","ts_ms":1,"type":"page_view","page":"login"}],
    {"events":[{"session_id":"api-1","account_id":"B","ts_ms":2,"type":"txn_initiate","page":"transfer","source":"server","amount_inr":500,"payee_id":"P1"}]}
  ]
}
```

The batch returns an array in input order. Each item includes its zero-based `index`, `status`, and either a `score` with the same fields as `/score` or an error in `detail`. The HTTP response is 200 for a valid batch envelope, even when some sessions have an item status of 422. The envelope accepts 1–50 sessions and at most 25,000 events in total.

Browser events, mobile events mapped to the same schema, and bank-only transaction records can use all three scoring endpoints. Omit unavailable optional fields. Only report a bank event or a prior payment when the bank can attest to it. For live updates to one session, use `POST /score/stream` with `session_id` and the new `events`.

## Event fields

| Field | Type | Required | Origin | Meaning |
|---|---|---|---|---|
| `session_id` | str (1–128) | yes | brief | Session identifier. The mock bank's logger creates it client-side; raw-HTTP clients send it as `X-Session-Id`. |
| `account_id` | str (1–64) | yes | added | Synthetic account (the principal), e.g. `ACC0007`. Needed for the split by account and for principal history. |
| `ts_ms` | int ≥ 0 | yes | brief | Unix epoch time in milliseconds. |
| `type` | enum, see below | yes | brief (values extended) | Event type. |
| `page` | str (1–64) | yes | added | Logical page name: `login`, `balance`, `payee`, `transfer`, `pay`, `confirm`, or `api` for server events with no page header. |
| `target` | str or null | no | added | Element id/name the event hit (`login_btn`, `amount`), or the API path for `api_call`, or `transfer`/`merchant` for transactions. Never a value. |
| `key_interval_ms` | int ≥ 0 | no | added | On `key` down: ms since the previous keydown on this page (down-to-down). On `key` up: ms since the last keydown (approximate hold time). Absent on the first keydown. |
| `key_phase` | `down` or `up` | no | added | Key event phase. Allowed only on `key` events. |
| `key_class` | `char`, `backspace`, `enter`, `tab`, `nav`, `other` | no | added | Coarse class of the key; the key itself is never recorded. Allowed only on `key` events. |
| `value_len` | int ≥ 0 | no | added | Length of a field's value after `input_change`, or of pasted text for `paste`. Content is never recorded. |
| `key_timing` | `{presses, hold_mean_ms, overlaps}` | no | added | Only with `KYA_KEY_TIMING=1` on the mock bank. Totals for one field on its `blur` or the form's `form_submit`: completed key presses, mean hold time with each release paired with its own press, and presses that began while another key was held. Auto-repeats and modifier keys are left out. No feature reads it. |
| `amount_inr` | finite float, 0 to 1e10 | on `txn_initiate` | brief | Transaction amount in INR. NaN, Infinity and values above 1e10 are rejected (422). |
| `payee_id` | str | on `txn_initiate` | brief | Payee account id (transfer) or merchant id (merchant payment). |
| `payee_new` | bool | no | brief | True if the account has never completed a transfer to this payee (includes payees added in this session). Always false for merchant payments. |
| `mcc` | str, 4 digits | no | brief | Merchant category code (ISO 18245) for merchant payments, e.g. `5411`. |
| `txn_id` | str | no | added | Links `txn_initiate` to its `txn_confirm`. |
| `user_agent` | str | no | brief (category) | User-Agent string (client `navigator.userAgent` on `page_view`; request header on server events). |
| `client_hints` | dict | no | brief (category) | Client side: `navigator.userAgentData` (`brands`, `mobile`, `platform`). Server side: the `sec-ch-ua*` request headers. |
| `webdriver_flag` | bool | no | brief (category) | `navigator.webdriver`, recorded on `page_view`. |
| `headless_hints` | dict | no | brief (category) | Cheap headless-browser indicators on `page_view`: `plugins`, `languages` (counts), `has_chrome_obj`, `outer_zero`, `hardware_concurrency`, `notification_perm`. |
| `viewport` | dict of int | no | added | `w`, `h` (inner window) and `screen_w`, `screen_h`, on `page_view`. Used for client-consistency features. |
| `pointer` | `{x: float, y: float}` | no | added | Click position in viewport CSS pixels. Scripted `element.click()` gives (0, 0). |
| `trusted` | bool | no | added | The DOM event's `isTrusted`; false for events synthesised by page scripts. |
| `source` | `client` or `server` | no | added | Which side wrote the event (see "Producers"). |
| `mandate` | str or null | on `mandate_present` | brief | The attached agent mandate token, verbatim (format and verification: `kya/mandate.py`). Also copied onto `txn_initiate`. |
| `agent_id` | str or null | no | added | Self-declared agent id from the `X-Agent-Id` header, for the agent registry / provenance check. |
| `event_id` | str (1-96) or null | no | added | Live path only. Unique per event; a resent event keeps its id, so readers drop repeats. The logger uses `<session_id>-c<seq>-<page-load tag>`, the bank `srv-<random>`. Generated data leaves it null and no feature reads it. |
| `seq` | int ≥ 0 or null | no | added | Live path only. The logger's per-session counter. Orders events that share a `ts_ms` (`kya.schema.order_key`); events without it sort by `ts_ms` alone, in their original order, as before. |
| `meta` | dict | no | added | Escape hatch for experimental attributes. Features must not depend on it without a schema change. On a client `page_view` of a consented recording it holds the pseudonymous codes from the URL, `{"participant": "P07", "task": "T2"}` (see `generator/humans/README.md`). |

Session IDs, account IDs, page names and supplied event IDs must contain a non-whitespace character.
KYA preserves the original string so distinct IDs stay distinct. Equal timestamps are valid.
For browser interoperability, `ts_ms`, `seq`, `value_len` and `key_interval_ms` have an upper bound of
9,007,199,254,740,991. These fields and `amount_inr` reject JSON booleans.

### Event types

| `type` | Origin | Written by | Notes |
|---|---|---|---|
| `page_view` | brief | client | Carries the device/client attributes. |
| `click` | brief | client | `pointer`, `trusted`. |
| `key` | brief ("keystroke") | client | One event per keydown and per keyup. |
| `input_change` | added | client | DOM `input` event; `value_len`. A Playwright `fill()` gives one of these with no `key` events. |
| `focus`, `blur` | added | client | `focusin` / `focusout` on the target element. |
| `scroll` | added | client | Throttled to one per 250 ms. |
| `paste` | added | client | `value_len` of the pasted text. |
| `form_submit` | brief | client | Target is the form id. |
| `api_call` | brief | server | One per `/api/*` request; `target` is the path, `ts_ms` is the request arrival time. |
| `login`, `logout` | added | server | Successful login / logout. |
| `txn_initiate` | brief ("transaction") | server | Transfer or merchant payment created; requires `amount_inr` and `payee_id`. |
| `txn_confirm` | added | server | The pending transaction was confirmed and executed. |
| `mandate_present` | added | server | A mandate token arrived with a transaction request (body field `mandate` or header `X-KYA-Mandate`). |

## Producers (mock bank)

- **Client**: `mockbank/static/logger.js` buffers UI events in `sessionStorage` until the account is known (after
  login), stamps `account_id`, and POSTs them as a JSON list to `POST /events` (every 1.5 s, at 25 events, and with
  `sendBeacon` on `pagehide`). The server validates the list against `Event` and returns 422 on any invalid event.
  - Client telemetry only: the bank refuses an event of a bank-only type (`kya.schema.SERVER_EVENT_TYPES`: `api_call`,
    `login`, `logout`, `txn_initiate`, `txn_confirm`, `mandate_present`), one with a bank-only field
    (`kya.schema.BANK_ONLY_FIELDS`: `amount_inr`, `payee_id`, `payee_new`, `mcc`, `txn_id`, `mandate`, `agent_id`), one
    claiming `source: "server"`, and one whose `session_id` and `account_id` do not match a login on this bank (a
    logged-out session may still deliver its last batch). Accepted events are stored with `source: "client"`.
  - Acknowledgement: the reply is `{"accepted": n, "acked": [event_id...], "duplicates": n, "rejected": [{"index",
    "event_id", "reason"}]}`. The logger keeps each event until its `event_id` is acked or refused, resends on a
    network error, 408, 429 or 5xx, and drops a batch the bank answers with another 4xx. The bank logs a resent
    `event_id` once per session. One post is in flight at a time; `KYA.drain()` empties the buffer before logout.
- **Readers**: `kya.live.LiveLog` drops a repeated `event_id` and any bank-only type not marked `source: "server"`,
  and gives each session a revision that rises whenever a new event lands. `GET /live/score` is cached by that
  revision and returns it with the events and the score computed from them. `POST /score/stream` ignores an
  `event_id` it has applied, re-scores from the start when an event arrives late, and acknowledges in the headers
  `X-KYA-Accepted`, `X-KYA-Duplicates` and `X-KYA-Revision`.
- **Server**: `mockbank/app.py` writes `api_call`, `login`, `logout`, `txn_initiate`, `txn_confirm`,
  `mandate_present` itself, so a raw-HTTP bot that never runs the page JavaScript still leaves a session trace. Request
  headers used: `X-Session-Id` (required after login), `X-KYA-Page`, `X-Agent-Id`, `X-KYA-Mandate`, `User-Agent`,
  `sec-ch-ua*`.
- Both append to `data/live_sessions.jsonl` (override with env `KYA_LIVE_LOG`). Lines interleave; use `read_sessions`.

## Mandate token (`mandate` field)

The event schema is unchanged and the token still arrives verbatim in `mandate`, but the token now carries more
scopes. Format and verification are in `kya/mandate.py`: `base64url(canonical JSON payload).base64url(Ed25519 signature)`, payload
`{v: 1, mandate_id, agent_id, account_id, iat_ms, exp_ms, scopes, agent_key?}`, signed by the bank's consent
service. It is loosely inspired by AP2 open mandates and is not AP2-compatible.

### Scopes

An absent scope does not constrain. Unknown scope keys are refused at issue time and give `MANDATE_UNKNOWN_SCOPE`
at check time.

| Scope | Type | Origin | Meaning |
|---|---|---|---|
| `max_amount_inr` | float | added | Per-payment ceiling (for `AUTOPAY`, the maximum value of any debit). |
| `max_total_inr` | float | added | Sum of payments under the mandate within one session. |
| `max_txn_count` | int | added | Payments under the mandate within one session. |
| `allowed_payees` | list | added | Payee and merchant ids the agent may pay. |
| `allow_new_payee` | bool | added | `false` forbids paying a payee the account never paid. |
| `allowed_mccs` | list | added | Merchant categories allowed. |
| `allowed_actions` | list | added | Any of `transfer`, `merchant`, `add_payee`, `view_balance`, `confirm`, `login`, `logout`. |
| `profile` | `CIRCLE`, `AUTOPAY`, `RESERVE_PAY` | added (this phase) | Delegation profile, modelled on an NPCI UPI instrument (below). |
| `window_ms` | int > 0 | added (this phase) | Length of a rolling window counted back from each payment. |
| `window_max_inr` | float | added (this phase) | Cap on debits under the mandate inside the window: the bank's ledger of earlier sessions plus this one. |
| `window_max_txn` | int | added (this phase) | Cap on the number of debits inside the window. |
| `block_amount_inr` | float | added (this phase) | Amount blocked for one merchant; every debit under the mandate, in any session, draws it down. |
| `max_validity_ms` | int > 0 | added (this phase) | Longest allowed `exp_ms - iat_ms`. |
| `afa_threshold_inr` | float | added (this phase) | Above this amount a payment needs an additional factor of authentication. |
| `afa_threshold_by_mcc` | dict MCC -> float | added (this phase) | Per-category thresholds that override `afa_threshold_inr`. |
| `bound_device` | str | added (this phase) | `kya.mandate.device_id(User-Agent)` of the client the mandate was registered on; checked on every payment. |

Which payments count toward `max_total_inr` and `max_txn_count` is set by `MANDATE_COUNTER_SCOPE` in `kya/features.py`. The default, `"session"`, counts every mandate payment in the session, under whichever token it came. `"mandate"` counts only earlier payments under the same `mandate_id` (remediation F06). Rolling-window and merchant-block limits are keyed by `mandate_id` either way.

### Profiles

The profiles are modelled on the NPCI UPI Consolidated Circular v1.0 of 18 Sep 2026 (sections 14, 16 and 17,
https://www.npci.org.in/uploads/UPI_Consolidated_Circular_f9c023a0ef.pdf) and the BHIM UPI Circle press release of
25 Nov 2025. KYA checks a subset of those rules and claims no compliance with them.

| Profile | Modelled on | Limits KYA applies |
|---|---|---|
| `CIRCLE` | UPI Circle full delegation: "monthly spending limit up to ₹15,000 and an expiry duration up to 5 years" (BHIM press release); device and user identifiers validated on every payment (circular 17.4). | Rolling 30-day window, cap at most ₹15,000 (a token claiming more is held to ₹15,000), validity at most 5 years, optional `bound_device`. |
| `AUTOPAY` | UPI AutoPay: validity at most 30 years (14.5), a maximum value per recurring debit (14.6), later debits below ₹15,000, or ₹1,00,000 for some merchant categories, without AFA (14.11 to 14.13), revocation by the user (14.18, 14.19). | `max_amount_inr` required, exactly one payee, validity at most 30 years, optional frequency window, no-AFA threshold ₹15,000 by default and ₹1,00,000 for MCCs 6211 and 6300 (our mapping, configurable). |
| `RESERVE_PAY` | UPI Reserve Pay: funds blocked for one merchant, debited until the block is used up, expires or is revoked; P2M only; unused block checked before each debit (16.2, 16.4, 16.8). | `block_amount_inr` required, exactly one merchant, no `transfer` action, block drawn down across sessions. |

### Bank-side input: the mandate ledger

Window caps, Reserve Pay blocks and revocation depend on earlier debits and revocations that no event carries. The
scorer reads them from the bank's books, here `data/history.json`, key `mandates` per account:

```
"mandates": {"<mandate_id>": {"debits": [{"ts_ms": 1790000000000, "amount_inr": 2400.0, "payee_id": "PAY0012A"}],
                              "revoked_ms": null}}
```

`kya.model.load_ledgers` turns it into `kya.features.MandateLedger` objects, passed to `SessionState(ledger=...)`.
The agent never supplies this record.

### Reason codes

Codes come out in a fixed order (`kya.mandate.REASON_TEXT`). Each one becomes a plain-language reason; for the codes
added in this phase the reason quotes the numbers involved, for example "₹16,000 is above the ₹15,000 no-AFA
threshold for this merchant category; additional factor of authentication required (modelled on UPI AutoPay
rules)" or "Rolling 30-day spend under this mandate ₹14,200 + this ₹2,000 = ₹16,200, above the ₹15,000 cap
(modelled on the UPI Circle monthly limit of up to ₹15,000)".

| Code | Added in this phase | Policy floor |
|---|---|---|
| `MANDATE_BAD_SIGNATURE` | | block |
| `MANDATE_MALFORMED`, `MANDATE_UNVERIFIABLE`, `MANDATE_EXPIRED`, `MANDATE_NOT_YET_VALID`, `MANDATE_ACCOUNT_MISMATCH`, `MANDATE_AGENT_MISMATCH` | | hold |
| `MANDATE_REVOKED`, `MANDATE_DEVICE_MISMATCH`, `MANDATE_VALIDITY_EXCEEDED`, `MANDATE_UNKNOWN_SCOPE` | yes | hold |
| `SCOPE_ACTION_NOT_ALLOWED`, `SCOPE_AMOUNT_EXCEEDED`, `SCOPE_TOTAL_EXCEEDED`, `SCOPE_FREQUENCY_EXCEEDED`, `SCOPE_PAYEE_NOT_ALLOWED`, `SCOPE_NEW_PAYEE_NOT_ALLOWED`, `SCOPE_MCC_NOT_ALLOWED` | | hold |
| `SCOPE_WINDOW_AMOUNT_EXCEEDED`, `SCOPE_WINDOW_FREQUENCY_EXCEEDED`, `SCOPE_BLOCK_EXHAUSTED` | yes | hold |
| `AFA_REQUIRED` | yes | step_up (not a violation) |
| `MANDATE_MISSING` | | none (left to the model) |

### What "step-up" means

A step-up asks the customer for an additional factor of authentication (AFA) before the payment is released,
modelled on the RBI Authentication Mechanisms for Digital Payment Transactions Directions, 2025 (RBI/2025-26/79,
https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12898&Mode=0): at least two distinct factors, one of them
dynamically created or proven for payments that are not card-present, with issuers free to add checks based on
behavioural and contextual risk. Every `step_up` decision carries a reason saying so. The cost matrix is unchanged
(₹20 if legitimate, 30% of the amount if fraudulent).

## Output contract: `ScoreResponse`

| Field | Type | Meaning |
|---|---|---|
| `agent_class` | `human`, `scripted_bot`, `llm_agent` | Predicted class of the actor. |
| `trust_score` | float 0–100 | Agent Trust Score, higher is safer. |
| `action` | `allow`, `step_up`, `hold`, `block` | Recommended action. |
| `reasons` | list of non-empty str, at least one | Ranked plain-language reason codes, most important first. At least one is required so 100% of decisions carry reasons. |
| `latency_ms` | float ≥ 0 | Scoring latency in ms, excluding network time. |
| `review_queue` | bool, default `false` | **Added** (not in the brief). True when the decision goes to the human-review queue: every `hold`, and a `block` unless a bad mandate signature (`MANDATE_BAD_SIGNATURE`) forced it. False for `allow` and `step_up`. |
| `expected_costs_inr` | object `{allow, step_up, hold, block}` of float ≥ 0, or `null` | **Added.** Expected cost in INR of each action at this decision, E[a] = (1 − p)·legit[a] + p·fraud_share[a]·A under the brief's cost matrix (`Decision.expected_costs`), rounded to 0.01. |
| `chosen_by` | `cost_optimal`, `guard`, `mandate_override`, `accessible_friction`, or `null` | **Added.** What set the final action: the cheapest action, one of the two guards, a deterministic mandate rule that raised it, or the accessibility cap (off by default). |
| `analyst_counterfactual` | object or `null` | **Added, meant for analysts.** `{audience: "analyst", text, allow_max_amount_inr, cost_only_max_amount_inr}`: what would change the action with the fraud estimate held fixed. `cost_only_max_amount_inr` is set only when a valid mandate's remaining limit is lower than the cost threshold. `kya/api.py` returns it only to callers that send `X-KYA-Role: analyst` (the dashboard does) and `null` to everyone else, since the exact allow ceiling is what a cap-probing agent wants; the header is a convention, not authentication. See "Decision receipts" below. |
| `receipt_id` | 64 hex chars, or `null` | **Added.** SHA-256 hash of this decision's entry in the signed receipt log. Set by `kya/api.py` when the log is on; `null` from a bare `KYAModel.score()` call or with `KYA_RECEIPTS=off`. |
| `class_confidence` | float 0–1, or `null` | **Added (dashboard).** Calibrated stage-1 probability of `agent_class`, rounded to 4 places. Display only. |
| `mandate_check` | object or `null` | **Added (dashboard).** The mandate as a list of clauses, each marked from the reason codes the policy saw. Display only; see "Mandate slip" below. `null` when the session neither declared an agent nor sent a mandate. |

The first five fields are the brief's contract and are unchanged. The seven fields marked **Added** are optional
additions; clients that read the five brief fields can ignore them. The dashboard's agreement check compares class,
trust, action and reasons, and also every added field it draws (`class_confidence`, `review_queue`,
`expected_costs_inr`, `chosen_by`, `analyst_counterfactual`, `mandate_check`); `latency_ms` and `receipt_id` differ
from call to call and are not compared. No other fields are allowed in the response. The mandate profiles, the
ledger and the reason codes change which reasons are listed and, through the policy floors above, the action;
`mandate_check` only shows the clauses those codes came from.

### Mandate slip (`mandate_check`)

Built by `kya.mandate.mandate_slip` after the decision, from the verified mandate payload and the reason codes the
policy used. It changes nothing in the decision and is not written to the receipt (the receipt already holds the
mandate codes).

```json
{"status": "violated", "profile": "AUTOPAY", "profile_name": "UPI AutoPay", "mandate_id": "e2f9a388",
 "clauses": [{"id": "payees", "label": "Payees: MER001", "status": "fail", "codes": ["SCOPE_PAYEE_NOT_ALLOWED"]}, ...]}
```

| Field | Values |
|---|---|
| `status` | `missing` (an agent declared itself and sent no mandate), `unverified` (the token did not verify), `verified` (signature checked, no payment yet), `valid` (every clause met at the payment), `violated` (at least one clause broken) |
| `profile`, `profile_name` | `CIRCLE` / `AUTOPAY` / `RESERVE_PAY` and the UPI instrument it is modelled on, or `null` and "Custom mandate" |
| `mandate_id` | first 8 characters of the mandate id |
| `clauses[]` | one per scope the mandate carries, in a fixed order: signature, principal, validity, device, actions, per-payment cap, session total, session count, window cap, window count, block, payees, new payee, merchant category, AFA threshold |
| `clauses[].status` | `pass`, `fail` (a code for this clause fired), `step_up` (inside the mandate but above the no-AFA threshold: `AFA_REQUIRED`), `pending` (no payment checked against the mandate yet) |
| `clauses[].codes` | the reason codes that marked it |

A token that fails verification gives one failed signature clause and no others, since its clauses cannot be
trusted.

### Human review and accessibility-safe friction

`review_queue` gives held payments, and blocks a person could contest, a route to a reviewer who can release them.
It follows direction (xvi) of the Supreme Court in Pragya Prasun v. Union of India, 2025 INSC 599 (a mechanism for
human review with an officer empowered to override automated rejections); KYA only sets the flag, the queue itself
belongs to the bank.

The accessibility-safe friction rule (flag `kya.policy.ACCESSIBLE_FRICTION`; rule, criteria and dev results in
`report/DEV-SELECTION.md`) applies when the only evidence against a session is how it was operated: no mandate
violation or AFA requirement, a known payee, a usual amount with history, a known merchant category and no client
automation signal (`kya.policy.cadence_only`). With the flag on, such a session is never held or blocked; its action
is capped at `step_up`, and the step-up reason says the check is an in-app confirmation with no time limit that
works with a screen reader or switch access, instead of a 30-second OTP. The cap never lowers a `step_up` to
`allow`.

### Decision receipts

Every response carries the rupee cost of all four actions (`expected_costs_inr`) and what chose the action
(`chosen_by`), so a risk officer can see why, say, a step-up was cheaper than an allow.

`analyst_counterfactual` (`kya.policy.counterfactual`) holds the fraud estimate p fixed and says what would change
the action:

- No mandate rule sets the action: the largest amount at which the payment would be allowed. From
  E[allow] ≤ E[a] for every other action a, the closed form is
  A ≤ (1 − p)·(legit[a] − legit[allow]) / (p·(fraud_share[allow] − fraud_share[a])), minimum over a; with the
  default matrix the binding action is step-up, so A ≤ (1 − p)·20 / (0.7·p). Example text: "Would be allowed if the
  amount were ₹542 or less (now ₹3,000), holding the fraud estimate 5.0% and the mandate checks fixed".
  `allow_max_amount_inr` carries the number.
- A mandate rule raised the action: what the action would be without that finding, for example "If the payee were in
  the mandate, the payment would be allowed". `allow_max_amount_inr` is then `null`, since no amount alone reaches
  allow.
- A valid mandate binds before the cost threshold does: above the mandate's tightest remaining limit (per-payment
  cap, what is left of the per-session or rolling limit, a merchant block, or the no-AFA threshold) the payment would
  break the mandate, so `allow_max_amount_inr` is that limit and `cost_only_max_amount_inr` keeps the cost threshold.
  Example: "Stays allowed up to ₹12,000, what is left of the mandate's per-session limit; on fraud cost alone the
  threshold would be ₹28,542 at this fraud estimate 0.1% (amount now ₹6,500)". Added after the Receipts test run as
  display text; it changes no action.

The counterfactual is for analysts reading the receipt. It must not be shown to the customer or the agent, who could
otherwise split a payment to fit under the threshold. KYA does not enforce this: the API returns the field to any
caller, so the bank's front end has to drop it.

`kya/api.py` appends each decision to a hash-chained JSONL log signed with Ed25519 (PyNaCl), by default
`data/receipts/decisions.jsonl` (git-ignored; `KYA_RECEIPTS` sets another path or `off`). Each entry holds `seq`, a
UTC timestamp, the previous entry's hash, the signing key id, a body and its own hash and signature; `receipt_id` is
that hash. The body holds the decision (the brief's five fields, `review_queue`, p_fraud, amount, expected costs,
`chosen_by`, the cost-optimal and model actions, the guard, the mandate codes and the counterfactual), the model's data
fingerprint and calibration, and a SHA-256 digest of the submitted events, never the events themselves.
`make verify-receipts KID=<key id>` (`python -m kya.receipts verify --expect-kid KID`) reports an edited, deleted,
inserted or reordered entry, or one signed with any key other than the pinned one, and exits 1. Pin the key: by
default the verify key is read from the log's own directory, and anyone who can write that directory can re-sign the
whole log with a new key and replace the verify key file. Unpinned, the verifier still runs but prints a warning and
says the check proves consistency only. `python -m kya.receipts kid` prints the key id to record elsewhere (the
server also prints it when it creates a key); `KYA_RECEIPTS_KID` or `--key <file kept elsewhere>` pin it too. A cut
at the end of the log leaves a valid shorter chain; it is caught only against a head hash kept elsewhere
(`--expect-head`). The signing key sits next to the log for the demo; a bank would keep it apart.

This design is modelled on AP2's signed mandates and receipts, on the evidence an issuer needs under para 9 of the RBI
Authentication Directions 2025 (RBI/2025-26/79), which make the issuer compensate a customer in full for losses from
non-compliance, and on the one-year log retention in DPDP Rule 6(1)(e) as given in secondary copies of the Rules. It is
not a claim of compliance with any of them. Retention and deletion stay with the bank.
