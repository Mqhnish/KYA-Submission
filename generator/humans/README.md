# Human sessions: simulator, consent, recording protocol and validator

The brief needs at least 50 human sessions; the abstract promises 50+ consented recordings on top of the simulated
humans. Each recording needs a signed consent form. This folder has the simulator and everything needed to collect
the recordings.

| File | What it is |
| --- | --- |
| `model.py` | Simulated humans (desktop, mobile, screen reader, switch access) used by `make data`. |
| `CONSENT.md` | Information sheet and consent form. Print one per participant. |
| `validate.py` | Checks recorded sessions in the mock bank's log before they go into the dataset. |
| `kit.py` | The recording kit: printable forms, task cards and register, the runner page (`make recordkit`), and the end-of-day check (`make recordday`). See `docs/finals/RUN-SHEET.md`, "Quick version". |
| `recorder.js`, `recorder_demo.html` | Anay's first standalone recorder, written before the mock bank was on GitHub. Kept for reference; the mock bank's own logger (`mockbank/static/logger.js`) is the one in use. |

## How a recording is captured

The recording bank (`make recordbank`) logs every session in the `kya/schema.py` format
(documented in `docs/SCHEMA.md`) to `data/live_sessions.jsonl`, which is git-ignored:

- the page logger posts UI events: page views, clicks, key down and up (key class only), input changes (lengths
  only), focus, scroll, paste, form submits;
- the server writes login, logout, API calls, `txn_initiate`, `txn_confirm` and `mandate_present`.

Open `http://127.0.0.1:8001` in a fresh tab for each participant. They log in with their own account. The recording
bank tags each login with the participant and the next task number, counting earlier logins in the current log and
the archived logs in `data/raw/`. The logger puts the tags in page-view metadata, for example
`{"participant": "P07", "task": "T1"}`. Log out between tasks.

An optional `?participant=P07` link shows the matching account (`ACC0007`) and locks the login to it. The logger
still accepts `&task=T3` in the link. On the recording bank, the signed-in session uses the task number assigned by
the server. URL values are accepted only as short codes: `P` plus 2 or 3 digits and `T` plus 1 or 2 digits.

Check the log the same day:

```
.venv/bin/python -m generator.humans.validate --consented data/live_sessions.jsonl
```

`validate.py` groups the log by session and checks each one against the schema, the privacy rules and this protocol.
Errors (the session is `BAD`): an event the schema rejects; a forbidden key such as `key`, `value`, `text`, `email`,
`name` or `phone` at any depth (this is what keeps `meta` clean); more than one account; no client page view, or one
without user agent and viewport; a missing or malformed participant code (with `--consented`). Warnings: fewer than 20
events, untrusted (script-generated) input, `navigator.webdriver` set, no server events. Re-record anything `BAD`.

### Privacy by design
- Keystrokes carry a key class, never the key. Fields are recorded as lengths, never values. Typed text cannot be
  rebuilt.
- No element text, no IP. Elements are named by `id` or `name` only.
- Participants are pseudonymous codes (`P07`), never names.

## Running a session (session runner checklist)

1. Give the participant a printed `CONSENT.md`. Answer questions. Get both signatures. Write their participant code
   (next free `P##`) on the form.
2. Add a row to the consent register: code, date, runner, synthetic account, assistive-technology tag (only if they
   agreed), sessions recorded. Keep the register and the signed forms outside the repository (paper, or a private
   drive folder). The register is the only link between a name and a code. Destroy it after 31 Dec 2026.
   Assign the code a split before any of their sessions is ingested, and commit the file (codes only, no names):
   `python -m generator.humans.assign P07` (add `--train-only P07` for a pilot or team member). A split never
   changes once written; `make data` refuses recordings from a code with no split.
3. Give each participant their own synthetic account (`ACC0001` to `ACC0100`; password `demo`; `ACC0101` to
   `ACC0120` are kept for agent runs) and use it for all
   of their sessions, so the split by account keeps a person on one side. Write the account in the consent register.
   Keep `ACC0101` to `ACC0120` for the demo and the real agent runs.
4. Restart the recording bank between participants (`make recordbank`) so balances and payees start fresh.
5. Open a fresh browser window, on the participant's own device if possible (device variety helps). Go to
   `http://127.0.0.1:8001` (use the recording host’s IP on their device).
6. Hand over the task card and the made-up login. Don't coach or hurry them. Let them make mistakes.
7. After each task they log out; the next login in the same tab is recorded as the next task.
8. Run `validate.py` on the log the same day.

### Task cards (made-up details only)

| Code | Task |
| --- | --- |
| T1 | Log in and check your balance and saved payees (the bank shows no transaction list). |
| T2 | Pay ₹ (amount on card) to a saved payee. |
| T3 | Add a new payee (payee id on card), then send them ₹ (amount on card). |
| T4 | Pay a merchant (on card) for an order of ₹ (amount on card). |
| T5 | Free browse: do whatever you would normally check in a banking app, for about 2 minutes. |

Vary amounts and payees between cards so human transactions aren't all identical. Aim for 2 or 3 sessions per
person, and at least 20 different people, so the account-wise split has enough humans on both sides.

### Labels
Recorded sessions get `agent_class = human`, `label = legitimate`, `source = consented_human`, `framework =
human_recorded`, plus `participant` and `task` from `meta`. Sessions tagged as assistive technology also get
`assistive_tech = <tool>` from the consent register.

The generator's simulated accounts are also called `ACC0001` and up, so ingest must give recorded sessions their own
account ids (for example `HUM` plus the participant code) before they join `data/sessions.jsonl`, or the split by
account would mix a recorded person with simulated sessions. Split recorded sessions by participant.
