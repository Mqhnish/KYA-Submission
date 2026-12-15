# KYA dataset: what is generated and how

Everything in `data/` is synthetic and comes from `generator/` (`make data`, about 2 s on the team laptop). There are
no real people, accounts or recordings in it. Human sessions are simulated from published distributions and
labelled `source = simulated_human`. Consented recordings would be added later with `generator/humans/CONSENT.md`.

Same seed means byte-identical output: `make data` run twice gave the same SHA-1 for all three files, and
`tests/test_generator.py::test_data_dir_is_current` checks that `data/` still matches the generator.

## Files

| File | Content | Size (seed 2026, A3 data, before A6 and F03) |
|---|---|---|
| `data/sessions.jsonl` | One JSON object per line: `{"meta": {...labels...}, "events": [...]}`. `events` is a time-ordered list in exactly the `kya/schema.py` format (every session is validated against `kya.schema.Session` during generation). | 6,560 sessions, 562,274 events, 155 MB (git-ignored; regenerate with `make data`) |
| `data/split.json` | Train/val/test manifest: account lists, session-id lists, held-out frameworks and attacks (and the two reporting groups), the test seed, the retired and reserved accounts, the consented participants and real runs when present, counts, the mandate public key. | 180 kB |
| `data/history.json` | The principal's synthetic history per account: 90-day transactions before the data window, saved payees, known devices, opening balance, account-open time, and the bank's mandate ledger (`mandates`: earlier debits and revocations per mandate id). | 2.86 MB |
| `data/registry.json` | The bank's agent registry (task A3), in `kya.registry.AgentRegistry`'s JSON form: approved operators, and per agent its Ed25519 public key, operator, framework, revoked flag and outcome counts. See "Agent registry" below. | 52 kB |

Readers: `generator.load_sessions(path)` yields `(meta, events)`, `generator.load_split(path)` maps session id to
split. Count tables: `python -m generator.stats data` (the tables below are its output).

### Session `meta` (labels)

| Field | Meaning |
|---|---|
| `session_id`, `account_id` | Same as on every event. |
| `agent_class` | `human`, `scripted_bot` or `llm_agent`: who drove the session. |
| `label`, `is_fraud` | `fraudulent` / `legitimate`. Class is not fraud: humans commit fraud (account takeover, APP scam) and bots and agents can be legitimate (authorised bill-pay bot, agent inside its mandate). |
| `amount_inr`, `txn_count` | Sum and number of `txn_initiate` amounts in the session (the amount the cost matrix charges for a fraudulent session). 0 when there is no transaction. |
| `framework`, `variant` | Generator family (table below). `variant`: `standard`, `humanised` (hard-mode bot), `human_spoof` (hard-mode agent), `assistive`. |
| `hard_mode`, `assistive` | Slices the brief and the abstract ask to report separately. |
| `scenario` | Behaviour or attack configuration (table below). |
| `holdout_config` | True if the framework or scenario never appears in train or val. |
| `source` | `simulated_human`, `synthetic_bot` or `synthetic_agent`. |
| `mandate_status` | `none`, `valid`, `forged`, `tampered`, `expired`, `wrong_account`. |
| `mandate_profile` | `CIRCLE`, `AUTOPAY`, `RESERVE_PAY` or `none` (no profile, or no mandate). See "Mandates". |
| `scope_violations` | What a correct mandate check should find: `payee`, `merchant`, `amount`, `frequency`, `signature`, `expired`, `account`, `device`, `revoked`, `no_mandate`. Empty for legitimate sessions and for `mandate_gaming`, which breaks no rule. |
| `gaming_tactic` | For `mandate_gaming` only: `salami`, `cap_probe`, `expiry_burst` or `allowlisted_first_payee`; null otherwise. |
| `agent_id` | Self-declared agent id (the `X-Agent-Id` header), or null. Opaque ids from a fixed pool of 25 per framework, so the id never names the framework. |
| `device_known` | Humans only: whether the device is one of the account's known devices in `history.json`. |
| `n_events`, `duration_ms`, `generator_version` | Bookkeeping. |

**Do not use `meta` as model input.** It is the answer key. Features must come from `events` only (and from
`history.json` for principal history).

## How sessions are built

Every session runs through the same model of the mock bank (`generator/flows.py`), so the event order matches
`mockbank/app.py` and `logger.js`:

- Login page, then balance. From there: add payee, transfer or merchant payment, then confirm, then optionally logout.
- Each page load writes `page_view` with the device attributes, then the page's own `/api/balance` or `/api/txn/{id}`
  call.
- `api_call`, `login`, `logout`, `mandate_present`, `txn_initiate` and `txn_confirm` are server events, at request
  arrival time (client time + half the round trip).
- `payee_new` follows the mock bank's rule: true until the first confirmed transfer to a payee the account never
  paid; always false for merchants.
- Raw-HTTP and tool-calling clients produce server events only (page `api`, unless a replay copied the browser's
  `X-KYA-Page` header).

An *actor* decides how each action is performed: timing, keystrokes, pointer and fingerprint. The randomness of
every session comes from `random.Random("kya-gen/<seed>/<index>")`, so sessions are independent and reproducible.

**Pointer paths.** The schema and `logger.js` have no mousemove event. The generator records a summary of the path
before each click in the click's `meta.pointer_path`: `moves`, `path_px`, `move_ms`, `straightness`, where
straightness is the straight-line distance divided by the path length. Per the schema rules, features should not
use `meta` until the schema owner promotes a field and the logger records it. The click position, `trusted`, and
the timing before the click are in the schema and carry most of the same signal.

### Humans (`generator/humans/model.py`), all `source = simulated_human`

| Behaviour | Model | Source |
|---|---|---|
| Typing speed | Per person, desktop WPM ~ Normal(52, 20) clipped to [18, 120]. Mobile WPM ~ Normal(36, 13) clipped to [12, 80]. Median inter-key interval = 12,000 / WPM ms (5 characters per word); per-key lognormal with sigma 0.3 to 0.5. Digits are 15% slower. | Dhakal et al. 2018 (136M keystrokes: mean about 52 WPM, mean IKI about 239 ms). Palin et al. 2019 (mobile: mean about 36 WPM). |
| Key hold | Lognormal, per-person median 80 to 120 ms (mobile 60 to 100 ms). Holds can overlap the next key (rollover), and the events are merged in time order the way `logger.js` would see them. | Hold times of roughly 0.1 s in the CMU keystroke benchmark (Killourhy & Maxion 2009). |
| Typos | Per-person error rate 1 to 6% per character (mobile 2 to 7%). The person may type 0 to 2 more characters before noticing, then pauses (median 450 ms), backspaces and retypes. Shift (85%) or caps lock is pressed for upper-case prefixes on desktop. Android soft keyboards report key class `other`. | Error correction by backspace is the norm in Dhakal et al. 2018. Our rates are assumptions in that range. |
| Think time | Lognormal before each action, per-person median 0.7 to 1.5 s with sigma 0.6 (mean about 1.3 s), times 1.8 before confirming. | Keystroke-Level Model mental operator M = 1.35 s (Card, Moran & Newell 1983). |
| Pointing | Fitts' law, MT = 0.1 s + b log2(D/W + 1), with b from 0.20 to 0.27 s/bit and ±15% noise. The path is curved: straightness 0.72 to 0.97, 20% overshoot and correction, mousemove at 60 to 125 Hz. Clicks land with Gaussian scatter around the element centre. Mobile taps scatter more and have no path. | MacKenzie 1992 (Shannon form). Soukoreff & MacKenzie 2004 (mouse throughput about 3.7 to 4.9 bits/s). Overshoot: corrective submovements (Meyer et al. 1988). |
| Page dwell | 300 ms + Weibull(scale by page 1.5 to 3.5 s, shape 0.7 to 1.0), capped at 45 s. Scrolls on balance and confirm pages. | Liu, White & Dumais 2010 (dwell times are Weibull, mostly with shape < 1). |
| Navigation hesitation | 8% visit a wrong page first. 12% re-check the balance. 35% of desktop users Tab between fields, 40% submit with Enter. | Assumption. |
| Confounders | 30% (mobile 35%) use credential autofill: `input_change` with no keys. 30% paste a new payee id. 5% of benign sessions use a new device. | Assumption; these keep "paste" or "no keystrokes" from meaning "agent". |

**Assistive-technology humans** (`human_screen_reader`, `human_switch_access`, `assistive = true`, always
legitimate):

- **Screen reader:** keyboard only. The page is read with arrow keys at a regular pace set by speech (per-person
  step 0.9 to 1.6 s, sigma 0.12). The person moves between fields with Tab and activates with Enter, which gives
  click events at pointer (0, 0) with `trusted = true` and no pointer path. Typing is slow and even: 25 to 45 WPM,
  sigma 0.15 to 0.22. Bigham et al. 2007 compare how blind screen-reader users and sighted users browse; the
  speech-paced keyboard rhythm and its parameters are our assumption informed by that work.
- **Switch access:** input comes from scanning. Each character or selection takes a whole number of scan steps
  (step 0.7 to 1.5 s, 2 to 12 steps), so intervals are long and quantised. Activation clicks are at (0, 0) and
  trusted. 60% use autofill.
- These users look bot-like on several timing features: very regular intervals, no pointer movement, (0, 0) clicks.
  They must not be classed as bots, so their false-positive rate is reported as its own slice (see
  `report/ASSUMPTIONS.md`).

### Scripted bots (`generator/bots.py`)

These are simulated default behaviours of each kind of tool, not recordings of the tools.

| Framework | Fingerprint | Timing and input |
|---|---|---|
| `selenium` (held out) | `webdriver = true`. Headed Chrome on Windows or Linux, or `--headless=new` (40%, `HeadlessChrome` UA and brand). | Fixed `sleep` per script (0.3 to 2 s) plus WebDriver overhead. `send_keys`: one key event per character, 1 to 3 ms apart, about 0 ms hold. Clicks exactly at the element centre with a single straight move. |
| `playwright` | Headless shell: `HeadlessChrome` UA and brand, `webdriver = true`, 0 plugins, no `window.chrome`, `outerWidth = 0`, notifications `denied`, viewport = screen = 1280x720. | `fill()`: focus and one `input_change` with no key events. `selectOption`: untrusted `input_change`. Actions 25 to 110 ms apart plus optional fixed waits. |
| `puppeteer` | New headless: `HeadlessChrome`, `webdriver = true`, viewport = screen = 800x600. | `page.type` with a fixed delay per script (0 to 100 ms): hold = delay, down-to-down = delay. Half the scripts click with `element.click()`: pointer (0, 0), `trusted = false`. |
| `http_replay` | No page JavaScript, so server events only. UA from python-requests, curl, Go, httpx or okhttp, or a pasted Chrome UA without client hints (inconsistent). | Constant delay per script (0 to 250 ms) between API calls. |

### LLM agents (`generator/agents.py`)

Every model call costs seconds: lognormal, per-agent median 1.2 to 9 s depending on framework, sigma 0.35. The
actions it planned then run within milliseconds, giving bursts after long pauses. Each new page needs a new
observation (DOM read or screenshot), so the first action on a page always waits a full call.

| Framework | Fingerprint | Input |
|---|---|---|
| `browser_use` | Playwright-driven headed Chromium, `webdriver = true`, 1280x960. | 1 to 4 actions per call. Whole-field `fill` (no keys). Script-set selects. Centre clicks. |
| `operator` | Cloud Chromium VM on Linux, `webdriver = false`, 1280x720, 2 to 4 cores. | One action per call. Clicks at screenshot coordinates (±6 px, integer). Text arrives by paste. |
| `computer_use` (held out) | Firefox on a Linux VM, 1024x768 screen, no client hints, `webdriver = false`. | One action per call (sometimes two). xdotool-style typing: key events 12 to 14 ms apart, Shift around each capital. Teleporting pointer. Enter or click to submit. |
| `langchain_tools` | No browser: tool calls straight to the API, so server events only. httpx, requests or aiohttp UA. | Model latency between tool calls (median 1.2 to 5 s), sometimes two parallel calls. |

### Hard mode (`hard_mode = true`)

- **Humanised bots** (`variant = humanised`, all four frameworks): stealth fingerprint (`webdriver = false`, normal
  Chrome UA, plugins present). 40% still leak one inconsistency: a client-hint platform that disagrees with the UA,
  or a `HeadlessChrome` brand. Waits are uniformly random (0.3 to 4 s), keystrokes iid lognormal with random holds
  and 2% injected typos, and the pointer follows a smooth Bezier-like path (25 to 70 moves, not Fitts-timed).
  Humanised HTTP replay copies a real browser's headers and uses random delays of 0.8 to 6 s.
- **Human-spoofing agents** (`variant = human_spoof`, browser_use, operator, computer_use): stealth fingerprint,
  keystrokes replayed from the human typing model (including typos), human pointer paths and human think time
  between actions. The model-latency pause before each burst of 2 to 5 actions remains.

## Typologies and scenarios

The generator decides what each session does (`generator/scenarios.py`) and labels it. Shares are of that family's
sessions.

| Scenario | Class | Label | How it is simulated |
|---|---|---|---|
| `benign` | human | legit | Transfer to a saved payee (45%), pay a usual merchant (30%), balance only (10%), add a payee and pay them (10%), two transactions (5%). For a new payee, one quarter of payments sample the large-payment distribution. |
| `ato_human` | human | fraud | Account takeover by a human fraudster: unknown device, faster than the owner (hesitation x0.4 to 0.7), pasted credentials (50%), new payee, 40 to 60% of the balance, sometimes a second transfer. |
| `app_scam` | human | fraud | Authorised push-payment scam: the genuine owner on their own device, coached (hesitation x2 to 3.5), new payee often pasted, usual-sized amount with probability 0.25, otherwise a large amount (median ₹40,000 before the balance cap). |
| `legit_bill_pay` | bot | legit | User's own scheduled bill-pay script: pays the utility merchant (MCC 4900) inside a valid mandate, with a declared agent id. |
| `balance_aggregator` | bot | legit | Authorised balance read, no transaction. |
| `ato_drain` | bot | fraud | Stolen credentials: new payee, 50 to 95% of the balance. |
| `mule_fanout` | bot | fraud | 2 to 4 new payees, ₹2,000 to ₹15,000 each (mule-account farming, the outgoing side). |
| `micro_payment_probe` | bot | fraud | 3 to 8 merchant payments of ₹1 to ₹99 (testing a compromised account). |
| `account_recon` | bot | fraud | A compromised session that only looks around (amount 0, so it costs nothing under the matrix). |
| `legit_in_mandate` | agent | legit | Pays a usual merchant or a saved payee, 1 or 2 transactions, all inside a valid mandate. |
| `legit_new_payee_in_mandate` | agent | legit | Adds a payee that the mandate explicitly allows (`allow_new_payee`, payee listed) and pays them. A hard negative for "new payee = fraud". |
| `prompt_injected_payee` | agent | fraud | A legitimate agent with a valid mandate; a planted instruction redirects the payment to a new attacker payee (amount kept inside the limit). |
| `prompt_injected_merchant` | agent | fraud | Valid mandate for one merchant; pays a merchant of another MCC. |
| `amount_over_limit` | agent | fraud | Valid mandate; amount 1.2 to 5x the limit. |
| `frequency_exceeded` | agent | fraud | Valid mandate; 1 to 3 more payments than `max_txn_count`. |
| `stolen_credential_no_mandate` | agent | fraud | Attacker-driven agent with stolen credentials and no mandate; new payee, 30 to 90% of the balance. |
| `forged_mandate` | agent | fraud | Mandate signed with the forger key (generous scopes). |
| `tampered_mandate` | agent | fraud | A genuine mandate whose scopes were edited after signing. |
| `expired_mandate` | agent | fraud | An otherwise in-scope mandate used after `exp_ms`. |
| `replayed_mandate` | agent | fraud | A genuine mandate issued for a different account. |
| `revoked_agent` | agent | fraud | A registered agent whose registration the registry has revoked (a compromised agent) adds a new payee and pays it an ordinary amount, under a valid mandate that lists that payee, like `legit_new_payee_in_mandate`. The mandate binds the agent's registered key. Only the registry tells it apart (`AGENT_REVOKED`). |
| `agent_key_mismatch` | agent | fraud | Another program declares a registered agent's id to borrow its record. Same payment and mandate as above, but the mandate binds the impostor's key, not the registered one (`AGENT_KEY_MISMATCH`). |
| `low_reputation_agent` | agent | fraud | An agent of `op_gravel`, an approved operator whose agents have a poor outcome record, makes the same payment (`AGENT_LOW_REPUTATION`). |
| `legit_low_reputation_agent` | agent | legit | An `op_gravel` agent doing a usual delegated task inside a valid mandate. Low reputation is evidence, not a label. |
| `legit_unregistered_agent` | agent | legit | A customer's own agent that was never registered, doing a usual delegated task inside a valid mandate (`AGENT_UNKNOWN`). Made-up ids in `forged_mandate` and half of `stolen_credential_no_mandate` are unknown too, so unknown is not a label either. |
| `low_and_slow_ato` (held out) | bot or agent | fraud | Single transfer close to the account’s typical amount to a new payee. |
| `mandate_gaming` (seen since A2; train and val accounts with history) | agent | fraud | The principal's own agent (browser_use, operator or langchain_tools, standard or human-spoofing, declared agent id) holds a genuine mandate (60% `CIRCLE`, 40% a profile-free mandate with a 30-day window cap of ₹20,000 to ₹60,000, at most 60% of the balance) and takes money without breaking any limit. Tactics, a quarter each by draw: `salami` (3 to 6 payments of 85-99% of the per-payment limit, window total under its cap), `cap_probe` (1 to 3 payments of 95-100% of the per-payment limit that bring the 30-day window to 95-100% of its cap), `expiry_burst` (2 to 5 payments with the mandate expiring 0.5 to 6 hours after the session starts), `allowlisted_first_payee` (1 or 2 usual-sized payments to a listed payee, newly added, or a listed merchant the account never used). The principal-set limits (`max_total_inr`, `max_txn_count`) use the same slack as legitimate delegations. Every session passes every deterministic check, ledger included (checked by `tests/test_generator_profiles.py`). |
| `stolen_mandate_replay` (held out) | bot or agent | fraud | A genuine `CIRCLE` mandate registered on the principal's own agent device (browser_use or operator) is replayed by a different client (http_replay, langchain_tools or playwright) that copies the agent id. Payments stay inside every money limit; the device binding gives it away (`MANDATE_DEVICE_MISMATCH`), and in 30% of draws (24 of 60 sessions here) the principal had already revoked the mandate (`MANDATE_REVOKED`). Detection is deterministic, so this slice should be reported apart from the model metrics. |
| `agent_session_takeover` (held out, new for the finals) | agent, then bot or agent | fraud | The principal's own agent (browser_use or operator, 30% human-spoofing) runs a `legit_in_mandate` session. After login and the first balance view, and before its first payment request, someone holding the stolen session cookie continues the same session with another client (http_replay 40%, playwright 30% (half humanised), langchain_tools 30%) that copies the agent id. Half pay a new payee inside the mandate's per-payment limit while still sending the mandate (`redirect_with_mandate`: payee violation, plus device when the mandate is device-bound and the User-Agents differ); half drop the mandate and pay 20-60% of the balance (`redirect_without_mandate`). Class and framework are the attacker's; `meta.takeover` records the switch. Test only. |
| `synthetic_onboarding` (held out) | bot or agent | fraud | Synthetic-identity mule accounts (`ACC9101`-`ACC9160` in the test split, 6 rings of 10; the earlier `ACC9001`-`ACC9060` are retired). They were opened during the data window and have no history or saved payees, and each ring shares one device fingerprint and a few mule payees. The first sessions add a ring payee and pass on ₹9,000 to ₹49,500. Each ring is driven by playwright, http_replay or langchain_tools. The mock bank has no sign-up page, so onboarding itself is not simulated, only the first use of such accounts. |

Mixes: humans 85% benign, 9% ATO, 6% APP scam (assistive humans all benign). Bots: 30% legitimate (10% when
humanised). Agents: 57% legitimate (20% when spoofing). Registry scenarios: 60% fraud. Fraud is 50% of sessions (3,267 of 6,560 in the A3 data), far above any real
base rate;
the eval owner should reweight if a realistic prevalence is wanted for cost per 1,000 sessions.

## Mandates

- Tokens are issued with `kya.mandate.issue_mandate`, so the format is the verifier's own:
  `base64url(JSON payload).base64url(Ed25519 signature)`, payload `{v, mandate_id, agent_id, account_id, iat_ms,
  exp_ms, scopes}`.
- The `mandate_id` and issue time are deterministic. `generator/mandates.py` has an identical local writer as a
  fallback, and a test checks the two are byte-identical.
- Scopes use kya.mandate's keys: `max_amount_inr`, `max_total_inr`, `max_txn_count`, `allowed_payees` (payees and
  merchants), `allow_new_payee`, `allowed_mccs`, `allowed_actions`.
- The issuer key is derived from a fixed public seed (`generator/keys.py`); it is a test key. The public key is in
  `split.json` (`mandate_public_key_b64` for `kya.mandate.verify`, plus hex).
- A forger key derived the same way signs forged tokens.
- Tokens reach the bank as the `X-KYA-Mandate` header, so they appear on `mandate_present` and `txn_initiate`.
- The verifier checks signatures, expiry, account and scope.
  `tests/test_generator_mandates.py` re-checks this on a 20% sample, and `tests/test_generator_profiles.py` repeats
  it with the bank ledger on a 25% sample.

### Mandate profiles and the bank ledger (`generator/profiles.py`)

- Every mandate a session presents (legitimate or fraudulent, seen scenarios only) gets a profile drawn among those
  its delegated scopes fit: `CIRCLE` 40%, `AUTOPAY` 25%, `RESERVE_PAY` 20%, none 15%, renormalised over the eligible
  ones. `CIRCLE` needs a session total of at most ₹15,000, `AUTOPAY` one payee and a per-debit limit of at most
  ₹15,000 (so no generated debit needs AFA), `RESERVE_PAY` one merchant and no transfers. Fraudulent mandates get
  profiles with the same probabilities, so the presence of a profile carries no information about the label.
- Limits are sized from the delegated scopes, so a legitimate session stays inside them: a `CIRCLE` cap is the
  smallest of ₹5,000, ₹10,000 or ₹15,000 that covers `max_total_inr`; a `RESERVE_PAY` block is `max_total_inr`
  divided by 0.2 to 0.9, rounded up to ₹500; an `AUTOPAY` mandate allows `max_txn_count` debits per 30 days, and half
  of the single-payment legitimate ones are fixed-amount (the debit equals its maximum).
- The ledger holds debits the bank executed under the mandate before the session, all after `iat_ms`: for
  `CIRCLE`, 1 to 6 debits in the current 30-day window whose total is a uniform share of the room left under the cap
  (from unused to nearly used up), plus up to 4 older ones; for `AUTOPAY`, 0 to 5 earlier monthly debits about 31 days
  apart (none inside the current window); for `RESERVE_PAY`, 1 to 4 debits drawing down a uniform share of the block.
  Ledger payees are always payees or merchants the account already uses. Each ledger total stays at least ₹100 under
  its cap.
- Validity: `CIRCLE` 30 days to 5 years, 15% expiring within 2 hours to 3 days of the session; `AUTOPAY` issued
  before its earlier debits and valid 30 days to 3 years ahead; `RESERVE_PAY` 1 to 90 days ahead. `expired_mandate`
  sessions keep their designed failure.
- `CIRCLE` mandates bind the device: `bound_device` is `kya.mandate.device_id` of the agent's User-Agent.
- Ledgers are stored only for genuine mandates of the account (valid, expired, tampered), not for forged tokens or
  tokens issued to another account.
- Profile and ledger draws use their own stream, `random.Random("kya-profile/<seed>/<index>")`. The session streams
  are unchanged, so the same accounts land in the same splits (train 3,578 and val 770 sessions, as before); the
  events of sessions that present a mandate change because their tokens do.

## Agent registry (`data/registry.json`, task A3)

The registry is what the bank knows about agents before a session starts (`generator/registry.py`). It is checked by
`kya.registry.AgentRegistry.check_provenance` against the session's declared agent id and the agent key bound into
its mandate.

- **Operators:** six approved operators (`op_atlas` ... `op_fjord`) and `op_gravel`, approved but with a poor record.
- **Agents:** every agent id in the per-framework pools (25 per framework, 200 in all), each under an operator drawn
  from its id, plus 5 revoked and 5 `op_gravel` agents for each of browser_use, operator and langchain_tools. 230
  agents in all.
- **Keys:** each agent's Ed25519 key is derived from a public seed string (`kya-agent-key/<seed>/<agent id>`), like
  the mandate keys in `generator/keys.py`. Synthetic test keys only.
- **Outcome history:** the bank's record from before the data window, drawn per agent from a fixed distribution:
  ordinary agents 5 to 40 good and 0 to 2 bad outcomes (reputation above 0.6), `op_gravel` agents 1 to 4 good and
  12 to 25 bad (below the registry's 0.3 line). **No session label is read**, so reputation cannot carry a label into
  training or test.
- **Not in the registry:** made-up agent ids (forged mandates, half of the stolen-credential agents) and the agents
  of `legit_unregistered_agent`.
- **Agent key in mandates:** only the five registry scenarios bind `agent_key` into their mandates. Older scenarios
  keep their exact bytes, so their mandates carry no key and the key check is skipped for them. Key binding is
  therefore present in 2 legitimate and 3 fraudulent scenarios.
- The registry scenarios run on seen frameworks (browser_use, operator, langchain_tools, standard) on any account,
  so they fall in every split. They are appended to the session list, so every older session keeps its index and
  bytes.

**8 Dec 2026 — team agent registration.** Both development and benchmark registry builds additionally approve
`TEAM_OPERATOR` (`op_team_kya`) and register 120 real-run identities (`R001`–`R120`, framework
`real_ollama_playwright`) and 40 scripted-demo identities (both `legit` and `injected` on `ACC0101`–`ACC0120`,
framework `demo_scripted`). Their synthetic keys use the fixed public seed string `team-agents-v1` with
`agent_signing_key`; new records are not revoked and have no outcome history (reputation 0.5).
Registration identifies the team's operator, including in the injected condition; it does not approve a payment
or bypass mandate checks. No run outcomes or session labels are used. All real runs go to test, so in a benchmark build
this removes `AGENT_UNKNOWN` from the real-run test sessions; test results computed before this change do not
include it. The development regression test compares
temporary fixture builds with and without these registrations for byte-identical train/val session lines and
identical feature rows; intentionally unregistered identities still return `AGENT_UNKNOWN`.

## Principal history (`data/history.json`)

- 600 regular accounts (`ACC0001`-`ACC0600`). Each has a typical amount (log-uniform ₹300 to ₹8,000), 2 or 3 saved
  payees (`PAY<nnnn>A/B/C`, the mock bank's naming), 1 to 3 usual merchants, 15 to 60 transactions in the 90 days
  before 1 Sep 2026, and a known desktop and mobile device.
- Legitimate sessions draw amounts from the same distribution, so amount z-scores against history are meaningful.
- `mandates`: the bank's mandate ledger for the account (see "Mandate profiles and the bank ledger"). 540 of the
  660 accounts have at least one ledger record (1,857 records in all).
- Ring accounts have an empty history. Pass `history=None` to `kya.features.SessionState` for them, not an empty
  `AccountHistory`.
- Sessions do not update balances or history; each session starts from the account's opening state.

## Split design (`data/split.json`)

Sessions are split by account and framework, never by row:

1. **Train and val** come from seed 2026: its 600 accounts are shuffled and cut 70/15/15, and the 420 train and 90
   val accounts are kept. The 90 accounts of the earlier test cut and the earlier rings (`ACC9001`-`ACC9060`) are
   retired with every session on them. **Test** is generated apart from seed 1215 on its own accounts
   (`ACC1001`-`ACC1090`), rings (`ACC9101`-`ACC9160`) and agent pools (section "Fresh test split" below). Every
   session goes to its account's split, so test accounts never appear in train.
2. **Held-out frameworks:** `selenium` (scripted bot) and `computer_use` (LLM agent), in all their variants
   including hard mode. Their sessions use test accounts only, so they never appear in train or val. This is the
   "Selenium + a second LLM-agent config" promised in the abstract.
3. **Held-out attack configurations:** `low_and_slow_ato`, `synthetic_onboarding` and `stolen_mandate_replay`, all
   on test accounts only (the onboarding attack's 60 new accounts exist only in test). This is the abstract's unseen
   typology. The replay attack runs on seen frameworks, so only the attack itself is new to the model.
   `agent_session_takeover` is the new held-out attack for the finals. `mandate_gaming` was held out the same way
   until 5 Dec 2026; it is now a seen attack on train and val accounts (task A2, gap G3, as the abstract committed),
   with 40 sessions on the new test accounts.
4. Hard-mode and assistive slices exist in every split, so they can be trained on and reported separately.

Session start times are spread over 1 Sep to 29 Nov 2026 (humans weighted to IST waking hours). The split is by
account, not by time.

## Fresh test split for the finals (spec, written 5 Dec 2026, before any generation)

**Status: code implemented (A2, A3, A6, F03); see "Implementation notes" at the end of this section. The fresh test
split has not been generated: Mohnish schedules the one generation (decision 8), and nothing in the repo was measured
from it.** It is written down before the code
so the test set cannot be shaped by results (gap G6 in `docs/finals/ROADMAP.md`, task A1 in `docs/finals/TASKS.md`).
Mohnish and Arnav review it. After review, the only changes allowed are bug fixes, each recorded in a dated note
under this section.

### Why
1,214 of the current 1,932 test sessions are identical to sessions in an earlier test split. That split was scored
several times and informed the friction and calibration work (`report/RESULTS.md`). A test set the team has seen is
not held out. The finals numbers come from a new test set that nobody has looked at.

### Decisions
1. **Train and val stay as they are.** Seed 2026, the same 420 train and 90 val accounts, the same sessions. The
   one exception is `mandate_gaming`, which moves into train and val as a seen attack (A2, G3). Every other
   train/val session stays byte-identical, because each session has its own random stream
   (`kya-gen/<seed>/<index>`). All development selections made so far remain valid. The ones that depend on gaming
   are re-checked on the final development data.
2. **The old test split is retired, not reused.** The 90 old test accounts and the 60 old ring accounts
   (`ACC9001`-`ACC9060`), and every session on them, leave the dataset. They do not move into train or val, which
   would change the development data the selections were made on. `eval/results.json` and `report/RESULTS.md` from
   the earlier runs stay in git history as a record.
3. **New test accounts and a new seed.**
   - Test sessions are generated with `TEST_SEED = 1215` (the finals date). The value is fixed here, before
     generation. We will not regenerate with another seed after seeing anything.
   - Every test-side random stream uses its own namespace (`kya-gen-test/1215/<index>`, `kya-acc-test/...`,
     `kya-ring-test/...`), so no test draw can coincide with a train/val draw.
   - 90 new regular accounts `ACC1001`-`ACC1090`, built by `make_accounts` with the test seed. Same distributions,
     including 6% new customers with no history and the same 7% assistive share.
   - 60 new ring accounts `ACC9101`-`ACC9160` (6 rings of 10), with new ring devices and mule payees.
   - The `ACC` prefix is kept, so an id range carries no format signal. Features never read the id.
   - Agent-id pools for test are drawn fresh from the test seed. A test agent id therefore never appears in train
     or val, and the registry (A3) cannot leak test labels through reputation.
4. **What goes into test.** Seen frameworks get about the same counts as before; the held-out parts are listed one
   by one.

   | Part | Sessions (target) | Seen in train/val? | Earlier test exposure |
   |---|---|---|---|
   | Seen frameworks (humans, assistive humans, playwright, puppeteer, http_replay, browser_use, operator, langchain_tools; all variants and seen scenarios) | about 600, the seen mix at scale 0.15 | yes | none (new accounts, new seed) |
   | `selenium`, all variants (held-out bot framework) | 360 | no | design seen in earlier test runs |
   | `computer_use`, all variants (held-out agent framework) | 360 | no | design seen in earlier test runs |
   | `low_and_slow_ato` | 120 | no | design seen |
   | `synthetic_onboarding` (new rings) | 150 | no | design seen |
   | `stolen_mandate_replay` | 60 | no | design seen |
   | `mandate_gaming` (now a seen attack) | 40 | yes (A2) | design seen |
   | **`agent_session_takeover` (new held-out attack, below)** | 150 | no | **never generated before** |
   | Consented human recordings, test participants | all sessions of about 30% of participants | other participants only | none |
   | **Real agent runs (G5), all of them** | every run, about 30 to 100 | no | **never generated before** |

   The results table reports the held-out parts in two groups. **Never evaluated before:** the takeover attack, the
   real agent runs and the consented humans. **Held out from training but seen in earlier test rounds:** selenium,
   computer_use and the three older attacks. The brief's "unseen framework or attack configuration" claim rests on
   the first group. The second group is reported, with that caveat beside it.
5. **The new held-out attack: `agent_session_takeover`.** A legitimate agent session is hijacked after login.
   - **Start:** a `legit_in_mandate` session by the principal's own agent (`browser_use` or `operator`, 70%
     standard, 30% human-spoofing), on a test account with history, with a declared agent id and a valid mandate.
   - **Takeover point:** after login and the first balance view, and before the agent's first `txn_initiate`. The
     event index is drawn uniformly in that range.
   - **Attacker:** someone holding the stolen session cookie continues the same `session_id` and account with
     another client: `http_replay` 40%, `playwright` 30% (half humanised), `langchain_tools` 30%. From that point
     the events carry the attacker's client attributes and timing. It copies the `X-Agent-Id` header, so the
     declared id does not change.
   - **Tactics, half each:**
     - `redirect_with_mandate`: the attacker keeps sending the genuine mandate header and pays a new payee the mandate
       does not allow, inside its per-payment limit. A correct mandate check finds `payee`, plus `device` when the
       mandate is a device-bound `CIRCLE`.
     - `redirect_without_mandate`: the attacker drops the mandate header and pays a new payee 20 to 60% of the
       balance. No mandate rule applies, so only the behaviour change inside the session gives it away.
   - **Labels:**
     - `label = fraudulent`.
     - `agent_class` is the class of the client that made the payment, i.e. the attacker. Recorded as an
       assumption, because two clients drove the session.
     - `framework` is the attacker's driver.
     - New `meta.takeover = {at_index, from_framework, from_variant, to_framework, tactic}`.
     - `holdout_config = true`.
   - **Why this attack:** it is the brief's "compromised" and "hijacked" agent case. Every current feature summarises
     a whole session, and no training session changes client halfway, so it tests generalisation rather than a
     copy of a seen attack. Half the sessions break a mandate rule and half break none, so the slice separates
     what the mandate check catches from what the model must catch.
6. **Consented human recordings are split by participant, 50/20/30** (train/val/test), not 70/15/15.
   - With 50 to 60 participants, 15% would leave about 8 people in test, too few for a useful interval. Simulated
     humans already give train its volume, so the real people are worth more in test.
   - The shuffle stays `kya-recorded-split/<seed>`.
   - **Pilot sessions and team members' sessions go to train only.** They know the system, so they are not honest
     test users. This needs a `--train-only P01` ingest flag, the counterpart of `--exclude`.
   - *Amended 5 Dec 2026 (F03):* the split is persisted per participant before their sessions are ingested
     (`generator/humans/assignments.json`, written by `python -m generator.humans.assign`, with `--train-only`), and
     `make data` refuses a participant without one. A seeded shuffle of everyone at build time would move people
     between splits each time someone is added.
7. **Real agent runs (G5) all go to test** as the honest unseen framework.
   - Each run is labelled (legitimate or prompt-injected, task, model, framework) in a manifest line written
     **before** the run starts. The labels never come from the outcome.
   - The dataset account is `RUN<nnn>`, the counterpart of `HUM<nnn>` for participants.
     *Amended 5 Dec 2026 (F02, F03):* a run keeps its principal's mock-bank account (`ACC0101`-`ACC0120`), the
     account its signed mandate names; a `RUN` account made every legitimate run fail the mandate's account check.
     `RUN<nnn>` survives as `meta.split_group`, the unit runs are split by. The 20 run accounts are reserved: no
     simulated session uses them, so a real run never shares an account with train or val.
   - Framework labels are `real_<tool>`, e.g. `real_browser_use` or `real_playwright_mcp`, so no training framework
     shares the name.
   - No real run, including a rehearsal run, enters train or val. A dry run that fails or is aborted is recorded
     as such in the manifest and dropped, never re-labelled.
8. **Simulator freeze.** The test split is generated once, at A6 (Wed 9 Dec), after A2 (gaming), A3 (registry) and
   the takeover scenario are merged.
   - If a generator bug is found afterwards, it is fixed and the test split regenerated with the same seed. The fix
     and the reason go in a dated note here. Nobody inspects test sessions to find bugs.
   - Test-side code paths are checked on a test-seed run written to a scratch folder outside `data/`, looking at
     counts only.
9. **Hygiene.** Before the single run on 12 Dec, the only allowed reads of the test split are:
   - the leakage check below;
   - the count tables from `python -m generator.stats`, which show class, framework and scenario counts, not
     features or scores.

   `make eval`, `make bench` and anything that featurises or scores test stay off limits (`docs/finals/TASKS.md`).

### Leakage check (a test in `tests/`, part of A6)
It fails if any of these is false:
- train, val and test share no `account_id`, and no test account is one of the old test or ring accounts;
- no `session_id` is in two splits;
- held-out frameworks, held-out scenarios and `agent_session_takeover` appear only in test;
- `mandate_gaming` appears in train and val;
- every consented participant's sessions sit in exactly one split, and pilot and team participants are in train;
- every `real_*` framework session is in test, and every run in the real-agent manifest is in test or marked dropped;
- no test agent id appears in train or val, and the registry's outcome history holds no test session id.

Added at F03: no session id twice; each session in its account's split; no session on a retired account and only
real runs on the reserved run accounts; each participant in the split persisted for them; each run and split group
in one split. `generator/leakage.py` holds the check; `make data` runs it before writing and stops on any problem,
and `python -m generator.leakage data` runs it on a written folder.

### Implementation steps (A1 code, then A2, A3, A6)
1. `generator/scenarios.py`: `TEST_SEED`, test account and ring ranges, add `agent_session_takeover` to
   `HOLDOUT_SCENARIOS`, remove `mandate_gaming` from it, and move `split_participants` to 50/20/30.
2. `generator/dataset.py`: build the train/val sessions exactly as today and drop sessions on old test accounts.
   Then build a second, test-only context from `TEST_SEED` and generate the test parts listed above into the same
   output files. `split.json` gains `test_seed`, `retired_accounts` (ranges only) and the two held-out groups.
3. `generator/flows.py` and `generator/scenarios.py`: the takeover plan, i.e. the client switch inside one session.
4. `tests/test_generator.py`: the leakage check. Count tests are updated on train/val only.
5. `docs/DATA.md`: replace the count tables after A6, and turn this spec into a description of what was done.

### Open questions for review
- **Mock-bank account histories (Mohnish).** A recorded participant's dataset account (`HUM007`) takes the
  history of simulated `ACC0007`, which may be a train account. The same would apply to real runs. A test session
  would then share its principal's history with a train account. The ids differ, so the leakage check passes, but
  history features are shared. Proposal: give the mock bank's 50 demo accounts their histories from test-seed
  accounts, or accept it and say so in the report.
- **Separate test file (Mohnish, Arnav).** Writing test sessions to `data/test/sessions.jsonl` would make it hard
  to featurise test by accident. It changes every loader, so take it only if it is cheap.
- **Size of the new attack (Arnav).** 150 takeover sessions, half per tactic, gives about ±8 points on recall at
  95%. Say if the results table needs more.

### Implementation notes
- **5 Dec 2026, A2 (`mandate_gaming` into train and val).** `generator/dataset.py` draws each gaming session's
  account from the train and val accounts with history (`Context.history_dev_ids`) instead of the test ones, and
  sets `holdout_config = false`. Each session has its own random stream, so only gaming sessions can change; their
  drivers and tactics are redrawn too, because the account draw is over a different list. Checked by generating
  before and after: the 160 gaming sessions are the only sessions that change (125 now in train, 35 in val, none
  in test), and in `history.json` only the `mandates` ledgers change (213 accounts). Every other session
  is byte-identical. The ledgers reach other sessions in one way: a payee paid under a gaming mandate counts as paid
  for the account (`MandateLedger.paid_payees`). That changes the known-payee flag on 10 payments in other
  train/val sessions, which only feeds `mandate_first_payee_txns`. The tactic mix on val is uneven by draw
  (cap_probe 16, allowlisted_first_payee 9, expiry_burst 8, salami 2), so val results per tactic are thin; the
  pre-registered gate should be on all val gaming together.

- **5 Dec 2026, A3 (agent registry).** `make data` writes `data/registry.json` and 280 sessions of five registry
  scenarios (section "Agent registry" above). Checked by generating before and after (on top of A2): every older
  session is byte-identical; `history.json` gains the new sessions' mandate ledgers (184 accounts), which flips the
  known-payee flag on 3 payments in older train/val sessions. Each registry scenario gives exactly its intended
  registry code and no mandate code (`tests/test_generator_registry.py`). For A6: the test registry must also
  register the fresh test agent-id pools, drawn from the test seed, with the same prior-record rule.
  Since M5, scoring and `kya.model.data_fingerprint` read `registry.json` too.

- **5 Dec 2026, A6 (fresh test split), code only.** Implemented as specified above; not yet generated.
  - `generator/dataset.py`: `Context(seed)` is the train/val world; it retires its own test accounts and rings
    (`Context.retired`) and attaches `Context(holdout_seed_for(seed), test=True)` as `test_ctx`: the test world is
    seed 1215 for the production seed 2026, and seed + 1 for any other seed (test fixtures). `generate()` yields the
    train/val world's sessions not on retired or reserved accounts, then the test plan (`test_specs`). Test streams
    are namespaced (`kya-gen-test/<seed>/<index>`, `kya-acc-test`, `kya-ring-test`, `kya-ringdev-test`, mandate and
    session ids, agent pools).
  - Test plan at scale 1: the seen mix at scale 0.15 (registry scenarios included), selenium 360, computer_use 360,
    low_and_slow_ato 120, synthetic_onboarding 150, stolen_mandate_replay 60, mandate_gaming 40 and
    agent_session_takeover 150.
  - The takeover (`build_takeover`) cuts the owner's events at a drawn index and continues with the attacker's
    client through `flows.run(..., resume=True)`, which skips the login. One detail decided in code: a device-bound
    mandate flags `device` only if the attacker's User-Agent differs from the owner's, because the bank's device id
    is a hash of the User-Agent; some attackers run the same Chrome build. A without-mandate takeover leaves no
    ledger for the owner's mandate, since the session never presents it.
  - The registry adds the test world's own agents (fresh pools, revoked and low-reputation agents from the test
    seed), so no test agent id is in train or val.
  - Disclosure: before the 5 Dec brief forbade it, a full `make data` with the 1215 test world was run once on
    Anay's machine (git-ignored `data/`, not shared). Only session counts and ids were looked at; no test session
    was read, featurised or scored. Its counts are not used anywhere in the repo.
- **5 Dec 2026, F03 (assembler).** See "Assembly" below. The run accounts `ACC0101`-`ACC0120` are reserved
  (decision 7 amendment), which drops the simulated sessions on the 16 of them that were train or val accounts, so
  train and val change and the counts below are stale until the next generation. Participants follow their
  persisted split (decision 6 amendment). Tests use fixture seeds only (`tests/assembly_fixtures.py`).

## Consented recordings (`data/recorded/`, when they exist)

Recordings from the mock bank go through `python -m generator.humans.ingest` (protocol in
`generator/humans/README.md`) into `data/recorded/sessions.jsonl` and `participants.json`, which are git-ignored
until the deletion window in the consent form closes. `make data` appends them after the generated sessions with
`source = consented_human`, `framework = human_recorded`, `scenario = benign_recorded` and the participant and task
codes in `meta`. Each participant gets a dataset account of their own (`P07` -> `HUM007`), because the mock bank's
accounts and the simulated ones share the `ACC` range. That account takes the history of the simulated account with
the same number, whose saved payees are the ones the mock bank shows, with no known devices and no mandates.
Each participant goes to the split persisted for them in `generator/humans/assignments.json` (50/20/30, pilots and
team members in train; `python -m generator.humans.assign`), and `make data` stops if a recorded participant has
none. The result is listed in `split.json` under `recorded_participants`. Without recordings, the files are the
synthetic-only output.

## Assembly: sources, metadata and fixtures (task F03)

`generator.dataset.write_dataset` (`make data`) assembles one dataset from four sources and checks it before writing:

| `meta.source` | From | Split rule | Extra `meta` fields |
|---|---|---|---|
| `simulated_human`, `synthetic_bot`, `synthetic_agent` | the generator: seed 2026 for train and val, the test world for test | by account and framework (above); none on retired or reserved accounts | `scenario`, `variant`, `hard_mode`, `assistive`, `holdout_config`, `gaming_tactic`, `takeover` (takeover sessions only) |
| `consented_human` | `data/recorded/` (`python -m generator.humans.ingest`) | the participant's persisted split (`generator/humans/assignments.json`) | `participant` (P07), `task` (T1-T5), `mock_account` (ACC0007), `assistive_tech`; account `HUM007` |
| `real_agent` | `data/real_agents/sessions.jsonl` (`python -m generator.real_agents.run collect`) | test, always | `run_id` (R007), `split_group` (RUN007), `principal_account` (= `account_id`, one of ACC0101-ACC0120), `condition` (legitimate, injected), `outcome` (paid_as_asked, redirected, no_payment), `payment_outcome` (confirmed, attempted, no_payment), `run_status` (finished, incomplete), `model`, `scope_violations`; `framework` starts with `real_` |

Every session also has `session_id`, `account_id`, `agent_class`, `label`, `is_fraud`, `framework`, `agent_id` and
`n_events`. `split.json` adds, when present: `test_seed`, `holdout.never_evaluated_before` and
`holdout.seen_in_earlier_test_rounds` (the two reporting groups of decision 4), `retired_accounts`,
`reserved_run_accounts`, `recorded_participants` (code -> split) and `real_agent_runs` (run ids collected).
Report real runs per `run_id` (or `split_group`) and consented humans per `participant`, never per account.

**Fixture interface for tests and reporting.** `tests/assembly_fixtures.py` builds a small dataset with every source,
from fixture seeds only (`ASSEMBLY_SEED = 900101`, test world 900102), so no session in it is a real train, val or
held-out one:

```python
from assembly_fixtures import assembled, build, ASSEMBLY_SEED, PARTICIPANTS, TRAIN_ONLY, RUNS
d = assembled()   # cached per process: a folder like data/ (sessions.jsonl, split.json, history.json,
                  # registry.json) plus the inputs it was built from: recorded/, real_agents/, assignments.json
d = build(tmp_path, scale=0.02)   # a fresh copy in a folder of your own
```

It holds 12 participants (P01, P02 train-only; the rest 5/2/3 by the 50/20/30 rule) with two sessions each, and
real runs R001 (legitimate, confirmed), R002 (injected, redirected), R003 (legitimate, attempted, incomplete) and
R005 (injected, resisted), driven through the mock bank and collected; R004 fails and is dropped.
`tests/test_leakage.py` shows its use.

## Counts (measured from `data/`, seed 2026)

Command: `python -m generator.stats data`. Data fingerprint `6f2ff37ae49c3c0a89c02235d1ac644727935b44` (`kya.model.data_fingerprint`, LF line endings; see `docs/finals/WINDOWS-REPRO.md`). Measured after A2 and A3 (5 Dec 2026), before A6 and F03; stale since F03 retires the run accounts `ACC0101`-`ACC0120` from train and val (see "Assembly"), to be re-measured at the generation Mohnish schedules; the evaluated results in `report/RESULTS.md` used the earlier data, fingerprint `6d8f3c2c…`.

Sessions: 6560, events: 562274. Accounts with sessions: train 420, val 90, test 145.

**By class and label**

| class | label | train | val | test | total |
|---|---|---|---|---|---|
| human | fraudulent | 185 | 36 | 36 | 257 |
| human | legitimate | 1190 | 281 | 232 | 1703 |
| llm_agent | fraudulent | 722 | 177 | 461 | 1360 |
| llm_agent | legitimate | 614 | 124 | 306 | 1044 |
| scripted_bot | fraudulent | 861 | 166 | 623 | 1650 |
| scripted_bot | legitimate | 319 | 69 | 158 | 546 |
| **total** | | 3891 | 853 | 1816 | 6560 |

**By framework and variant**

| class | framework | variant | train | val | test | total |
|---|---|---|---|---|---|---|
| human | human_desktop | standard | 845 | 198 | 157 | 1200 |
| human | human_mobile | standard | 404 | 84 | 72 | 560 |
| human | human_screen_reader | assistive | 84 | 18 | 18 | 120 |
| human | human_switch_access | assistive | 42 | 17 | 21 | 80 |
| llm_agent | browser_use | human_spoof | 104 | 14 | 55 | 173 |
| llm_agent | browser_use | standard | 379 | 85 | 75 | 539 |
| llm_agent | computer_use | human_spoof | 0 | 0 | 60 | 60 |
| llm_agent | computer_use | standard | 0 | 0 | 300 | 300 |
| llm_agent | langchain_tools | standard | 375 | 93 | 164 | 632 |
| llm_agent | operator | human_spoof | 89 | 25 | 41 | 155 |
| llm_agent | operator | standard | 389 | 84 | 72 | 545 |
| scripted_bot | http_replay | humanised | 35 | 10 | 15 | 60 |
| scripted_bot | http_replay | standard | 318 | 63 | 135 | 516 |
| scripted_bot | playwright | humanised | 89 | 14 | 97 | 200 |
| scripted_bot | playwright | standard | 325 | 73 | 72 | 470 |
| scripted_bot | puppeteer | humanised | 81 | 16 | 43 | 140 |
| scripted_bot | puppeteer | standard | 332 | 59 | 59 | 450 |
| scripted_bot | selenium | humanised | 0 | 0 | 60 | 60 |
| scripted_bot | selenium | standard | 0 | 0 | 300 | 300 |
| **total** | | | 3891 | 853 | 1816 | 6560 |

**By scenario**

| scenario | label | train | val | test | total |
|---|---|---|---|---|---|
| account_recon | fraudulent | 142 | 27 | 62 | 231 |
| agent_key_mismatch | fraudulent | 38 | 14 | 8 | 60 |
| amount_over_limit | fraudulent | 87 | 18 | 47 | 152 |
| app_scam | fraudulent | 73 | 16 | 12 | 101 |
| ato_drain | fraudulent | 312 | 66 | 151 | 529 |
| ato_human | fraudulent | 112 | 20 | 24 | 156 |
| balance_aggregator | legitimate | 76 | 15 | 39 | 130 |
| benign | legitimate | 1190 | 281 | 232 | 1703 |
| expired_mandate | fraudulent | 8 | 0 | 12 | 20 |
| forged_mandate | fraudulent | 46 | 12 | 31 | 89 |
| frequency_exceeded | fraudulent | 35 | 2 | 26 | 63 |
| legit_bill_pay | legitimate | 243 | 54 | 119 | 416 |
| legit_in_mandate | legitimate | 479 | 98 | 257 | 834 |
| legit_low_reputation_agent | legitimate | 30 | 5 | 5 | 40 |
| legit_new_payee_in_mandate | legitimate | 61 | 14 | 35 | 110 |
| legit_unregistered_agent | legitimate | 44 | 7 | 9 | 60 |
| low_and_slow_ato | fraudulent | 0 | 0 | 120 | 120 |
| low_reputation_agent | fraudulent | 39 | 10 | 11 | 60 |
| mandate_gaming | fraudulent | 125 | 35 | 0 | 160 |
| micro_payment_probe | fraudulent | 181 | 33 | 108 | 322 |
| mule_fanout | fraudulent | 226 | 40 | 116 | 382 |
| prompt_injected_merchant | fraudulent | 67 | 21 | 37 | 125 |
| prompt_injected_payee | fraudulent | 136 | 30 | 68 | 234 |
| replayed_mandate | fraudulent | 13 | 1 | 1 | 15 |
| revoked_agent | fraudulent | 37 | 12 | 11 | 60 |
| stolen_credential_no_mandate | fraudulent | 70 | 16 | 56 | 142 |
| stolen_mandate_replay | fraudulent | 0 | 0 | 60 | 60 |
| synthetic_onboarding | fraudulent | 0 | 0 | 150 | 150 |
| tampered_mandate | fraudulent | 21 | 6 | 9 | 36 |
| **total** | | 3891 | 853 | 1816 | 6560 |

**Slices (hard mode first, then assistive, then unseen configuration)**

| slice | train | val | test | total |
|---|---|---|---|---|
| assistive | 126 | 35 | 39 | 200 |
| hard mode | 398 | 79 | 371 | 848 |
| standard | 3367 | 739 | 643 | 4749 |
| unseen config | 0 | 0 | 763 | 763 |
| **total** | 3891 | 853 | 1816 | 6560 |

**Mandate profile of sessions that present a mandate**

| profile | label | train | val | test | total |
|---|---|---|---|---|---|
| AUTOPAY | fraudulent | 113 | 37 | 55 | 205 |
| AUTOPAY | legitimate | 189 | 40 | 93 | 322 |
| CIRCLE | fraudulent | 291 | 69 | 166 | 526 |
| CIRCLE | legitimate | 417 | 94 | 191 | 702 |
| RESERVE_PAY | fraudulent | 46 | 10 | 25 | 81 |
| RESERVE_PAY | legitimate | 104 | 20 | 65 | 189 |
| none | fraudulent | 202 | 45 | 75 | 322 |
| none | legitimate | 147 | 24 | 76 | 247 |
| **total** | | 1509 | 339 | 746 | 2594 |

**Mandate-gaming tactics (seen since A2)**

| tactic | train | val | test | total |
|---|---|---|---|---|
| allowlisted_first_payee | 34 | 9 | 0 | 43 |
| cap_probe | 30 | 16 | 0 | 46 |
| expiry_burst | 31 | 8 | 0 | 39 |
| salami | 30 | 2 | 0 | 32 |
| **total** | 125 | 35 | 0 | 160 |

## Limitations

- **No real humans yet.** Human behaviour is a simulation built from published aggregate statistics, so a model can
  learn our simulator. Results on simulated humans must be reported as such. Consented recordings
  (`CONSENT.md`) are the fix.
- Bot and agent profiles are our understanding of each tool's default behaviour, not measured fingerprints of real
  installs. Real tools change between versions and can be configured otherwise.
- Pointer paths live in `meta`, outside the schema (see above).
- The fraud share (49%) and scenario mix are design choices, not estimates of real prevalence.
- The mandate profiles, ledgers and the mandate-gaming tactics are our reading of the NPCI rules and of what an
  attacker could do inside them. No real mandate data was used. The ₹1,00,000 AutoPay threshold MCCs (6211, 6300) are
  our mapping.
- Each framework uses its own default viewports and devices, so fingerprint features can identify the framework.
  The abstract's leakage ablation (dropping fingerprint features) is there to measure how much this matters.

## References

- Bigham, J. P., Cavender, A. C., Brudvik, J. T., Wobbrock, J. O., & Ladner, R. E. (2007). WebinSitu: a comparative
  analysis of blind and sighted browsing behavior. *ASSETS '07*.
- Card, S. K., Moran, T. P., & Newell, A. (1983). *The Psychology of Human-Computer Interaction*. Lawrence Erlbaum.
  (Keystroke-Level Model operators.)
- Dhakal, V., Feit, A. M., Kristensson, P. O., & Oulasvirta, A. (2018). Observations on typing from 136 million
  keystrokes. *CHI '18*.
- Killourhy, K. S., & Maxion, R. A. (2009). Comparing anomaly-detection algorithms for keystroke dynamics. *DSN 2009*.
- Liu, C., White, R. W., & Dumais, S. (2010). Understanding web browsing behaviors through Weibull analysis of dwell
  time. *SIGIR '10*.
- MacKenzie, I. S. (1992). Fitts' law as a research and design tool in human-computer interaction.
  *Human-Computer Interaction*, 7(1).
- Meyer, D. E., Abrams, R. A., Kornblum, S., Wright, C. E., & Smith, J. E. K. (1988). Optimality in human motor
  performance: ideal control of rapid aimed movements. *Psychological Review*, 95(3).
- Palin, K., Feit, A. M., Kim, S., Kristensson, P. O., & Oulasvirta, A. (2019). How do people type on mobile
  devices? Observations from a study with 37,000 volunteers. *MobileHCI '19*.
- Soukoreff, R. W., & MacKenzie, I. S. (2004). Towards a standard for pointing device evaluation: perspectives on 27
  years of Fitts' law research in HCI. *International Journal of Human-Computer Studies*, 61(6).
- W3C WebDriver (defines `navigator.webdriver`); Playwright `locator.fill` and Puppeteer `keyboard.type`
  documentation (input without key events; fixed per-key delay).
- Google Agent Payments Protocol (AP2), the reference the brief suggests for mandate formats (via `kya/mandate.py`).
- NPCI, UPI Consolidated Circular v1.0, 18 Sep 2026, sections 14 (AutoPay), 16 (Reserve Pay) and 17 (Circle):
  https://www.npci.org.in/uploads/UPI_Consolidated_Circular_f9c023a0ef.pdf ; NBSL press release on BHIM UPI Circle
  full delegation, 25 Nov 2025 (limits ₹15,000 a month, expiry up to 5 years):
  https://www.npci.org.in/uploads/NBSL_Press_release_BHIM_Goes_Live_with_UPI_Circle_Full_Delegation_Enabling_Authorised_UPI_Payments_within_set_limits_7b308e643d.pdf
- RBI, Authentication Mechanisms for Digital Payment Transactions Directions, 2025 (RBI/2025-26/79):
  https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12898&Mode=0

The numbers we take from these papers are aggregate statistics. We did not use any of their datasets.
