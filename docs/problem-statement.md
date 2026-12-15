# Problem statement: structured summary

Source: `docs/Perfios_Problem_Statement.pdf` ("Agentic AI in BFSI: Hackathon 2026", Perfios x IIT Bombay Techfest,
13 pages). This file summarises the parts that bind Problem 2. Quoted phrases are taken from the PDF; numbers are
copied exactly. Where the team's own plan (`abstract.html`) is stricter than the brief, that is marked
**[team rule]** so the two are not confused.

## 1. Problem 2: Know Your Agent (KYA)

Theme 2, Fraud Detection & Prevention. Full title: "Know Your Agent (KYA): Real-Time Detection and Trust Scoring for
AI Agents in Banking".

**Context.** AI agents browse, decide and transact for customers. Bank fraud controls were built for human behaviour
(typing cadence, device, navigation) and classical bots (scripts, credential stuffing). Agents sit in between: they can
be legitimate, compromised, hijacked through prompt injection, or built for fraud at scale, and existing controls can
neither identify them reliably nor tell good agents from bad ones.

**Challenge.** For a stream of payment and banking interactions, build a system that:

1. detects whether a non-human agent is involved;
2. produces an explainable **Agent Trust Score** reflecting how safe it is to let the action proceed;
3. recommends a real-time action: **allow, step-up authentication, hold or block**.

## 2. Input / output specification

"Every solution must expose a scoring function or API that takes one session's event log and returns a decision."

**Input:** a time-ordered JSON list of events, each with:

- session ID, timestamp (ms), event type (page view, click, keystroke, form submit, API call, transaction);
- device and client attributes;
- for transactions: the amount, payee, new-payee flag, merchant category and any attached agent mandate.

"Teams may add fields but must document their schema." (Ours: `kya/schema.py`, documented in `docs/SCHEMA.md`.)

**Output:**

- agent class (human / scripted bot / LLM agent);
- Agent Trust Score (0–100, **higher is safer**);
- action;
- ranked plain-language reason codes;
- scoring latency in ms.

**[team rule]** Concrete contract of `POST /score`:
`{agent_class: human|scripted_bot|llm_agent, trust_score: 0-100, action: allow|step_up|hold|block, reasons: [ranked plain-language strings], latency_ms}`.

## 3. Starter resources (suggested, none provided)

- A mock banking environment (login, balance view, add payee, fund transfer, merchant payment) as a simple web app
  and/or API.
- Human sessions from team members or volunteers; scripted bots via Selenium, Playwright or plain HTTP scripts;
  LLM-driven agents via any open-source browser-agent framework or tool-calling LLM, including legitimate agents
  within a mandate and malicious or prompt-injected ones.
- Public transaction datasets such as PaySim or IEEE-CIS Fraud Detection for feature enrichment.
- Google's Agent Payments Protocol (AP2) as a reference for mandate formats.
- "No bank data will be provided."

## 4. Dataset requirements

- Teams build and label their own dataset: **at least 1,000 labelled sessions (at least 50 human)**.
- A held-out test set that includes **at least one agent framework or attack configuration unseen in training**.
- "Submit the generator, dataset and labels for reproducibility."
- **[team rule]** The abstract commits to more: target ≥1,200 sessions, ≥60 human; held-out split with an unseen
  framework (Selenium + a second LLM-agent config) and an unseen typology (synthetic onboarding).

## 5. Tracks

"Core pipeline mandatory; go deep on at least one."

- **Agent detection:** classify human vs. scripted bot vs. LLM agent. Hard mode covers agents that deliberately mimic
  human timing and navigation, **reported separately**.
- **Agent trust scoring:** score a legitimate-looking agent on delegation validity, mandate scope (amount, merchant,
  frequency), behavioural consistency with the principal's history, and agent provenance or reputation. Teams define
  their own mandate format, e.g. a signed token stating principal, permitted amount, merchants, frequency and expiry.
- **Agentic fraud typologies:** detect agent-enabled attacks such as mule-account farming, automated social
  engineering and APP scams, prompt-injected shopping agents redirected to fraudulent payees, and synthetic identity
  onboarding at scale. "Document each typology and how it was simulated."

The abstract says the team goes deep on the **agent trust scoring** track.

## 6. Bank-realistic constraints

- **Latency:** p95 under **100 ms** for the scoring path on a standard laptop CPU, excluding network time.
- **Explainability:** every score comes with reason codes a fraud analyst or auditor can read.
- **Cost of error:** treat false positives as customer friction and lost revenue; report expected cost using the
  default matrix below (teams may substitute justified values).
- **Privacy:** work on engineered features, and use only synthetic or public data.

### Default cost matrix

| Actual \ Action | Allow | Step-up | Hold | Block |
|---|---|---|---|---|
| Legitimate (human or authorised agent) | ₹0 | ₹20 | ₹150 | ₹500 |
| Fraudulent or compromised agent | 100% of amount | 30% of amount | 10% of amount | ₹0 |

## 7. Minimum Viable (Problem 2)

- The end-to-end pipeline (detection, trust score, action with reason codes) at least at baseline level, behind the
  specified scoring API.
- A self-built labelled dataset meeting the minimum size and split.
- Results on all success metrics, and depth in at least one track.

## 8. Stretch goals

- Hard-mode results for agents that mimic human behaviour.
- Coverage of multiple agentic fraud typologies, each documented.
- A signed-mandate scheme with scope checks on amount, merchant and frequency.

## 9. Success metrics and targets

| Metric | Target stated in the brief |
|---|---|
| Macro-F1 and per-class recall across human / scripted bot / LLM agent | none stated; hard mode reported separately |
| ROC-AUC and PR-AUC, malicious vs legitimate sessions | none stated; must include the unseen agent or attack configuration |
| Expected cost per 1,000 sessions under the cost matrix | compare against an allow-all baseline and a simple rule-based policy |
| p50 and p95 scoring latency | against the 100 ms budget (p95 < 100 ms) |
| Share of decisions with reason codes | 100% |

**[team rule]** The abstract adds its own impact target: ≥60% cost reduction over the rule policy with ≤5% step-ups on
legitimate sessions. This is the team's target, not the brief's.

## 10. Data and tool rules (general, both themes)

- Self-contained: no data, APIs or mentoring are provided beyond the brief. Where something is unspecified, make a
  reasonable assumption and state it in the report. "Documented assumptions will not be penalised."
- Data: only public datasets, synthetic data, or data collected with informed written consent. No real customer or
  personal data. Cite every dataset and respect its licence.
- Tools: any open-source library or pretrained model. Paid or closed APIs may be used for data generation or tooling
  but must be declared, and the core solution must run from the submitted code.

## 11. Evaluation rules

- "Report all results on a held-out test set never used for training or tuning, and compare against at least one
  simple baseline."
- "Results that cannot be reproduced from your repository may be discounted."
- Held-out set must contain at least one agent framework or attack configuration unseen in training (section 4).
- Baselines named for the cost metric: allow-all and a simple rule-based policy.
- **[team rule]** Split by **account AND framework**, never by random row; baselines are allow-all and the rule
  "new payee AND amount > threshold"; ablations: timing-only, no-mandate, no-history, framework-fingerprint leakage
  check; assistive-tech slice FPR reported separately; everything reproduces from `make eval`.

## 12. Round structure, dates

| Event | Date |
|---|---|
| Registration closes | 25 November |
| Submission link opened | 15 November |
| Round 1 submission deadline | 30 November |
| Shortlist announcement | 4 December |
| Finals at IIT Bombay | 15–18 December |

Round 1 is plan-only (600–900 words, optional 1-page diagram); only the Team Leader submits, once. Round 2 requires a
functioning build covering the Minimum Viable scope plus any stretch goals attempted. Team size max 4.

### Round 2 (finals) judging weights

| Criterion | Weight |
|---|---|
| Working prototype and live demo | 25% |
| Performance against success metrics (every listed metric, improvement over baseline) | 30% |
| Rigour of evaluation (clean held-out testing, ablations, reproducibility from the repo) | 15% |
| Responsible design (fairness, privacy, explainability, safety) | 15% |
| Presentation and documentation (framing, stated assumptions, honest limitations) | 15% |

## 13. Finals deliverables

- **Code repository with README:** setup steps, how to run the demo, how to reproduce every reported number.
- **Technical report (max 6 pages):** problem framing and assumptions, data, approach, results against every success
  metric, limitations and ethical considerations.
- **Results summary table:** one row per success metric: the metric, our value, the test set used, the baseline value.
  Mark any metric not attempted as "not attempted" rather than omitting it.
- **Demo video (max 3 minutes):** backup in case the live demo fails.
- **Presentation:** 20 minutes presentation + live demo, then 5 minutes Q&A. Suggested flow: problem and approach, live
  demo, results summary table, limitations and next steps.
- **Problem 2 demo requirement:** run at least one human, one legitimate-agent and one malicious-agent session in real
  time, showing agent class, trust score, action and reason codes. Include a scenario note on the typologies covered
  and the cost matrix used.
