# Public rehearsal approval check · 16 December 2026

Scope is the synthetic public model only. Keep A20, the default library policy and the existing public challenge inputs unchanged. Compare the current public scorer with its fitted previously paid transfer estimate (training cap ₹10,000, no hold or block overrides), plus a single-event estimate capped at ₹250, ₹1,000 or ₹3,000. Fit only on the public development training accounts. Use the account-level Wilson upper bound from the ₹10,000 cohort. A single-event transfer requires explicit bank evidence of a previously paid payee. Treat that evidence as trusted only on a bank-controlled ingestion path.

Reject any candidate with a newly allowed fraud, increased fraud loss, increased total cost or fewer legitimate approvals on any available development validation view (full, server, transaction, with and without history). Require improved direct approvals on both existing human and sparse rehearsal sets without additional approvals for redirects or mandate violations. Choose the most validation human approvals summed across views, breaking ties by the smaller cap. Check the winner separately on fresh synthetic development seeds 913421 and 913423 and reject on the same safety criteria. Repeated views are correlated. These checks cannot establish safety on new fraud populations. A transfer to a compromised saved payee may be indistinguishable from a genuine one.

## Results

Run `.venv/bin/python -m eval.approval_check` from the project root. It generates temporary synthetic training and validation data. The risk estimate used 157 training accounts. The cap below applies to a single transfer event without history or login.

| Cap | Human-style approvals / 200 | Sparse approvals / 100 | Extra validation human approvals across views | Newly allowed validation fraud |
|---|---:|---:|---:|---:|
| Original | 90 | 12 | 0 | 0 |
| ₹250 | 105 | 29 | 18 | 0 |
| ₹1,000 | 105 | 29 | 26 | 0 |
| ₹3,000 | 105 | 29 | 26 | 0 |

₹1,000 won the tie. All 71 remaining sparse cases were held. The human-style cases had 63 holds and 32 step-ups. None of the 150 redirects or 100 mandate violations were allowed.

| Fresh seed | Full human approvals | Server only | Transaction only | Server with history | Transaction with history |
|---|---:|---:|---:|---:|---:|
| 913421 | 82 → 82 | 3 → 7 | 0 → 10 | 3 → 7 | 0 → 15 |
| 913423 | 85 → 85 | 10 → 12 | 0 → 6 | 10 → 13 | 0 → 9 |

Neither seed had newly allowed fraud or higher cost in any view. Existing fraud approvals remained, including 8 and 7 respectively in the full view. The full view showed no human approval gain.

A separate scripted check compares 250 cases each of delegation, handoff, redirection and mandate violations at scenario indices 1000 through 1249. All decisions matched the original. All 500 redirects and violations were held or blocked. These are synthetic variations and do not increase the real browser sample.

## Partial-session study · 16 December 2026

Compare v2 with a secondary fraud classifier trained on full, server-only and transaction-only training views, grouped by original session with equal total weight per session. Use the existing histogram gradient boosting library with 100 iterations, 15 leaves and L2 of 1. Evaluate transfer ceilings of ₹1,000, ₹5,000 and ₹10,000. Only consider the second estimate for single bank-confirmed previous-payee transfers passing the existing profile checks, with original risk below 60%, no block and no mandate issue. Require the second estimate to justify allow under the same cost policy. Keep existing approvals. No changes to the frozen benchmark.

Use the previous validation and challenge rejection rules against v2. Select most validation human gains across views, then smaller ceiling. Confirm on unused synthetic seeds 917101, 917103 and 917105. Reject if any previously challenged fraud is allowed or cost increases on any view. Require unchanged scripted agent actions. Stress missing evidence and new payees. A compromised previously paid beneficiary with identical inputs remains indistinguishable. Synthetic results cannot rule out new fraud in deployment.

The ₹1,000, ₹5,000 and ₹10,000 candidates approved 106, 124 and 141 of 200 human-style cases respectively. Each approved 47 of 100 sparse cases. The ₹10,000 candidate won and passed the three fresh seeds and scripted checks.

## Single-event agreement check · 16 December 2026

Test one extension against that winner. A single bank event with no account history may lack the inputs needed by the full model. For those events only, permit a hold below the model block threshold to change when both the partial model and a second partial model fitted on a separate simulated world (seed 918201, training split only) independently justify approval under the existing costs. Use the higher estimate. Keep all evidence checks, ₹10,000 ceiling and block decisions. No change to other cases. Require more sparse approvals, unchanged human-style decisions and the same validation safety checks against both v2 and the winner. Repeat on unused seeds 918301, 918303 and 918305. The models share a simulator and can share errors.

## Public model v3 results

Run `.venv/bin/python -m eval.approval_check --partial` for the first comparison and `.venv/bin/python -m eval.approval_check --agreement` for the second. Then run `make public-check` for the saved model.

The original 71 sparse holds consisted of 18 transfers around ₹950, 17 around ₹3,000, 13 around ₹8,400 and 23 above ₹50,000. For example, the original model assigned a ₹995 transfer a fraud estimate of 54.3% from the single event. The earlier rule could only waive step-ups. The partial models learn from sessions with browser signals removed as well as complete sessions.

| Public synthetic scenarios | v2 direct | v3 direct | v3 step-up | v3 hold |
|---|---:|---:|---:|---:|
| One bank event | 29/100 | 64/100 | 0 | 36 |
| Human-style | 105/200 | 141/200 | 3 | 56 |

The saved model allowed no redirects (150 cases) or mandate violations (100 cases). The extra 1,000 scripted decisions matched the prior profile. These checks helped select the profile and are not independent performance estimates.

| Fresh seed | Transaction-only human approvals, v2 → v3 | Transaction-only fraud approvals, v2 → v3 |
|---|---:|---:|
| 918301 | 9 → 42 of 90 | 0 → 0 |
| 918303 | 11 → 40 of 87 | 0 → 0 |
| 918305 | 2 → 34 of 83 | 2 → 2 |

No additional labelled fraud was allowed in any of the five views on these seeds. Full-view human approvals did not increase on those seeds. The extra classifiers produce uncalibrated estimates. Simulator agreement cannot establish a safe real-world fraud rate. Only a trusted bank can attest that a payee received an earlier payment. A client can fabricate that flag in a standalone scoring request.
