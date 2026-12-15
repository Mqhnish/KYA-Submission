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
