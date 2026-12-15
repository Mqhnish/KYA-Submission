# A20 evaluation

The team selected A20 after evaluating a different configuration on the same test split. These exploratory results do not establish independent performance. The table comes from [saved aggregates](../eval/results-human-fix.json). The comparison uses identical sessions for A20 and both baselines.

## How to check the numbers

Use `policies.kya`, `policies.rule_policy` and `policies.allow_all`. Read `all_test` unless the row specifies `hard_mode` or `unseen_config`. Read `class`, `fraud` and `cost` for each slice. For holds plus blocks, divide the sum of legitimate holds and blocks by all sessions and multiply by 1,000. Latency uses `latency.score_full_session` and coverage uses `reasons.share`. Intervals use 1,000 account bootstrap draws.

| Metric (brief section 9) | KYA | Test set | Baseline | 95% account-bootstrap interval |
|---|---|---|---| --- |
| Macro-F1, human / scripted bot / LLM agent | 0.902 | all test (n=2093) | rule classifier 0.688 | [0.885021, 0.917326] (n=1000 of 1,000) |
| Per-class recall (human / bot / agent) | 0.997 / 0.867 / 0.885 | all test | rule classifier 1.000 / 0.712 / 0.549 | [0.989865, 1] (n=1000 of 1,000) / [0.841449, 0.893561] (n=1000 of 1,000) / [0.859174, 0.909295] (n=1000 of 1,000) |
| Macro-F1, hard mode (reported separately) | 0.847 | hard-mode test sessions (n=374) | rule classifier 0.363 | [0.805775, 0.889926] (n=1000 of 1,000) |
| ROC-AUC, fraudulent vs legitimate | 0.993 | all test | rule policy 0.652 | [0.990298, 0.995227] (n=1000 of 1,000) |
| PR-AUC, fraudulent vs legitimate | 0.996 | all test | rule policy 0.705 | [0.994477, 0.997345] (n=1000 of 1,000) |
| Fraudulent sessions not allowed (recall of the action) | 98.6% | all test (n_fraud=1317) | rule policy 64.3% | [0.979325, 0.992464] (n=1000 of 1,000) |
| ROC-AUC / PR-AUC on the unseen configurations | 0.986 / 0.995 | unseen frameworks + unseen attack (n=1228) | rule policy 0.573 / 0.767 | [0.980042, 0.991091] (n=1000 of 1,000) / [0.993672, 0.997033] (n=1000 of 1,000) |
| Expected cost per 1,000 sessions | ₹32,071 | all test | rule policy ₹2,950,466; allow-all ₹13,024,823 | [22649.1, 42441.1] (n=1000 of 1,000) |
| Expected cost per 1,000 sessions, re-weighted to 1% fraud (scenario) | ₹16,311 | all test, each class's realised cost re-weighted | rule policy ₹173,302; allow-all ₹206,993 | [12081.6, 21012.3] (n=1000 of 1,000) |
| Legitimate step-up rate | 0.126289 | all test | — | [0.102388, 0.150002] (n=1000 of 1,000) |
| Legitimate holds + blocks per 1,000 sessions | 23.4114 | all test | — | [17.125, 29.091] (n=1000 of 1,000) |
| p50 / p95 scoring latency (in-process, this laptop CPU) | 1.08 / 1.52 ms (4186 runs) | full test sessions, this `make eval` run (varies with machine load) | budget p95 < 100 ms | not bootstrapped (timing / coverage) |
| Share of decisions with reason codes | 100.0% (2093/2093) | all test | target 100% | not bootstrapped (timing / coverage) |


## Model and inputs

The private bundle fingerprint is `e19d4dfdc16495704d61374425fde36b7c7af1d9`. Exact refitting requires the original session files, participant assignments, histories and splits. The public rehearsal cannot reconstruct them. The recorded model SHA-256 is `146470af7e67780c97d07adf33ce554e5135a47a049f8aaa518b86025229a733`.

The run used 3,820 training and 878 validation sessions. Fit both stages with `kya.model.train`, passing `recorded_weight=20` and the `model` object from [fit settings](../eval/fit-spec.json) as `fixed_spec`. Calibration remained unweighted. The decision point is the last transaction initiation, or the complete session when none exists. The standard ablation refits were unweighted, so their differences cannot isolate a feature's effect on A20. Scoring time varies by machine.
