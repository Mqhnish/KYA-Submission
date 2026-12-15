# A20 metric audit

Exploratory evaluation on a reused split. See [full results](RESULTS.md).

| Metric | KYA | Test set | Baseline or target |
|---|---|---|---|
| Class macro-F1 | {{results.policies.kya.all_test.class.macro_f1}} | All test | {{results.policies.rule_policy.all_test.class.macro_f1}} |
| Human recall | {{results.policies.kya.all_test.class.per_class.human.recall}} | All test | {{results.policies.rule_policy.all_test.class.per_class.human.recall}} |
| Scripted bot recall | {{results.policies.kya.all_test.class.per_class.scripted_bot.recall}} | All test | {{results.policies.rule_policy.all_test.class.per_class.scripted_bot.recall}} |
| LLM agent recall | {{results.policies.kya.all_test.class.per_class.llm_agent.recall}} | All test | {{results.policies.rule_policy.all_test.class.per_class.llm_agent.recall}} |
| Class macro-F1, hard mode | {{results.policies.kya.hard_mode.class.macro_f1}} | Hard mode | {{results.policies.rule_policy.hard_mode.class.macro_f1}} |
| Fraud ROC-AUC | {{results.policies.kya.all_test.fraud.roc_auc}} | All test | {{results.policies.rule_policy.all_test.fraud.roc_auc}} |
| Fraud PR-AUC | {{results.policies.kya.all_test.fraud.pr_auc}} | All test | {{results.policies.rule_policy.all_test.fraud.pr_auc}} |
| Cost per 1,000 sessions | {{results.policies.kya.all_test.cost.per_1000_sessions_inr}} | All test | Rules {{results.policies.rule_policy.all_test.cost.per_1000_sessions_inr}}, allow-all {{results.policies.allow_all.all_test.cost.per_1000_sessions_inr}} |
| Scoring latency p50 | {{results.latency.score_full_session.p50_ms}} ms | Full held-out sessions, in-process | — |
| Scoring latency p95 | {{results.latency.score_full_session.p95_ms}} ms | Full held-out sessions, in-process | <100 ms |
| Decisions with reasons | {{results.reasons.share}} | All test | 100% |
