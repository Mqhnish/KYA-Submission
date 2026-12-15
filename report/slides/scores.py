"""Format the saved evaluations for the offline results slides."""
import json
from pathlib import Path


def rupees(amount):
    return f"₹{amount:,.0f}"


def metrics(policy):
    sessions = policy["all_test"]
    cost = sessions["cost"]
    agents = policy["real_agents"]["cost"]
    humans = policy["consented_humans"]["cost"]
    counts = cost["legit_action_counts"]
    return {
        "macroF1": f"{sessions['class']['macro_f1']:.3f}",
        "hardF1": f"{policy['hard_mode']['class']['macro_f1']:.3f}",
        "roc": f"{sessions['fraud']['roc_auc']:.3f}",
        "pr": f"{sessions['fraud']['pr_auc']:.3f}",
        "unseen": f"{policy['unseen_config']['fraud']['roc_auc']:.3f}",
        "unseenF1": f"{policy['unseen_frameworks']['class']['macro_f1']:.3f}",
        "cost": rupees(cost["per_1000_sessions_inr"]),
        "scenario": rupees(cost["per_1000_at_0.01_fraud_inr"]),
        "agent": rupees(agents["per_1000_sessions_inr"]),
        "agents": f"{agents['legit_action_counts']['allow']} of {agents['legit_sessions']}",
        "humans": f"{humans['legit_action_counts']['allow']} of {humans['legit_sessions']}",
        "fraud": f"{cost['fraud_allowed']} of {sessions['fraud']['n_fraud']:,}",
        "exposure": rupees(cost["fraud_allowed_inr"]),
        "stepUp": f"{cost['legit_step_up_rate']:.1%}",
        "holdsBlocks": f"{1000 * (counts['hold'] + counts['block']) / cost['n']:.1f}",
        "size": f"{cost['n']:,}",
    }


def saved_scores():
    folder = Path(__file__).resolve().parents[2] / "eval"
    run = json.loads((folder / "results-human-fix.json").read_text(encoding="utf-8"))
    policies = run["policies"]
    result = metrics(policies["kya"])
    rules = metrics(policies["rule_policy"])
    latency = run["latency"]["score_full_session"]
    result.update(p50=f"{latency['p50_ms']:.2f}", p95=f"{latency['p95_ms']:.2f} ms",
                  reasonsCoverage=f"{run['reasons']['share']:.0%}", baseline=rules)
    agents = policies["kya"]["real_agents"]["cost"]
    counts = agents["legit_action_counts"]
    misses = dict(realAgentsAllowed=counts["allow"], realAgentsLegit=agents["legit_sessions"],
                  realAgentsStepUp=counts["step_up"], realAgentsHeld=counts["hold"],
                  realAgentsBlocked=counts["block"],
                  ruleAgentsBlocked=policies["rule_policy"]["real_agents"]["cost"]["legit_action_counts"]["block"],
                  legitStepUp=result["stepUp"], holdsBlocks=result["holdsBlocks"],
                  unseenF1=result["unseenF1"], unseenRuleF1=rules["unseenF1"])
    return json.dumps(dict(results=result, misses=misses), ensure_ascii=False, indent=2)
