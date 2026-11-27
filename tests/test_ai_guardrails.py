"""
Checks that the Reporting Agent only accepts valid answers from the AI model.
Simulates the AI model's reply (no API key needed).

Run:  python -m tests.test_ai_guardrails
"""

import json

import pandas as pd

import agents.reporting_agent as ra


def run():
    scores = pd.read_csv("data/scores/scores.csv")
    ind = pd.read_csv("data/features/indicators.csv")
    recs = ra.build_recommendations(scores, ind).sort_values(
        ["sicr_candidate", "score", "ml_prob_90plus_3m"], ascending=False)
    top = recs[recs["sicr_candidate"]].head(ra.TOP_N_FOR_CLAUDE)
    a, b = top["contract_id"].iloc[0], top["contract_id"].iloc[1]
    current_a = top["recommended_action"].iloc[0]
    new_a = next(x for x in ra.ACTIONS if x != current_a)

    fake_reply = "إليك المراجعة:\n" + json.dumps([
        {"contract_id": a, "action": new_a, "rationale": "سبب مختلف مبني على تأخّر يوم السداد"},  # valid change
        {"contract_id": b, "action": "إيقاف التمويل فورًا", "rationale": "..."},                   # action not allowed
        {"contract_id": "K99999", "action": ra.ACTIONS[0], "rationale": "عميل غير موجود"},          # unknown contract
        {"contract_id": b, "action": ra.ACTIONS[2], "rationale": ""},                              # no rationale
    ], ensure_ascii=False)

    ra.call_claude = lambda system, user, max_tokens=3000: fake_reply
    out, stats = ra.claude_review(recs.copy())

    assert stats == {"sent": len(top), "accepted": 1, "rejected_invalid": 3, "changed_action": 1, "engine": "claude"}, stats
    row_a = out.set_index("contract_id").loc[a]
    row_b = out.set_index("contract_id").loc[b]
    assert row_a["recommended_action"] == new_a and row_a["source"] == "Claude"
    assert row_a["rule_action"] == current_a                       # the rule's original choice is kept for audit
    assert row_b["source"] == "قواعد"                               # invalid answers left the rule result untouched
    assert set(out["recommended_action"]) <= set(ra.ACTIONS)

    ra.call_claude = lambda system, user, max_tokens=3000: "عذرًا لا أستطيع"   # reply with no JSON at all
    out2, stats2 = ra.claude_review(recs.copy())
    assert stats2["accepted"] == 0 and (out2["source"] == "قواعد").all()
    print("guardrail tests passed:", stats)


if __name__ == "__main__":
    run()
