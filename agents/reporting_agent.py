"""
Agent 4 - Reporting Agent
-------------------------
1. Proposes an action for every high- and medium-risk customer:
     rules first (always available, fully predictable)
     Claude then reviews the top high-risk cases and may propose a different action
     from the SAME allowed list, with a one-line rationale citing the indicators.
     Any answer from Claude that breaks the rules (unknown action, unknown contract) is discarded.
2. Writes the executive report for the risk officer.
3. Every recommendation is saved as "pending approval". Nothing is executed here.

Run:
    python -m agents.reporting_agent
"""

import json
import re
from pathlib import Path

import pandas as pd

from agents.common import AS_OF, call_claude, load_env

OUT_DEC = Path("data/decisions")
OUT_REPORTS = Path("reports")
TOP_N_FOR_CLAUDE = 20

ACTIONS = ["تواصل استباقي", "دراسة إعادة جدولة", "متابعة شهرية"]
PENDING = "بانتظار الاعتماد"


# ------------------------------------------------------------------
# 1. Rule-based actions
# ------------------------------------------------------------------
def rule_action(row) -> str:
    """Restructuring only when the customer asked for it, or is already behind AND paying partially
    (a sign that the installment no longer fits their capacity). Otherwise: call them early."""
    if row["category"] == "مرتفع":
        if row["deferral_request_90d"] >= 1 or (row["partial_count_last3"] >= 1 and row["dpd_current"] > 30):
            return "دراسة إعادة جدولة"
        return "تواصل استباقي"
    return "متابعة شهرية"


def build_recommendations(scores: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    cols = ["contract_id", "deferral_request_90d", "partial_count_last3", "drift_days_per_month", "last_late_days"]
    d = scores[scores["category"].isin(["مرتفع", "متوسط"])].merge(ind[cols], on="contract_id")
    d["recommended_action"] = d.apply(rule_action, axis=1)
    why = pd.Series("", index=d.index)
    why[d["deferral_request_90d"] >= 1] = "العميل طلب تأجيل أو إعادة جدولة. "
    why[(why == "") & (d["recommended_action"] == "دراسة إعادة جدولة")] = "متأخر قسطين ويسدد جزئيًا. "
    why[d["recommended_action"] == "تواصل استباقي"] = "إشارات تعثر قبل التأخير الفعلي. "
    d["rationale"] = why + "أهم المؤشرات: " + d["reasons"].str.split("، ").str[:3].str.join("، ")
    d["source"] = "قواعد"
    return d


# ------------------------------------------------------------------
# 2. Claude reviews the top high-risk cases
# ------------------------------------------------------------------
CASE_PROMPT = f"""أنت وكيل تقارير في فريق المخاطر الائتمانية لشركة تمويل شخصي.
ستستلم قائمة عملاء عالي الخطورة مع مؤشراتهم والإجراء المقترح من القواعد.
لكل عميل: أكّد الإجراء أو اقترح بديلًا، واكتب سطرًا واحدًا يشرح السبب ويذكر المؤشر الذي بُني عليه.
الإجراءات المسموحة فقط: {", ".join(ACTIONS)}.
قواعد صارمة:
- لا تخترع أرقامًا غير موجودة في البيانات.
- لا تتخذ قرارًا نهائيًا: أنت تقترح فقط، ومسؤول المخاطر يعتمد.
- أعد JSON فقط بهذا الشكل، بدون أي نص آخر:
[{{"contract_id": "...", "action": "...", "rationale": "..."}}]"""


def claude_review(recs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    top = recs[recs["sicr_candidate"]].head(TOP_N_FOR_CLAUDE)   # early cases need judgment most
    cases = top[["contract_id", "score", "ml_prob_90plus_3m", "dpd_current", "drift_days_per_month",
                 "reasons", "recommended_action"]].to_dict(orient="records")
    reply = call_claude(CASE_PROMPT, json.dumps(cases, ensure_ascii=False, indent=1))
    stats = {"sent": len(cases), "accepted": 0, "rejected_invalid": 0, "changed_action": 0, "engine": "rules"}
    if reply is None:
        return recs, stats
    stats["engine"] = "claude"

    match = re.search(r"\[.*\]", reply, re.S)
    try:
        items = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        items = []

    valid_ids = set(top["contract_id"])
    recs = recs.set_index("contract_id")
    for it in items:
        cid, action, why = it.get("contract_id"), it.get("action"), str(it.get("rationale", "")).strip()
        if cid not in valid_ids or action not in ACTIONS or not why:
            stats["rejected_invalid"] += 1        # guardrail: ignore anything outside the rules
            continue
        if action != recs.at[cid, "recommended_action"]:
            stats["changed_action"] += 1
            recs.at[cid, "rule_action"] = recs.at[cid, "recommended_action"]
        recs.at[cid, "recommended_action"] = action
        recs.at[cid, "rationale"] = why
        recs.at[cid, "source"] = "Claude"
        stats["accepted"] += 1
    return recs.reset_index(), stats


# ------------------------------------------------------------------
# 3. Executive report
# ------------------------------------------------------------------
REPORT_PROMPT = """أنت وكيل تقارير في فريق المخاطر الائتمانية. اكتب تقريرًا تنفيذيًا بالعربية لمسؤول المخاطر (صفحة واحدة):
1. الخلاصة في 3 نقاط.
2. جودة البيانات: هل النتائج موثوقة؟
3. وضع المحفظة: فئات الخطر ومراحل IFRS 9 ومرشحو الانتقال للمرحلة الثانية (SICR).
4. أهم الحالات التي تحتاج قرارًا الآن.
5. نتيجة اختبار النموذج على البيانات التاريخية (backtest) بلغة بسيطة.
قواعد صارمة: استخدم الأرقام الموجودة فقط. لا تعرض أرقام العملاء أو العقود. اذكر أن كل الإجراءات بانتظار اعتماد مسؤول المخاطر."""


def build_context(recs, scores):
    read = lambda f: json.loads((OUT_REPORTS / f).read_text(encoding="utf-8"))  # noqa: E731
    sc = read("scoring_summary.json")
    return {
        "as_of": str(AS_OF.date()),
        "data_quality": read("data_quality_checks.json")["issues_found"],
        "portfolio": {k: v for k, v in read("portfolio_summary.json").items() if k != "roll_rate_pct"},
        "risk_categories": sc["categories"],
        "sicr_candidates": sc["sicr_candidates"],
        "models_disagree": sc["models_disagree"],
        "backtest": {k: sc["backtest"][k] for k in ("test_out_of_time", "auc", "same_alert_volume")},
        "recommended_actions": recs["recommended_action"].value_counts().to_dict(),
    }


def template_report(ctx, recs) -> str:
    bt = ctx["backtest"]
    # the most actionable cases: high risk but still current (SICR candidates), highest score first
    top = (recs[recs["sicr_candidate"]].assign(current=lambda x: x["dpd_current"] == 0)
           .sort_values(["current", "score"], ascending=False).head(10))
    lines = [
        "# التقرير التنفيذي: الإنذار المبكر بالتعثر",
        f"تاريخ البيانات: {ctx['as_of']}", "",
        "## الخلاصة",
        f"- عملاء عالي الخطورة: {ctx['risk_categories'].get('مرتفع', 0):,} | متوسط: {ctx['risk_categories'].get('متوسط', 0):,}",
        f"- مرشحون للانتقال للمرحلة الثانية (SICR) وهم منتظمون حسب التأخير: {ctx['sicr_candidates']:,}",
        f"- عملاء منتظمون اليوم وعليهم إشارة إنذار: {ctx['portfolio']['current_customers_with_any_warning']:,}", "",
        "## جودة البيانات",
    ]
    lines += [f"- {i['description']}: {i['count']} ({i['action']})" for i in ctx["data_quality"]]
    lines += ["", "## مراحل IFRS 9", *[f"- {k}: {v:,}" for k, v in ctx["portfolio"]["ifrs9_stage_by_dpd"].items()],
              "", "## الإجراءات المقترحة (بانتظار الاعتماد)",
              *[f"- {k}: {v:,}" for k, v in ctx["recommended_actions"].items()],
              "", "## أهم 10 حالات: عالية الخطورة وما زالت في المرحلة الأولى", "| الدرجة | أيام التأخير | احتمال التعثر (ML) | الإجراء المقترح | السبب |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {r.score} | {r.dpd_current} | {r.ml_prob_90plus_3m:.0%} | {r.recommended_action} | {r.rationale} |"
              for r in top.itertuples()]
    lines += ["", "## اختبار النموذج على بيانات تاريخية",
              f"على بيانات {bt['test_out_of_time']['as_of']} ({bt['test_out_of_time']['defaults_3m']} حالة تعثر خلال 3 أشهر):",
              f"- قدرة التمييز (AUC): النقاط {bt['auc']['points']} | التعلّم الآلي {bt['auc']['ml']}",
              f"- بنفس عدد التنبيهات ({bt['same_alert_volume']['alerts']}): النقاط اكتشفت {bt['same_alert_volume']['points_catch_pct']}%، "
              f"والتعلّم الآلي {bt['same_alert_volume']['ml_catch_pct']}%",
              "", "_كل الإجراءات بانتظار اعتماد مسؤول المخاطر._",
              "_تقرير آلي بدون Claude: أضيفي ANTHROPIC_API_KEY في ملف .env للحصول على التقرير التحليلي._"]
    return "\n".join(lines)


# ------------------------------------------------------------------
def main():
    load_env()
    scores = pd.read_csv("data/scores/scores.csv")
    ind = pd.read_csv("data/features/indicators.csv")

    recs = build_recommendations(scores, ind)
    recs = recs.sort_values(["sicr_candidate", "score", "ml_prob_90plus_3m"], ascending=False)
    recs, stats = claude_review(recs)
    recs.insert(0, "rec_id", [f"R{i:05d}" for i in range(1, len(recs) + 1)])
    recs["status"] = PENDING

    keep = ["rec_id", "contract_id", "customer_id", "category", "score", "dpd_current", "ml_prob_90plus_3m", "stage_dpd",
            "sicr_candidate", "models_disagree", "recommended_action", "rationale", "source", "status"]
    OUT_DEC.mkdir(parents=True, exist_ok=True)
    recs[keep].to_csv(OUT_DEC / "recommendations.csv", index=False, encoding="utf-8-sig")

    ctx = build_context(recs, scores)
    report = call_claude(REPORT_PROMPT, json.dumps(ctx, ensure_ascii=False, indent=1)) or template_report(ctx, recs)
    (OUT_REPORTS / "executive_report.md").write_text(report, encoding="utf-8")

    print(f"recommendations: {len(recs)} (pending approval)")
    print("actions:", recs["recommended_action"].value_counts().to_dict())
    print("claude review:", stats)


if __name__ == "__main__":
    main()
