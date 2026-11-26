"""
Agent 1 - Data Agent
--------------------
1. Loads the raw portfolio (local CSV or Supabase)
2. Runs data-quality checks (deterministic code, fully auditable)
3. Cleans the data: drops exact duplicates, fills harmless gaps,
   and QUARANTINES records it cannot trust instead of guessing a fix
4. Asks Claude to write a data-quality report for the risk officer
   (falls back to a template report when no API key is set)
5. Optionally evaluates itself against the planted errors (--evaluate)

Run:
    python -m agents.data_agent                       # local CSV files
    python -m agents.data_agent --source supabase     # Supabase (needs DATABASE_URL)
    python -m agents.data_agent --evaluate            # + score against planted errors
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from agents.common import AS_OF, load_env, load_from_csv, load_from_supabase, load_hidden_issues

OUT_CLEAN = Path("data/clean")
OUT_QUAR = Path("data/quarantine")
OUT_REPORTS = Path("reports")


# ------------------------------------------------------------------
# 1. Checks: each returns the ids of the records that fail
# ------------------------------------------------------------------
def run_checks(d: dict[str, pd.DataFrame]) -> list[dict]:
    cu, co, pa, cl = d["customers"], d["contracts"], d["payments"], d["collections"]
    start = pa["contract_id"].map(co.set_index("contract_id")["start_date"])
    results = []

    def add(rule, table, severity, mask_or_ids, desc, action, id_col):
        df = d[table]
        ids = (df.loc[mask_or_ids, id_col] if isinstance(mask_or_ids, pd.Series) else mask_or_ids)
        ids = list(pd.unique(pd.Series(ids)))
        results.append({
            "rule": rule, "table": table, "severity": severity,
            "count": int(mask_or_ids.sum()) if isinstance(mask_or_ids, pd.Series) else len(ids),
            "description": desc, "action": action, "ids": ids,
        })

    # customers
    for col in ["age", "city", "sector", "monthly_income_at_origination", "dbr_at_origination"]:
        add(f"customers_missing_{col}", "customers", "low" if col == "city" else "high",
            cu[col].isna(), f"قيمة ناقصة في الحقل {col}",
            "تعبئة بـ 'غير محدد'" if col == "city" else "عزل السجل", "customer_id")
    add("customers_duplicate_id", "customers", "high", cu["customer_id"].duplicated(keep=False),
        "رقم عميل مكرر", "عزل السجل", "customer_id")
    add("customers_age_out_of_range", "customers", "medium", ~cu["age"].between(18, 70),
        "عمر خارج النطاق المنطقي (18-70)", "تنبيه فقط", "customer_id")

    # contracts
    add("contracts_orphan_customer", "contracts", "high", ~co["customer_id"].isin(cu["customer_id"]),
        "عقد لعميل غير موجود", "عزل السجل", "contract_id")
    add("contracts_non_positive_installment", "contracts", "high", co["installment_amount"] <= 0,
        "قسط صفر أو بالسالب", "عزل السجل", "contract_id")

    # payments
    add("payments_exact_duplicate", "payments", "medium", pa.duplicated(keep="first"),
        "صف قسط مكرر بالكامل", "حذف النسخة المكررة", "payment_id")
    add("payments_negative_amount", "payments", "high", pa["amount_paid"] < 0,
        "مبلغ مسدد بالسالب", "عزل السجل (لا نخمن الإشارة الصحيحة)", "payment_id")
    add("payments_overpaid", "payments", "low", pa["amount_paid"] > pa["amount_due"] * 1.01,
        "مبلغ مسدد أكبر من القسط", "تنبيه فقط", "payment_id")
    add("payments_paid_before_contract_start", "payments", "high", pa["paid_date"] < start,
        "تاريخ سداد قبل بداية العقد", "عزل السجل", "payment_id")
    add("payments_paid_far_before_due", "payments", "high",
        (pa["due_date"] - pa["paid_date"]).dt.days > 31,
        "قسط مسدد قبل موعده بأكثر من شهر (خطأ تاريخ محتمل)", "عزل السجل", "payment_id")
    add("payments_paid_after_as_of", "payments", "high", pa["paid_date"] > AS_OF,
        "تاريخ سداد في المستقبل", "عزل السجل", "payment_id")
    add("payments_orphan_contract", "payments", "high", ~pa["contract_id"].isin(co["contract_id"]),
        "قسط لعقد غير موجود", "عزل السجل", "payment_id")

    # collections
    add("collections_orphan_contract", "collections", "medium", ~cl["contract_id"].isin(co["contract_id"]),
        "تواصل لعقد غير موجود", "عزل السجل", "contact_id")
    add("collections_ptp_before_contact", "collections", "low", cl["ptp_date"] < cl["contact_date"],
        "موعد وعد السداد قبل تاريخ التواصل", "تنبيه فقط", "contact_id")

    return results


# ------------------------------------------------------------------
# 2. Cleaning
# ------------------------------------------------------------------
QUARANTINE_RULES = {
    "payments": ["payments_negative_amount", "payments_paid_before_contract_start",
                 "payments_paid_far_before_due", "payments_paid_after_as_of", "payments_orphan_contract"],
    "contracts": ["contracts_orphan_customer", "contracts_non_positive_installment"],
    "collections": ["collections_orphan_contract"],
    "customers": ["customers_duplicate_id", "customers_missing_age", "customers_missing_sector",
                  "customers_missing_monthly_income_at_origination", "customers_missing_dbr_at_origination"],
}
ID_COL = {"customers": "customer_id", "contracts": "contract_id",
          "payments": "payment_id", "collections": "contact_id"}


def clean(d: dict[str, pd.DataFrame], checks: list[dict]):
    by_rule = {c["rule"]: set(c["ids"]) for c in checks}
    clean_d, quarantine = {}, {}

    for table, df in d.items():
        df = df.copy()
        if table == "payments":
            df = df.drop_duplicates(keep="first")
        if table == "customers":
            df["city"] = df["city"].fillna("غير محدد")

        bad_ids = set().union(*[by_rule.get(r, set()) for r in QUARANTINE_RULES[table]])
        bad = df[ID_COL[table]].isin(bad_ids)
        reasons = df.loc[bad, ID_COL[table]].map(
            lambda i: "; ".join(r for r in QUARANTINE_RULES[table] if i in by_rule.get(r, set())))
        quarantine[table] = df[bad].assign(quarantine_reason=reasons)
        clean_d[table] = df[~bad]

    return clean_d, quarantine


# ------------------------------------------------------------------
# 3. Report (Claude, with a template fallback)
# ------------------------------------------------------------------
SYSTEM_PROMPT = """أنت وكيل جودة بيانات في فريق إدارة المخاطر الائتمانية لشركة تمويل شخصي.
ستستلم نتائج فحوصات جودة البيانات بصيغة JSON.
اكتب تقريرًا قصيرًا بالعربية لمسؤول المخاطر يتضمن:
1. خلاصة في جملتين: هل البيانات صالحة للتحليل؟
2. جدول بالمشاكل المكتشفة: المشكلة، العدد، الخطورة، الإجراء المتخذ.
3. أثر كل مشكلة عالية الخطورة على تحليل التعثر (مثلًا: مبلغ بالسالب قد يُظهر العميل متأخرًا وهو ليس كذلك).
4. توصيات لمالك البيانات لتصحيح المصدر.
قواعد صارمة: استخدم الأرقام الموجودة في البيانات فقط ولا تخترع أي رقم. لا تذكر أسماء أو أرقام عملاء."""


def build_summary(d, checks, quarantine) -> dict:
    return {
        "as_of": str(AS_OF.date()),
        "rows_in": {t: len(df) for t, df in d.items()},
        "rows_quarantined": {t: len(df) for t, df in quarantine.items()},
        "issues_found": [{k: c[k] for k in ("rule", "table", "severity", "count", "description", "action")}
                         for c in checks if c["count"] > 0],
        "checks_passed": [c["rule"] for c in checks if c["count"] == 0],
    }


def write_report(summary: dict) -> tuple[str, str]:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(summary, ensure_ascii=False, indent=2)}],
        )
        return "".join(b.text for b in msg.content if b.type == "text"), "claude"

    # fallback: plain template so the pipeline still runs without an API key
    sev = {"high": "عالية", "medium": "متوسطة", "low": "منخفضة"}
    lines = [
        "# تقرير جودة البيانات",
        f"تاريخ البيانات: {summary['as_of']}",
        "",
        "| المشكلة | الجدول | العدد | الخطورة | الإجراء |",
        "| --- | --- | --- | --- | --- |",
    ]
    for i in summary["issues_found"]:
        lines.append(f"| {i['description']} | {i['table']} | {i['count']} | {sev[i['severity']]} | {i['action']} |")
    lines += ["", f"الفحوصات اللي نجحت: {len(summary['checks_passed'])}",
              "", "_تقرير آلي بدون Claude: أضيفي ANTHROPIC_API_KEY في ملف .env للحصول على التقرير التحليلي._"]
    return "\n".join(lines), "template"


# ------------------------------------------------------------------
# 4. Self-evaluation against the planted errors
# ------------------------------------------------------------------
EVAL_MAP = {
    "customers_missing_city": ["customers_missing_city"],
    "payments_negative_amount": ["payments_negative_amount"],
    "payments_duplicated_rows": ["payments_exact_duplicate"],
    "payments_paid_date_before_contract": ["payments_paid_before_contract_start", "payments_paid_far_before_due"],
}


def evaluate(checks, hidden) -> dict:
    by_rule = {c["rule"]: set(c["ids"]) for c in checks}
    out = {}
    for planted, rules in EVAL_MAP.items():
        truth = set(hidden.get(planted, []))
        found = set().union(*[by_rule.get(r, set()) for r in rules])
        out[planted] = {
            "planted": len(truth),
            "found": len(truth & found),
            "recall": round(len(truth & found) / len(truth), 3) if truth else None,
            "extra_flagged": len(found - truth),
        }
    return out


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["csv", "supabase"], default="csv")
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    load_env()

    d = load_from_csv() if args.source == "csv" else load_from_supabase()
    checks = run_checks(d)
    clean_d, quarantine = clean(d, checks)

    for p in (OUT_CLEAN, OUT_QUAR, OUT_REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    for t, df in clean_d.items():
        df.to_csv(OUT_CLEAN / f"{t}.csv", index=False, encoding="utf-8-sig")
    for t, df in quarantine.items():
        if len(df):
            df.to_csv(OUT_QUAR / f"{t}.csv", index=False, encoding="utf-8-sig")

    summary = build_summary(d, checks, quarantine)
    with open(OUT_REPORTS / "data_quality_checks.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    report, engine = write_report(summary)
    (OUT_REPORTS / "data_quality_report.md").write_text(report, encoding="utf-8")

    print(f"source: {args.source} | report by: {engine}")
    for i in summary["issues_found"]:
        print(f"  [{i['severity']:6}] {i['rule']:40} {i['count']:>5}")
    print("quarantined:", summary["rows_quarantined"])
    print("clean rows :", {t: len(df) for t, df in clean_d.items()})

    if args.evaluate:
        ev = evaluate(checks, load_hidden_issues(args.source))
        with open(OUT_REPORTS / "data_agent_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=2)
        print("evaluation:")
        for k, v in ev.items():
            print(f"  {k:40} found {v['found']}/{v['planted']}  extra {v['extra_flagged']}")


if __name__ == "__main__":
    main()
