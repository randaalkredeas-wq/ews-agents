"""
Agent 2 - Analysis Agent
------------------------
Reads the CLEAN data produced by the Data Agent and computes, for every contract:

  Payment-behavior indicators (post-disbursement data only)
    dpd_current            days past due on the oldest unpaid installment
    late_count_last3       installments paid >5 days late among the last 3 due
    partial_count_last3    installments paid below the amount due among the last 3
    drift_days_per_month   trend of lateness over the last 4 installments (slope)
    payment_day_drift      flag: lateness growing >= 3 days per month and now >= 5 days
    failed_collection_last3
    broken_ptp_90d         promises to pay not kept, last 90 days
    unreachable_90d        collection calls not answered, last 90 days
    deferral_request_90d   deferral / restructuring requests, last 90 days

  IFRS 9
    stage_dpd              1 / 2 / 3 from the DPD backstops (30 and 90 days)

  Portfolio
    roll-rate matrix       how contracts moved between DPD buckets over the last month

Claude then writes a short portfolio analysis (template fallback without an API key).

Run:
    python -m agents.analysis_agent
    python -m agents.analysis_agent --evaluate   # check each indicator against the hidden segments
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from agents.common import AS_OF, load_env

CLEAN = Path("data/clean")
OUT_FEAT = Path("data/features")
OUT_REPORTS = Path("reports")

GRACE_DAYS = 5          # paying up to 5 days late is treated as on time
WINDOW = pd.Timedelta(days=90)
# Delinquency buckets in monthly cycles (30+ / 60+ / 90+).
# DPD is converted to cycles (DPD / 30.44 days, rounded) so a missed installment counts as one cycle
# whether the month has 29, 30 or 31 days, and matured contracts keep growing in DPD.
BUCKET_LABELS = ["منتظم", "30+", "60+", "90+"]


def bucket(dpd: pd.Series) -> pd.Series:
    cycles = np.where(dpd > 0, np.maximum(1, np.round(dpd / 30.44)), 0).clip(max=3).astype(int)
    return pd.Series(np.array(BUCKET_LABELS)[cycles], index=dpd.index)


def load_clean():
    p = pd.read_csv(CLEAN / "payments.csv", parse_dates=["due_date", "paid_date"])
    c = pd.read_csv(CLEAN / "collections.csv", parse_dates=["contact_date", "ptp_date"])
    k = pd.read_csv(CLEAN / "contracts.csv", parse_dates=["start_date"])
    return p, c, k


# ------------------------------------------------------------------
# DPD at any date
# ------------------------------------------------------------------
def _unpaid_at(payments: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    due = payments[payments["due_date"] <= at]
    return due[due["paid_date"].isna() | (due["paid_date"] > at)]


def dpd_at(payments: pd.DataFrame, at: pd.Timestamp) -> pd.Series:
    return (at - _unpaid_at(payments, at).groupby("contract_id")["due_date"].min()).dt.days


def missed_at(payments: pd.DataFrame, at: pd.Timestamp) -> pd.Series:
    return _unpaid_at(payments, at).groupby("contract_id").size()


# ------------------------------------------------------------------
# Indicators per contract
# ------------------------------------------------------------------
def payment_indicators(p: pd.DataFrame, as_of: pd.Timestamp = AS_OF) -> pd.DataFrame:
    p = p[p["due_date"] <= as_of].copy()
    # a payment made after as_of did not exist yet at that date
    future = p["paid_date"] > as_of
    p.loc[future, "paid_date"] = pd.NaT
    p.loc[future, "amount_paid"] = 0
    p["late_days"] = np.where(p["paid_date"].notna(),
                              (p["paid_date"] - p["due_date"]).dt.days,
                              (as_of - p["due_date"]).dt.days)
    p["is_late"] = p["late_days"] > GRACE_DAYS
    p["is_partial"] = p["paid_date"].notna() & (p["amount_paid"] < p["amount_due"] * 0.99)
    p["is_failed"] = p["collection_attempt"] == "فشل"
    p = p.sort_values(["contract_id", "installment_no"])

    last3 = p.groupby("contract_id").tail(3)
    agg3 = last3.groupby("contract_id").agg(
        late_count_last3=("is_late", "sum"),
        partial_count_last3=("is_partial", "sum"),
        failed_collection_last3=("is_failed", "sum"),
    )

    def slope(s: pd.Series) -> float:
        y = s.to_numpy(dtype=float)
        return float(np.polyfit(np.arange(len(y)), y, 1)[0]) if len(y) >= 3 else 0.0

    last4 = p.groupby("contract_id").tail(4)
    drift = last4.groupby("contract_id")["late_days"].agg(slope).rename("drift_days_per_month")
    last_late = p.groupby("contract_id")["late_days"].last().rename("last_late_days")

    out = agg3.join(drift).join(last_late)
    out["payment_day_drift"] = (out["drift_days_per_month"] >= 3) & (out["last_late_days"] >= GRACE_DAYS)
    out["installments_due"] = p.groupby("contract_id").size()
    return out


def collection_indicators(c: pd.DataFrame, as_of: pd.Timestamp = AS_OF) -> pd.DataFrame:
    recent = c[(c["contact_date"] > as_of - WINDOW) & (c["contact_date"] <= as_of)].copy()
    # a promise is only "broken" once its date has passed
    recent["broken"] = (recent["ptp_kept"] == False) & (recent["ptp_date"] <= as_of)  # noqa: E712
    return recent.groupby("contract_id").agg(
        broken_ptp_90d=("broken", "sum"),
        unreachable_90d=("outcome", lambda s: int((s == "لم يرد").sum())),
        deferral_request_90d=("customer_request", lambda s: int((s != "لا يوجد").sum())),
    )


def build_indicators(p, c, k, as_of: pd.Timestamp = AS_OF) -> pd.DataFrame:
    """Indicators as they looked on `as_of` (used with earlier dates to backtest the scoring model)."""
    k = k[k["start_date"] < as_of]
    ind = k[["contract_id", "customer_id", "product", "installment_amount"]].set_index("contract_id")
    ind = ind.join(payment_indicators(p, as_of)).join(collection_indicators(c, as_of))
    ind["dpd_current"] = dpd_at(p, as_of)
    ind["missed_installments"] = missed_at(p, as_of)
    ind["installments_due"] = ind["installments_due"].fillna(0).astype(int)
    count_cols = ["late_count_last3", "partial_count_last3", "failed_collection_last3",
                  "broken_ptp_90d", "unreachable_90d", "deferral_request_90d", "dpd_current", "missed_installments"]
    ind[count_cols] = ind[count_cols].fillna(0).astype(int)
    ind["payment_day_drift"] = ind["payment_day_drift"].fillna(False).astype(bool)
    ind["drift_days_per_month"] = ind["drift_days_per_month"].fillna(0).round(1)
    ind["dpd_bucket"] = bucket(ind["dpd_current"])
    # IFRS 9 backstops: more than 30 days past due -> Stage 2, more than 90 -> Stage 3 (credit-impaired)
    ind["stage_dpd"] = np.select([ind["dpd_current"] > 90, ind["dpd_current"] > 30], [3, 2], 1)
    return ind.reset_index()


# ------------------------------------------------------------------
# Roll rates: last month-end -> as-of
# ------------------------------------------------------------------
def roll_rates(p: pd.DataFrame, contract_ids) -> pd.DataFrame:
    prev = (AS_OF.to_period("M") - 1).to_timestamp(how="end").normalize()
    zero = pd.Series(0, index=pd.Index(contract_ids, name="contract_id"))
    b_prev = bucket(zero.add(dpd_at(p, prev), fill_value=0))
    b_now = bucket(zero.add(dpd_at(p, AS_OF), fill_value=0))
    m = pd.crosstab(b_prev, b_now, normalize="index").mul(100).round(1)
    m.index.name, m.columns.name = f"من ({prev.date()})", f"إلى ({AS_OF.date()})"
    return m.reindex(index=BUCKET_LABELS, columns=BUCKET_LABELS, fill_value=0)


# ------------------------------------------------------------------
# Portfolio summary + report
# ------------------------------------------------------------------
INDICATOR_FLAGS = {
    "dpd_current": ("أيام التأخير الحالية > 0", lambda d: d["dpd_current"] > 0),
    "late_count_last3": ("تأخر متكرر (2 من آخر 3 أقساط)", lambda d: d["late_count_last3"] >= 2),
    "partial_count_last3": ("سداد جزئي في آخر 3 أقساط", lambda d: d["partial_count_last3"] >= 1),
    "payment_day_drift": ("تأخّر يوم السداد تدريجيًا", lambda d: d["payment_day_drift"]),
    "failed_collection_last3": ("فشل التحصيل في آخر 3 أقساط", lambda d: d["failed_collection_last3"] >= 1),
    "broken_ptp_90d": ("وعد سداد مكسور (90 يوم)", lambda d: d["broken_ptp_90d"] >= 1),
    "unreachable_90d": ("تعذّر التواصل (90 يوم)", lambda d: d["unreachable_90d"] >= 1),
    "deferral_request_90d": ("طلب تأجيل أو إعادة جدولة (90 يوم)", lambda d: d["deferral_request_90d"] >= 1),
}


def portfolio_summary(ind: pd.DataFrame, rr: pd.DataFrame) -> dict:
    n = len(ind)
    stage = ind["stage_dpd"].value_counts().sort_index()
    return {
        "as_of": str(AS_OF.date()),
        "contracts": n,
        "dpd_buckets": ind["dpd_bucket"].value_counts().reindex(BUCKET_LABELS, fill_value=0).to_dict(),
        "ifrs9_stage_by_dpd": {f"Stage {s}": int(v) for s, v in stage.items()},
        "customers_flagged_per_indicator": {
            label: int(fn(ind).sum()) for _, (label, fn) in INDICATOR_FLAGS.items()},
        "current_customers_with_any_warning": int(
            ((ind["dpd_current"] == 0) & pd.concat(
                [fn(ind) for k, (_, fn) in INDICATOR_FLAGS.items() if k != "dpd_current"], axis=1).any(axis=1)).sum()),
        "roll_rate_pct": {str(i): {str(c): float(v) for c, v in row.items()} for i, row in rr.iterrows()},
    }


SYSTEM_PROMPT = """أنت وكيل تحليل مخاطر ائتمانية في شركة تمويل شخصي.
ستستلم ملخص مؤشرات الإنذار المبكر للمحفظة بصيغة JSON.
اكتب تحليلًا قصيرًا بالعربية لمسؤول المخاطر:
1. خلاصة في 3 نقاط: وضع المحفظة الآن.
2. توزيع المراحل حسب IFRS 9 وماذا يعني للمخصصات.
3. قراءة لمعدلات الانتقال (Roll rates): أين التدهور الأكبر.
4. أهم رقم: كم عميل منتظم اليوم لكن تظهر عليه إشارات إنذار، ولماذا هو مهم.
قواعد صارمة: استخدم الأرقام الموجودة فقط ولا تخترع أي رقم أو نسبة. لا تحسب درجات خطر، هذا عمل وكيل التقييم."""


def write_report(summary: dict) -> tuple[str, str]:
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(summary, ensure_ascii=False, indent=2)}],
        )
        return "".join(b.text for b in msg.content if b.type == "text"), "claude"

    s = summary
    lines = ["# تحليل المحفظة", f"تاريخ البيانات: {s['as_of']} | عدد العقود: {s['contracts']:,}", "",
             "## توزيع التأخير", "| الفئة | العقود |", "| --- | --- |"]
    lines += [f"| {k} | {v:,} |" for k, v in s["dpd_buckets"].items()]
    lines += ["", "## المراحل حسب IFRS 9 (حدود التأخير فقط)", "| المرحلة | العقود |", "| --- | --- |"]
    lines += [f"| {k} | {v:,} |" for k, v in s["ifrs9_stage_by_dpd"].items()]
    lines += ["", "## العملاء حسب كل مؤشر", "| المؤشر | العملاء |", "| --- | --- |"]
    lines += [f"| {k} | {v:,} |" for k, v in s["customers_flagged_per_indicator"].items()]
    lines += ["", f"**عملاء منتظمون اليوم وعليهم إشارة إنذار واحدة على الأقل: {s['current_customers_with_any_warning']:,}**",
              "", "_تقرير آلي بدون Claude: أضيفي ANTHROPIC_API_KEY في ملف .env للحصول على التحليل المكتوب._"]
    return "\n".join(lines), "template"


# ------------------------------------------------------------------
# Evaluation: does each indicator separate future defaulters from healthy customers?
# ------------------------------------------------------------------
def evaluate(ind: pd.DataFrame) -> dict:
    t = pd.read_csv("data/hidden/ground_truth.csv")[["contract_id", "segment", "dpd_as_of"]]
    d = ind.merge(t, on="contract_id")
    early = (d["segment"] == "gradual_default") & (d["dpd_current"] < 90)   # still catchable
    healthy = d["segment"].isin(["good", "chronic_late", "recovered"])
    out = {"early_defaulters_not_yet_90": int(early.sum()), "healthy_customers": int(healthy.sum()), "indicators": {}}
    for key, (label, fn) in INDICATOR_FLAGS.items():
        f = fn(d)
        out["indicators"][key] = {
            "label": label,
            "catches_early_defaulters_pct": round(100 * (f & early).sum() / early.sum(), 1),
            "false_alarm_on_healthy_pct": round(100 * (f & healthy).sum() / healthy.sum(), 1),
            "by_segment_pct": (d.groupby("segment").apply(lambda g: fn(g).mean() * 100, include_groups=False)
                               .round(1).to_dict()),
        }
    return out


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    load_env()

    p, c, k = load_clean()
    ind = build_indicators(p, c, k)
    rr = roll_rates(p, k["contract_id"])

    OUT_FEAT.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    ind.to_csv(OUT_FEAT / "indicators.csv", index=False, encoding="utf-8-sig")
    rr.to_csv(OUT_REPORTS / "roll_rate.csv", encoding="utf-8-sig")

    summary = portfolio_summary(ind, rr)
    with open(OUT_REPORTS / "portfolio_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    report, engine = write_report(summary)
    (OUT_REPORTS / "portfolio_analysis.md").write_text(report, encoding="utf-8")

    print(f"report by: {engine}")
    print("dpd buckets:", summary["dpd_buckets"])
    print("stages     :", summary["ifrs9_stage_by_dpd"])
    print("current but warned:", summary["current_customers_with_any_warning"])
    print("roll rate (%):\n", rr.to_string())

    if args.evaluate:
        ev = evaluate(ind)
        with open(OUT_REPORTS / "analysis_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=2)
        print(f"\nearly defaulters (not yet 90+): {ev['early_defaulters_not_yet_90']} | healthy: {ev['healthy_customers']}")
        print(f"{'indicator':28} {'catches early':>14} {'false alarm':>12}")
        for key, v in ev["indicators"].items():
            print(f"{key:28} {v['catches_early_defaulters_pct']:>13}% {v['false_alarm_on_healthy_pct']:>11}%")


if __name__ == "__main__":
    main()
