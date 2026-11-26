"""
Agent 3 - Scoring Agent
-----------------------
Two models side by side (champion / challenger):

  Champion  - points-based score (0-100). Transparent: every point traces to one indicator.
              Decides the official risk category.
  Challenger - logistic regression that estimates the probability of reaching 90+ DPD
              within 3 months. Trained by BACKTESTING on the portfolio's own history:
                train: indicators on 2026-06-30 -> did the contract reach 90+ by 2026-09-30?
                test : indicators on 2026-07-31 -> did the contract reach 90+ by 2026-10-31?
              (out-of-time test: the model never sees the test period while training)

Customers where the two models disagree are flagged for a second look.
High-risk customers still in IFRS 9 Stage 1 are flagged as SICR candidates (possible move to Stage 2).

Run:
    python -m agents.scoring_agent
    python -m agents.scoring_agent --evaluate
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agents.analysis_agent import build_indicators, dpd_at, load_clean
from agents.common import AS_OF

OUT_SCORES = Path("data/scores")
OUT_REPORTS = Path("reports")

# ------------------------------------------------------------------
# Champion: points
# ------------------------------------------------------------------
POINTS = [
    # (name in Arabic, points, condition)
    ("تأخير قسطين (60+)", 35, lambda d: d["dpd_current"] > 30),
    ("تأخير قسط واحد (30+)", 15, lambda d: d["dpd_current"].between(1, 30)),
    ("تأخر متكرر في آخر 3 أقساط", 15, lambda d: d["late_count_last3"] >= 2),
    ("سداد جزئي", 10, lambda d: d["partial_count_last3"] >= 1),
    ("تأخّر يوم السداد تدريجيًا", 10, lambda d: d["payment_day_drift"]),
    ("فشل التحصيل", 10, lambda d: d["failed_collection_last3"] >= 1),
    ("وعد سداد مكسور", 10, lambda d: d["broken_ptp_90d"] >= 1),
    ("تعذّر التواصل", 5, lambda d: d["unreachable_90d"] >= 1),
    ("طلب تأجيل أو إعادة جدولة", 5, lambda d: d["deferral_request_90d"] >= 1),
]
CATEGORIES = [(60, "مرتفع"), (30, "متوسط"), (0, "منخفض")]


def points_score(ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    flags = pd.DataFrame({name: fn(ind).astype(bool) for name, _, fn in POINTS}, index=ind.index)
    pts = pd.Series({name: p for name, p, _ in POINTS})
    score = (flags * pts).sum(axis=1).clip(upper=100)
    reasons = flags.apply(lambda r: "، ".join(f"{n} (+{pts[n]})" for n in pts.index if r[n]), axis=1)
    return score, reasons


def category(score: pd.Series, dpd: pd.Series) -> pd.Series:
    cat = pd.Series("منخفض", index=score.index)
    for threshold, name in reversed(CATEGORIES):
        cat[score >= threshold] = name
    cat[dpd > 90] = "متعثر"         # already defaulted: collections, not early warning
    return cat


# ------------------------------------------------------------------
# Challenger: logistic regression, backtested on the portfolio's history
# ------------------------------------------------------------------
FEATURES = ["dpd_current", "late_count_last3", "partial_count_last3", "drift_days_per_month",
            "payment_day_drift", "failed_collection_last3", "broken_ptp_90d",
            "unreachable_90d", "deferral_request_90d"]
HORIZON = pd.DateOffset(months=3)


def cohort(p, c, k, as_of: pd.Timestamp) -> pd.DataFrame:
    """Indicators on `as_of` + label: reached 90+ DPD within 3 months."""
    ind = build_indicators(p, c, k, as_of)
    ind = ind[(ind["dpd_current"] <= 90) & (ind["installments_due"] >= 3)].copy()
    later = (as_of + HORIZON).to_period("M").to_timestamp(how="end").normalize()
    dpd_later = dpd_at(p, later)
    ind["label_90plus_3m"] = ind["contract_id"].map(dpd_later).fillna(0).gt(90).astype(int)
    return ind


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def backtest(p, c, k) -> tuple[dict, object]:
    train_date, test_date = AS_OF - pd.DateOffset(months=4), AS_OF - pd.DateOffset(months=3)
    train_date = train_date.to_period("M").to_timestamp(how="end").normalize()
    test_date = test_date.to_period("M").to_timestamp(how="end").normalize()
    tr, te = cohort(p, c, k, train_date), cohort(p, c, k, test_date)

    model = make_model().fit(tr[FEATURES].astype(float), tr["label_90plus_3m"])
    ml_prob = model.predict_proba(te[FEATURES].astype(float))[:, 1]
    pts, _ = points_score(te)

    # compare at the same alert volume: flag as many customers as the points model calls "high"
    n_alerts = int((pts >= 60).sum())
    top_ml = pd.Series(ml_prob, index=te.index).rank(ascending=False, method="first") <= n_alerts
    y = te["label_90plus_3m"].astype(bool)

    def catch(mask):
        return round(100 * (mask & y).sum() / max(y.sum(), 1), 1)

    def precision(mask):
        return round(100 * (mask & y).sum() / max(mask.sum(), 1), 1)

    result = {
        "train": {"as_of": str(train_date.date()), "contracts": len(tr), "defaults_3m": int(tr["label_90plus_3m"].sum())},
        "test_out_of_time": {"as_of": str(test_date.date()), "contracts": len(te), "defaults_3m": int(y.sum())},
        "auc": {"points": round(roc_auc_score(y, pts), 3), "ml": round(roc_auc_score(y, ml_prob), 3)},
        "same_alert_volume": {
            "alerts": n_alerts,
            "points_catch_pct": catch(pts >= 60), "points_precision_pct": precision(pts >= 60),
            "ml_catch_pct": catch(top_ml), "ml_precision_pct": precision(top_ml),
        },
        "ml_weights": dict(zip(FEATURES, np.round(model[-1].coef_[0], 2).tolist())),
    }
    # final challenger: retrain on both historical cohorts
    both = pd.concat([tr, te])
    final = make_model().fit(both[FEATURES].astype(float), both["label_90plus_3m"])
    return result, final


# ------------------------------------------------------------------
# Hidden-truth check at AS_OF
# ------------------------------------------------------------------
def evaluate_hidden(scores: pd.DataFrame) -> dict:
    t = pd.read_csv("data/hidden/ground_truth.csv")[["contract_id", "segment"]]
    d = scores.merge(t, on="contract_id")
    d = d[d["category"] != "متعثر"]
    early = d["segment"] == "gradual_default"
    healthy = d["segment"].isin(["good", "chronic_late", "recovered"])
    n_high = int((d["category"] == "مرتفع").sum())
    top_ml = d["ml_prob_90plus_3m"].rank(ascending=False, method="first") <= n_high

    def stats(mask):
        return {"catch_early_defaulters_pct": round(100 * (mask & early).sum() / early.sum(), 1),
                "false_alarm_healthy_pct": round(100 * (mask & healthy).sum() / healthy.sum(), 1),
                "flagged": int(mask.sum())}

    return {
        "early_defaulters": int(early.sum()),
        "points_high": stats(d["category"] == "مرتفع"),
        "points_high_or_medium": stats(d["category"].isin(["مرتفع", "متوسط"])),
        "ml_top_same_volume": stats(top_ml),
        "category_by_segment": pd.crosstab(d["segment"], d["category"]).to_dict(orient="index"),
    }


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()

    p, c, k = load_clean()
    ind = pd.read_csv("data/features/indicators.csv")

    score, reasons = points_score(ind)
    bt, model = backtest(p, c, k)

    out = ind[["contract_id", "customer_id", "product", "dpd_current", "dpd_bucket", "stage_dpd"]].copy()
    out["score"] = score
    out["category"] = category(score, ind["dpd_current"])
    out["reasons"] = reasons
    out["ml_prob_90plus_3m"] = model.predict_proba(ind[FEATURES].astype(float))[:, 1].round(3)
    out["sicr_candidate"] = (out["stage_dpd"] == 1) & (out["category"] == "مرتفع")
    ml_high = out["ml_prob_90plus_3m"] >= 0.5
    out["models_disagree"] = (out["category"] != "متعثر") & (ml_high != (out["category"] == "مرتفع"))
    out = out.sort_values(["score", "ml_prob_90plus_3m"], ascending=False)

    OUT_SCORES.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_SCORES / "scores.csv", index=False, encoding="utf-8-sig")
    summary = {
        "as_of": str(AS_OF.date()),
        "categories": out["category"].value_counts().to_dict(),
        "sicr_candidates": int(out["sicr_candidate"].sum()),
        "models_disagree": int(out["models_disagree"].sum()),
        "backtest": bt,
    }
    if args.evaluate:
        summary["hidden_truth_check"] = evaluate_hidden(out)
    with open(OUT_REPORTS / "scoring_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("categories     :", summary["categories"])
    print("SICR candidates:", summary["sicr_candidates"], "| models disagree:", summary["models_disagree"])
    print("backtest       :", json.dumps({k: bt[k] for k in ("train", "test_out_of_time", "auc", "same_alert_volume")},
                                         ensure_ascii=False, indent=1))
    print("ml weights     :", bt["ml_weights"])
    if args.evaluate:
        h = summary["hidden_truth_check"]
        print("hidden check   :", {k: h[k] for k in ("early_defaulters", "points_high", "points_high_or_medium", "ml_top_same_volume")})
        print(pd.DataFrame(h["category_by_segment"]).T.fillna(0).astype(int))


if __name__ == "__main__":
    main()
