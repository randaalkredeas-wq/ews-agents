"""
generate_data.py
----------------
Generates a SYNTHETIC personal-finance portfolio for the
AI Early Warning System project. No real customer data is used.

Outputs (data/raw/):
  customers.csv    - one row per customer (origination data only)
  contracts.csv    - one financing contract per customer
  payments.csv     - one row per due installment up to the as-of date
  collections.csv  - collection contacts made on late installments
Outputs (data/hidden/)  -> NOT given to the agents, used only for evaluation:
  ground_truth.csv           - each customer's true behavior segment + default flag
  injected_quality_issues.json - data errors planted on purpose for the Data Agent

Run:  python generate_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 1. Settings
# ------------------------------------------------------------------
SEED = 42
N_CUSTOMERS = 5_000
AS_OF = pd.Timestamp("2026-10-31")        # the "today" of the portfolio
START_MIN = pd.Timestamp("2024-11-01")     # earliest contract start
START_MAX = pd.Timestamp("2026-04-01")     # latest start -> at least ~6 installments

OUT_RAW = Path("data/raw")
OUT_HIDDEN = Path("data/hidden")

rng = np.random.default_rng(SEED)

# Behavior segments (hidden). Shares add up to 1.
#   good           : pays on time
#   chronic_late   : always a bit late but always pays in full
#   recovered      : one stress episode, then back to normal
#   gradual_default: early warning signs build up, then default  <- what we want to catch early
#   sudden_default : pays fine, then stops with no warning
SEGMENTS = {
    "good": 0.80,
    "chronic_late": 0.05,
    "recovered": 0.07,
    "gradual_default": 0.06,
    "sudden_default": 0.02,
}

CITIES = ["الرياض", "جدة", "الدمام", "مكة المكرمة", "المدينة المنورة", "أبها", "بريدة", "تبوك"]
CITY_W = [0.32, 0.22, 0.12, 0.09, 0.08, 0.06, 0.06, 0.05]
SECTORS = ["حكومي", "خاص", "عسكري"]
SECTOR_W = [0.55, 0.38, 0.07]


# ------------------------------------------------------------------
# 2. Customers (data known at origination only)
# ------------------------------------------------------------------
def make_customers(n: int) -> pd.DataFrame:
    sector = rng.choice(SECTORS, size=n, p=SECTOR_W)
    base_income = np.where(sector == "خاص", 9_000, 12_000)
    income = (base_income * rng.lognormal(0, 0.35, n)).round(-2).clip(4_000, 60_000)

    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "age": rng.integers(22, 59, n),
        "city": rng.choice(CITIES, size=n, p=CITY_W),
        "sector": sector,
        "monthly_income_at_origination": income,
        "dbr_at_origination": rng.uniform(0.10, 0.33, n).round(3),
    })


# ------------------------------------------------------------------
# 3. Contracts (flat-rate personal finance, one per customer)
# ------------------------------------------------------------------
def make_contracts(customers: pd.DataFrame) -> pd.DataFrame:
    n = len(customers)
    tenor = rng.choice([12, 18, 24, 36], size=n, p=[0.15, 0.20, 0.35, 0.30])
    # financing amount scales with income (roughly 2x to 5x monthly income)
    principal = (customers["monthly_income_at_origination"].to_numpy()
                 * rng.uniform(2, 5, n)).round(-3).clip(5_000, 150_000)
    annual_rate = rng.uniform(0.08, 0.16, n).round(4)          # flat annual profit rate
    total_payable = principal * (1 + annual_rate * tenor / 12)
    installment = (total_payable / tenor).round(2)

    days_range = (START_MAX - START_MIN).days
    start = START_MIN + pd.to_timedelta(rng.integers(0, days_range, n), unit="D")
    start = start.to_period("M").to_timestamp()  # first day of the month

    return pd.DataFrame({
        "contract_id": [f"K{i:05d}" for i in range(1, n + 1)],
        "customer_id": customers["customer_id"],
        "product": rng.choice(["تورق", "مرابحة"], size=n, p=[0.7, 0.3]),
        "principal": principal,
        "annual_profit_rate": annual_rate,
        "tenor_months": tenor,
        "installment_amount": installment,
        "start_date": start,
    })


# ------------------------------------------------------------------
# 4. Payment behavior per segment
#    For each installment we decide: days late, amount paid, collection success
# ------------------------------------------------------------------
def installment_behavior(segment: str, k: int, n_due: int, trigger: int):
    """
    k       : installment index (0-based)
    n_due   : number of installments due up to AS_OF
    trigger : installment index where stress starts (for stressed segments)
    returns (days_late or None if unpaid, paid_fraction, collection_failed)
    """
    if segment == "good":
        late = int(rng.choice([0, 0, 0, 0, 0, 0, 1, 2, 3, 5]))
        return late, 1.0, False

    if segment == "chronic_late":
        return int(rng.integers(5, 21)), 1.0, bool(rng.random() < 0.15)

    if segment == "recovered":
        if trigger <= k < trigger + 3:                     # 3-month stress episode
            late = int(rng.integers(8, 46))                  # some cross a month-end, then cure
            frac = float(rng.choice([1.0, 0.5, 0.7]))
            return late, frac, bool(rng.random() < 0.5)
        return int(rng.choice([0, 0, 0, 1, 2])), 1.0, False

    if segment == "gradual_default":
        if k < trigger:
            return int(rng.choice([0, 0, 0, 1, 2])), 1.0, False
        step = k - trigger                                   # months since stress began
        if step < 4:                                         # warning phase: day slips, partial pays
            late = 3 + step * 6 + int(rng.integers(0, 4))   # ~3, 9, 15, 21 days
            frac = 1.0 if step < 1 else float(rng.choice([0.5, 0.6, 0.8, 1.0]))
            return late, frac, bool(rng.random() < 0.3 + 0.15 * step)
        return None, 0.0, True                               # stops paying

    if segment == "sudden_default":
        if k < trigger:
            return int(rng.choice([0, 0, 0, 1])), 1.0, False
        return None, 0.0, True

    raise ValueError(segment)


def make_payments_and_collections(contracts: pd.DataFrame, segments: np.ndarray):
    pay_rows, col_rows, truth_rows = [], [], []
    pid = cid = 0

    for (_, c), seg in zip(contracts.iterrows(), segments):
        due_dates = pd.date_range(c.start_date + pd.DateOffset(months=1),
                                  periods=c.tenor_months, freq="MS")
        due_dates = due_dates[due_dates <= AS_OF]
        n_due = len(due_dates)
        if n_due == 0:
            continue

        # stressed segments: stress begins somewhere in the second half of history,
        # leaving enough months before AS_OF for the pattern to show
        trigger = 10_000
        if seg in ("gradual_default", "sudden_default", "recovered"):
            lo = max(1, n_due // 3)
            hi = max(lo + 1, n_due - (2 if seg == "sudden_default" else 3))
            trigger = int(rng.integers(lo, hi))

        for k, due in enumerate(due_dates):
            late, frac, failed = installment_behavior(seg, k, n_due, trigger)
            paid_date = None if late is None else due + pd.Timedelta(days=late)
            if paid_date is not None and paid_date > AS_OF:   # not paid yet as of today
                paid_date, frac = None, 0.0

            pid += 1
            pay_rows.append({
                "payment_id": f"P{pid:07d}",
                "contract_id": c.contract_id,
                "installment_no": k + 1,
                "due_date": due,
                "paid_date": paid_date,
                "amount_due": c.installment_amount,
                "amount_paid": round(c.installment_amount * frac, 2),
                "collection_attempt": "فشل" if failed else "نجح",
            })

            # collections contact when the installment is late > 5 days or unpaid
            days_overdue = (late if late is not None else (AS_OF - due).days)
            if days_overdue > 5:
                n_contacts = 1 if days_overdue < 15 else 2
                for j in range(n_contacts):
                    contact_date = due + pd.Timedelta(days=6 + j * 10)
                    if contact_date > AS_OF:
                        break
                    stressed_now = seg in ("gradual_default", "sudden_default") and k >= trigger
                    reached = rng.random() > (0.55 if stressed_now else 0.15)
                    ptp = reached and rng.random() < 0.6
                    ptp_date = contact_date + pd.Timedelta(days=int(rng.integers(3, 10))) if ptp else None
                    if ptp:
                        kept = paid_date is not None and paid_date <= ptp_date
                    else:
                        kept = None
                    request = "لا يوجد"
                    if reached and seg in ("gradual_default", "recovered") and k >= trigger and rng.random() < 0.25:
                        request = rng.choice(["تأجيل", "إعادة جدولة"])
                    cid += 1
                    col_rows.append({
                        "contact_id": f"T{cid:07d}",
                        "contract_id": c.contract_id,
                        "installment_no": k + 1,
                        "contact_date": contact_date,
                        "outcome": "تم الرد" if reached else "لم يرد",
                        "promise_to_pay": bool(ptp),
                        "ptp_date": ptp_date,
                        "ptp_kept": kept,
                        "customer_request": request,
                    })

        truth_rows.append({
            "customer_id": c.customer_id,
            "contract_id": c.contract_id,
            "segment": seg,
            "stress_start_installment": (trigger + 1) if trigger < 10_000 else None,
        })

    payments = pd.DataFrame(pay_rows)
    collections = pd.DataFrame(col_rows)
    truth = pd.DataFrame(truth_rows)
    return payments, collections, truth


# ------------------------------------------------------------------
# 5. Current DPD + default flag (for ground truth only)
# ------------------------------------------------------------------
def add_default_flag(truth: pd.DataFrame, payments: pd.DataFrame) -> pd.DataFrame:
    unpaid = payments[payments["paid_date"].isna()]
    oldest_unpaid = unpaid.groupby("contract_id")["due_date"].min()
    dpd = (AS_OF - oldest_unpaid).dt.days
    truth = truth.merge(dpd.rename("dpd_as_of").reset_index(), on="contract_id", how="left")
    truth["dpd_as_of"] = truth["dpd_as_of"].fillna(0).astype(int)
    truth["default_90plus"] = truth["dpd_as_of"] >= 90
    return truth


# ------------------------------------------------------------------
# 6. Plant data-quality issues for the Data Agent to find
# ------------------------------------------------------------------
def inject_quality_issues(customers, payments):
    log = {}

    idx = rng.choice(customers.index, 25, replace=False)
    customers.loc[idx, "city"] = None
    log["customers_missing_city"] = customers.loc[idx, "customer_id"].tolist()

    paid = payments[payments["amount_paid"] > 0].index
    idx = rng.choice(paid, 8, replace=False)
    payments.loc[idx, "amount_paid"] *= -1
    log["payments_negative_amount"] = payments.loc[idx, "payment_id"].tolist()

    dup = payments.sample(15, random_state=SEED)
    payments = pd.concat([payments, dup], ignore_index=True)
    log["payments_duplicated_rows"] = dup["payment_id"].tolist()

    idx = rng.choice(paid, 5, replace=False)
    payments.loc[idx, "paid_date"] = payments.loc[idx, "due_date"] - pd.Timedelta(days=400)
    log["payments_paid_date_before_contract"] = payments.loc[idx, "payment_id"].tolist()

    return customers, payments, log


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    OUT_HIDDEN.mkdir(parents=True, exist_ok=True)

    customers = make_customers(N_CUSTOMERS)
    contracts = make_contracts(customers)
    segments = rng.choice(list(SEGMENTS), size=N_CUSTOMERS, p=list(SEGMENTS.values()))

    payments, collections, truth = make_payments_and_collections(contracts, segments)
    truth = add_default_flag(truth, payments)
    customers, payments, issues = inject_quality_issues(customers, payments)

    customers.to_csv(OUT_RAW / "customers.csv", index=False, encoding="utf-8-sig")
    contracts.to_csv(OUT_RAW / "contracts.csv", index=False, encoding="utf-8-sig")
    payments.to_csv(OUT_RAW / "payments.csv", index=False, encoding="utf-8-sig")
    collections.to_csv(OUT_RAW / "collections.csv", index=False, encoding="utf-8-sig")
    truth.to_csv(OUT_HIDDEN / "ground_truth.csv", index=False, encoding="utf-8-sig")
    with open(OUT_HIDDEN / "injected_quality_issues.json", "w", encoding="utf-8") as f:
        json.dump(issues, f, ensure_ascii=False, indent=2)

    print(f"customers   : {len(customers):,}")
    print(f"contracts   : {len(contracts):,}")
    print(f"payments    : {len(payments):,}")
    print(f"collections : {len(collections):,}")
    print(f"default 90+ : {truth['default_90plus'].mean():.1%}")
    print("segments    :", truth["segment"].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
