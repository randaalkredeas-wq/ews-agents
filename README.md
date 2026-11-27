# AI Early Warning System for Credit Default

A multi-agent system that monitors a personal-finance portfolio, flags customers showing early signs of default **before** they become delinquent, and recommends an action for a risk officer to approve.

> All data in this repository is **synthetic**. No real customer data is used.

## Pipeline

```
Synthetic data -> 1. Data Agent -> 2. Analysis Agent -> 3. Scoring Agent -> 4. Reporting Agent -> 5. Human approval
```

| Step | Role |
| --- | --- |
| Data Agent | Cleans the data and reports data-quality issues |
| Analysis Agent | Computes payment-behavior indicators (DPD, repeated delays, partial payments, payment-day drift, IFRS 9 stage) |
| Scoring Agent | Gives each customer a 0–100 risk score (rules + ML) |
| Reporting Agent | Writes an executive summary and proposes an action per high-risk customer |
| Risk officer | Approves or rejects every action; nothing is executed automatically |

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env                  # add your AI provider API key (and DATABASE_URL for Supabase)
python generate_data.py               # synthetic portfolio (skip if using Supabase)
python run_pipeline.py --evaluate     # agents 1-4, stops before any action
python -m agents.approval export      # then review in Excel and import
```

Without an API key every agent still runs: the AI parts fall back to template reports and rule-based actions.

## Headline results

| Question | Answer |
| --- | --- |
| Data errors caught by the Data Agent | 53 of 53, no false alarms |
| Best early-warning indicator | Payment-day drift: catches 100% of future defaulters, 0.3% false alarms |
| Days past due alone | Misses 41% of future defaulters (they still look current) |
| High-risk category vs hidden truth | Catches 82% of future defaulters with 0% false alarms; high + medium catch 100% |
| Backtest, out-of-time (AUC) | Points 0.927, ML 0.935 |
| Same number of alerts | ML catches 79% of 3-month defaults vs 61% for points |
| High-risk customers still in IFRS 9 Stage 1 | 80 flagged as SICR candidates |

## Week 1: Synthetic portfolio

```bash
pip install -r requirements.txt
python generate_data.py
```

### Two ways to get the data

| Option | How | Where the data lands |
| --- | --- | --- |
| Database (main) | Run `sql/01_schema.sql`, then `select ews.generate_data();` in Supabase | Schema `ews` (agents' data) and `ews_hidden` (evaluation only) |
| Local files | `python generate_data.py` | `data/raw/` and `data/hidden/` as CSV |

Both use the same logic. Their random draws differ, so counts differ slightly (e.g. 71,552 vs 70,837 payments). The database is the source of truth for the agents.

### Files

| File | Rows | Content |
| --- | --- | --- |
| `data/raw/customers.csv` | 5,000 | Origination data: age, city, sector, income and DBR at origination |
| `data/raw/contracts.csv` | 5,000 | Product (Tawarruq / Murabaha), amount, tenor, flat profit rate, installment |
| `data/raw/payments.csv` | ~70,800 | One row per due installment: due date, paid date, amount paid, collection attempt |
| `data/raw/collections.csv` | ~10,700 | Collection contacts: reached or not, promise to pay, kept or broken, deferral requests |
| `data/hidden/ground_truth.csv` | 5,000 | True behavior segment and default flag. **Never shown to the agents**, used only to evaluate them |
| `data/hidden/injected_quality_issues.json` | - | Errors planted on purpose for the Data Agent to find |

### Behavior segments (hidden)

| Segment | Share | Behavior |
| --- | --- | --- |
| good | 80% | Pays on time |
| chronic_late | 5% | Always 5–20 days late, always pays in full |
| recovered | 7% | One 3-month stress episode, then back to normal |
| gradual_default | 6% | Payment day slips, partial payments, broken promises, then stops paying |
| sudden_default | 2% | Pays normally, then stops with no warning |

The system's goal is to catch **gradual_default** customers while they still look current, and to not confuse them with **chronic_late** or **recovered** customers.

### Design choice: behavior-only monitoring

Indicators use only data a lender records after disbursement: payments and collections. Income, DBR and employment are known only at origination and are used for segmentation, not monitoring.

## Agent 1: Data Agent

Checks the raw data, cleans what is safe to clean, and quarantines what it cannot trust instead of guessing a fix. The AI model then writes a data-quality report for the risk officer.

```bash
cp .env.example .env          # add your keys
python -m agents.data_agent --evaluate                     # from local CSV
python -m agents.data_agent --source supabase --evaluate   # from Supabase
```

| Step | Done by | Why |
| --- | --- | --- |
| 18 quality checks | Python | Exact and auditable |
| Cleaning: drop exact duplicates, fill missing city | Python | Safe, rule-based fixes |
| Quarantine: negative amounts, impossible dates | Python | Never guess a correction on financial data |
| Data-quality report in Arabic | AI model | Explains impact on default analysis and what the data owner should fix |

Outputs: `data/clean/`, `data/quarantine/`, `reports/data_quality_report.md`, `reports/data_agent_evaluation.json`.

### Result against the planted errors

| Planted error | Planted | Found | False alarms |
| --- | --- | --- | --- |
| Missing city | 25 | 25 | 0 |
| Negative amount | 8 | 8 | 0 |
| Duplicated rows | 15 | 15 | 0 |
| Impossible payment date | 5 | 5 | 0 |

The first version found only 4 of the 5 date errors: one payment was dated after the contract start but 13 months before its due date. Evaluating against planted errors exposed the gap, and a new rule (paid more than 31 days before due) closed it.

## Agent 2: Analysis Agent

Computes early-warning indicators for every contract from post-disbursement data only, assigns the IFRS 9 stage from the DPD backstops, and builds the portfolio roll-rate matrix. The AI model writes the portfolio analysis.

```bash
python -m agents.analysis_agent --evaluate
```

| Indicator | Definition |
| --- | --- |
| Days past due | Days since the oldest unpaid installment |
| Repeated lateness | Paid more than 5 days late in 2 of the last 3 installments |
| Partial payment | Paid below the installment in the last 3 |
| Payment-day drift | Lateness growing by 3+ days a month over the last 4 installments, now 5+ days |
| Failed collection | Failed collection attempt in the last 3 installments |
| Broken promise to pay | In the last 90 days |
| Unreachable | Collection call not answered in the last 90 days |
| Deferral request | Deferral or restructuring requested in the last 90 days |

IFRS 9 stage from DPD backstops: more than 30 days → Stage 2, more than 90 → Stage 3. Delinquency buckets are counted in monthly cycles (30+ / 60+ / 90+) so month length does not distort them.

### Which indicators actually warn early?

Tested against the hidden segments: 148 customers who are on their way to default but are not yet 90+ days past due, and 4,610 healthy customers.

| Indicator | Catches future defaulters | False alarms on healthy customers |
| --- | --- | --- |
| Payment-day drift | 100% | 0.3% |
| Failed collection | 98.6% | 3.6% |
| Unreachable | 97.3% | 3.1% |
| Partial payment | 91.9% | 2.0% |
| Repeated lateness | 100% | 6.5% |
| Broken promise to pay | 68.9% | 4.2% |
| Days past due > 0 | 58.8% | 0% |
| Deferral request | 57.4% | 0.8% |

Days past due, the indicator most lenders watch, catches only 59% of future defaulters because 41% of them still look current. Payment-day drift catches all of them with almost no false alarms. Synthetic data is cleaner than reality, so real-world numbers will be lower; the ranking is the point.

## Agent 3: Scoring Agent

Champion / challenger set-up:

| | Champion: points | Challenger: ML |
| --- | --- | --- |
| Method | Each indicator adds fixed points (0–100) | Logistic regression, probability of 90+ DPD within 3 months |
| Decides the official category | Yes | No, shown as a second opinion |
| Explainable | Every point traces to one indicator | Weights can look counter-intuitive (correlated indicators) |
| Trained on | Expert judgment | The portfolio's own history (backtest) |

Categories: 0–29 low, 30–59 medium, 60+ high; more than 90 DPD = defaulted (handled by collections). A high-risk customer still in Stage 1 is flagged as a SICR candidate. When the two models disagree, the case is flagged for a second look.

**Backtest.** Indicators were recomputed as they looked on 2026-06-30 (training) and 2026-07-31 (out-of-time test), and the label is whether the contract reached 90+ DPD within the next 3 months. The test period is never seen during training.

Why the points model stays champion even though ML catches more: a credit decision must be explainable to the customer, the auditor and the regulator. The ML model is kept as a challenger and a candidate for promotion once validated on real data.

## Agent 4: Reporting Agent

1. Proposes an action for every high- and medium-risk customer from a fixed list: proactive contact, restructuring review, or monthly follow-up. Rules decide first.
2. The AI model reviews the 20 most important early cases and may change the action, but only within the allowed list and with a rationale. Any answer outside the rules is discarded (`tests/test_ai_guardrails.py`).
3. Writes the executive report (`reports/executive_report.md`).
4. Every recommendation is saved as pending approval.

## Step 5: Human approval

```bash
python -m agents.approval export                          # creates data/decisions/for_review.csv
# fill: decision (اعتماد / رفض / تعديل), final_action, reason
python -m agents.approval import --name "Approver Name"
```

- The approver's name is mandatory.
- A reason is mandatory for a rejection or a change. The database enforces this too.
- A recommendation can be decided only once.
- Every decision goes to `data/decisions/decision_log.csv` and to `ews.decision_log` in Supabase.

## Governance

- Synthetic data only
- Human-in-the-loop: the AI recommends, a person decides
- Every recommendation cites the indicator behind it
- API keys live in `.env` (git-ignored)
