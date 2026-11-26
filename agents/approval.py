"""
Step 5 - Human approval (risk officer)
--------------------------------------
Nothing the agents recommend is executed until a person approves it.
Every decision is logged with who decided, when, and why.

Two ways to review:

  1. In Excel (easiest)
     python -m agents.approval export
        -> creates data/decisions/for_review.csv
     Open it in Excel, fill the columns:
        decision      : اعتماد / رفض / تعديل
        final_action  : only when decision = تعديل (one of the allowed actions)
        reason        : required for رفض and تعديل
     Save it, then:
     python -m agents.approval import --name "Randa Alkridees"

  2. In the terminal, one case at a time
     python -m agents.approval review --name "Randa Alkridees"

Decisions go to data/decisions/decision_log.csv, and to Supabase (ews.decision_log)
when DATABASE_URL is set.
"""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from agents.common import load_env
from agents.reporting_agent import ACTIONS, PENDING

DEC = Path("data/decisions")
RECS = DEC / "recommendations.csv"
REVIEW = DEC / "for_review.csv"
LOG = DEC / "decision_log.csv"

DECISIONS = {"اعتماد": "معتمد", "رفض": "مرفوض", "تعديل": "معدّل"}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(entries: list[dict]):
    if not entries:
        return
    df = pd.DataFrame(entries)
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False, encoding="utf-8-sig")
    if os.getenv("DATABASE_URL"):
        import psycopg
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
            cur.executemany(
                """insert into ews.decision_log (decided_at, approver, rec_id, contract_id,
                   recommended_action, decision, final_action, reason)
                   values (%(decided_at)s, %(approver)s, %(rec_id)s, %(contract_id)s,
                   %(recommended_action)s, %(decision)s, %(final_action)s, %(reason)s)""", entries)


def _validate(decision: str, final_action: str, reason: str, recommended: str):
    if decision not in DECISIONS:
        return None, f"القرار لازم يكون واحد من: {', '.join(DECISIONS)}"
    if decision in ("رفض", "تعديل") and not reason:
        return None, "السبب مطلوب عند الرفض أو التعديل"
    if decision == "تعديل":
        if final_action not in ACTIONS:
            return None, f"الإجراء البديل لازم يكون واحد من: {', '.join(ACTIONS)}"
        return final_action, None
    return (recommended if decision == "اعتماد" else ""), None


def _apply(recs: pd.DataFrame, rec_id: str, decision: str, final_action: str, reason: str, name: str):
    i = recs.index[recs["rec_id"] == rec_id][0]
    recs.at[i, "status"] = DECISIONS[decision]
    return {
        "decided_at": _now(), "approver": name, "rec_id": rec_id,
        "contract_id": recs.at[i, "contract_id"], "recommended_action": recs.at[i, "recommended_action"],
        "decision": DECISIONS[decision], "final_action": final_action, "reason": reason,
    }


# ------------------------------------------------------------------
def export():
    recs = pd.read_csv(RECS)
    pending = recs[recs["status"] == PENDING].copy()
    pending["decision"] = ""
    pending["final_action"] = ""
    pending["reason"] = ""
    pending.to_csv(REVIEW, index=False, encoding="utf-8-sig")
    print(f"{len(pending)} recommendations exported to {REVIEW}")
    print("Allowed decisions:", " / ".join(DECISIONS), "| allowed actions:", " / ".join(ACTIONS))


def import_reviewed(name: str):
    recs = pd.read_csv(RECS)
    rev = pd.read_csv(REVIEW, dtype=str).fillna("")
    entries, errors, skipped = [], [], 0
    for r in rev.itertuples():
        decision = r.decision.strip()
        if not decision:
            skipped += 1
            continue
        status = recs.loc[recs["rec_id"] == r.rec_id, "status"]
        if status.empty or status.iloc[0] != PENDING:
            errors.append(f"{r.rec_id}: غير موجود أو تم البت فيه مسبقًا")
            continue
        final, err = _validate(decision, r.final_action.strip(), r.reason.strip(), r.recommended_action)
        if err:
            errors.append(f"{r.rec_id}: {err}")
            continue
        entries.append(_apply(recs, r.rec_id, decision, final, r.reason.strip(), name))

    _log(entries)
    recs.to_csv(RECS, index=False, encoding="utf-8-sig")
    print(f"recorded: {len(entries)} | left pending: {skipped} | errors: {len(errors)}")
    for e in errors:
        print("  -", e)


def review(name: str):
    recs = pd.read_csv(RECS)
    pending = recs[recs["status"] == PENDING]
    print(f"{len(pending)} pending. Answer: a = اعتماد, r = رفض, m = تعديل, s = تخطي, q = خروج\n")
    entries = []
    for r in pending.itertuples():
        print(f"[{r.rec_id}] {r.category} | الدرجة {r.score} | التأخير {r.dpd_current} يوم | "
              f"احتمال التعثر {r.ml_prob_90plus_3m:.0%}")
        print(f"  الإجراء المقترح: {r.recommended_action}")
        print(f"  السبب: {r.rationale}")
        ans = input("  القرار: ").strip().lower()
        if ans == "q":
            break
        if ans not in ("a", "r", "m"):
            continue
        decision = {"a": "اعتماد", "r": "رفض", "m": "تعديل"}[ans]
        final_action = ""
        if decision == "تعديل":
            for n, a in enumerate(ACTIONS, 1):
                print(f"    {n}. {a}")
            pick = input("  الإجراء البديل (رقم): ").strip()
            final_action = ACTIONS[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(ACTIONS) else ""
        reason = input("  السبب (مطلوب للرفض والتعديل): ").strip() if decision != "اعتماد" else ""
        final, err = _validate(decision, final_action, reason, r.recommended_action)
        if err:
            print("  !", err, "- لم يُسجّل")
            continue
        entries.append(_apply(recs, r.rec_id, decision, final, reason, name))
        print("  ✓ سُجّل\n")
    _log(entries)
    recs.to_csv(RECS, index=False, encoding="utf-8-sig")
    print(f"recorded {len(entries)} decisions")


def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["export", "import", "review"])
    ap.add_argument("--name", help="approver name (required for import and review)")
    args = ap.parse_args()
    if args.command != "export" and not args.name:
        ap.error("--name is required: every decision must record who approved it")
    {"export": lambda: export(), "import": lambda: import_reviewed(args.name),
     "review": lambda: review(args.name)}[args.command]()


if __name__ == "__main__":
    main()
