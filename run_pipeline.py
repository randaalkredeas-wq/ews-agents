"""
Runs the whole flow: Data Agent -> Analysis Agent -> Scoring Agent -> Reporting Agent.
Stops before any action is taken: the risk officer approves next.

    python run_pipeline.py                     # local CSV data
    python run_pipeline.py --source supabase   # Supabase data (needs DATABASE_URL in .env)
    python run_pipeline.py --evaluate          # also score each agent against the hidden truth
"""

import argparse
import subprocess
import sys

STEPS = [
    ("1. Data Agent", "agents.data_agent", True),
    ("2. Analysis Agent", "agents.analysis_agent", False),
    ("3. Scoring Agent", "agents.scoring_agent", False),
    ("4. Reporting Agent", "agents.reporting_agent", False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["csv", "supabase"], default="csv")
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()

    for title, module, takes_source in STEPS:
        print(f"\n===== {title} =====")
        cmd = [sys.executable, "-m", module]
        if takes_source:
            cmd += ["--source", args.source]
        if args.evaluate and module != "agents.reporting_agent":
            cmd.append("--evaluate")
        if subprocess.run(cmd).returncode != 0:
            sys.exit(f"{title} failed - pipeline stopped")

    print("\n===== 5. Human approval =====")
    print("Read reports/executive_report.md, then:")
    print("  python -m agents.approval export")
    print('  (fill data/decisions/for_review.csv in Excel)')
    print('  python -m agents.approval import --name "Your Name"')


if __name__ == "__main__":
    main()
