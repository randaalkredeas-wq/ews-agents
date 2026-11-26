"""Shared helpers: load the portfolio from local CSV files or from Supabase."""

import os
from pathlib import Path

import pandas as pd

TABLES = ["customers", "contracts", "payments", "collections"]
DATE_COLS = {
    "contracts": ["start_date"],
    "payments": ["due_date", "paid_date"],
    "collections": ["contact_date", "ptp_date"],
}
AS_OF = pd.Timestamp("2026-10-31")


def _parse_dates(name: str, df: pd.DataFrame) -> pd.DataFrame:
    for col in DATE_COLS.get(name, []):
        df[col] = pd.to_datetime(df[col])
    return df


def load_from_csv(folder: str = "data/raw") -> dict[str, pd.DataFrame]:
    return {t: _parse_dates(t, pd.read_csv(Path(folder) / f"{t}.csv")) for t in TABLES}


def load_from_supabase(schema: str = "ews") -> dict[str, pd.DataFrame]:
    """Needs DATABASE_URL in .env (Supabase -> Connect -> Session pooler URI)."""
    import psycopg

    url = os.environ["DATABASE_URL"]
    data = {}
    with psycopg.connect(url) as conn:
        for t in TABLES:
            with conn.cursor() as cur:
                cur.execute(f"select * from {schema}.{t}")
                cols = [d.name for d in cur.description]
                data[t] = _parse_dates(t, pd.DataFrame(cur.fetchall(), columns=cols))
    # the database adds a technical row id to payments; drop it so both sources match
    data["payments"] = data["payments"].drop(columns=["row_id"], errors="ignore")
    for t, df in data.items():  # numeric columns arrive as Decimal
        for col in df.columns:
            if df[col].dtype == object and len(df) and type(df[col].dropna().iloc[0]).__name__ == "Decimal":
                df[col] = df[col].astype(float)
    return data


def load_hidden_issues(source: str):
    """Planted errors, used only to evaluate the agent."""
    if source == "csv":
        import json
        with open("data/hidden/injected_quality_issues.json", encoding="utf-8") as f:
            return json.load(f)
    import psycopg
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.execute("select issue, record_id from ews_hidden.injected_quality_issues")
        out: dict[str, list] = {}
        for issue, rid in cur.fetchall():
            out.setdefault(issue, []).append(rid)
        return out


def call_claude(system: str, user: str, max_tokens: int = 16000) -> str | None:
    """Returns Claude's reply, or None when no API key is configured (agents then use their fallback)."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
