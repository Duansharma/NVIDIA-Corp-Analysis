"""Pull NVIDIA's recent SEC filings (8-K by default) from EDGAR into data/filings.csv.

SEC requires a descriptive User-Agent with contact info. Set it with:
    export SEC_USER_AGENT="Your Name your.email@example.com"

Usage:
    python src/fetch_filings.py --forms 8-K --since 2026-10-01
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
NVIDIA_CIK = "0001045810"


# Plain English names for 8-K item numbers (SEC Form 8-K instructions)
ITEM_NAMES = {
    "1.01": "Material agreement", "1.02": "Agreement ended", "1.05": "Cybersecurity incident",
    "2.01": "Acquisition or sale of assets", "2.02": "Earnings results", "2.03": "New debt or obligation",
    "2.05": "Restructuring costs", "2.06": "Impairment", "3.01": "Listing notice",
    "3.02": "Unregistered share sale", "4.01": "Auditor change", "4.02": "Restatement",
    "5.01": "Change in control", "5.02": "Executive or director change", "5.03": "Bylaw or charter change",
    "5.07": "Shareholder vote results", "7.01": "Reg FD disclosure", "8.01": "Other event",
}
# Item 9.01 is just "exhibits attached", so it is left out of labels
SKIP_ITEMS = {"9.01"}
MARKET_CLOSE = "16:00:00"


def describe_items(items: str) -> str:
    codes = [c.strip() for c in str(items or "").split(",") if c.strip() and c.strip() not in SKIP_ITEMS]
    return "; ".join(ITEM_NAMES.get(c, f"Item {c}") for c in codes)


def _column(recent: dict, key: str, n: int, default=""):
    values = recent.get(key)
    return values if isinstance(values, list) and len(values) == n else [default] * n


def get_submissions(cik: str, user_agent: str, attempts: int = 3) -> dict:
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    for i in range(attempts):
        resp = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
        if resp.status_code in (429, 500, 502, 503, 504) and i < attempts - 1:
            time.sleep(2 * (i + 1))  # SEC asks for at most 10 requests a second
            continue
        resp.raise_for_status()
        return resp.json()
    raise SystemExit("SEC EDGAR did not respond")


def parse_filings(data: dict, cik: str, forms: list[str], since: str) -> pd.DataFrame:
    recent = data.get("filings", {}).get("recent", {})
    n = len(recent.get("form", []))
    df = pd.DataFrame({
        "filing_date": _column(recent, "filingDate", n),
        "form": _column(recent, "form", n),
        "accession": _column(recent, "accessionNumber", n),
        "primary_doc": _column(recent, "primaryDocument", n),
        "description": _column(recent, "primaryDocDescription", n),
        "items": _column(recent, "items", n),
        # EDGAR acceptance time in UTC, e.g. 2026-11-17T21:20:51.000Z (4:20 PM Eastern)
        "accepted": _column(recent, "acceptanceDateTime", n),
    })
    df = df[df["form"].isin(forms) & (df["filing_date"] >= since)].copy()
    accepted_et = pd.to_datetime(df["accepted"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    df["accepted_time_et"] = accepted_et.dt.strftime("%H:%M:%S")
    df["after_close"] = df["accepted_time_et"].fillna("") >= MARKET_CLOSE
    df["item_names"] = df["items"].map(describe_items)
    cik_int = int(cik)
    df["url"] = [
        f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{doc}"
        for acc, doc in zip(df["accession"], df["primary_doc"])
    ]
    cols = ["filing_date", "accepted_time_et", "after_close", "form", "items", "item_names",
            "description", "accession", "url"]
    return df[cols].sort_values("filing_date").reset_index(drop=True)


def fetch_filings(cik: str, forms: list[str], since: str) -> pd.DataFrame:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("Set SEC_USER_AGENT to 'Your Name your.email@example.com' (SEC requirement).")
    return parse_filings(get_submissions(cik, ua), cik, forms, since)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cik", default=NVIDIA_CIK)
    p.add_argument("--forms", nargs="+", default=["8-K"])
    p.add_argument("--since", default="2026-01-01")
    p.add_argument("--out", default=str(ROOT / "data" / "filings.csv"))
    args = p.parse_args()

    df = fetch_filings(args.cik, args.forms, args.since)
    import warehouse
    rows = df.copy()
    rows["filing_date"] = pd.to_datetime(rows["filing_date"]).dt.date
    warehouse.upsert("filings", rows)
    full = warehouse.read("filings").sort_values("filing_date")
    full[list(df.columns)].to_csv(args.out, index=False)  # CSV view of the warehouse table
    print(f"Saved {len(df)} filings to {args.out}")


if __name__ == "__main__":
    main()
