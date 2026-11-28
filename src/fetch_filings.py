"""Pull NVIDIA's recent SEC filings (8-K by default) from EDGAR into data/filings.csv.

SEC requires a descriptive User-Agent with contact info. Set it with:
    export SEC_USER_AGENT="Your Name your.email@example.com"

Usage:
    python src/fetch_filings.py --forms 8-K --since 2026-10-01
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
NVIDIA_CIK = "0001045810"


def fetch_filings(cik: str, forms: list[str], since: str) -> pd.DataFrame:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("Set SEC_USER_AGENT to 'Your Name your.email@example.com' (SEC requirement).")
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers={"User-Agent": ua}, timeout=30)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]

    df = pd.DataFrame({
        "filing_date": recent["filingDate"],
        "form": recent["form"],
        "accession": recent["accessionNumber"],
        "primary_doc": recent["primaryDocument"],
        "description": recent["primaryDocDescription"],
        "items": recent.get("items", [""] * len(recent["form"])),
    })
    df = df[df["form"].isin(forms) & (df["filing_date"] >= since)].copy()
    cik_int = int(cik)
    df["url"] = [
        f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{doc}"
        for acc, doc in zip(df["accession"], df["primary_doc"])
    ]
    return df.sort_values("filing_date").reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cik", default=NVIDIA_CIK)
    p.add_argument("--forms", nargs="+", default=["8-K"])
    p.add_argument("--since", default="2026-01-01")
    p.add_argument("--out", default=str(ROOT / "data" / "filings.csv"))
    args = p.parse_args()

    df = fetch_filings(args.cik, args.forms, args.since)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} filings to {args.out}")


if __name__ == "__main__":
    main()
