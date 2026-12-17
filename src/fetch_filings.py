"""Pull a company's recent SEC filings (8-K by default) from EDGAR into the warehouse and its
filings.csv. The company's CIK comes from config.yaml.

SEC requires a descriptive User-Agent with contact info. Set it with:
    export SEC_USER_AGENT="Your Name your.email@example.com"

Usage:
    python src/fetch_filings.py --ticker AMD --forms 8-K --since 2026-10-01
"""

import argparse
import os
import time

import pandas as pd
import requests

import config

# Plain English names for 8-K item numbers (SEC Form 8-K instructions)
ITEM_NAMES = {
    "1.01": "Material agreement",
    "1.02": "Agreement ended",
    "1.05": "Cybersecurity incident",
    "2.01": "Acquisition or sale of assets",
    "2.02": "Earnings results",
    "2.03": "New debt or obligation",
    "2.05": "Restructuring costs",
    "2.06": "Impairment",
    "3.01": "Listing notice",
    "3.02": "Unregistered share sale",
    "4.01": "Auditor change",
    "4.02": "Restatement",
    "5.01": "Change in control",
    "5.02": "Executive or director change",
    "5.03": "Bylaw or charter change",
    "5.07": "Shareholder vote results",
    "7.01": "Reg FD disclosure",
    "8.01": "Other event",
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


def _get_json(url: str, user_agent: str, attempts: int = 3) -> dict:
    for i in range(attempts):
        resp = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
        if resp.status_code in (429, 500, 502, 503, 504) and i < attempts - 1:
            time.sleep(2 * (i + 1))  # SEC asks for at most 10 requests a second
            continue
        resp.raise_for_status()
        return resp.json()
    raise SystemExit("SEC EDGAR did not respond")


def get_submissions(cik: str, user_agent: str, since: str | None = None) -> dict:
    """The company's submissions. EDGAR's main file holds only the most recent filings (about 1,000);
    older ones are in extra pages listed under filings.files. Pages that end before `since` are skipped,
    and the rest are merged into filings.recent."""
    data = _get_json(f"https://data.sec.gov/submissions/CIK{cik}.json", user_agent)
    pages = data.get("filings", {}).get("files", []) or []
    recent = data.setdefault("filings", {}).setdefault("recent", {})
    for page in pages:
        if since and page.get("filingTo", "9999") < since:
            continue
        older = _get_json(f"https://data.sec.gov/submissions/{page['name']}", user_agent)
        n_old = len(older.get("form", []))
        n_new = len(recent.get("form", []))
        for key in set(recent) | set(older):
            new, old = recent.get(key), older.get(key)
            new_vals = new if isinstance(new, list) else [""] * n_new
            old_vals = old if isinstance(old, list) else [""] * n_old
            recent[key] = list(new_vals) + list(old_vals)
        time.sleep(0.2)  # stay well under the SEC's 10 requests a second
    return data


def parse_filings(data: dict, cik: str, forms: list[str], since: str) -> pd.DataFrame:
    recent = data.get("filings", {}).get("recent", {})
    n = len(recent.get("form", []))
    df = pd.DataFrame(
        {
            "filing_date": _column(recent, "filingDate", n),
            "form": _column(recent, "form", n),
            "accession": _column(recent, "accessionNumber", n),
            "primary_doc": _column(recent, "primaryDocument", n),
            "description": _column(recent, "primaryDocDescription", n),
            "items": _column(recent, "items", n),
            # EDGAR acceptance time in UTC, e.g. 2026-11-17T21:20:51.000Z (4:20 PM Eastern)
            "accepted": _column(recent, "acceptanceDateTime", n),
        }
    )
    df = df[df["form"].isin(forms) & (df["filing_date"] >= since)].copy()
    accepted_et = pd.to_datetime(df["accepted"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    df["accepted_time_et"] = accepted_et.dt.strftime("%H:%M:%S")
    df["after_close"] = df["accepted_time_et"].fillna("") >= MARKET_CLOSE
    df["item_names"] = df["items"].map(describe_items)
    cik_int = int(cik)
    df["url"] = [
        f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{doc}"
        for acc, doc in zip(df["accession"], df["primary_doc"], strict=True)
    ]
    cols = [
        "filing_date",
        "accepted_time_et",
        "after_close",
        "form",
        "items",
        "item_names",
        "description",
        "accession",
        "url",
    ]
    return df[cols].sort_values("filing_date").reset_index(drop=True)


def fetch_filings(cik: str, forms: list[str], since: str, symbol: str | None = None) -> pd.DataFrame:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("Set SEC_USER_AGENT to 'Your Name your.email@example.com' (SEC requirement).")
    data = get_submissions(cik, ua, since)
    print(f"EDGAR company for CIK {cik}: {data.get('name', 'unknown')} {data.get('tickers', [])}")
    check_cik(data, cik, symbol)
    return parse_filings(data, cik, forms, since)


def check_cik(data: dict, cik: str, symbol: str | None) -> None:
    """Stop if EDGAR lists tickers for this CIK and the configured symbol isn't one of them, so a
    mistyped CIK can't file another company's 8-Ks under this ticker."""
    listed = [str(t).upper() for t in data.get("tickers") or []]
    if symbol and listed and symbol.upper() not in listed:
        raise SystemExit(f"CIK {cik} is {data.get('name', '?')} {listed} on EDGAR, not {symbol}; fix config.yaml")


def run(cfg, forms: list[str] | None = None, since: str | None = None) -> pd.DataFrame:
    import warehouse

    if not cfg.cik:
        raise SystemExit(f"{cfg.symbol} has no cik in config.yaml")
    df = fetch_filings(cfg.cik, forms or ["8-K"], since or config.settings()["filings_since"], cfg.symbol)
    rows = df.copy()
    rows["filing_date"] = pd.to_datetime(rows["filing_date"]).dt.date
    warehouse.upsert("filings", rows.assign(ticker=cfg.symbol))
    warehouse.export_csvs(cfg)  # filings.csv is written from the table
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker")
    p.add_argument("--forms", nargs="+", default=["8-K"])
    p.add_argument("--since", default=None)
    args = p.parse_args()
    cfg = config.get(args.ticker)
    df = run(cfg, args.forms, args.since)
    print(f"Saved {len(df)} filings for {cfg.symbol} to {cfg.path('filings.csv')}")


if __name__ == "__main__":
    main()
