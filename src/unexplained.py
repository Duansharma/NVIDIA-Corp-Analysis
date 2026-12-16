"""Flag big moves that nothing in the event log or the SEC filings explains, and track them as
GitHub issues.

A big move is a day whose close to close change is at least thresholds.big_move_pct (5%). It is
explained when a news event or a filing has its day 0 within unexplained.window_sessions (1) trading
day of the move. Day 0 follows the event study's rule: the first trading day on or after the date,
or the next trading day for anything after the close.

Issues (label: unexplained-move):
    recent moves   one issue per move in the last unexplained.recent_sessions (5) sessions
    older moves    a single backlog issue per ticker listing all of them, edited in place
    explained      an open issue whose move is now explained is commented on and closed

Every issue carries a hidden marker, so reruns never open duplicates, and a move whose issue was
closed by hand is never reopened.

Usage:
    python src/unexplained.py --tickers NVDA AMD            # write unexplained_moves.csv per ticker
    python src/unexplained.py --issues --dry-run            # show the issue changes without making them
    python src/unexplained.py --issues                      # needs GITHUB_TOKEN and GITHUB_REPOSITORY

With --issues each unexplained move also gets ranked news headlines and a ready to paste events.csv
row (see src/news.py). Nothing is written to the event log automatically; --no-news turns this off.
"""

import argparse
import os
import re
from dataclasses import dataclass, field

import pandas as pd

import config

LABEL = "unexplained-move"
MOVE_MARKER = "<!-- unexplained-move:{ticker}:{date} -->"
BACKLOG_MARKER = "<!-- unexplained-backlog:{ticker} -->"
MARKER_RE = re.compile(r"<!-- unexplained-(move|backlog):([A-Z.\-]+)(?::(\d{4}-\d{2}-\d{2}))? -->")


def _setting(name: str, default):
    return config.settings().get("unexplained", {}).get(name, default)


def day0(dates: pd.DatetimeIndex, when, after_close: bool) -> int | None:
    pos = int(dates.searchsorted(pd.Timestamp(when), side="right" if after_close else "left"))
    return pos if pos < len(dates) else None


def find_unexplained(
    closes: pd.DataFrame,
    events: pd.DataFrame,
    filings: pd.DataFrame,
    sector: str,
    threshold_pct: float = 5.0,
    window: int = 1,
) -> pd.DataFrame:
    """Big moves of the stock (first column of closes) with no event or filing within `window`
    sessions of their day 0."""
    stock = closes.columns[0]
    dates = pd.DatetimeIndex(closes.index)
    ret = closes.pct_change() * 100

    explained_days: dict[int, list[str]] = {}
    for frame, date_col, label_col in [(events, "date", "short"), (filings, "filing_date", "item_names")]:
        if frame is None or frame.empty:
            continue
        for _, r in frame.iterrows():
            after = str(r.get("after_close", "")).strip().lower() in ("true", "1", "yes")
            pos = day0(dates, r[date_col], after)
            if pos is None:
                continue
            label = (
                r.get(label_col)
                if isinstance(r.get(label_col), str) and r.get(label_col)
                else str(r.get("form", "filing"))
            )
            for p in range(pos - window, pos + window + 1):
                explained_days.setdefault(p, []).append(label)

    rows = []
    for pos in range(1, len(dates)):
        move = ret[stock].iloc[pos]
        if pd.isna(move) or abs(move) < threshold_pct:
            continue
        sector_move = ret[sector].iloc[pos] if sector in ret else float("nan")
        rows.append(
            {
                "date": dates[pos].date().isoformat(),
                "ticker": stock,
                "move_pct": round(float(move), 2),
                "sector": sector,
                "sector_move_pct": round(float(sector_move), 2),
                "abnormal_vs_sector_pct": round(float(move - sector_move), 2),
                "close": round(float(closes[stock].iloc[pos]), 2),
                "explained_by": "; ".join(sorted(set(explained_days.get(pos, [])))),
            }
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "date",
            "ticker",
            "move_pct",
            "sector",
            "sector_move_pct",
            "abnormal_vs_sector_pct",
            "close",
            "explained_by",
        ],
    )
    df["explained"] = df["explained_by"] != ""
    return df


def template_row(move: dict) -> str:
    return f"{move['date']},SHORT LABEL,What happened (and whether it was before the open or after the close),https://link-to-source,False"


NOT_SEARCHED = object()  # news suggestions were not requested (issue bodies stay as before)


def _suggestion_lines(suggestions, move: dict) -> list[str]:
    """The 'Possible causes' section. `suggestions` is a list from news.suggest, or None when no
    news source could be reached this run."""
    import news

    lines = ["### Possible causes from the news", ""]
    if suggestions is None:
        return [*lines, "The news search could not be reached this run; it is retried on the next one.", ""]
    if not suggestions:
        return [
            *lines,
            "No headlines naming the company were found for the day before or the day of the move. "
            "It may have moved with the sector or the market.",
            "",
        ]
    lines += [
        "Ranked automatically, so check the article before logging anything.",
        "",
        "| Score | Published (ET) | Source | Headline |",
        "|---|---|---|---|",
    ]
    for sg in suggestions:
        when = pd.Timestamp(sg.published).tz_convert("America/New_York").strftime("%b %d %H:%M")
        title = sg.title.replace("|", "/")
        lines.append(f"| {sg.score} | {when} | {sg.source} | [{title}]({sg.url}) |")
    lines += [
        "",
        "If the top headline is the cause, this row is ready to paste:",
        "",
        "```csv",
        news.events_row(suggestions[0], move["move_pct"]),
        "```",
        "",
    ]
    return lines


def move_issue(move: dict, events_path: str, suggestions=NOT_SEARCHED) -> tuple[str, str]:
    title = f"Unexplained {move['move_pct']:+.1f}% move in {move['ticker']} on {move['date']}"
    news_section = "" if suggestions is NOT_SEARCHED else "\n".join(_suggestion_lines(suggestions, move)) + "\n"
    body = f"""{MOVE_MARKER.format(ticker=move["ticker"], date=move["date"])}
**{move["ticker"]}** moved **{move["move_pct"]:+.2f}%** on **{move["date"]}** (close {move["close"]}), and nothing in the event log or the SEC filings explains it.

| | Move |
|---|---|
| {move["ticker"]} | {move["move_pct"]:+.2f}% |
| {move["sector"]} (sector) | {move["sector_move_pct"]:+.2f}% |
| Abnormal vs {move["sector"]} | {move["abnormal_vs_sector_pct"]:+.2f}% |

{news_section}If this was news, add a row to `{events_path}`:

```csv
{template_row(move)}
```

Set the last column to `True` if it was announced after the close. Once the event is logged, the next daily run closes this issue.
"""
    return title, body


def backlog_issue(ticker: str, moves: pd.DataFrame, events_path: str, suggest=None) -> tuple[str, str]:
    title = f"Backlog: {len(moves)} unexplained big moves in {ticker}"
    lines = [
        BACKLOG_MARKER.format(ticker=ticker),
        f"Older moves of 5% or more in **{ticker}** that nothing in the event log or SEC filings explains. "
        f"This issue is updated in place each day; logging an event removes its row.",
        "",
        "| Date | Move | Sector | Abnormal |" + (" Top headline |" if suggest else ""),
        "|---|---|---|---|" + ("---|" if suggest else ""),
    ]
    rows = []
    for m in moves.itertuples():
        line = f"| {m.date} | {m.move_pct:+.2f}% | {m.sector_move_pct:+.2f}% | {m.abnormal_vs_sector_pct:+.2f}% |"
        row = template_row(m._asdict())
        if suggest:
            found = suggest(m._asdict())
            if found:
                import news

                line += f" [{found[0].title.replace('|', '/')}]({found[0].url}) ({found[0].source}) |"
                row = news.events_row(found[0], m.move_pct)
            else:
                line += " not searched yet |" if found is None else " none found |"
        lines.append(line)
        rows.append(row)
    if suggest:
        lines += ["", "Headlines are ranked automatically; check each one before logging it."]
    lines += ["", f"Rows to check, fill in and paste into `{events_path}`:", "", "```csv"]
    lines += rows
    lines += ["```"]
    return title, "\n".join(lines) + "\n"


@dataclass
class Plan:
    create: list = field(default_factory=list)  # (title, body)
    update: list = field(default_factory=list)  # (number, title, body)
    close: list = field(default_factory=list)  # (number, comment)


def plan_issues(
    ticker: str,
    moves: pd.DataFrame,
    existing: list[dict],
    events_path: str,
    latest_date: str,
    recent_sessions: int = 5,
    suggest=None,
) -> Plan:
    """Decide which issues to open, edit or close. `existing` is every issue with the label, open or
    closed, as dicts with number, state, title and body. `latest_date` is the last trading day in the
    data; moves in the `recent_sessions` sessions up to it get their own issues. `suggest`, if given,
    maps a move to news suggestions (a list, or None when the search failed) for the issue bodies."""
    from quality import sessions

    plan = Plan()
    by_marker = {}
    for issue in existing:
        m = MARKER_RE.search(issue.get("body") or "")
        if m and m.group(2) == ticker:
            by_marker[(m.group(1), m.group(3))] = issue

    unexplained = moves[~moves["explained"]].sort_values("date")
    window = sessions(pd.Timestamp(latest_date) - pd.Timedelta(days=recent_sessions * 3 + 7), latest_date)[
        -recent_sessions:
    ]
    recent = unexplained[pd.to_datetime(unexplained["date"]).isin(window)]
    backlog = unexplained[~unexplained["date"].isin(recent["date"])]
    open_moves = {d for (k, d), i in by_marker.items() if k == "move" and i["state"] == "open"}
    backlog = backlog[~backlog["date"].isin(open_moves)]  # those still have their own issues

    for move in recent.to_dict("records"):
        if ("move", move["date"]) not in by_marker:  # never reopen one closed by hand
            found = suggest(move) if suggest else NOT_SEARCHED
            plan.create.append(move_issue(move, events_path, found))

    if suggest:  # refresh open move issues (recent or not) with the latest suggestions
        for move in unexplained.to_dict("records"):
            open_issue = by_marker.get(("move", move["date"]))
            if open_issue is None or open_issue["state"] != "open":
                continue
            found = suggest(move)
            if found is None:  # keep what the issue already says
                continue
            title, body = move_issue(move, events_path, found)
            if (open_issue.get("body") or "").strip() != body.strip() or open_issue["title"] != title:
                plan.update.append((open_issue["number"], title, body))

    explained_dates = set(moves.loc[moves["explained"], "date"])
    for (kind, date), issue in by_marker.items():
        if kind == "move" and issue["state"] == "open" and date in explained_dates:
            why = moves.loc[moves["date"] == date, "explained_by"].iloc[0]
            plan.close.append((issue["number"], f"Explained by: {why}. Closing."))

    backlog_existing = by_marker.get(("backlog", None))
    if not backlog.empty:
        title, body = backlog_issue(ticker, backlog, events_path, suggest)
        if backlog_existing is None:
            plan.create.append((title, body))
        elif (backlog_existing.get("body") or "").strip() != body.strip() or backlog_existing["title"] != title:
            plan.update.append((backlog_existing["number"], title, body))
    elif backlog_existing is not None and backlog_existing["state"] == "open":
        plan.close.append((backlog_existing["number"], "Every older big move is now explained. Closing."))
    return plan


class GitHub:
    """The few issue calls this needs, over the REST API with the workflow's GITHUB_TOKEN."""

    def __init__(self, repo: str, token: str):
        import requests

        self.s = requests.Session()
        self.s.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )
        self.base = f"https://api.github.com/repos/{repo}"

    def _call(self, method, path, **kw):
        r = self.s.request(method, self.base + path, timeout=30, **kw)
        r.raise_for_status()
        return r.json() if r.content else None

    def ensure_label(self):
        r = self.s.get(f"{self.base}/labels/{LABEL}", timeout=30)
        if r.status_code == 404:
            self._call(
                "POST",
                "/labels",
                json={"name": LABEL, "color": "FBCA04", "description": "Big move with no logged event"},
            )

    def issues(self) -> list[dict]:
        out, page = [], 1
        while True:
            batch = self._call(
                "GET", "/issues", params={"labels": LABEL, "state": "all", "per_page": 100, "page": page}
            )
            out += [i for i in batch if "pull_request" not in i]
            if len(batch) < 100:
                return out
            page += 1

    def create(self, title, body):
        return self._call("POST", "/issues", json={"title": title, "body": body, "labels": [LABEL]})["number"]

    def update(self, number, title, body):
        self._call("PATCH", f"/issues/{number}", json={"title": title, "body": body, "state": "open"})

    def close(self, number, comment):
        self._call("POST", f"/issues/{number}/comments", json={"body": comment})
        self._call("PATCH", f"/issues/{number}", json={"state": "closed", "state_reason": "completed"})


def apply(plan: Plan, gh: GitHub) -> None:
    for title, body in plan.create:
        print(f"  opened #{gh.create(title, body)}: {title}")
    for number, title, body in plan.update:
        gh.update(number, title, body)
        print(f"  updated #{number}: {title}")
    for number, comment in plan.close:
        gh.close(number, comment)
        print(f"  closed #{number}: {comment}")


def run(cfg) -> tuple[pd.DataFrame, str]:
    """Write the ticker's unexplained_moves.csv; return the moves and the last trading day in the data."""
    import warehouse

    closes = warehouse.closes_wide(tickers=[cfg.symbol, cfg.sector])
    since = config.settings()["prices_start"]
    events = warehouse.read("events", "ticker = ?", [cfg.symbol])
    filings = warehouse.read("filings", "ticker = ?", [cfg.symbol])
    moves = find_unexplained(
        closes, events, filings, cfg.sector, config.threshold("big_move_pct"), _setting("window_sessions", 1)
    )
    moves = moves[moves["date"] >= since].reset_index(drop=True)
    cfg.ensure_dirs()
    moves.to_csv(cfg.path("unexplained_moves.csv"), index=False)
    n = int((~moves["explained"]).sum())
    print(f"{cfg.symbol}: {len(moves)} big moves since {since}, {n} unexplained -> {cfg.path('unexplained_moves.csv')}")
    return moves, closes.index[-1].date().isoformat()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="*", help="Tickers from config.yaml (default: tracked)")
    p.add_argument("--issues", action="store_true", help="Open, update and close GitHub issues")
    p.add_argument("--dry-run", action="store_true", help="With --issues: print the plan only")
    p.add_argument("--no-news", action="store_true", help="With --issues: skip the news suggestions")
    args = p.parse_args()

    gh, existing = None, []
    if args.issues and not args.dry_run:
        token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
        if not token or not repo:
            raise SystemExit("--issues needs GITHUB_TOKEN and GITHUB_REPOSITORY")
        gh = GitHub(repo, token)
        gh.ensure_label()
        existing = gh.issues()

    from config import ROOT

    for t in [t.upper() for t in (args.tickers or config.tracked())]:
        cfg = config.get(t)
        moves, latest = run(cfg)
        if not args.issues:
            continue
        events_path = str(cfg.events.relative_to(ROOT)) if cfg.events.is_relative_to(ROOT) else str(cfg.events)
        suggest = None
        if not args.no_news:
            import news

            searcher = news.Searcher(cfg.path("news_cache"))
            suggest = lambda m, s=searcher, c=cfg: news.suggest(s, c.symbol, c.name, m["date"], m["move_pct"])  # noqa: E731
        plan = plan_issues(t, moves, existing, events_path, latest, _setting("recent_sessions", 5), suggest)
        if suggest:
            print(f"  news: {searcher.calls} searches this run")
            for f in searcher.failures:
                print(f"  news source failed: {f}")
        print(f"  plan: {len(plan.create)} to open, {len(plan.update)} to update, {len(plan.close)} to close")
        if args.dry_run:
            for title, _ in plan.create:
                print(f"    would open: {title}")
            for number, title, _ in plan.update:
                print(f"    would update #{number}: {title}")
            for number, comment in plan.close:
                print(f"    would close #{number}: {comment}")
        else:
            assert gh is not None  # only None in a dry run
            apply(plan, gh)


if __name__ == "__main__":
    main()
