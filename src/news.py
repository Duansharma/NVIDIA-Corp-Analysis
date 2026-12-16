"""Suggest likely causes for unexplained big moves from news headlines.

For a move on date D, headlines that mention the company and were published from the day before D
through D are fetched and ranked. Nothing here writes to the event log: the suggestions go into the
unexplained move issues, and a person confirms a cause by pasting the row into events.csv.

Sources, tried in order until one answers:
    gdelt    GDELT DOC 2.0 API (free, no key, asks for at most one request every 5 seconds)
    google   Google News RSS search with after: and before: date operators

Results are cached per ticker and date in <data_dir>/news_cache/, so reruns never refetch. A search
for a very recent move is not cached, because news about it is still coming in.

Ranking (higher is more likely the cause):
    +3  the headline names the company or its ticker (headlines that don't are dropped)
    +2  it talks about the stock (shares, stock, falls, jumps, ...)
    +2  its direction matches the move (falls for a drop, jumps for a gain); -1 if it is the opposite
    +1  per cause word (probe, downgrade, earnings, export, ...), up to +3
    +2  a major financial or wire source (Reuters, Bloomberg, CNBC, ...)
    +1  published on the day of the move, or after the close the day before
Near duplicate headlines keep only the best ranked one.

Usage:
    python src/news.py NVDA 2026-12-04 -7.8      # print suggestions for one move
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GOOGLE_URL = "https://news.google.com/rss/search"
USER_AGENT = "NVIDIA-Corp-Analysis/1.0 (+https://github.com/Duansharma/NVIDIA-Corp-Analysis)"
GDELT_PAUSE = 5.5  # seconds between GDELT calls, per its usage note
RECENT_DAYS = 2  # moves this recent are searched again on every run

STOCK_WORDS = {
    "stock",
    "stocks",
    "shares",
    "share",
    "investors",
    "market",
    "selloff",
    "sell-off",
    "rout",
    "valuation",
    "wall street",
    "nasdaq",
    "trading",
    "premarket",
}
DOWN_WORDS = {
    "falls",
    "fall",
    "fell",
    "drops",
    "drop",
    "dropped",
    "slides",
    "slid",
    "slide",
    "plunges",
    "plunge",
    "plunged",
    "tumbles",
    "tumble",
    "tumbled",
    "sinks",
    "sink",
    "sank",
    "slumps",
    "slump",
    "slumped",
    "declines",
    "decline",
    "declined",
    "down",
    "lower",
    "loses",
    "lost",
    "selloff",
    "sell-off",
    "rout",
    "crash",
    "crashes",
    "retreats",
    "slips",
    "slipped",
    "skid",
    "sheds",
    "wipes",
    "worst",
    "downgrade",
    "downgrades",
    "downgraded",
    "cut",
    "cuts",
    "weak",
    "miss",
    "misses",
    "warning",
    "warns",
    "fears",
    "concerns",
    "probe",
}
UP_WORDS = {
    "rises",
    "rise",
    "rose",
    "jumps",
    "jump",
    "jumped",
    "surges",
    "surge",
    "surged",
    "soars",
    "soar",
    "soared",
    "rallies",
    "rally",
    "rallied",
    "gains",
    "gain",
    "gained",
    "climbs",
    "climb",
    "climbed",
    "up",
    "higher",
    "rebounds",
    "rebound",
    "rebounded",
    "record",
    "best",
    "upgrade",
    "upgrades",
    "upgraded",
    "beats",
    "beat",
    "boost",
    "boosts",
    "strong",
    "pops",
    "spikes",
}
CAUSES = {  # cause word -> short label for the event log
    "probe": "Probe",
    "investigation": "Investigation",
    "subpoena": "Subpoena",
    "sec": "SEC",
    "doj": "DOJ",
    "antitrust": "Antitrust",
    "lawsuit": "Lawsuit",
    "sued": "Lawsuit",
    "downgrade": "Analyst downgrade",
    "downgrades": "Analyst downgrade",
    "downgraded": "Analyst downgrade",
    "upgrade": "Analyst upgrade",
    "upgrades": "Analyst upgrade",
    "upgraded": "Analyst upgrade",
    "earnings": "Earnings",
    "results": "Earnings",
    "guidance": "Guidance",
    "forecast": "Guidance",
    "outlook": "Guidance",
    "revenue": "Earnings",
    "export": "Export curbs",
    "exports": "Export curbs",
    "ban": "Export curbs",
    "curbs": "Export curbs",
    "tariff": "Tariffs",
    "tariffs": "Tariffs",
    "china": "China",
    "chinese": "China",
    "deal": "Deal",
    "acquisition": "Acquisition",
    "acquire": "Acquisition",
    "merger": "Merger",
    "ceo": "CEO news",
    "resigns": "Leadership change",
    "resignation": "Leadership change",
    "steps down": "Leadership change",
    "delay": "Product delay",
    "delayed": "Product delay",
    "recall": "Recall",
    "short seller": "Short report",
    "fed": "Fed",
    "inflation": "Macro data",
    "jobs report": "Macro data",
    "deepseek": "AI competition",
    "chip": None,
    "chips": None,
}
MAJOR_SOURCES = (
    "reuters.com",
    "bloomberg.com",
    "cnbc.com",
    "wsj.com",
    "ft.com",
    "apnews.com",
    "marketwatch.com",
    "barrons.com",
    "finance.yahoo.com",
    "investors.com",
    "nytimes.com",
    "fortune.com",
    "theinformation.com",
    "axios.com",
    "washingtonpost.com",
    "economist.com",
    "reuters",
    "bloomberg",
    "cnbc",
    "the wall street journal",
    "financial times",
    "associated press",
    "marketwatch",
    "barron's",
    "yahoo finance",
    "investor's business daily",
)


@dataclass
class Article:
    title: str
    url: str
    source: str
    published: str  # ISO time in UTC
    provider: str


@dataclass
class Suggestion:
    title: str
    url: str
    source: str
    published: str
    score: int
    label: str
    event_date: str
    after_close: bool


class NewsUnavailable(Exception):
    """Every news source failed (blocked, down or rate limited)."""


# fetching


def _http_get(url: str, params: dict, timeout: float = 20) -> str:
    import requests

    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    return r.text


def parse_gdelt(text: str) -> list[Article]:
    """GDELT answers JSON, or a plain text message when the query is rejected or rate limited."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"GDELT did not return JSON: {text[:120]!r}") from e
    out = []
    for a in data.get("articles") or []:
        try:
            seen = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except (KeyError, ValueError):
            continue
        if a.get("language", "English") != "English":
            continue
        out.append(
            Article(a.get("title", "").strip(), a.get("url", ""), a.get("domain", ""), seen.isoformat(), "gdelt")
        )
    return out


def parse_google(text: str) -> list[Article]:
    root = ET.fromstring(text)
    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        src_el = item.find("source")
        source = (src_el.text or "").strip() if src_el is not None else ""
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].strip()
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(UTC)
        except (TypeError, ValueError):
            continue
        out.append(Article(title, (item.findtext("link") or "").strip(), source, when.isoformat(), "google"))
    return out


def _window(move_date: str) -> tuple[datetime, datetime]:
    """From midnight ET the day before the move to midnight ET after it."""
    d = date.fromisoformat(move_date)
    start = datetime.combine(d - timedelta(days=1), datetime.min.time(), ET_TZ)
    return start, start + timedelta(days=2)


def _terms(symbol: str, name: str) -> list[str]:
    terms = [name] if name and name.upper() != symbol.upper() else []
    return [*terms, symbol]


def fetch_gdelt(symbol: str, name: str, move_date: str, get=_http_get) -> list[Article]:
    start, end = (t.astimezone(UTC) for t in _window(move_date))
    words = " OR ".join(f'"{t}"' if " " in t else t for t in _terms(symbol, name))
    params = {
        "query": f"({words}) sourcelang:english",
        "mode": "artlist",
        "format": "json",
        "maxrecords": 100,
        "sort": "hybridrel",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    return parse_gdelt(get(GDELT_URL, params))


def fetch_google(symbol: str, name: str, move_date: str, get=_http_get) -> list[Article]:
    d = date.fromisoformat(move_date)
    words = " OR ".join(f'"{t}"' for t in _terms(symbol, name))
    q = f"({words}) stock after:{d - timedelta(days=1)} before:{d + timedelta(days=1)}"
    params = {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    start, end = _window(move_date)
    arts = parse_google(get(GOOGLE_URL, params))
    return [a for a in arts if start <= datetime.fromisoformat(a.published) < end]


PROVIDERS = {"gdelt": fetch_gdelt, "google": fetch_google}


class Searcher:
    """Fetch headlines with caching, a pause between GDELT calls and a cap on calls per run."""

    def __init__(
        self,
        cache_dir: Path,
        providers=("gdelt", "google"),
        get=_http_get,
        max_calls: int = 40,
        today: date | None = None,
        sleep=time.sleep,
    ):
        self.cache_dir, self.providers, self.get = Path(cache_dir), list(providers), get
        self.max_calls, self.calls, self.sleep = max_calls, 0, sleep
        self.today = today or datetime.now(ET_TZ).date()
        self._last_gdelt = 0.0
        self.failures: list[str] = []
        self._strikes: dict[str, int] = {}  # failures in a row per source; 3 and it is skipped this run

    def _cache_file(self, move_date: str) -> Path:
        return self.cache_dir / f"{move_date}.json"

    def articles(self, symbol: str, name: str, move_date: str) -> list[Article] | None:
        """Headlines for the move, or None if no source could be reached (try again next run)."""
        f = self._cache_file(move_date)
        if f.exists():
            data = json.loads(f.read_text())
            return [Article(**a) for a in data["articles"]]
        for p in [p for p in self.providers if self._strikes.get(p, 0) < 3]:
            if self.calls >= self.max_calls:
                return None
            if p == "gdelt":
                wait = GDELT_PAUSE - (time.monotonic() - self._last_gdelt)
                if self._last_gdelt and wait > 0:
                    self.sleep(wait)
                self._last_gdelt = time.monotonic()
            self.calls += 1
            try:
                arts = PROVIDERS[p](symbol, name, move_date, get=self.get)
            except Exception as e:
                self.failures.append(f"{p} {move_date}: {type(e).__name__}: {str(e)[:100]}")
                self._strikes[p] = self._strikes.get(p, 0) + 1
                continue
            self._strikes[p] = 0
            if not arts and p != self.providers[-1]:
                continue  # an empty answer: see if the next source has more
            recent = date.fromisoformat(move_date) >= self.today - timedelta(days=RECENT_DAYS)
            if not recent:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                f.write_text(
                    json.dumps(
                        {
                            "provider": p,
                            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                            "articles": [asdict(a) for a in arts],
                        },
                        indent=1,
                    )
                    + "\n"
                )
            return arts
        return None


# ranking


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+(?:-[a-z0-9]+)?", text.lower()))


def _has(text_lower: str, words: set[str], phrase: str) -> bool:
    return phrase in text_lower if " " in phrase else phrase in words


def score(article: Article, symbol: str, name: str, move_pct: float, move_date: str) -> tuple[int, str]:
    """Score one headline; returns (score, short label). A score of 0 means it doesn't name the company."""
    low = article.title.lower()
    words = _words(article.title)
    names = {t.lower() for t in _terms(symbol, name)} | {name.split()[0].lower()} if name else {symbol.lower()}
    if not any(_has(low, words, n) for n in names):
        return 0, ""
    s = 3
    if any(_has(low, words, w) for w in STOCK_WORDS):
        s += 2
    down = any(w in words for w in DOWN_WORDS)
    up = any(w in words for w in UP_WORDS)
    if (move_pct < 0 and down and not up) or (move_pct > 0 and up and not down):
        s += 2
    elif (move_pct < 0 and up and not down) or (move_pct > 0 and down and not up):
        s -= 1
    found = [c for c in CAUSES if _has(low, words, c)]
    s += min(len(found), 3)
    src = (article.source + " " + article.url).lower()
    if any(m in src for m in MAJOR_SOURCES):
        s += 2
    when = datetime.fromisoformat(article.published).astimezone(ET_TZ)
    d = date.fromisoformat(move_date)
    if when.date() == d or (when.date() == d - timedelta(days=1) and when.hour >= 16):
        s += 1
    label = next((lab for c in found if (lab := CAUSES[c])), "News")
    return s, label


def _similar(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) > 0.6


def clean_title(title: str) -> str:
    """GDELT spaces out punctuation ("Nvidia , AMD" and "50 %"); put it back."""
    t = re.sub(r"\s+([,.:;!?%)])", r"\1", title)
    return re.sub(r"([($])\s+", r"\1", t).strip()


def rank(
    articles: list[Article], symbol: str, name: str, move_pct: float, move_date: str, top: int = 5
) -> list[Suggestion]:
    scored = []
    for a in articles:
        a = Article(clean_title(a.title), a.url, a.source, a.published, a.provider)
        if not a.title or not a.url:
            continue
        s, label = score(a, symbol, name, move_pct, move_date)
        if s > 0:
            scored.append((s, a.published, a, label))
    # best score first; among equals, the earliest report (closest to the cause)
    scored.sort(key=lambda x: (-x[0], x[1]))
    out: list[Suggestion] = []
    for s, _, a, label in scored:
        if any(_similar(a.title, o.title) for o in out):
            continue
        when = datetime.fromisoformat(a.published).astimezone(ET_TZ)
        prior_evening = when.date() < date.fromisoformat(move_date) and when.hour >= 16
        out.append(
            Suggestion(
                a.title,
                a.url,
                a.source,
                a.published,
                s,
                label,
                when.date().isoformat() if prior_evening else move_date,
                prior_evening,
            )
        )
        if len(out) == top:
            break
    return out


def events_row(s: Suggestion, move_pct: float) -> str:
    """A ready to paste events.csv row (date,short,event,source,after_close) for a suggestion."""
    buf = io.StringIO()
    event = f"{s.title} ({s.source})" if s.source else s.title
    csv.writer(buf, lineterminator="").writerow([s.event_date, s.label, event, s.url, s.after_close])
    return buf.getvalue()


def suggest(
    searcher: Searcher, symbol: str, name: str, move_date: str, move_pct: float, top: int = 5
) -> list[Suggestion] | None:
    arts = searcher.articles(symbol, name, move_date)
    return None if arts is None else rank(arts, symbol, name, move_pct, move_date, top)


def main() -> None:
    import config

    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    symbol, move_date, pct = sys.argv[1].upper(), sys.argv[2], float(sys.argv[3])
    cfg = config.get(symbol)
    searcher = Searcher(cfg.path("news_cache"))
    found = suggest(searcher, symbol, cfg.name, move_date, pct)
    if found is None:
        raise SystemExit("No news source answered: " + "; ".join(searcher.failures))
    for s in found:
        print(f"{s.score:>3}  {s.published[:16]}  {s.source:<22} {s.title}\n     {events_row(s, pct)}")


if __name__ == "__main__":
    main()
