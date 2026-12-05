"""Loads config.yaml. Scripts call `config.get(ticker)` instead of hard coding a stock.

    cfg = config.get("AMD")
    cfg.symbol, cfg.cik, cfg.sector, cfg.peers
    cfg.market_tickers      # [stock, benchmarks..., peers...] with no duplicates
    cfg.path("prices.csv")  # data/tickers/AMD/prices.csv
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.environ.get("PIPELINE_CONFIG", ROOT / "config.yaml"))


@lru_cache(maxsize=4)
def settings(path: str | None = None) -> dict:
    with open(path or CONFIG_FILE) as f:
        return yaml.safe_load(f)


def _unique(items):
    seen = []
    for i in items:
        if i not in seen:
            seen.append(i)
    return seen


@dataclass(frozen=True)
class TickerConfig:
    symbol: str
    name: str
    cik: str
    sector: str
    peers: tuple[str, ...]
    events: Path
    data_dir: Path
    charts_dir: Path
    market_benchmark: str
    event_benchmarks: tuple[str, ...]

    @property
    def benchmarks(self) -> list[str]:
        return _unique([self.sector, *self.event_benchmarks, self.market_benchmark])

    @property
    def comparison(self) -> list[str]:
        return [t for t in _unique([*self.benchmarks, *self.peers]) if t != self.symbol]

    @property
    def market_tickers(self) -> list[str]:
        return [self.symbol, *self.comparison]

    @property
    def months_dir(self) -> Path:
        return self.data_dir / "months"

    def path(self, name: str) -> Path:
        return self.data_dir / name

    def chart(self, name: str) -> Path:
        return self.charts_dir / name

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.charts_dir.mkdir(parents=True, exist_ok=True)


def _resolve(p: str, root: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else root / path


def get(symbol: str | None = None, root: Path = ROOT, path: str | None = None) -> TickerConfig:
    s = settings(path)
    symbol = (symbol or os.environ.get("TICKER") or s["default_ticker"]).upper()
    if symbol not in s["tickers"]:
        raise SystemExit(f"{symbol} is not in config.yaml. Add it under `tickers` first.")
    t = s["tickers"][symbol]
    return TickerConfig(
        symbol=symbol,
        name=t.get("name", symbol),
        cik=str(t.get("cik", "")),
        sector=t["sector"],
        peers=tuple(t.get("peers", [])),
        events=_resolve(t["events"], root),
        data_dir=_resolve(t["data_dir"], root),
        charts_dir=_resolve(t["charts_dir"], root),
        market_benchmark=s["market_benchmark"],
        event_benchmarks=tuple(s["event_benchmarks"]),
    )


def tracked() -> list[str]:
    return list(settings()["tracked"])


def threshold(name: str):
    return settings()["thresholds"][name]


def quality_threshold(name: str):
    return settings()["thresholds"]["quality"][name]
