"""AMD and AVGO through the full pipeline, offline.

A scratch config points every ticker's folders and the warehouse at a temp directory, downloads are
replaced with synthetic prices on real NYSE trading days, and pipeline.daily / pipeline.monthly run
exactly as the workflows do.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
import fetch_prices
import pipeline
import quality
import warehouse

SYMBOLS = ["NVDA", "AMD", "AVGO", "SMH", "QQQ", "SPY"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    data = tmp_path / "data"
    settings = yaml.safe_load((ROOT / "config.yaml").read_text())
    for t in settings["tickers"].values():
        t["data_dir"] = str(tmp_path / t["data_dir"])
        t["charts_dir"] = str(tmp_path / t["charts_dir"])
        src = ROOT / t["events"]
        t["events"] = str(tmp_path / t["events"])
        Path(t["events"]).parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            Path(t["events"]).write_text(src.read_text())
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_file)
    config.settings.cache_clear()
    monkeypatch.setattr(warehouse, "WAREHOUSE", data / "warehouse")
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)

    days = quality.sessions(settings["history_start"], quality.last_completed_session())
    rng = np.random.default_rng(11)
    sector = np.cumprod(1 + rng.normal(0.0004, 0.012, len(days)))
    closes = pd.DataFrame(index=days)
    for i, sym in enumerate(SYMBOLS):
        own = np.cumprod(1 + rng.normal(0, 0.008, len(days)))
        closes[sym] = (100 + 50 * i) * sector ** (1.5 if sym in ("NVDA", "AMD", "AVGO") else 1.0) * own
    closes.index.name = "date"

    def fake_closes(start, end=None, tickers=None):
        return closes.loc[start:end, tickers].round(4)

    def fake_prices(ticker, start, end=None):
        c = closes.loc[start:end, ticker]
        return pd.DataFrame(
            {"open": c * 0.995, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": c, "volume": 1_000_000}
        )

    monkeypatch.setattr(pipeline, "fetch_closes", fake_closes)
    monkeypatch.setattr("market_data.fetch_closes", fake_closes)
    monkeypatch.setattr(fetch_prices, "fetch_prices", fake_prices)
    monkeypatch.setattr("intraday.fetch_bars", lambda *a, **k: pd.DataFrame())  # no Yahoo in tests
    monkeypatch.setattr("intraday.run_probe", lambda *a, **k: [])
    yield tmp_path
    config.settings.cache_clear()


@pytest.mark.parametrize("symbol", ["AMD", "AVGO"])
def test_daily_pipeline_for_another_ticker(world, symbol):
    cfg = config.get(symbol)
    assert pipeline.daily(cfg) == "pass"

    for name in [
        "prices.csv",
        "market_closes.csv",
        "analysis.csv",
        "big_moves.csv",
        "relative_performance.csv",
        "unexplained_moves.csv",
        "monthly_vs_peers.csv",
        "event_study.csv",
        "monthly_summary.csv",
        "quality_report.md",
    ]:
        assert cfg.path(name).exists(), name
    for chart in [f"{symbol.lower()}.png", "relative_performance.png", "event_study.png"]:
        assert cfg.chart(chart).exists(), chart

    # its own comparison set: the other two chip stocks are peers, and it is not its own peer
    closes = pd.read_csv(cfg.path("market_closes.csv"), index_col=0)
    assert next(iter(closes.columns)) == symbol
    assert set(closes.columns) == set(SYMBOLS)

    month = str(pd.Period(quality.last_completed_session(), freq="M"))
    summary = json.loads((cfg.months_dir / month / "summary.json").read_text())
    assert summary["ticker"] == symbol and summary["sector"] == "SMH"
    assert "NVDA" in summary["returns"] and symbol not in summary["returns"]

    # events come from the ticker's own file
    study = pd.read_csv(cfg.path("event_study.csv"))
    expected = pd.read_csv(cfg.events)["short"].tolist()
    assert study["label"].tolist() == expected


def test_tickers_share_one_warehouse_without_mixing(world):
    for symbol in ["NVDA", "AMD", "AVGO"]:
        assert pipeline.daily(config.get(symbol)) == "pass"

    info = warehouse.info().set_index("table")
    for table in ["prices", "events", "event_study", "monthly_summary", "monthly_returns"]:
        assert info.loc[table, "tickers"] == "AMD, AVGO, NVDA", table

    # NVDA still writes to the original locations; the others to their own folders
    assert config.get("NVDA").data_dir == world / "data"
    assert config.get("AMD").data_dir == world / "data" / "tickers" / "AMD"
    nvda_events = pd.read_csv(config.get("NVDA").path("event_study.csv"))
    assert "OpenAI deal" not in nvda_events["label"].tolist()
    amd_summary = pd.read_csv(config.get("AMD").path("monthly_summary.csv"))
    assert set(amd_summary["ticker"]) == {"AMD"}
    assert "NVDA_return_pct" in amd_summary.columns and "AMD_return_pct" not in amd_summary.columns


def test_monthly_backfill_for_another_ticker(world):
    cfg = config.get("AVGO")
    assert pipeline.monthly(cfg, start="2025-01", end="2025-06") == "pass"
    summary = pd.read_csv(cfg.path("monthly_summary.csv"))
    assert summary["month"].tolist() == ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
    assert summary["complete"].all()
    assert (cfg.months_dir / "2025-03" / "relative.csv").exists()


def test_unexplained_move_blocks_only_that_ticker(world, monkeypatch):
    """A big AMD move with no AMD event fails AMD's quality check; AVGO still passes."""
    amd_cfg = config.get("AMD")
    amd_cfg.events.write_text("date,short,event,source,after_close\n")  # forget the event log

    real = fetch_prices.fetch_prices

    def jumpy(ticker, start, end=None):
        df = real(ticker, start, end)
        if ticker == "AMD":
            df.iloc[-5:, :5] *= 1.30  # late enough in the 45 day download for 20 sessions of history
        return df

    monkeypatch.setattr(fetch_prices, "fetch_prices", jumpy)
    assert pipeline.daily(amd_cfg) == "fail"
    report = json.loads(amd_cfg.path("quality_report.json").read_text())
    assert {i["check"] for i in report["issues"] if i["severity"] == "error"} >= {"outlier_move"}
    assert pipeline.daily(config.get("AVGO")) == "pass"


def test_unknown_ticker_is_a_clear_error(world):
    with pytest.raises(SystemExit, match=r"not in config\.yaml"):
        config.get("TSLA")


def test_dashboard_builds_for_every_ticker_with_data(world):
    import json as _json

    import dashboard

    for symbol in ["NVDA", "AMD"]:
        assert pipeline.daily(config.get(symbol)) == "pass"
    out = dashboard.build(world / "site")
    page = out.read_text()
    assert '<option value="NVDA">' in page and '<option value="AMD">' in page
    for key in ["price", "events", "comparison", "monthly", "regimes", "drawdowns", "earnings"]:
        assert f'id="chart-{key}"' in page
    # the page stays small: plotly.js comes from the pinned CDN and the data from per ticker files
    assert dashboard.PLOTLY_CDN in page and dashboard.PLOTLY_SRI in page
    assert "window.INLINE_DATA = null;" in page
    assert out.stat().st_size < 100_000
    files = {f.name for f in (world / "site" / "data").glob("*.json")}
    assert files == {"NVDA.json", "AMD.json", "shared.json"}  # AVGO has no data in this run
    nvda = _json.loads((world / "site" / "data" / "NVDA.json").read_text())
    assert nvda["tiles"][0]["label"] == "Last close"
    assert nvda["last_date"]
    assert (world / "site" / ".nojekyll").exists()


def test_dashboard_offline_build_inlines_everything(world):
    import json as _json

    import dashboard

    assert pipeline.daily(config.get("NVDA")) == "pass"
    page = dashboard.build(world / "offline", offline=True).read_text()
    assert dashboard.PLOTLY_CDN not in page
    inline = _json.loads(page.split("window.INLINE_DATA = ", 1)[1].split(";\n", 1)[0])
    assert {"NVDA", "shared"} <= set(inline)
    assert not (world / "offline" / "data").exists()


def test_cdn_plotly_matches_the_python_bundle():
    """The SRI hash was taken from the npm file of this version; the Python package must ship the same
    plotly.js, or the online and offline pages would differ."""
    import base64
    import hashlib

    from plotly.offline import get_plotlyjs

    import dashboard

    assert get_plotlyjs().startswith(f"/**\n* plotly.js v{dashboard.PLOTLY_VERSION}") or (
        f"v{dashboard.PLOTLY_VERSION}" in get_plotlyjs()[:200]
    )
    digest = base64.b64encode(hashlib.sha384(get_plotlyjs().encode()).digest()).decode()
    assert f"sha384-{digest}" == dashboard.PLOTLY_SRI
