"""Build the dashboard: one self contained HTML page (site/index.html) with interactive charts for every
ticker that has data in the warehouse. The daily workflow deploys it to GitHub Pages.

Sections, per ticker (switch tickers with the selector at the top):
    headline numbers, price with events marked, event study with significance, comparison with the
    sector, market and peers, monthly stats, volatility regimes, drawdowns, earnings reactions

Charts use the reference data viz palette (fixed categorical order, validated for color vision
deficiency in light and dark mode), hover tooltips, direct labels and a table beside each chart.

Usage:
    python src/dashboard.py              # writes site/index.html
"""

import argparse
import html
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
import warehouse

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
REPO_URL = "https://github.com/Duansharma/NVIDIA-Corp-Analysis"

# Reference palette: categorical slots in fixed order, light and dark steps (validated with the
# dataviz skill's validator; the light steps below 3:1 get direct labels and tables as relief)
PALETTE = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "neutral": "#c9c9c9",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "up": "#257de0",
        "down": "#ec4647",
        "ordinal": ["#84b9f3", "#2370cd", "#0e3d7e"],
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
        "neutral": "#555555",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "up": "#338ced",
        "down": "#eb6263",
        "ordinal": ["#1757ac", "#338ced", "#9dc8f7"],
    },
}
REGIME_SLOT = {"calm": 0, "normal": 1, "stressed": 2}


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.date().isoformat()
    if v is pd.NA or v is pd.NaT:
        return None
    return v


def _list(s) -> list:
    return [_clean(v) for v in (s.tolist() if hasattr(s, "tolist") else s)]


def _dates(s) -> list:
    return [pd.Timestamp(d).date().isoformat() for d in s]


def _table(df: pd.DataFrame, cols: dict) -> dict:
    """{headers, rows} for the HTML tables, with values already formatted."""
    rows = []
    for _, r in df.iterrows():
        row = []
        for c, fmt in cols.items():
            v = r.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
                row.append("")
            elif fmt == "pct":
                row.append(f"{float(v):+.1f}%")
            elif fmt == "pct2":
                row.append(f"{float(v):+.2f}%")
            elif fmt == "vol":
                row.append(f"{float(v):.0f}%")
            elif fmt == "abs":
                row.append(f"{float(v):.1f}%")
            elif fmt == "num":
                row.append(f"{float(v):.2f}")
            elif fmt == "int":
                row.append(f"{int(v)}")
            elif fmt == "sig":
                row.append("yes" if bool(v) else "no")
            elif fmt == "date":
                row.append(pd.Timestamp(v).date().isoformat())
            else:
                row.append(html.escape(str(v)))
        rows.append(row)
    return {"headers": list(cols), "rows": rows}


def _t(df, spec):
    """spec: list of (column, header, format)."""
    t = _table(df, {c: f for c, _, f in spec})
    t["headers"] = [h for _, h, _ in spec]
    return t


def _csv(path: Path) -> pd.DataFrame:
    """A CSV the analytics step wrote, or an empty frame if it's missing or empty (no earnings yet)."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def sector_section() -> tuple[dict | None, dict | None]:
    """The latest month in the sector tables: day 0 moves of every chip stock on NVIDIA's event
    days (figure) and each stock's month against SMH and NVDA (table). Same on every ticker's page."""
    comp = warehouse.read("sector_comparison")
    moves = warehouse.read("sector_event_moves")
    if comp.empty:
        return None, None
    month = comp["month"].max()
    comp = comp[comp["month"] == month].sort_values("month_return_pct")
    moves = moves[moves["month"] == month].sort_values("day0")
    order = list(config.settings()["tickers"])
    fig = None
    if not moves.empty:
        labels = {
            d: f"{pd.Timestamp(d).strftime('%b %d')} {e}" for d, e in zip(moves["day0"], moves["event"], strict=True)
        }
        x = list(dict.fromkeys(labels[d] for d in moves["day0"]))
        traces = []
        for i, t in enumerate([t for t in order if t in set(moves["ticker"])]):
            m = moves[moves["ticker"] == t]
            traces.append(
                {
                    "type": "bar",
                    "x": [labels[d] for d in m["day0"]],
                    "y": _list(m["move_pct"]),
                    "name": t,
                    "meta": {"color": f"s{i}"},
                    "customdata": _list(m["abnormal_vs_sector_pct"]),
                    "hovertemplate": f"%{{x}}<br>{t} %{{y:+.1f}}% (%{{customdata:+.1f}} vs SMH)<extra></extra>",
                }
            )
        fig = {
            "traces": traces,
            "layout": {
                "barmode": "group",
                "bargap": 0.25,
                "xaxis": {"categoryorder": "array", "categoryarray": x},
                "yaxis": {"title": f"Day 0 move in {month} (%)"},
                "hovermode": "x unified",
            },
        }
    table = _t(
        comp,
        [
            ("ticker", "Stock", "str"),
            ("month_return_pct", month, "pct"),
            ("vs_sector_pct", "vs SMH", "pct"),
            ("vs_anchor_pct", "vs NVDA", "pct"),
            ("max_drawdown_pct", "Max drawdown", "pct"),
            ("corr_month", f"Corr with NVDA, {month}", "num"),
            ("corr_before", "Corr with NVDA, prior year", "num"),
            ("beta_to_anchor", "Beta to NVDA", "num"),
        ],
    )
    return fig, table


def build_ticker(cfg) -> dict | None:
    closes = warehouse.closes_wide(tickers=cfg.market_tickers)
    # a ticker gets a page once its own pipeline has run, not just because it is someone's peer
    if closes.empty or cfg.symbol not in closes or warehouse.read("prices", "ticker = ?", [cfg.symbol]).empty:
        return None
    since = pd.Timestamp(config.settings()["prices_start"])
    sym, sector, market = cfg.symbol, cfg.sector, cfg.market_benchmark
    c = closes.loc[since:]
    close = c[sym]

    events = warehouse.read("events", "ticker = ?", [sym])
    study = warehouse.read("event_study", "ticker = ?", [sym])
    news = study[study["kind"] == "news"].sort_values("day0")
    summary = warehouse.monthly_summary_wide(sym).sort_values("month")
    regimes = warehouse.read("volatility_regimes", "ticker = ?", [sym]).sort_values("month")
    dd = warehouse.read("drawdowns", "ticker = ?", [sym]).sort_values("peak_date")
    earnings = warehouse.read("earnings_reactions", "ticker = ?", [sym]).sort_values("day0")

    # ---- headline numbers
    full = closes[sym]
    high = full.cummax()
    last = summary.iloc[-1] if not summary.empty else None
    tiles = [
        {"label": "Last close", "value": f"${close.iloc[-1]:,.2f}", "note": close.index[-1].date().isoformat()},
        {
            "label": "From all time high",
            "value": f"{(full.iloc[-1] / high.iloc[-1] - 1) * 100:+.1f}%",
            "note": f"high ${high.iloc[-1]:,.2f}",
        },
    ]
    if last is not None:
        tiles.append(
            {
                "label": f"{last['month']} so far" if not bool(last["complete"]) else last["month"],
                "value": f"{last['month_return_pct']:+.1f}%",
                "note": f"{last['stock_minus_sector_pct']:+.1f} pts vs {sector}"
                if pd.notna(last.get("stock_minus_sector_pct"))
                else "",
            }
        )
    if not regimes.empty:
        r = regimes.iloc[-1]
        tiles.append(
            {
                "label": "Volatility regime",
                "value": str(r["regime"]),
                "note": f"{r['realized_vol_annual_pct']:.0f}% annualized, {r['month']}",
            }
        )

    # ---- price with events
    ev_rows = []
    if not events.empty:
        dates = pd.DatetimeIndex(close.index)
        for _, e in events.iterrows():
            side = "right" if bool(e.get("after_close")) else "left"
            p = dates.searchsorted(pd.Timestamp(e["date"]), side=side)
            if p < len(dates) and dates[p] >= since:
                ev_rows.append(
                    {
                        "date": dates[p].date().isoformat(),
                        "close": float(close.iloc[p]),
                        "label": str(e["short"]),
                        "detail": str(e["event"]),
                    }
                )
    earn_pts = []
    for _, e in earnings.iterrows():
        d = pd.Timestamp(e["day0"])
        if d >= since and d in close.index:
            earn_pts.append(
                {
                    "date": d.date().isoformat(),
                    "close": float(close.loc[d]),
                    "label": f"Earnings ({e['raw_1d_pct']:+.1f}%)",
                }
            )
    price = {
        "traces": [
            {
                "type": "scatter",
                "mode": "lines",
                "x": _dates(close.index),
                "y": _list(close.round(2)),
                "name": f"{sym} close",
                "meta": {"color": "s0"},
                "line": {"width": 2},
                "hovertemplate": "%{x}<br>$%{y:.2f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [e["date"] for e in earn_pts],
                "y": [e["close"] for e in earn_pts],
                "name": "Earnings",
                "text": [e["label"] for e in earn_pts],
                "meta": {"color": "s1"},
                "marker": {"size": 9, "symbol": "diamond"},
                "hovertemplate": "%{x}<br>%{text}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [e["date"] for e in ev_rows],
                "y": [e["close"] for e in ev_rows],
                "name": "News event (hover for details)",
                "text": [e["label"] for e in ev_rows],
                "customdata": [e["detail"] for e in ev_rows],
                "meta": {"color": "s7"},
                "marker": {"size": 10, "symbol": "circle"},
                "hovertemplate": "%{x}<br><b>%{text}</b><br>%{customdata}<extra></extra>",
            },
        ],
        "layout": {"yaxis": {"title": "Close (USD)"}, "hovermode": "closest"},
    }

    # ---- event study
    sig = news["mm_sector_sig_0d"].fillna(False).astype(bool).tolist() if not news.empty else []
    ev_fig = {
        "traces": [
            {
                "type": "bar",
                "x": _list(news["label"]),
                "y": _list(news["stock_0d_pct"]),
                "name": f"{sym} on day 0",
                "meta": {"color": "neutral"},
                "hovertemplate": "%{x}<br>Raw move %{y:+.1f}%<extra></extra>",
            },
            {
                "type": "bar",
                "x": _list(news["label"]),
                "y": _list(news["mm_sector_car_0d_pct"]),
                "name": f"Abnormal vs {sector} (market model)",
                "meta": {"colors": ["s0" if s else "s0faint" for s in sig]},
                "text": ["significant" if s else "" for s in sig],
                "textposition": "outside",
                "showlegend": False,
                "customdata": _list(news["mm_sector_t_0d"]),
                "hovertemplate": "%{x}<br>Abnormal %{y:+.1f}%<br>t = %{customdata:.1f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [None],
                "y": [None],
                "name": f"Abnormal vs {sector}, significant",
                "meta": {"color": "s0"},
                "marker": {"symbol": "square", "size": 12},
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [None],
                "y": [None],
                "name": "not significant",
                "meta": {"color": "s0faint"},
                "marker": {"symbol": "square", "size": 12},
            },
        ],
        "layout": {"barmode": "group", "yaxis": {"title": "Day 0 return (%)"}, "hovermode": "closest"},
    }
    ev_table = _t(
        news,
        [
            ("day0", "Day 0", "date"),
            ("label", "Event", "str"),
            ("stock_0d_pct", f"{sym}", "pct"),
            ("mm_sector_car_0d_pct", f"Abnormal vs {sector}", "pct"),
            ("mm_sector_t_0d", "t", "num"),
            ("mm_sector_sig_0d", "Significant day 0", "sig"),
            ("mm_sector_car_3d_pct", "Abnormal days 0 to 3", "pct"),
            ("mm_sector_sig_3d", "Significant days 0 to 3", "sig"),
        ],
    )

    # ---- comparison (growth of 100, direct labels at line ends)
    growth = c / c.iloc[0] * 100
    comp_traces = []
    for i, t in enumerate(growth.columns):
        comp_traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "x": _dates(growth.index),
                "y": _list(growth[t].round(2)),
                "name": t,
                "meta": {"color": f"s{i}"},
                "line": {"width": 2.5 if t == sym else 1.5},
                "hovertemplate": f"{t} %{{y:.1f}}<extra></extra>",
            }
        )
    ends = growth.iloc[-1]
    gap = (growth.max().max() - growth.min().min()) * 0.045  # keep labels at least this far apart
    placed: dict[str, float] = {}
    ys = sorted(ends.items(), key=lambda kv: kv[1])
    for t, v in ys:
        y = float(v)
        if placed and y - max(placed.values()) < gap:
            y = max(placed.values()) + gap
        placed[t] = y
    end_labels = [
        {
            "x": _dates(growth.index[-1:])[0],
            "y": placed[t],
            "text": f"{t} {ends[t]:.0f}",
            "xanchor": "left",
            "yanchor": "middle",
            "showarrow": False,
            "font": {"size": 11},
        }
        for t in growth.columns
    ]
    comp = {
        "traces": comp_traces,
        "layout": {
            "yaxis": {"title": f"Growth of 100 since {since.date().isoformat()}"},
            "hovermode": "x unified",
            "annotations": end_labels,
            "margin": {"r": 80},
        },
    }

    # ---- monthly stats (last 24 months)
    m = summary.tail(24)
    monthly = {
        "traces": [
            {
                "type": "bar",
                "x": _list(m["month"]),
                "y": _list(m["month_return_pct"]),
                "name": sym,
                "meta": {"color": "s0"},
                "hovertemplate": f"%{{x}}<br>{sym} %{{y:+.1f}}%<extra></extra>",
            },
            {
                "type": "bar",
                "x": _list(m["month"]),
                "y": _list(m["sector_return_pct"]),
                "name": f"{sector} (sector)",
                "meta": {"color": "s1"},
                "hovertemplate": f"%{{x}}<br>{sector} %{{y:+.1f}}%<extra></extra>",
            },
        ],
        "layout": {"barmode": "group", "yaxis": {"title": "Monthly return (%)"}, "hovermode": "x unified"},
    }
    monthly_table = _t(
        m.iloc[::-1].head(12),
        [
            ("month", "Month", "str"),
            ("month_return_pct", "Return", "pct"),
            ("stock_minus_sector_pct", f"vs {sector}", "pct"),
            ("stock_minus_market_pct", f"vs {market}", "pct"),
            ("max_drawdown_pct", "Max drawdown", "pct"),
            ("realized_vol_annual_pct", "Volatility", "vol"),
            ("vol_regime", "Regime", "str"),
            ("big_move_days", "5%+ days", "int"),
            ("beta_vs_market", f"Beta vs {market}", "num"),
        ],
    )

    # ---- regimes
    reg_fig = {
        "traces": [
            {
                "type": "bar",
                "x": _list(regimes["month"]),
                "y": _list(regimes["realized_vol_annual_pct"]),
                "name": "Realized volatility",
                "text": _list(regimes["regime"]),
                "showlegend": False,
                "meta": {"colors": [f"o{REGIME_SLOT.get(r, 1)}" for r in regimes["regime"]]},
                "hovertemplate": "%{x}<br>%{y:.0f}% annualized<br>%{text}<extra></extra>",
            }
        ]
        + [
            {
                "type": "scatter",
                "mode": "markers",
                "x": [None],
                "y": [None],
                "name": name,
                "meta": {"color": f"o{slot}"},
                "marker": {"symbol": "square", "size": 12},
            }
            for name, slot in REGIME_SLOT.items()
        ],
        "layout": {"yaxis": {"title": "Realized volatility (%, annualized)"}, "hovermode": "closest", "bargap": 0.15},
    }
    reg_summary = _csv(cfg.path("regime_summary.csv"))
    reg_table = (
        _t(
            reg_summary,
            [
                ("regime", "Regime", "str"),
                ("months", "Months", "int"),
                ("avg_vol_pct", "Avg volatility", "vol"),
                ("avg_next_1m_return_pct", "Next month, avg", "pct"),
                ("next_1m_positive_pct", "Next month up (%)", "int"),
                ("avg_next_3m_return_pct", "Next 3 months, avg", "pct"),
            ],
        )
        if not reg_summary.empty
        else None
    )

    # ---- drawdowns
    under = (full / full.cummax() - 1) * 100
    dd_fig = {
        "traces": [
            {
                "type": "scatter",
                "mode": "lines",
                "x": _dates(under.index),
                "y": _list(under.round(2)),
                "name": "Below previous high",
                "fill": "tozeroy",
                "meta": {"color": "down"},
                "line": {"width": 1.5},
                "hovertemplate": "%{x}<br>%{y:.1f}% below the high<extra></extra>",
            }
        ],
        "layout": {"yaxis": {"title": "Below previous high (%)"}, "hovermode": "x unified"},
    }
    dd_table = _t(
        dd.sort_values("depth_pct").head(8),
        [
            ("peak_date", "Peak", "date"),
            ("trough_date", "Trough", "date"),
            ("depth_pct", "Depth", "pct"),
            ("days_to_trough", "Days to trough", "int"),
            ("days_to_recover", "Days to recover", "int"),
            ("status", "Status", "str"),
        ],
    )

    # ---- earnings
    e_sig = earnings["mm_sig_1d"].fillna(False).astype(bool).tolist() if not earnings.empty else []
    earn_fig = {
        "traces": [
            {
                "type": "bar",
                "x": _list(pd.to_datetime(earnings["day0"]).dt.strftime("%b %Y")),
                "y": _list(earnings["raw_1d_pct"]),
                "name": "Next session",
                "meta": {"color": "neutral"},
                "hovertemplate": "%{x}<br>%{y:+.1f}%<extra></extra>",
            },
            {
                "type": "bar",
                "x": _list(pd.to_datetime(earnings["day0"]).dt.strftime("%b %Y")),
                "y": _list(earnings["mm_car_1d_pct"]),
                "name": f"Abnormal vs {sector}",
                "meta": {"colors": ["s0" if s else "s0faint" for s in e_sig]},
                "customdata": _list(earnings["mm_t_1d"]),
                "showlegend": False,
                "hovertemplate": "%{x}<br>Abnormal %{y:+.1f}%<br>t = %{customdata:.1f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [None],
                "y": [None],
                "name": f"Abnormal vs {sector}, significant",
                "meta": {"color": "s0"},
                "marker": {"symbol": "square", "size": 12},
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [None],
                "y": [None],
                "name": "not significant",
                "meta": {"color": "s0faint"},
                "marker": {"symbol": "square", "size": 12},
            },
        ],
        "layout": {
            "barmode": "group",
            "yaxis": {"title": "Return (%)"},
            "hovermode": "closest",
            "xaxis": {"type": "category", "tickangle": -60, "tickfont": {"size": 10}},
            "margin": {"b": 80},
        },
    }
    earn_summary = _csv(cfg.path("earnings_summary.csv"))
    earn_table = (
        _t(
            earn_summary,
            [
                ("group", "Releases", "str"),
                ("releases", "Count", "int"),
                ("avg_move_pct", "Avg move", "pct"),
                ("avg_abs_move_pct", "Avg size", "abs"),
                ("up_pct", "Up (%)", "int"),
                ("significant_1d", "Significant", "int"),
            ],
        )
        if not earn_summary.empty
        else None
    )

    sector_fig, sector_table = sector_section()
    return {
        "symbol": sym,
        "name": cfg.name,
        "sector": sector,
        "market": market,
        "tiles": tiles,
        "figures": {
            "price": price,
            "events": ev_fig,
            "comparison": comp,
            "monthly": monthly,
            "regimes": reg_fig,
            "drawdowns": dd_fig,
            "earnings": earn_fig,
            "sector": sector_fig,
        },
        "tables": {
            "events": ev_table,
            "monthly": monthly_table,
            "regimes": reg_table,
            "drawdowns": dd_table,
            "earnings": earn_table,
            "sector": sector_table,
        },
    }


SECTIONS = [
    (
        "price",
        "Price and events",
        "Daily close with news events and earnings marked. Hover a marker for what happened.",
        None,
    ),
    (
        "events",
        "How much of each move was company specific",
        "Raw day 0 move next to the abnormal return from the market model (the move beyond what the sector predicts). "
        "Solid bars are significant at 5%; faded bars are not.",
        "events",
    ),
    (
        "comparison",
        "Against the sector, the market and peers",
        "Growth of 100 for each ticker since the start of the data.",
        None,
    ),
    (
        "monthly",
        "Monthly stats",
        "Monthly return for the stock and its sector. The table has the last 12 months.",
        "monthly",
    ),
    (
        "regimes",
        "Volatility regimes",
        "Each month's realized volatility, labeled calm, normal or stressed against all months since 2018. "
        "The table shows what followed each regime.",
        "regimes",
    ),
    (
        "drawdowns",
        "Drawdowns",
        "How far the stock was below its previous high on each day. The table lists the deepest falls.",
        "drawdowns",
    ),
    (
        "earnings",
        "Earnings reactions",
        "Every quarterly earnings release: the next session's move and the abnormal move vs the sector. "
        "Solid bars are significant at 5%.",
        "earnings",
    ),
    (
        "sector",
        "Did NVIDIA's selloff spread? The chip sector",
        "Every chip stock's move on the days of NVIDIA's news in the last complete month (hover for the move "
        "beyond SMH), and each stock's month against SMH and NVDA. Correlation is of daily returns with NVDA.",
        "sector",
    ),
]


def render(payloads: list[dict], generated: str) -> str:
    from plotly.offline import get_plotlyjs

    sections = "\n".join(
        f'<section id="{key}"><h2>{title}</h2><p class="note">{note}</p><div class="chart" id="chart-{key}"></div>'
        + (f'<div class="table-wrap" id="table-{tkey}"></div>' if tkey else "")
        + "</section>"
        for key, title, note, tkey in SECTIONS
    )
    options = "".join(
        f'<option value="{p["symbol"]}">{p["symbol"]} ({html.escape(p["name"])})</option>' for p in payloads
    )
    data = json.dumps({p["symbol"]: p for p in payloads}, separators=(",", ":"), default=_clean)
    palette = json.dumps(PALETTE)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVIDIA Corp Analysis dashboard</title>
<style>
.viz-root {{ color-scheme: light; --surface: #ffffff; --page: #f7f7f7; --text: #191919; --muted: #666666; --line: #e6e6e6; }}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{ color-scheme: dark; --surface: #191919; --page: #111111; --text: #efefef; --muted: #9c9c9c; --line: #333333; }}
}}
:root[data-theme="dark"] .viz-root {{ color-scheme: dark; --surface: #191919; --page: #111111; --text: #efefef; --muted: #9c9c9c; --line: #333333; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; }}
.viz-root {{ background: var(--page); color: var(--text); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; min-height: 100vh; }}
header, main, footer {{ max-width: 1100px; margin: 0 auto; padding: 0 20px; }}
header {{ padding-top: 28px; }}
h1 {{ font-size: 26px; margin: 0 0 4px; }}
h2 {{ font-size: 18px; margin: 0 0 4px; }}
.sub, .note, footer {{ color: var(--muted); }}
.note {{ margin: 0 0 10px; font-size: 14px; }}
.controls {{ display: flex; gap: 12px; align-items: center; margin: 16px 0; flex-wrap: wrap; }}
select, button {{ font: inherit; color: var(--text); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 6px 10px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 20px; }}
.tile, section {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }}
.tile {{ padding: 12px 14px; }}
.tile .label {{ color: var(--muted); font-size: 13px; }}
.tile .value {{ font-size: 26px; font-weight: 600; }}
.tile .tnote {{ color: var(--muted); font-size: 13px; }}
section {{ padding: 16px 18px; margin-bottom: 18px; }}
.chart {{ width: 100%; height: 380px; }}
.table-wrap {{ overflow-x: auto; margin-top: 10px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
th {{ color: var(--muted); font-weight: 500; }}
footer {{ padding-bottom: 30px; font-size: 13px; }}
a {{ color: inherit; }}
</style>
</head>
<body>
<div class="viz-root">
<header>
  <h1 id="title">NVIDIA Corp Analysis</h1>
  <div class="sub">An automated pipeline: daily prices, SEC filings and news events, analyzed every weekday after the market closes.
  Code and data on <a href="{REPO_URL}">GitHub</a>.</div>
  <div class="controls">
    <label for="ticker">Ticker</label>
    <select id="ticker">{options}</select>
    <button id="theme" type="button">Toggle dark mode</button>
  </div>
  <div class="tiles" id="tiles"></div>
</header>
<main>{sections}</main>
<footer>Data: Yahoo Finance (prices), SEC EDGAR (filings), hand curated news events. Updated {generated}.
Not investment advice. <a href="{REPO_URL}">Source</a> · <a href="dbt/">dbt models and lineage</a></footer>
</div>
<script>{get_plotlyjs()}</script>
<script>
const DATA = {data};
const PALETTE = {palette};
const tableKeys = {json.dumps({k: t for k, _, _, t in SECTIONS})};

function mode() {{
  const forced = document.documentElement.getAttribute("data-theme");
  if (forced) return forced;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}}
function faint(hex) {{ return hex + "4d"; }}
function role(r, p) {{
  if (!r) return undefined;
  if (r.startsWith("s")) {{ const i = parseInt(r.slice(1)); const c = p.series[i % p.series.length]; return r.endsWith("faint") ? faint(c) : c; }}
  if (r.startsWith("o")) return p.ordinal[parseInt(r.slice(1))];
  return p[r];
}}
function themed(fig, p) {{
  const traces = JSON.parse(JSON.stringify(fig.traces)).map(t => {{
    const m = t.meta || {{}};
    const color = m.colors ? m.colors.map(r => role(r, p)) : role(m.color, p);
    if (t.type === "bar") t.marker = Object.assign({{}}, t.marker, {{ color }});
    else {{ t.line = Object.assign({{}}, t.line, {{ color }}); t.marker = Object.assign({{}}, t.marker, {{ color, line: {{ color: p.surface, width: t.x && t.x[0] === null ? 0 : 2 }} }});
      if (t.fill) t.fillcolor = faint(color); }}
    if (m.textcolor) t.textfont = Object.assign({{}}, t.textfont, {{ color: p.text }});
    if (t.type === "bar" && t.text) t.textfont = Object.assign({{}}, t.textfont, {{ color: p.muted, size: 10 }});
    return t;
  }});
  const base = {{
    paper_bgcolor: p.surface, plot_bgcolor: p.surface, font: {{ color: p.text, family: "system-ui, sans-serif", size: 12 }},
    margin: {{ l: 60, r: 30, t: 10, b: 50 }}, legend: {{ orientation: "h", y: 1.12, x: 0 }},
    xaxis: {{ gridcolor: p.grid, linecolor: p.grid, zerolinecolor: p.neutral }},
    yaxis: {{ gridcolor: p.grid, linecolor: p.grid, zerolinecolor: p.neutral }},
    hoverlabel: {{ bgcolor: p.surface, bordercolor: p.neutral, font: {{ color: p.text }} }}
  }};
  const layout = JSON.parse(JSON.stringify(fig.layout));
  for (const k of ["xaxis", "yaxis"]) layout[k] = Object.assign({{}}, base[k], layout[k] || {{}});
  if (layout.annotations) layout.annotations.forEach((a, i) => {{ a.font = Object.assign({{}}, a.font, {{ color: traces[i] ? (traces[i].line || {{}}).color : p.text }}); }});
  if (layout.margin) layout.margin = Object.assign({{}}, base.margin, layout.margin);
  return {{ traces, layout: Object.assign(base, layout) }};
}}
function renderTable(el, t) {{
  if (!el) return;
  if (!t || !t.rows.length) {{ el.innerHTML = ""; return; }}
  el.innerHTML = "<table><thead><tr>" + t.headers.map(h => "<th>" + h + "</th>").join("") + "</tr></thead><tbody>" +
    t.rows.map(r => "<tr>" + r.map(v => "<td>" + v + "</td>").join("") + "</tr>").join("") + "</tbody></table>";
}}
function draw() {{
  const sym = document.getElementById("ticker").value;
  const d = DATA[sym];
  const p = PALETTE[mode()];
  document.getElementById("title").textContent = d.name + " (" + sym + ")";
  document.getElementById("tiles").innerHTML = d.tiles.map(t =>
    '<div class="tile"><div class="label">' + t.label + '</div><div class="value">' + t.value + '</div><div class="tnote">' + t.note + '</div></div>').join("");
  for (const [key, fig] of Object.entries(d.figures)) {{
    if (!fig) {{ Plotly.purge("chart-" + key); continue; }}
    const f = themed(fig, p);
    Plotly.react("chart-" + key, f.traces, f.layout, {{ responsive: true, displaylogo: false }});
  }}
  for (const [key, tkey] of Object.entries(tableKeys)) if (tkey) renderTable(document.getElementById("table-" + tkey), d.tables[tkey]);
}}
document.getElementById("ticker").addEventListener("change", draw);
document.getElementById("theme").addEventListener("click", () => {{
  document.documentElement.setAttribute("data-theme", mode() === "dark" ? "light" : "dark"); draw();
}});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
draw();
</script>
</body>
</html>
"""


def build(out_dir: Path = SITE) -> Path:
    tickers = [*config.tracked(), *[t for t in config.settings()["tickers"] if t not in config.tracked()]]
    payloads = [p for p in (build_ticker(config.get(t)) for t in tickers) if p]
    if not payloads:
        raise SystemExit("No ticker has data in the warehouse yet")
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "index.html"
    out.write_text(render(payloads, generated))
    (out_dir / ".nojekyll").write_text("")
    print(f"Dashboard for {', '.join(p['symbol'] for p in payloads)}: {out} ({out.stat().st_size // 1024} KB)")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(SITE))
    args = p.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
