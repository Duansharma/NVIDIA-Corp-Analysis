"""Three longer view analyses for a ticker, read from the warehouse.

    Volatility regimes   each month's realized volatility labeled calm, normal or stressed by its
                         percentile across all complete months, and the returns that followed each regime
    Drawdowns            every fall of at least 10% from a high: peak, trough, depth, trading days to
                         the trough and to recover, or still open
    Earnings reactions   every quarterly earnings release (8-K item 2.02); the next session's move and
                         the 3 day move (days 0 to 2), raw, minus the sector, and from the market model

Writes, to the ticker's data_dir and charts_dir:
    volatility_regimes.csv, regime_summary.csv, drawdowns.csv, earnings_reactions.csv,
    earnings_summary.csv, volatility_regimes.png, drawdowns.png, earnings_reactions.png

Usage:
    python src/analytics.py --ticker NVDA
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

REGIMES = ["calm", "normal", "stressed"]
REGIME_COLORS = {"calm": "#3c9d5d", "normal": "#8a8f98", "stressed": "#d9534f"}


def _a(name):
    return config.settings()["analytics"][name]


# ---------------------------------------------------------------- volatility regimes


def monthly_volatility(close: pd.Series, last_session: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per calendar month: trading days, return, annualized realized volatility, and whether the
    month is complete (its last NYSE session is in the data)."""
    from quality import sessions

    close = close.dropna().sort_index()
    rets = close.pct_change()
    month = close.index.to_period("M")
    df = pd.DataFrame(
        {
            "trading_days": close.groupby(month).size(),
            "close": close.groupby(month).last(),
            "realized_vol_annual_pct": rets.groupby(month).std() * np.sqrt(252) * 100,
        }
    )
    df["return_pct"] = df["close"].pct_change() * 100
    last_session = last_session or close.index[-1]
    complete = []
    for m in df.index:
        month_sessions = sessions(m.start_time.normalize(), m.end_time.normalize())
        complete.append(len(month_sessions) > 0 and month_sessions[-1] <= close.index[-1])
    df["complete"] = complete
    df.index = df.index.astype(str)
    df.index.name = "month"
    return df.drop(columns="close")


def volatility_regimes(close: pd.Series, percentiles: tuple[float, float] = (33.3, 66.7)) -> tuple[pd.DataFrame, dict]:
    """Label months by realized volatility. Cutoffs are percentiles of the complete months, so they use
    the whole sample (a description of the past, not a forecast)."""
    df = monthly_volatility(close)
    done = df.loc[df["complete"], "realized_vol_annual_pct"].dropna()
    low, high = np.percentile(done, percentiles)
    df["regime"] = np.where(
        df["realized_vol_annual_pct"] < low,
        "calm",
        np.where(df["realized_vol_annual_pct"] > high, "stressed", "normal"),
    )
    df.loc[df["realized_vol_annual_pct"].isna(), "regime"] = None
    r = df["return_pct"] / 100
    df["next_1m_return_pct"] = r.shift(-1) * 100
    df["next_3m_return_pct"] = ((1 + r.shift(-1)) * (1 + r.shift(-2)) * (1 + r.shift(-3)) - 1) * 100
    # a following month that hasn't finished yet isn't a real outcome
    incomplete_next = ~df["complete"].shift(-1, fill_value=False).astype(bool)
    df.loc[incomplete_next, "next_1m_return_pct"] = np.nan
    df.loc[~df["complete"].shift(-3, fill_value=False).astype(bool), "next_3m_return_pct"] = np.nan
    df = df.iloc[1:]  # the first month has no prior close, so no return
    return df.round(2), {"calm_below": round(float(low), 1), "stressed_above": round(float(high), 1)}


def regime_summary(regimes: pd.DataFrame) -> pd.DataFrame:
    done = regimes[regimes["complete"]]
    rows = []
    for name in REGIMES:
        g = done[done["regime"] == name]
        nxt = g["next_1m_return_pct"].dropna()
        rows.append(
            {
                "regime": name,
                "months": len(g),
                "avg_vol_pct": round(g["realized_vol_annual_pct"].mean(), 1) if len(g) else np.nan,
                "avg_return_pct": round(g["return_pct"].mean(), 2) if len(g) else np.nan,
                "avg_next_1m_return_pct": round(nxt.mean(), 2) if len(nxt) else np.nan,
                "next_1m_positive_pct": round((nxt > 0).mean() * 100, 0) if len(nxt) else np.nan,
                "avg_next_3m_return_pct": round(g["next_3m_return_pct"].dropna().mean(), 2)
                if g["next_3m_return_pct"].notna().any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drawdowns


def drawdowns(close: pd.Series, min_pct: float = 10.0) -> pd.DataFrame:
    """Every peak to recovery episode whose trough is at least min_pct below the peak. Trading day
    counts come from positions in the series. An episode not yet back to its peak is 'open'."""
    close = close.dropna().sort_index()
    dates, values = close.index, close.to_numpy()
    episodes, peak_i, trough_i = [], 0, 0
    in_dd = False

    def record(recover_i):
        depth = (values[trough_i] / values[peak_i] - 1) * 100
        if round(depth, 6) <= -min_pct:  # rounded so an exact 10% fall counts despite float error
            episodes.append(
                {
                    "peak_date": dates[peak_i].date().isoformat(),
                    "peak_close": round(float(values[peak_i]), 2),
                    "trough_date": dates[trough_i].date().isoformat(),
                    "trough_close": round(float(values[trough_i]), 2),
                    "depth_pct": round(float(depth), 2),
                    "days_to_trough": int(trough_i - peak_i),
                    "recovery_date": dates[recover_i].date().isoformat() if recover_i is not None else None,
                    "days_to_recover": int(recover_i - trough_i) if recover_i is not None else None,
                    "total_days": int((recover_i if recover_i is not None else len(values) - 1) - peak_i),
                    "status": "recovered" if recover_i is not None else "open",
                }
            )

    for i in range(1, len(values)):
        if values[i] >= values[peak_i]:
            if in_dd:
                record(i)
                in_dd = False
            peak_i = trough_i = i
        else:
            in_dd = True
            if values[i] < values[trough_i]:
                trough_i = i
    if in_dd:
        record(None)
    cols = [
        "peak_date",
        "peak_close",
        "trough_date",
        "trough_close",
        "depth_pct",
        "days_to_trough",
        "recovery_date",
        "days_to_recover",
        "total_days",
        "status",
    ]
    df = pd.DataFrame(episodes, columns=cols)
    df["days_to_recover"] = df["days_to_recover"].astype("Int64")
    return df


# ---------------------------------------------------------------- earnings reactions


def earnings_dates(filings: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    if filings is None or filings.empty:
        return pd.DataFrame(columns=["filing_date", "accepted_time_et", "after_close"])
    codes = filings["items"].fillna("").astype(str)
    mask = codes.apply(lambda s: any(i in [c.strip() for c in s.split(",")] for i in items))
    out = filings.loc[mask, ["filing_date", "accepted_time_et", "after_close"]].copy()
    out["filing_date"] = pd.to_datetime(out["filing_date"])
    out["after_close"] = out["after_close"].astype(str).str.lower().isin(["true", "1", "yes"])
    return out.drop_duplicates("filing_date").sort_values("filing_date").reset_index(drop=True)


def earnings_from_events(events: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    """Event log rows labelled "Earnings", shaped like earnings filings so the same code can use them."""
    cols = ["filing_date", "accepted_time_et", "after_close", "items"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    e = events[events["short"].astype(str).str.strip().str.lower() == "earnings"]
    return pd.DataFrame(
        {
            "filing_date": pd.to_datetime(e["date"]),
            "accepted_time_et": "",
            "after_close": e["after_close"],
            "items": items[0] if items else "2.02",
        }
    ).reset_index(drop=True)


def earnings_reactions(
    closes: pd.DataFrame, filings: pd.DataFrame, sector: str, items: list[str] | None = None
) -> pd.DataFrame:
    """The stock is the first column of closes. Day 0 is the next session for releases after the close.
    1 day = day 0; 3 day = days 0 to 2. Abnormal = minus the sector over the same days; the market
    model fit leaves out the days around the other earnings releases."""
    from event_study import _mm_setting, market_model

    closes.columns[0]
    dates = pd.DatetimeIndex(closes.index)
    px = closes.to_numpy()
    rets = closes.pct_change().to_numpy()
    s_col, b_col = 0, list(closes.columns).index(sector)
    er = earnings_dates(filings, items or _a("earnings_items"))
    pos = [int(dates.searchsorted(r.filing_date, side="right" if r.after_close else "left")) for r in er.itertuples()]
    lo, hi = _mm_setting("exclude_window")
    mm_args = dict(
        estimation_days=_mm_setting("estimation_days"),
        gap_days=_mm_setting("gap_days"),
        min_obs=_mm_setting("min_obs"),
        alpha=_mm_setting("significance"),
        horizons=(0, 2),
    )

    def window(col, p, h):
        if p < 1 or p + h >= len(dates):
            return np.nan
        return (px[p + h, col] / px[p - 1, col] - 1) * 100

    rows = []
    for r, p in zip(er.itertuples(), pos, strict=True):
        if p >= len(dates) or p < 1:
            continue
        others = {q for o in pos if o != p for q in range(o + lo, o + hi + 1)}
        fit = market_model(rets[:, s_col], rets[:, b_col], p, others, **mm_args)
        raw1, raw3 = window(s_col, p, 0), window(s_col, p, 2)
        sec1, sec3 = window(b_col, p, 0), window(b_col, p, 2)
        rows.append(
            {
                "filing_date": r.filing_date.date().isoformat(),
                "accepted_time_et": r.accepted_time_et,
                "day0": dates[p].date().isoformat(),
                "quarter": f"{dates[p].year} Q{(dates[p].month - 1) // 3 + 1}",
                "raw_1d_pct": raw1,
                "raw_3d_pct": raw3,
                "sector_1d_pct": sec1,
                "sector_3d_pct": sec3,
                "abn_1d_pct": raw1 - sec1,
                "abn_3d_pct": raw3 - sec3,
                "mm_beta": fit["beta"],
                "mm_n": fit["n"],
                "mm_car_1d_pct": fit["car_0d_pct"],
                "mm_t_1d": fit["t_0d"],
                "mm_sig_1d": fit["sig_0d"],
                "mm_car_3d_pct": fit["car_2d_pct"],
                "mm_t_3d": fit["t_2d"],
                "mm_sig_3d": fit["sig_2d"],
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    num = [c for c in df.select_dtypes("number").columns if c != "mm_n"]
    df[num] = df[num].round(2)
    df["mm_n"] = df["mm_n"].astype("Int64")
    return df


def earnings_summary(er: pd.DataFrame, recent: int = 4) -> pd.DataFrame:
    if er.empty:
        return pd.DataFrame()

    def stats(g, label):
        r = g["raw_1d_pct"].dropna()
        return {
            "group": label,
            "releases": len(g),
            "avg_move_pct": round(r.mean(), 2),
            "avg_abs_move_pct": round(r.abs().mean(), 2),
            "up_pct": round((r > 0).mean() * 100, 0),
            "avg_abnormal_1d_pct": round(g["mm_car_1d_pct"].dropna().mean(), 2),
            "significant_1d": int(g["mm_sig_1d"].fillna(False).sum()),
            "avg_3d_move_pct": round(g["raw_3d_pct"].dropna().mean(), 2),
        }

    return pd.DataFrame(
        [stats(er, "all"), stats(er.tail(recent), f"last {recent}"), stats(er.iloc[:-recent], f"before last {recent}")]
    )


# ---------------------------------------------------------------- charts


def plot_regimes(reg: pd.DataFrame, cuts: dict, out: Path, symbol: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(reg))
    from matplotlib.colors import to_rgba

    colors = [
        to_rgba(REGIME_COLORS.get(r, "#cccccc"), 1.0 if done else 0.4)
        for r, done in zip(reg["regime"], reg["complete"], strict=True)
    ]
    ax1.bar(x, reg["realized_vol_annual_pct"], color=colors)
    for k, ls in (("calm_below", "--"), ("stressed_above", "--")):
        ax1.axhline(cuts[k], color="black", linewidth=0.7, linestyle=ls)
    ax1.set_ylabel("Realized vol (%, annualized)")
    ax1.set_title(
        f"{symbol} monthly volatility regimes (calm < {cuts['calm_below']}%, stressed > {cuts['stressed_above']}%)"
    )
    for name, c in REGIME_COLORS.items():
        ax1.bar(np.nan, np.nan, color=c, label=name)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)
    nxt = reg["next_1m_return_pct"]
    ax2.bar(x, nxt.fillna(0), color=["#3c9d5d" if v > 0 else "#d9534f" for v in nxt.fillna(0)])
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_ylabel("Next month (%)")
    step = max(1, len(reg) // 16)
    ax2.set_xticks(x[::step])
    ax2.set_xticklabels(reg.index[::step], rotation=45, fontsize=7)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_drawdowns(close: pd.Series, dd: pd.DataFrame, out: Path, symbol: str) -> None:
    close = close.dropna()
    under = (close / close.cummax() - 1) * 100
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(under.index, under, 0, color="#d9534f", alpha=0.35)
    ax.plot(under.index, under, color="#d9534f", linewidth=0.8)
    for row in dd.nsmallest(5, "depth_pct").itertuples():
        t = pd.Timestamp(row.trough_date)
        ax.annotate(
            f"{row.depth_pct:.0f}%",
            (t, row.depth_pct),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("Below previous high (%)")
    ax.set_title(f"{symbol} drawdowns ({len(dd)} of {int(_a('drawdown_min_pct'))}% or more; five deepest labeled)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_earnings(er: pd.DataFrame, out: Path, symbol: str, sector: str) -> None:
    if er.empty:
        return
    x = np.arange(len(er))
    fig, ax = plt.subplots(figsize=(max(10, len(er) * 0.35), 5))
    ax.bar(x - 0.2, er["raw_1d_pct"], 0.4, color="#2a6fdb", label=f"{symbol} next session (raw)")
    sig = er["mm_sig_1d"].fillna(False).astype(bool)
    for xi, v, s in zip(x + 0.2, er["mm_car_1d_pct"], sig, strict=True):
        if pd.notna(v):
            ax.bar(xi, v, 0.4, color="#f0ad4e", alpha=1 if s else 0.3, hatch=None if s else "//", edgecolor="#f0ad4e")
            if s:
                ax.annotate("*", (xi, v), ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
    ax.bar(np.nan, np.nan, color="#f0ad4e", label=f"Abnormal vs {sector} (market model; * significant)")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(er["quarter"], rotation=60, fontsize=7)
    ax.set_ylabel("Return (%)")
    ax.set_title(f"{symbol} reaction to every earnings release")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- run


def regime_for(ticker: str, month: str, root: Path | None = None) -> str | None:
    import warehouse

    df = warehouse.read("volatility_regimes", "ticker = ? AND month = ?", [ticker, month], root)
    return None if df.empty else df["regime"].iloc[0]


def run(cfg) -> dict:
    import warehouse

    closes = warehouse.closes_wide(tickers=[cfg.symbol, cfg.sector])
    if closes.empty:
        print(f"{cfg.symbol}: no closes in the warehouse yet, skipping analytics")
        return {}
    close = closes[cfg.symbol]
    cfg.ensure_dirs()

    reg, cuts = volatility_regimes(close, tuple(_a("regime_percentiles")))
    summary = regime_summary(reg)
    warehouse.replace("volatility_regimes", reg.reset_index(), cfg.symbol)
    reg.to_csv(cfg.path("volatility_regimes.csv"))
    summary.to_csv(cfg.path("regime_summary.csv"), index=False)
    plot_regimes(reg, cuts, cfg.chart("volatility_regimes.png"), cfg.symbol)

    dd = drawdowns(close, _a("drawdown_min_pct"))
    warehouse.replace("drawdowns", dd, cfg.symbol)
    dd.to_csv(cfg.path("drawdowns.csv"), index=False)
    plot_drawdowns(close, dd, cfg.chart("drawdowns.png"), cfg.symbol)

    filings = warehouse.read("filings", "ticker = ?", [cfg.symbol])
    if earnings_dates(filings, _a("earnings_items")).empty:
        # a foreign private issuer such as TSMC files 6-K, not 8-K item 2.02, so its results dates
        # come from the event log instead (rows whose short label is "Earnings")
        filings = earnings_from_events(warehouse.read("events", "ticker = ?", [cfg.symbol]), _a("earnings_items"))
    er = earnings_reactions(closes, filings, cfg.sector)
    if not er.empty:
        warehouse.replace("earnings_reactions", er, cfg.symbol)
    er.to_csv(cfg.path("earnings_reactions.csv"), index=False)
    earnings_summary(er).to_csv(cfg.path("earnings_summary.csv"), index=False)
    plot_earnings(er, cfg.chart("earnings_reactions.png"), cfg.symbol, cfg.sector)

    open_dd = dd[dd["status"] == "open"]
    print(
        f"{cfg.symbol}: {len(reg)} months ({', '.join(f'{r} {int((reg.regime == r).sum())}' for r in REGIMES)}), "
        f"{len(dd)} drawdowns of {int(_a('drawdown_min_pct'))}%+"
        f"{f' (open: {open_dd.depth_pct.iloc[-1]}%)' if len(open_dd) else ''}, {len(er)} earnings releases"
    )
    return {"regimes": reg, "cuts": cuts, "drawdowns": dd, "earnings": er}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker")
    args = p.parse_args()
    run(config.get(args.ticker))


if __name__ == "__main__":
    main()
