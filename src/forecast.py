"""Forecast next month's realized volatility and backtest the forecasts honestly.

At the end of each complete month t, three forecasts are made for month t+1's realized volatility
(the standard deviation of daily returns, annualized, in percent):

    naive   this month's volatility carries over (the baseline to beat)
    garch   GARCH(1,1) with a constant mean, fit on every daily return up to the end of month t
            (arch package), with the variance forecast averaged over the trading days in month t+1
    ridge   ridge regression on log volatility. Features known at the end of month t: this month's,
            last month's, the 3 and 6 month average volatility, SPY's volatility, the drawdown from
            the running high, the month's return and log(1 + logged events). It is trained only on
            months whose outcome was known by the end of month t, and a feature outside the range
            seen in training is clipped to it, as is the forecast itself.

Walk forward with no look ahead: every forecast is refit from data up to its origin month, and the
backtest starts once there are 18 months of history (mid 2019 for data from 2018). The month after
the latest complete one gets a live forecast with no actual yet.

Scores per ticker and model: RMSE and MAE in volatility points, both as a ratio to the naive
baseline (below 1 beats it), the mean error (bias), a Diebold Mariano p value for whether the gain
over the baseline could be luck, and how often the forecast lands in the same calm, normal or
stressed regime as the actual month. The regime cutoffs are the 33.3rd and 66.7th
percentiles of complete months up to the origin, so they don't peek either.

Writes the vol_forecasts and vol_forecast_scores tables, vol_forecast_scores.csv and
charts/vol_forecast.png.

Usage:
    python src/forecast.py [--ticker AMD]
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

MODELS = ("naive", "garch", "ridge")
MIN_HISTORY_MONTHS = 18  # first origin needs this many months of volatility behind it
MIN_TRAIN_ROWS = 12  # the ridge model needs this many known outcomes to fit
RIDGE_ALPHA = 1.0
FEATURES = ["lv0", "lv1", "lv3", "lv6", "spy_lv", "drawdown", "month_return", "events"]


# the models


@dataclass
class GarchFit:
    mu: float
    omega: float
    alpha: float
    beta: float
    forecast_vol_pct: float  # annualized, percent


def garch_forecast(returns_pct: pd.Series, horizon: int) -> GarchFit:
    """Fit GARCH(1,1) to daily returns in percent and forecast the average variance over the next
    `horizon` sessions, annualized to a volatility in percent."""
    from arch import arch_model

    r = returns_pct.dropna()
    model = arch_model(r, mean="constant", vol="garch", p=1, q=1, dist="normal", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(disp="off", show_warning=False)
    var = res.forecast(horizon=horizon, reindex=False).variance.to_numpy()[-1]
    p = res.params
    return GarchFit(
        float(p["mu"]),
        float(p["omega"]),
        float(p["alpha[1]"]),
        float(p["beta[1]"]),
        float(np.sqrt(var.mean() * 252)),
    )


def ridge_forecast(train: pd.DataFrame, x: pd.Series, alpha: float = RIDGE_ALPHA) -> float:
    """Fit ridge on standardized features to log volatility and predict for one row."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(train[FEATURES].to_numpy(), np.log(train["target"].to_numpy()))
    # a feature far outside anything seen in training (a month with many more logged events, say)
    # would push a linear model anywhere, so it is clipped to the training range first
    lo, hi = train[FEATURES].min(), train[FEATURES].max()
    row = x[FEATURES].astype(float).clip(lo, hi).to_numpy().reshape(1, -1)
    # and the forecast stays within the range of volatility the model was trained on
    pred = float(np.exp(model.predict(row)[0]))
    return float(np.clip(pred, train["target"].min(), train["target"].max()))


def regime(vol: float, low: float, high: float) -> str:
    return "calm" if vol < low else "stressed" if vol > high else "normal"


# the data


def monthly_features(
    close: pd.Series, market_close: pd.Series | None = None, event_dates: pd.Series | None = None
) -> pd.DataFrame:
    """One row per month with its volatility, completeness and the features known at its end."""
    from analytics import monthly_volatility

    close = close.dropna().sort_index()
    m = monthly_volatility(close)
    vol = m["realized_vol_annual_pct"]
    f = pd.DataFrame(index=m.index)
    f["vol"] = vol
    f["complete"] = m["complete"]
    f["sessions"] = m["trading_days"]
    f["lv0"] = np.log(vol)
    f["lv1"] = np.log(vol.shift(1))
    f["lv3"] = np.log(vol.rolling(3).mean())
    f["lv6"] = np.log(vol.rolling(6).mean())
    if market_close is not None and not market_close.dropna().empty:
        mv = monthly_volatility(market_close.dropna().sort_index())["realized_vol_annual_pct"]
        f["spy_lv"] = np.log(mv.reindex(f.index))
    else:
        f["spy_lv"] = 0.0
    month = close.index.to_period("M").astype(str)
    f["drawdown"] = (close / close.cummax() - 1).groupby(month).last()
    f["month_return"] = m["return_pct"].fillna(0) / 100
    if event_dates is not None and len(event_dates):
        counts = pd.to_datetime(event_dates).dt.to_period("M").astype(str).value_counts()
        f["events"] = np.log1p(counts.reindex(f.index).fillna(0))
    else:
        f["events"] = 0.0
    return f


def _target_sessions(target_month: str) -> int:
    from quality import sessions

    p = pd.Period(target_month, "M")
    return max(len(sessions(p.start_time.normalize(), p.end_time.normalize())), 1)


def walk_forward(
    close: pd.Series,
    market_close: pd.Series | None = None,
    event_dates: pd.Series | None = None,
    percentiles: tuple[float, float] = (33.3, 66.7),
    min_history: int = MIN_HISTORY_MONTHS,
    models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """Forecast every month after the first `min_history` from data up to the month before it.

    Returns one row per target month and model. The last row per model is the live forecast for the
    month after the latest complete one (actual is NaN until that month ends)."""
    close = close.dropna().sort_index()
    feats = monthly_features(close, market_close, event_dates)
    months = list(feats.index)
    returns_pct = close.pct_change() * 100
    month_of_day = close.index.to_period("M").astype(str)
    complete = feats["complete"]
    rows = []
    for i, origin in enumerate(months):
        if i < min_history or not complete[origin]:
            continue
        target = months[i + 1] if i + 1 < len(months) else str(pd.Period(origin, "M") + 1)
        known = i + 1 < len(months) and bool(complete[target])
        actual = float(feats["vol"][target]) if known else np.nan
        hist = feats.iloc[: i + 1]
        past = hist[hist["complete"]]["vol"].dropna()
        low, high = np.percentile(past, percentiles)
        x = feats.loc[origin]
        out = {"naive": float(x["vol"])}
        if "garch" in models:
            r = returns_pct[month_of_day <= origin]
            try:
                out["garch"] = garch_forecast(r, _target_sessions(target)).forecast_vol_pct
            except Exception:  # a fit that fails falls back to the baseline
                out["garch"] = out["naive"]
        if "ridge" in models:
            # outcomes known at the origin: pairs (s, s+1) with s+1 <= origin
            train = hist.iloc[:-1].copy()
            train["target"] = hist["vol"].shift(-1).iloc[:-1]
            train = train[hist["complete"].shift(-1).iloc[:-1].fillna(False).astype(bool)]
            train = train.dropna(subset=[*FEATURES, "target"])
            ok = len(train) >= MIN_TRAIN_ROWS and not x[FEATURES].isna().any()
            out["ridge"] = ridge_forecast(train, x) if ok else out["naive"]
        for model in models:
            fc = out[model]
            rows.append(
                {
                    "origin_month": origin,
                    "target_month": target,
                    "model": model,
                    "forecast_vol_pct": fc,
                    "actual_vol_pct": actual,
                    "error_pct": fc - actual,
                    "forecast_regime": regime(fc, low, high),
                    "actual_regime": regime(actual, low, high) if known else None,
                    "live": not known,
                }
            )
    return pd.DataFrame(rows)


def score(fc: pd.DataFrame) -> pd.DataFrame:
    """RMSE, MAE, bias and regime hit rate per model over months with a known outcome."""
    done = fc[~fc["live"]].dropna(subset=["actual_vol_pct"])
    rows = []
    for model, g in done.groupby("model", sort=False):
        e = g["error_pct"]
        rows.append(
            {
                "model": model,
                "months": len(g),
                "first_target": g["target_month"].min(),
                "last_target": g["target_month"].max(),
                "rmse": float(np.sqrt((e**2).mean())),
                "mae": float(e.abs().mean()),
                "bias": float(e.mean()),
                "regime_hit_pct": float((g["forecast_regime"] == g["actual_regime"]).mean() * 100),
            }
        )
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    base = s.set_index("model").loc["naive"]
    s["rmse_vs_naive"] = s["rmse"] / base["rmse"]
    s["mae_vs_naive"] = s["mae"] / base["mae"]
    naive_err = done[done["model"] == "naive"].set_index("target_month")["error_pct"]
    s["dm_p_vs_naive"] = [
        np.nan
        if m == "naive"
        else diebold_mariano(done[done["model"] == m].set_index("target_month")["error_pct"], naive_err)
        for m in s["model"]
    ]
    return s.round(3)


def diebold_mariano(e_model: pd.Series, e_base: pd.Series) -> float:
    """Two sided p value of the Diebold Mariano test that two one step forecasts have equal squared
    error. Small values mean the difference from the baseline is unlikely to be luck."""
    from scipy import stats

    e_model, e_base = e_model.align(e_base, join="inner")
    d = (e_model**2 - e_base**2).to_numpy()
    n = len(d)
    if n < 10 or d.std(ddof=1) == 0:
        return float("nan")
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    return float(2 * stats.t.sf(abs(t), df=n - 1))


# outputs


def plot(fc: pd.DataFrame, out, symbol: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wide = fc.pivot(index="target_month", columns="model", values="forecast_vol_pct")
    actual = fc.drop_duplicates("target_month").set_index("target_month")["actual_vol_pct"]
    x = pd.PeriodIndex(wide.index, freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(x, actual.reindex(wide.index), color="#1f1f1f", lw=2.2, label="Actual")
    colors = {"naive": "#a0a0a0", "garch": "#257de0", "ridge": "#f47230"}
    labels = {"naive": "Naive (last month)", "garch": "GARCH(1,1)", "ridge": "Ridge"}
    for m in [c for c in MODELS if c in wide]:
        ax.plot(x, wide[m], color=colors[m], lw=1.3, label=labels[m], ls="--" if m == "naive" else "-")
    ax.set_ylabel("Realized volatility, annualized %")
    ax.set_title(f"{symbol}: next month's volatility, forecast vs actual (walk forward)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncols=4, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def forecasts_for(ticker: str, origin_month: str, root=None) -> dict[str, float]:
    """Next month's forecasts made at the end of origin_month, by model (empty if none)."""
    import warehouse

    df = warehouse.read("vol_forecasts", "ticker = ? AND origin_month = ?", [ticker, origin_month], root)
    return {r.model: round(float(r.forecast_vol_pct), 1) for r in df.itertuples()}


def run(cfg) -> dict:
    import warehouse

    market = config.settings().get("market_benchmark", "SPY")
    closes = warehouse.closes_wide(tickers=[cfg.symbol, market])
    if closes.empty or cfg.symbol not in closes:
        print(f"{cfg.symbol}: no closes yet, skipping the volatility forecast")
        return {}
    events = warehouse.read("events", "ticker = ?", [cfg.symbol])
    pct = tuple(config.settings()["analytics"]["regime_percentiles"])
    fc = walk_forward(closes[cfg.symbol], closes.get(market), events["date"] if len(events) else None, percentiles=pct)
    if fc.empty:
        print(f"{cfg.symbol}: not enough history for a volatility forecast")
        return {}
    scores = score(fc)
    warehouse.replace("vol_forecasts", fc.round(4), cfg.symbol)
    warehouse.replace("vol_forecast_scores", scores, cfg.symbol)
    cfg.ensure_dirs()
    scores.to_csv(cfg.path("vol_forecast_scores.csv"), index=False)
    plot(fc[~fc["live"]], cfg.chart("vol_forecast.png"), cfg.symbol)

    live = fc[fc["live"]].set_index("model")["forecast_vol_pct"]
    s = scores.set_index("model")
    print(
        f"{cfg.symbol}: vol forecast backtest over {int(s.loc['naive', 'months'])} months, RMSE vs naive "
        + ", ".join(f"{m} {s.loc[m, 'rmse_vs_naive']:.2f}" for m in s.index if m != "naive")
        + f"; {fc[fc['live']]['target_month'].iloc[0] if len(live) else 'n/a'} forecast "
        + ", ".join(f"{m} {v:.0f}%" for m, v in live.items())
    )
    return {"forecasts": fc, "scores": scores}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker")
    args = p.parse_args()
    run(config.get(args.ticker))


if __name__ == "__main__":
    main()
