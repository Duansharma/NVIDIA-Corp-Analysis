import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forecast as F
from quality import sessions

# GARCH(1,1) in daily percent returns: persistence 0.97, long run daily variance 1.667
MU, OMEGA, ALPHA, BETA = 0.05, 0.05, 0.08, 0.89


def simulate_garch(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    var = OMEGA / (1 - ALPHA - BETA)
    r = np.empty(n)
    for t in range(n):
        eps = rng.standard_normal() * np.sqrt(var)
        r[t] = MU + eps
        var = OMEGA + ALPHA * eps**2 + BETA * var
    return r


def garch_closes(start="2018-01-01", end="2022-12-31", seed=7) -> pd.Series:
    days = sessions(pd.Timestamp(start), pd.Timestamp(end))
    r = simulate_garch(len(days), seed)
    return pd.Series(100 * np.cumprod(1 + r / 100), index=days)


@pytest.fixture(scope="module")
def closes():
    return garch_closes()


@pytest.fixture(scope="module")
def backtest(closes):
    return F.walk_forward(closes)


def test_garch_recovers_known_parameters():
    r = pd.Series(simulate_garch(6000, seed=3))
    fit = F.garch_forecast(r, horizon=21)
    assert abs(fit.alpha - ALPHA) < 0.03
    assert abs(fit.beta - BETA) < 0.04
    assert abs((fit.alpha + fit.beta) - (ALPHA + BETA)) < 0.02
    assert abs(fit.omega - OMEGA) < 0.04


def test_long_horizon_garch_forecast_converges_to_long_run_volatility():
    fit = F.garch_forecast(pd.Series(simulate_garch(6000, seed=3)), horizon=3000)
    long_run = np.sqrt(OMEGA / (1 - ALPHA - BETA) * 252)
    assert fit.forecast_vol_pct == pytest.approx(long_run, rel=0.15)


def test_backtest_starts_after_the_history_and_ends_with_a_live_forecast(backtest):
    months = sorted(backtest["target_month"].unique())
    assert months[0] == "2019-08"  # 18 months of history from Jan 2018, origin Jul 2019
    live = backtest[backtest["live"]]
    assert set(live["model"]) == set(F.MODELS) and live["target_month"].unique().tolist() == ["2023-01"]
    assert live["actual_vol_pct"].isna().all()
    assert not backtest[~backtest["live"]]["actual_vol_pct"].isna().any()


def test_no_look_ahead(closes, backtest):
    """Changing prices after a month must not change any forecast made at or before it."""
    cut = pd.Timestamp("2021-06-30")
    shocked = closes.copy()
    shocked[shocked.index > cut] *= np.linspace(1, 3, (shocked.index > cut).sum())
    again = F.walk_forward(shocked)
    key = ["origin_month", "model"]
    a = backtest[backtest["origin_month"] <= "2021-06"].set_index(key)["forecast_vol_pct"]
    b = again[again["origin_month"] <= "2021-06"].set_index(key)["forecast_vol_pct"]
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())
    later = backtest[backtest["origin_month"] >= "2021-08"].set_index(key)["forecast_vol_pct"]
    assert not np.allclose(
        later.sort_index(), again[again["origin_month"] >= "2021-08"].set_index(key)["forecast_vol_pct"].sort_index()
    )


def test_garch_beats_naive_on_a_garch_process(backtest):
    s = F.score(backtest).set_index("model")
    assert s.loc["naive", "rmse_vs_naive"] == 1
    assert np.isnan(s.loc["naive", "dm_p_vs_naive"])
    assert s.loc["garch", "rmse_vs_naive"] < 0.9
    assert s.loc["garch", "months"] == s.loc["naive", "months"] == 41


def test_regime_cutoffs():
    assert [F.regime(v, 30, 60) for v in (20, 30, 45, 60, 61)] == ["calm", "normal", "normal", "normal", "stressed"]


def test_ridge_clips_features_and_forecast_to_the_training_range():
    rng = np.random.default_rng(1)
    train = pd.DataFrame(rng.normal(size=(40, len(F.FEATURES))), columns=F.FEATURES)
    train["target"] = np.exp(3.5 + 0.3 * train["lv0"])
    x = pd.Series({f: 0.0 for f in F.FEATURES})
    x["events"] = 1e6  # far outside anything in training
    x["lv0"] = 50.0
    pred = F.ridge_forecast(train, x)
    assert train["target"].min() <= pred <= train["target"].max()


def test_diebold_mariano_sees_a_real_difference_and_not_noise():
    rng = np.random.default_rng(2)
    base = pd.Series(rng.normal(0, 10, 200))
    assert F.diebold_mariano(base * 0.5, base) < 0.01
    assert F.diebold_mariano(pd.Series(rng.normal(0, 10, 200)), base) > 0.05
