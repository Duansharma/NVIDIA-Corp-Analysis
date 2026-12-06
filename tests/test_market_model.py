"""Market model event study, checked against synthetic data where the answer is known:
stock return = 0.05% + 1.8 x benchmark return + noise, with a +10% abnormal jump on event days."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from event_study import event_study, market_model  # noqa: E402

ALPHA, BETA, NOISE = 0.0005, 1.8, 0.005
ARGS = dict(estimation_days=120, gap_days=10, min_obs=60, alpha=0.05)


def simulate(n=400, seed=1, jumps=None):
    rng = np.random.default_rng(seed)
    bench = rng.normal(0, 0.01, n)
    stock = ALPHA + BETA * bench + rng.normal(0, NOISE, n)
    for pos, size in (jumps or {}).items():
        stock[pos] += size
    stock[0] = bench[0] = np.nan          # pct_change leaves the first return empty
    return stock, bench


def test_recovers_alpha_beta_and_the_jump():
    stock, bench = simulate(jumps={300: 0.10})
    fit = market_model(stock, bench, 300, set(), **ARGS)
    assert fit["n"] == 120
    assert fit["beta"] == pytest.approx(BETA, abs=0.1)
    assert fit["alpha_pct"] == pytest.approx(ALPHA * 100, abs=0.1)
    # the true abnormal return is the jump plus the noise actually drawn on those days
    true_ar = (stock[300:311] - ALPHA - BETA * bench[300:311]) * 100
    assert fit["car_0d_pct"] == pytest.approx(true_ar[0], abs=0.5)
    assert fit["car_3d_pct"] == pytest.approx(true_ar[:4].sum(), abs=0.5)
    assert fit["car_10d_pct"] == pytest.approx(true_ar.sum(), abs=1.0)
    assert fit["t_0d"] > 10 and fit["sig_0d"] and fit["sig_3d"]


def test_no_event_no_significance():
    stock, bench = simulate()
    fit = market_model(stock, bench, 300, set(), **ARGS)
    assert abs(fit["car_0d_pct"]) < 1.5
    assert not fit["sig_0d"]


def test_t_statistic_is_correctly_sized():
    """With no real events, about 5% of placebo events should test significant at 5%."""
    stock, bench = simulate(n=3000, seed=7)
    hits = [market_model(stock, bench, p, set(), **ARGS)["sig_0d"] for p in range(200, 2980, 7)]
    rate = np.mean(hits)
    assert 0.02 < rate < 0.09, rate


def test_another_event_in_the_estimation_window_is_left_out():
    stock, bench = simulate(jumps={300: 0.10, 220: 0.30})     # a 30% shock 80 days earlier
    dirty = market_model(stock, bench, 300, set(), **ARGS)
    clean = market_model(stock, bench, 300, set(range(219, 224)), **ARGS)
    assert clean["n"] == 115
    assert clean["beta"] == pytest.approx(BETA, abs=0.1)
    # the shock inflates the residual variance, which shrinks the t statistic
    assert clean["t_0d"] > dirty["t_0d"] * 1.5


def test_too_little_history_gives_no_model():
    stock, bench = simulate(jumps={100: 0.10})
    fit = market_model(stock, bench, 100, set(), **ARGS)        # needs 130 sessions before day 0
    assert fit["n"] == 0 and np.isnan(fit["beta"]) and not fit["sig_0d"]


def test_long_window_waits_for_the_days_to_happen():
    stock, bench = simulate(jumps={395: 0.10})
    fit = market_model(stock, bench, 395, set(), **ARGS)
    assert fit["sig_0d"] and fit["sig_3d"]
    assert np.isnan(fit["car_10d_pct"]) and not fit["sig_10d"]


def test_event_study_adds_market_model_columns_and_skips_overlap():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2025-01-01", periods=400, name="date")
    smh_r = rng.normal(0, 0.01, len(days))
    spy_r = 0.5 * smh_r + rng.normal(0, 0.004, len(days))
    stock_r = ALPHA + BETA * smh_r + rng.normal(0, NOISE, len(days))
    stock_r[300] += 0.10
    stock_r[230] += 0.25                                   # an earlier logged event, inside the window
    closes = pd.DataFrame({"NVDA": 100 * np.cumprod(1 + stock_r), "SMH": 100 * np.cumprod(1 + smh_r),
                           "SPY": 100 * np.cumprod(1 + spy_r)}, index=days)
    events = pd.DataFrame([
        {"date": days[300], "label": "Jump", "detail": "", "kind": "news", "source": "", "after_close": False},
        {"date": days[230], "label": "Earlier", "detail": "", "kind": "news", "source": "", "after_close": False},
        {"date": days[150], "label": "Quiet", "detail": "", "kind": "news", "source": "", "after_close": False},
    ])
    study = event_study(closes, events, benches=["SMH"], sector="SMH", market="SPY").set_index("label")
    jump = study.loc["Jump"]
    assert jump["mm_sector_beta"] == pytest.approx(BETA, abs=0.15)
    assert jump["mm_sector_n"] == 115                      # the earlier event's days were left out
    assert jump["mm_sector_car_0d_pct"] == pytest.approx(10.0, abs=1.5) and jump["mm_sector_sig_0d"]
    assert jump["mm_market_sig_0d"]
    assert "abn_vs_SMH_0d_pct" in study.columns            # the simple columns are still there
    assert not study.loc["Quiet", "mm_sector_sig_0d"]
