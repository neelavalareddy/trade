import numpy as np
import pandas as pd
import pytest

import config
import factors
from conftest import bars_frame, price_series


def test_momentum_skips_the_most_recent_month():
    # Flat for a year, then a sharp spike inside the skipped final month.
    prices = pd.Series([100.0] * 280 + [200.0] * 20)
    assert factors._momentum(prices) == pytest.approx(0.0, abs=1e-9)


def test_momentum_needs_a_full_year():
    assert np.isnan(factors._momentum(pd.Series([100.0] * 100)))


def test_lowvol_is_inverse_volatility():
    calm = price_series(vol=0.005, seed=1)
    wild = price_series(vol=0.03, seed=1)
    assert factors._lowvol(calm) > factors._lowvol(wild)


def test_annual_vol_rejects_a_constant_series():
    assert np.isnan(factors._annual_vol(pd.Series([100.0] * 300)))


def test_zscore_is_winsorized_at_the_configured_clip():
    s = pd.Series([1.0] * 50 + [1000.0])
    z = factors._zscore_winsorize(s)
    assert z.max() <= config.WINSOR_CLIP
    assert z.min() >= -config.WINSOR_CLIP


def test_zscore_of_a_constant_series_is_zero_not_nan():
    z = factors._zscore_winsorize(pd.Series([5.0, 5.0, 5.0]))
    assert (z == 0).all()


def test_compute_factors_derives_quality_and_value(monkeypatch):
    symbols = ["AAA", "BBB"]
    monkeypatch.setattr(factors.fundamentals, "fetch_fundamentals", lambda syms: pd.DataFrame(
        {"gross_profit_ttm": [50.0, 10.0],
         "total_assets": [100.0, 100.0],
         "eps_ttm": [5.0, 1.0]},
        index=pd.Index(syms, name="symbol"),
    ))
    df = factors.compute_factors(symbols, bars_frame(symbols))

    assert df.loc["AAA", "quality"] == pytest.approx(0.5)
    assert df.loc["BBB", "quality"] == pytest.approx(0.1)
    # value is earnings yield = eps / price
    assert df.loc["AAA", "value"] == pytest.approx(5.0 / df.loc["AAA", "last_price"])


def test_compute_factors_guards_against_zero_assets(monkeypatch):
    symbols = ["AAA"]
    monkeypatch.setattr(factors.fundamentals, "fetch_fundamentals", lambda syms: pd.DataFrame(
        {"gross_profit_ttm": [50.0], "total_assets": [0.0], "eps_ttm": [np.nan]},
        index=pd.Index(syms, name="symbol"),
    ))
    df = factors.compute_factors(symbols, bars_frame(symbols))
    assert np.isnan(df.loc["AAA", "quality"])


def test_compute_factors_skips_symbols_with_no_bars(monkeypatch):
    monkeypatch.setattr(factors.fundamentals, "fetch_fundamentals",
                        lambda syms: pd.DataFrame(index=pd.Index(syms, name="symbol")))
    df = factors.compute_factors(["AAA", "MISSING"], bars_frame(["AAA"]))
    assert df.index.tolist() == ["AAA"]


def _frame(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame(cols, index=pd.Index([f"S{i}" for i in range(n)], name="symbol"))


def test_rank_orders_best_composite_first():
    df = _frame(mom=[0.5, 0.1, 0.3], quality=[0.5, 0.1, 0.3],
                lowvol=[0.5, 0.1, 0.3], value=[0.5, 0.1, 0.3])
    ranked = factors.rank_factors(df)
    assert ranked.index[0] == "S0"
    assert ranked.index[-1] == "S1"
    assert ranked.loc["S0", "rank"] == 1


def test_rank_pct_spans_zero_to_one():
    df = _frame(mom=[1.0, 2.0, 3.0, 4.0], quality=[1.0, 2.0, 3.0, 4.0],
                lowvol=[1.0, 2.0, 3.0, 4.0], value=[1.0, 2.0, 3.0, 4.0])
    ranked = factors.rank_factors(df)
    assert ranked["rank_pct"].min() == pytest.approx(0.25)
    assert ranked["rank_pct"].max() == pytest.approx(1.0)


def test_missing_factor_renormalises_instead_of_scoring_as_average():
    """
    A name with no fundamentals but strong momentum must not be dragged toward
    the middle by treating its missing factors as zero.
    """
    df = _frame(
        mom=[2.0, 2.0, -2.0],
        quality=[np.nan, 1.0, 1.0],
        lowvol=[np.nan, 1.0, 1.0],
        value=[np.nan, 1.0, 1.0],
    )
    ranked = factors.rank_factors(df)

    # S0 has only momentum; its composite is its momentum z-score, undiluted.
    assert ranked.loc["S0", "composite"] == pytest.approx(ranked.loc["S0", "mom_z"])
    assert ranked.loc["S0", "factor_coverage"] == pytest.approx(config.WEIGHTS["mom"])
    assert ranked.loc["S1", "factor_coverage"] == pytest.approx(1.0)


def test_full_coverage_composite_matches_plain_weighted_sum():
    df = _frame(mom=[1.0, -1.0], quality=[1.0, -1.0],
                lowvol=[0.5, -0.5], value=[-1.0, 1.0])
    ranked = factors.rank_factors(df)
    expected = sum(
        config.WEIGHTS[c] * ranked.loc["S0", f"{c}_z"] for c in factors.FACTORS
    )
    assert ranked.loc["S0", "composite"] == pytest.approx(expected)


def test_name_with_no_factors_at_all_scores_zero():
    df = _frame(mom=[1.0, np.nan], quality=[1.0, np.nan],
                lowvol=[1.0, np.nan], value=[1.0, np.nan])
    ranked = factors.rank_factors(df)
    assert ranked.loc["S1", "composite"] == 0.0
    assert ranked.loc["S1", "factor_coverage"] == 0.0


def test_rank_factors_handles_an_empty_frame():
    ranked = factors.rank_factors(pd.DataFrame(index=pd.Index([], name="symbol")))
    assert ranked.empty
    assert "composite" in ranked.columns
