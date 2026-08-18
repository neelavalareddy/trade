import numpy as np
import pandas as pd
import pytest

import config


def ranked_frame(vols: dict[str, float], price=100.0):
    return pd.DataFrame(
        {"annual_vol": list(vols.values()), "last_price": [price] * len(vols)},
        index=pd.Index(list(vols), name="symbol"),
    )


def test_weights_are_inverse_volatility(bot):
    # A full book of similar names, so the 10% per-name cap does not bind on
    # either of the two being compared and the raw ratio is observable.
    vols = {f"S{i}": 0.25 for i in range(14)}
    vols["MIDVOL"], vols["HIGHVOL"] = 0.20, 0.40
    w = bot.compute_target_weights(ranked_frame(vols), list(vols))

    assert max(w.values()) < config.MAX_POSITION_PCT   # cap is not binding
    assert w["MIDVOL"] > w["HIGHVOL"]
    assert w["MIDVOL"] / w["HIGHVOL"] == pytest.approx(2.0, rel=1e-6)


def test_cap_binds_on_a_concentrated_book(bot):
    """With only two names the per-name cap dominates inverse-vol weighting."""
    w = bot.compute_target_weights(ranked_frame({"LOWVOL": 0.10, "HIGHVOL": 0.40}),
                                   ["LOWVOL", "HIGHVOL"])
    assert w["LOWVOL"] == pytest.approx(config.MAX_POSITION_PCT)
    assert w["HIGHVOL"] == pytest.approx(config.MAX_POSITION_PCT)


def test_no_position_exceeds_the_hard_cap(bot):
    # One very calm name would otherwise soak up almost the whole book.
    ranked = ranked_frame({"CALM": 0.01, "A": 0.5, "B": 0.5})
    w = bot.compute_target_weights(ranked, ["CALM", "A", "B"])
    assert max(w.values()) <= config.MAX_POSITION_PCT + 1e-12


def test_gross_exposure_never_exceeds_one_hundred_percent(bot):
    vols = {f"S{i}": 0.15 + i * 0.01 for i in range(config.TARGET_MAX)}
    w = bot.compute_target_weights(ranked_frame(vols), list(vols))
    assert sum(w.values()) <= 1.0 + 1e-9


def test_symbols_with_nan_vol_are_dropped(bot):
    ranked = ranked_frame({"GOOD": 0.2, "BAD": np.nan})
    w = bot.compute_target_weights(ranked, ["GOOD", "BAD"])
    assert "BAD" not in w
    assert "GOOD" in w


def test_symbols_with_zero_vol_are_dropped(bot):
    """A zero vol would divide by zero and hand the name infinite weight."""
    ranked = ranked_frame({"GOOD": 0.2, "FLAT": 0.0})
    w = bot.compute_target_weights(ranked, ["GOOD", "FLAT"])
    assert "FLAT" not in w


def test_unknown_symbols_are_ignored(bot):
    w = bot.compute_target_weights(ranked_frame({"GOOD": 0.2}), ["GOOD", "NOTLISTED"])
    assert set(w) == {"GOOD"}


def test_empty_selection_returns_no_weights(bot):
    assert bot.compute_target_weights(ranked_frame({"GOOD": 0.2}), []) == {}


def test_calm_book_is_not_scaled_down(bot):
    """Portfolio vol below target means no de-scaling, so weights sum to ~1."""
    vols = {f"S{i}": 0.05 for i in range(10)}
    w = bot.compute_target_weights(ranked_frame(vols), list(vols))
    assert sum(w.values()) == pytest.approx(1.0, rel=1e-6)


def test_limit_prices_cross_the_spread_in_the_right_direction(bot):
    bot.limit_buy("AAA", 10, 100.0)
    bot.limit_sell("BBB", 10, 100.0, "test")
    buy, sell = bot.trading.orders
    assert float(buy.limit_price) > 100.0
    assert float(sell.limit_price) < 100.0
    offset = config.LIMIT_OFFSET_BPS / 10_000
    assert float(buy.limit_price) == pytest.approx(round(100.0 * (1 + offset), 2))


def test_dry_run_submits_nothing(bot, monkeypatch):
    monkeypatch.setattr(bot, "DRY_RUN", True)
    bot.limit_buy("AAA", 10, 100.0)
    bot.limit_sell("BBB", 10, 100.0, "test")
    bot.cancel_open_orders()
    bot.liquidate_all()
    assert bot.trading.orders == []
    assert bot.trading.cancelled == 0
    assert bot.trading.liquidated == 0


def test_order_failures_are_swallowed_not_raised(bot):
    def boom(_request):
        raise RuntimeError("broker rejected")
    bot.trading.submit_order = boom
    bot.limit_buy("AAA", 10, 100.0)   # must not propagate
