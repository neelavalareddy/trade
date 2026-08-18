"""End-to-end rebalance tests with the broker, universe and data layer stubbed."""

import numpy as np
import pandas as pd
import pytest

import config
from conftest import make_position

SYMBOLS = [f"S{i}" for i in range(30)]


@pytest.fixture
def wired(bot, monkeypatch):
    """rebalance() with a deterministic universe and no network."""
    ranked = pd.DataFrame(
        {
            "composite":  np.linspace(2.0, -2.0, len(SYMBOLS)),
            "annual_vol": np.full(len(SYMBOLS), 0.20),
            "last_price": np.full(len(SYMBOLS), 100.0),
        },
        index=pd.Index(SYMBOLS, name="symbol"),
    )
    ranked["rank"] = ranked["composite"].rank(ascending=False, method="min")
    ranked["rank_pct"] = ranked["rank"] / len(ranked)

    monkeypatch.setattr(bot, "build_universe", lambda client: (SYMBOLS, pd.DataFrame({"x": [1]})))
    monkeypatch.setattr(bot, "compute_factors", lambda u, b: ranked)
    monkeypatch.setattr(bot, "rank_factors", lambda f: ranked)
    monkeypatch.setattr(bot, "run_veto", lambda c: (list(c), []))
    bot._ranked = ranked
    return bot


def buys(client):
    return [o for o in client.orders if str(o.side).endswith("BUY")]


def sells(client):
    return [o for o in client.orders if str(o.side).endswith("SELL")]


def test_rebalance_opens_positions_from_an_empty_book(wired):
    wired.rebalance()
    assert len(buys(wired.trading)) == config.TARGET_MAX
    assert sells(wired.trading) == []
    # Only the highest-ranked names are bought.
    assert {o.symbol for o in buys(wired.trading)} == set(SYMBOLS[: config.TARGET_MAX])


def test_rebalance_cancels_stale_orders_first(wired):
    wired.rebalance()
    assert wired.trading.cancelled == 1


def test_rebalance_exits_a_name_that_fell_out_of_the_top_ranks(wired):
    # S29 is last in the ranking, far below RANK_EXIT_PCT.
    wired.trading._positions = [make_position("S29", qty=50, price=100.0)]
    wired.rebalance()
    exits = [o for o in sells(wired.trading) if o.symbol == "S29"]
    assert len(exits) == 1
    assert int(exits[0].qty) == 50


def test_rebalance_exits_a_name_that_left_the_universe(wired):
    wired.trading._positions = [make_position("DELISTED", qty=10, price=100.0)]
    wired.rebalance()
    assert any(o.symbol == "DELISTED" for o in sells(wired.trading))


def test_rebalance_keeps_a_name_that_is_still_ranked_highly(wired):
    """An at-target holding should be left alone, not churned."""
    target = 100_000 * (1 / config.TARGET_MAX)
    wired.trading._positions = [make_position("S0", qty=int(target / 100.0), price=100.0)]
    wired.rebalance()
    assert not any(o.symbol == "S0" for o in wired.trading.orders)


def test_rebalance_trims_an_overweight_holding(wired):
    wired.trading._positions = [make_position("S0", qty=99, price=100.0)]
    wired.rebalance()
    trims = [o for o in sells(wired.trading) if o.symbol == "S0"]
    assert len(trims) == 1


def test_rebalance_ignores_moves_below_the_minimum_trade_size(wired):
    """A position a hair off target must not generate a round trip."""
    weights = wired.compute_target_weights(wired._ranked, SYMBOLS[: config.TARGET_MAX])
    qty = int((weights["S0"] - config.MIN_TRADE_PCT / 2) * 100_000 / 100.0)
    wired.trading._positions = [make_position("S0", qty=qty, price=100.0)]
    wired.rebalance()
    assert not any(o.symbol == "S0" for o in wired.trading.orders)


def test_rebalance_respects_the_veto_layer(wired, monkeypatch):
    monkeypatch.setattr(wired, "run_veto", lambda c: ([s for s in c if s != "S0"], ["S0"]))
    wired.rebalance()
    assert not any(o.symbol == "S0" for o in buys(wired.trading))


def test_rebalance_submits_nothing_in_dry_run(wired, monkeypatch):
    monkeypatch.setattr(wired, "DRY_RUN", True)
    wired.trading._positions = [make_position("S29", qty=50, price=100.0)]
    wired.rebalance()
    assert wired.trading.orders == []
    assert wired.trading.cancelled == 0


def test_rebalance_aborts_on_an_empty_universe(wired, monkeypatch):
    monkeypatch.setattr(wired, "build_universe", lambda client: ([], pd.DataFrame()))
    wired.rebalance()
    assert wired.trading.orders == []


def test_rebalance_aborts_when_nothing_ranks(wired, monkeypatch):
    empty = pd.DataFrame(index=pd.Index([], name="symbol"),
                         columns=["composite", "annual_vol", "last_price", "rank_pct"])
    monkeypatch.setattr(wired, "rank_factors", lambda f: empty)
    wired.rebalance()
    assert wired.trading.orders == []


def test_rebalance_liquidates_instead_of_trading_when_halted(wired):
    wired.check_drawdown(200_000)          # peak well above current equity
    wired.rebalance()
    assert wired.trading.liquidated == 1
    assert buys(wired.trading) == []


def test_rebalance_derisks_instead_of_trading_on_a_deep_drawdown(wired):
    wired.trading._positions = [make_position("S0", qty=20, price=100.0)]
    wired.check_drawdown(118_000)          # 100k equity is -15.3% from here
    wired.rebalance()
    assert buys(wired.trading) == []
    assert len(sells(wired.trading)) == 1
    assert int(sells(wired.trading)[0].qty) == 10


def test_rebalance_skips_when_an_invariant_is_already_violated(wired):
    wired.trading._positions = [make_position("S0", qty=500, price=100.0)]  # 50% of book
    wired.rebalance()
    assert wired.trading.orders == []


def test_gross_exposure_after_a_full_rebalance_stays_within_equity(wired):
    wired.rebalance()
    notional = sum(int(o.qty) * float(o.limit_price) for o in buys(wired.trading))
    assert notional <= 100_000
