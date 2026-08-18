"""Execution-path tests: live pricing, the closed-market guard, resting orders."""

from types import SimpleNamespace

import pandas as pd
import pytest

import prices
from conftest import make_order, make_position
from test_rebalance import SYMBOLS, buys, wired   # noqa: F401  (wired is a fixture)


class FakeDataClient:
    def __init__(self, quotes=None, fail=False):
        self._quotes = quotes or {}
        self._fail = fail

    def get_stock_latest_trade(self, request):
        if self._fail:
            raise RuntimeError("feed unavailable")
        return {s: SimpleNamespace(price=p) for s, p in self._quotes.items()}


# ── Live pricing ───────────────────────────────────────────────────────────

def test_latest_prices_returns_live_trades():
    got = prices.latest_prices(FakeDataClient({"AAA": 10.5, "BBB": 20.0}), ["AAA", "BBB"])
    assert got == {"AAA": 10.5, "BBB": 20.0}


def test_latest_prices_returns_empty_on_feed_failure():
    assert prices.latest_prices(FakeDataClient(fail=True), ["AAA"]) == {}


def test_latest_prices_drops_non_positive_prints():
    got = prices.latest_prices(FakeDataClient({"AAA": 0.0, "BBB": 5.0}), ["AAA", "BBB"])
    assert got == {"BBB": 5.0}


def test_latest_prices_short_circuits_on_no_symbols():
    assert prices.latest_prices(FakeDataClient(fail=True), []) == {}


def test_rebalance_prices_orders_off_the_live_print(wired, monkeypatch):
    """The delayed bar close is 100.0; the live print is 120.0."""
    monkeypatch.setattr(wired.prices, "latest_prices",
                        lambda client, syms: {s: 120.0 for s in syms})
    wired.rebalance()
    offset = 1 + wired.config.LIMIT_OFFSET_BPS / 10_000
    assert all(float(o.limit_price) == pytest.approx(round(120.0 * offset, 2))
               for o in buys(wired.trading))


def test_rebalance_falls_back_to_the_bar_close_when_the_feed_is_down(wired, monkeypatch):
    monkeypatch.setattr(wired.prices, "latest_prices", lambda client, syms: {})
    wired.rebalance()
    offset = 1 + wired.config.LIMIT_OFFSET_BPS / 10_000
    assert buys(wired.trading)
    assert all(float(o.limit_price) == pytest.approx(round(100.0 * offset, 2))
               for o in buys(wired.trading))


def test_rebalance_falls_back_per_symbol(wired, monkeypatch):
    """One missing live print must not repice the whole book."""
    monkeypatch.setattr(wired.prices, "latest_prices",
                        lambda client, syms: {s: 120.0 for s in syms if s != "S0"})
    wired.rebalance()
    by_symbol = {o.symbol: float(o.limit_price) for o in buys(wired.trading)}
    offset = 1 + wired.config.LIMIT_OFFSET_BPS / 10_000
    assert by_symbol["S0"] == pytest.approx(round(100.0 * offset, 2))
    assert by_symbol["S1"] == pytest.approx(round(120.0 * offset, 2))


# ── Closed-market guard ────────────────────────────────────────────────────

def test_rebalance_now_is_refused_while_the_market_is_closed(bot, monkeypatch):
    monkeypatch.setattr(bot, "load_state", lambda: None)
    monkeypatch.setattr(bot, "connect", lambda: None)
    monkeypatch.setattr(bot, "market_is_open", lambda: False)
    monkeypatch.setattr(bot, "rebalance", lambda: pytest.fail("must not trade"))
    assert bot.main(["--rebalance-now"]) == 1


def test_rebalance_now_proceeds_while_the_market_is_open(bot, monkeypatch):
    ran = []
    monkeypatch.setattr(bot, "load_state", lambda: None)
    monkeypatch.setattr(bot, "connect", lambda: None)
    monkeypatch.setattr(bot, "market_is_open", lambda: True)
    monkeypatch.setattr(bot, "rebalance", lambda: ran.append(1))
    assert bot.main(["--rebalance-now"]) == 0
    assert ran == [1]


def test_force_overrides_the_closed_market_guard(bot, monkeypatch):
    ran = []
    monkeypatch.setattr(bot, "load_state", lambda: None)
    monkeypatch.setattr(bot, "connect", lambda: None)
    monkeypatch.setattr(bot, "market_is_open", lambda: False)
    monkeypatch.setattr(bot, "rebalance", lambda: ran.append(1))
    assert bot.main(["--rebalance-now", "--force"]) == 0
    assert ran == [1]


def test_dry_run_is_exempt_from_the_closed_market_guard(bot, monkeypatch):
    ran = []
    monkeypatch.setattr(bot, "load_state", lambda: None)
    monkeypatch.setattr(bot, "connect", lambda: None)
    monkeypatch.setattr(bot, "market_is_open", lambda: False)
    monkeypatch.setattr(bot, "rebalance", lambda: ran.append(1))
    assert bot.main(["--rebalance-now", "--dry-run"]) == 0
    assert ran == [1]


# ── Resting orders ─────────────────────────────────────────────────────────

def test_monitor_reports_unfilled_orders(bot, caplog):
    bot.trading._open_orders = [make_order("AAA", qty=25, limit_price=99.5)]
    with caplog.at_level("INFO"):
        bot.monitor()
    assert "1 unfilled order(s) resting" in caplog.text
    assert "AAA" in caplog.text


def test_monitor_is_quiet_when_nothing_is_resting(bot, caplog):
    with caplog.at_level("INFO"):
        bot.monitor()
    assert "unfilled" not in caplog.text


def test_open_order_read_failure_is_not_fatal(bot):
    def boom(filter=None):
        raise RuntimeError("api down")
    bot.trading.get_orders = boom
    assert bot.get_open_orders() == []
    bot.monitor()   # must still complete
