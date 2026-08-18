import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakePosition(SimpleNamespace):
    """Duck-types the fields of alpaca.trading.models.Position that the bot reads."""


def make_order(symbol, side="BUY", qty=10, limit_price=100.0):
    return SimpleNamespace(
        id="resting-order", symbol=symbol, side=f"OrderSide.{side}",
        qty=str(qty), limit_price=str(limit_price),
    )


def make_position(symbol, qty=10, entry=100.0, price=110.0):
    return FakePosition(
        symbol=symbol,
        qty=str(qty),
        avg_entry_price=str(entry),
        current_price=str(price),
        market_value=str(qty * price),
        unrealized_pl=str(qty * (price - entry)),
    )


class FakeTradingClient:
    """Records orders instead of sending them."""

    def __init__(self, equity=100_000.0, positions=None):
        self._equity = equity
        self._positions = positions or []
        self._open_orders = []
        self._market_open = True
        self.orders = []
        self.cancelled = 0
        self.liquidated = 0

    def get_orders(self, filter=None):
        return list(self._open_orders)

    def get_clock(self):
        return SimpleNamespace(is_open=self._market_open)

    def get_account(self):
        return SimpleNamespace(
            equity=str(self._equity),
            last_equity=str(self._equity),
            cash=str(self._equity),
            buying_power=str(self._equity),
            status="ACTIVE",
        )

    def get_all_positions(self):
        return list(self._positions)

    def submit_order(self, request):
        self.orders.append(request)
        return SimpleNamespace(id="test-order-id")

    def cancel_orders(self):
        self.cancelled += 1

    def close_all_positions(self, cancel_orders=True):
        self.liquidated += 1
        self._positions = []


@pytest.fixture
def bot(monkeypatch):
    """bot module wired to a fake broker, with risk state isolated per test."""
    import bot as bot_module

    client = FakeTradingClient()
    monkeypatch.setattr(bot_module, "trading", client)
    monkeypatch.setattr(bot_module, "DRY_RUN", False)
    monkeypatch.setattr(bot_module, "peak_equity", None)
    monkeypatch.setattr(bot_module, "halted", False)
    monkeypatch.setattr(bot_module, "derisked_at_peak", None)
    monkeypatch.setattr(bot_module, "save_state", lambda: None)
    bot_module._test_client = client
    return bot_module


def price_series(n=300, start=100.0, drift=0.0004, vol=0.01, seed=0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    prices = start * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(prices, index=idx, name="close")


def bars_frame(symbols, n=300, seed=0):
    """MultiIndex (symbol, timestamp) frame shaped like Alpaca's `.df`."""
    frames = []
    for i, sym in enumerate(symbols):
        s = price_series(n=n, seed=seed + i, drift=0.0002 * (i + 1))
        df = pd.DataFrame({
            "open": s.values,
            "high": s.values * 1.01,
            "low": s.values * 0.99,
            "close": s.values,
            "volume": np.full(n, 1_000_000.0 * (i + 1)),
            "trade_count": np.full(n, 5000.0),
            "vwap": s.values,
        }, index=pd.MultiIndex.from_product([[sym], s.index], names=["symbol", "timestamp"]))
        frames.append(df)
    return pd.concat(frames)
