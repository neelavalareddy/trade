"""
Fresh execution prices.

Factor computation runs off daily bars, which the free Alpaca plan only serves
with a DATA_DELAY_MINUTES lag. Pricing a limit order off that lagged close puts
the limit 20 minutes behind the market — wider than the LIMIT_OFFSET_BPS the
order is supposed to cross by, so most orders would simply never fill.

The IEX feed has no such delay on the free plan, so orders are priced off the
latest IEX trade and fall back to the bar close only if that is unavailable.
"""

import logging

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest

log = logging.getLogger(__name__)


def latest_prices(data_client: StockHistoricalDataClient,
                  symbols: list[str]) -> dict[str, float]:
    """
    {symbol: last traded price} from the IEX feed. Symbols the feed does not
    cover are simply absent, so callers must keep their own fallback.
    """
    if not symbols:
        return {}
    try:
        trades = data_client.get_stock_latest_trade(
            StockLatestTradeRequest(symbol_or_symbols=list(symbols), feed=DataFeed.IEX)
        )
    except Exception as e:
        log.warning(f"Latest-trade fetch failed ({e}) — falling back to bar closes")
        return {}

    out = {}
    for sym, trade in trades.items():
        price = getattr(trade, "price", None)
        if price and price > 0:
            out[sym] = float(price)
    if len(out) < len(symbols):
        missing = sorted(set(symbols) - set(out))
        log.info(f"  No live IEX print for {missing} — using bar close")
    return out
