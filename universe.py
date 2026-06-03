import logging
from datetime import datetime, timedelta

import pandas as pd
import pytz

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
import config

log = logging.getLogger(__name__)
ET = pytz.timezone("America/New_York")

# Fallback list if Wikipedia fetch fails
_FALLBACK = [
    "AAPL","MSFT","NVDA","AMZN","META","GOOGL","GOOG","BRK-B","LLY","AVGO",
    "JPM","TSLA","UNH","V","XOM","MA","JNJ","PG","HD","COST","MRK","ABBV",
    "CVX","BAC","CRM","NFLX","AMD","KO","PEP","ORCL","TMO","ACN","MCD",
    "CSCO","ABT","GE","DHR","TXN","PM","CAT","NEE","WMT","INTU","IBM",
    "SPGI","ISRG","LOW","BKNG","GS","AXP","SYK","VRTX","BLK","TJX","C",
    "ADI","MDLZ","GILD","MMC","CB","PGR","ETN","AMAT","BSX","DE","AMT",
    "CI","SCHW","REGN","MO","SO","DUK","AON","ZTS","CME","ITW","USB",
    "CL","EOG","SLB","FCX","WM","MCO","FDX","PLD","PNC","TGT","NSC",
    "COF","MMM","HUM","AFL","APD","F","GM","CARR","UBER","ABNB","DASH",
]


def fetch_sp500_symbols() -> list[str]:
    try:
        table = pd.read_html(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", flavor="lxml"
        )[0]
        symbols = (
            table["Symbol"]
            .str.replace(".", "-", regex=False)
            .tolist()
        )
        log.info(f"Fetched {len(symbols)} S&P 500 symbols from Wikipedia")
        return symbols
    except Exception as e:
        log.warning(f"Wikipedia fetch failed ({e}), using fallback list")
        return _FALLBACK


def build_universe(data_client: StockHistoricalDataClient) -> tuple[list[str], pd.DataFrame]:
    """
    Returns (universe_symbols, daily_bars_df).
    universe_symbols: top ~80% by dollar volume with full price history.
    daily_bars_df: MultiIndex (symbol, timestamp) daily bars for the universe.
    """
    symbols = fetch_sp500_symbols()

    end   = datetime.now(ET)
    start = end - timedelta(days=config.MIN_HISTORY_DAYS + 40)

    log.info(f"Downloading daily bars for {len(symbols)} candidates...")
    try:
        bars_df = data_client.get_stock_bars(StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
        )).df
    except Exception as e:
        log.error(f"Universe data fetch failed: {e}")
        return [], pd.DataFrame()

    if bars_df.empty:
        log.error("No bar data returned")
        return [], pd.DataFrame()

    present = bars_df.index.get_level_values(0).unique()

    # Require full history
    counts = bars_df.groupby(level=0).size()
    qualified = counts[counts >= config.MIN_HISTORY_DAYS].index.tolist()

    # Avg dollar volume over last 20 days
    dv = {}
    for sym in qualified:
        try:
            tail = bars_df.loc[sym].tail(20)
            dv[sym] = (tail["close"] * tail["volume"]).mean()
        except Exception:
            pass

    dv_series = pd.Series(dv).sort_values(ascending=False)
    keep_n    = int(len(dv_series) * (1 - config.SP500_LIQUIDITY_DROP))
    universe  = dv_series.iloc[:keep_n].index.tolist()

    log.info(
        f"Universe built: {len(universe)} names "
        f"(from {len(symbols)} S&P 500, {len(qualified)} with full history)"
    )
    return universe, bars_df
