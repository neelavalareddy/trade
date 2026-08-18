import io
import logging
from datetime import datetime, timedelta

import pandas as pd
import pytz
import requests

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
import config
import datacache

log = logging.getLogger(__name__)
ET = pytz.timezone("America/New_York")

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Wikipedia returns 403 to pandas' default urllib User-Agent.
WIKI_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# Fallback list if Wikipedia fetch fails
_FALLBACK = [
    "AAPL","MSFT","NVDA","AMZN","META","GOOGL","GOOG","BRK.B","LLY","AVGO",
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
    cached = datacache.get("sp500_symbols")
    if cached:
        return cached

    try:
        r = requests.get(SP500_URL, headers=WIKI_HEADERS, timeout=30)
        r.raise_for_status()
        table = pd.read_html(io.StringIO(r.text), flavor="lxml")[0]
        # Wikipedia already uses Alpaca's dotted class-share convention
        # ("BRK.B"). Rewriting the dot to a hyphen makes Alpaca reject the
        # whole batch request with "invalid symbol", which aborts the
        # rebalance; SEC lookups do that translation themselves.
        symbols = table["Symbol"].astype(str).str.strip().tolist()
        if len(symbols) < 400:
            raise ValueError(f"only {len(symbols)} symbols parsed")
        log.info(f"Fetched {len(symbols)} S&P 500 symbols from Wikipedia")
        datacache.put("sp500_symbols", symbols)
        return symbols
    except (requests.RequestException, ValueError, KeyError, IndexError) as e:
        log.warning(f"Wikipedia fetch failed ({e}), using fallback list of {len(_FALLBACK)}")
        return _FALLBACK


def build_universe(data_client: StockHistoricalDataClient) -> tuple[list[str], pd.DataFrame]:
    """
    Returns (universe_symbols, daily_bars_df).
    universe_symbols: top ~80% by dollar volume with full price history.
    daily_bars_df: MultiIndex (symbol, timestamp) daily bars for the universe.
    """
    symbols = fetch_sp500_symbols()

    end   = datetime.now(ET) - timedelta(minutes=config.DATA_DELAY_MINUTES)
    lookback = int((config.MIN_HISTORY_DAYS + 40) * config.CALENDAR_DAYS_PER_TRADING_DAY)
    start = end - timedelta(days=lookback)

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
