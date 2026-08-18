"""
Fundamental data from SEC EDGAR XBRL frames.

Replaces the previous yfinance path, which returns HTTP 401 ("Invalid Crumb")
for `.info` and `.calendar` and therefore silently produced all-NaN quality and
value factors.

The frames API returns one concept for every filer in a period in a single
request, so the whole universe costs ~a dozen HTTP calls rather than one call
per symbol. SEC requires a descriptive User-Agent and asks for <10 req/s.
"""

import logging
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests

import datacache

log = logging.getLogger(__name__)

SEC_UA = os.getenv("SEC_USER_AGENT", "alpaca-factor-bot (contact: set SEC_USER_AGENT)")
HEADERS = {"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/{unit}/{period}.json"

# How many calendar quarters back to scan. TTM needs 4, but filers with
# off-calendar fiscal quarters land in different frames, so we over-fetch.
LOOKBACK_QUARTERS = 7
REQUEST_PAUSE = 0.12  # stay under SEC's 10 req/s guidance

# Filers tag the same line item differently. These are alternates for one
# economic quantity, tried in order — never a mix of different quantities,
# since the factor is z-scored cross-sectionally and mixing definitions
# would bias every name that fell back to a smaller numerator.
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
COST_TAGS = ["CostOfGoodsAndServicesSold", "CostOfRevenue"]


def _recent_quarters(n: int = LOOKBACK_QUARTERS, today: datetime | None = None) -> list[str]:
    """Most recent completed calendar quarters, newest first, as CY####Q# labels."""
    today = today or datetime.now()
    y, q = today.year, (today.month - 1) // 3 + 1
    out = []
    for _ in range(n):
        q -= 1
        if q == 0:
            q, y = 4, y - 1
        out.append(f"CY{y}Q{q}")
    return out


def _get_json(url: str, cache_key: str | None = None):
    if cache_key:
        hit = datacache.get(cache_key)
        if hit is not None:
            return hit
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        time.sleep(REQUEST_PAUSE)
        if r.status_code != 200:
            log.debug(f"SEC {r.status_code} for {url}")
            return None
        payload = r.json()
    except (requests.RequestException, ValueError) as e:
        log.debug(f"SEC fetch failed {url}: {e}")
        return None
    if cache_key:
        datacache.put(cache_key, payload)
    return payload


def sec_symbol(symbol: str) -> str:
    """
    Alpaca (and Wikipedia) write class shares as "BRK.B"; SEC writes "BRK-B".
    Symbols are otherwise identical.
    """
    return symbol.upper().replace(".", "-")


def ticker_to_cik() -> dict[str, int]:
    payload = _get_json(TICKERS_URL, cache_key="sec_company_tickers")
    if not payload:
        log.warning("SEC ticker->CIK map unavailable")
        return {}
    return {row["ticker"].upper(): int(row["cik_str"]) for row in payload.values()}


def _frame(concept: str, unit: str, period: str) -> dict[int, float]:
    """{cik: value} for one concept in one period. Empty dict if unavailable."""
    url = FRAMES_URL.format(concept=concept, unit=unit, period=period)
    payload = _get_json(url, cache_key=f"frame_{concept}_{unit}_{period}")
    if not payload or "data" not in payload:
        return {}
    return {int(d["cik"]): float(d["val"]) for d in payload["data"] if d.get("val") is not None}


def _ttm(concept: str, unit: str, periods: list[str]) -> dict[int, float]:
    """
    Trailing-twelve-month sum per CIK: the 4 most recent quarterly values found.
    CIKs with fewer than 4 quarters in the window are dropped rather than
    annualised, since a partial sum would understate the true TTM figure.
    """
    per_cik: dict[int, list[float]] = {}
    for p in periods:
        for cik, val in _frame(concept, unit, p).items():
            bucket = per_cik.setdefault(cik, [])
            if len(bucket) < 4:
                bucket.append(val)
    return {cik: float(sum(vals)) for cik, vals in per_cik.items() if len(vals) == 4}


def _first_available(concepts: list[str], unit: str, periods: list[str]) -> dict[int, float]:
    """TTM values per CIK, taking the first tag in `concepts` that a filer uses."""
    out: dict[int, float] = {}
    for concept in concepts:
        for cik, val in _ttm(concept, unit, periods).items():
            out.setdefault(cik, val)
    return out


def _latest_instant(concept: str, unit: str, periods: list[str]) -> dict[int, float]:
    """Most recent instantaneous value per CIK (balance-sheet items)."""
    out: dict[int, float] = {}
    for p in periods:
        for cik, val in _frame(concept, unit, f"{p}I").items():
            out.setdefault(cik, val)
    return out


def fetch_fundamentals(symbols: list[str]) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by symbol with columns:
      gross_profit_ttm, total_assets, eps_ttm

    Missing values are NaN. Callers must treat NaN as "unknown", never as zero.
    """
    cik_map = ticker_to_cik()
    if not cik_map:
        return pd.DataFrame(
            index=pd.Index(symbols, name="symbol"),
            columns=["gross_profit_ttm", "total_assets", "eps_ttm"],
            dtype=float,
        )

    quarters = _recent_quarters()
    log.info(f"Fetching SEC fundamentals over {quarters[-1]}..{quarters[0]}")

    gross = _ttm("GrossProfit", "USD", quarters)

    # Many filers report revenue and cost separately instead of tagging
    # GrossProfit directly. Same quantity, so it is safe to fill the gap.
    revenue = _first_available(REVENUE_TAGS, "USD", quarters)
    cogs = _first_available(COST_TAGS, "USD", quarters)
    for cik in set(revenue) & set(cogs):
        gross.setdefault(cik, revenue[cik] - cogs[cik])

    assets = _latest_instant("Assets", "USD", quarters)
    eps = _ttm("EarningsPerShareDiluted", "USD-per-shares", quarters)

    records = []
    for sym in symbols:
        cik = cik_map.get(sec_symbol(sym))
        records.append({
            "symbol": sym,
            "gross_profit_ttm": gross.get(cik, np.nan) if cik else np.nan,
            "total_assets": assets.get(cik, np.nan) if cik else np.nan,
            "eps_ttm": eps.get(cik, np.nan) if cik else np.nan,
        })

    df = pd.DataFrame(records).set_index("symbol")
    log.info(
        f"SEC coverage: gross profit {df['gross_profit_ttm'].notna().sum()}/{len(df)}, "
        f"assets {df['total_assets'].notna().sum()}/{len(df)}, "
        f"EPS {df['eps_ttm'].notna().sum()}/{len(df)}"
    )
    return df
