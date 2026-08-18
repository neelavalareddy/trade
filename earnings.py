"""
Upcoming earnings dates from the Nasdaq calendar API.

Replaces yfinance's `Ticker.calendar`, which currently returns an empty dict
behind an HTTP 401. Nasdaq is queried by date rather than by symbol: one
request covers every company reporting that day, so a two-week veto window
costs ~10 requests for the whole universe instead of one per candidate.
"""

import logging
from datetime import date, datetime, timedelta

import pytz
import requests

import datacache

log = logging.getLogger(__name__)
ET = pytz.timezone("America/New_York")

CALENDAR_URL = "https://api.nasdaq.com/api/calendar/earnings"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}


def _symbols_reporting_on(day: date) -> list[str]:
    key = f"earnings_{day.isoformat()}"
    hit = datacache.get(key)
    if hit is not None:
        return hit

    try:
        r = requests.get(
            CALENDAR_URL, params={"date": day.isoformat()}, headers=HEADERS, timeout=25
        )
        if r.status_code != 200:
            log.debug(f"Nasdaq calendar {r.status_code} for {day}")
            return []
        rows = (r.json().get("data") or {}).get("rows") or []
    except (requests.RequestException, ValueError) as e:
        log.debug(f"Nasdaq calendar failed for {day}: {e}")
        return []

    symbols = [str(row["symbol"]).upper() for row in rows if row.get("symbol")]
    datacache.put(key, symbols)
    return symbols


def upcoming_earnings(window_days: int, today: date | None = None) -> dict[str, int]:
    """
    Returns {symbol: days_until_report} for every company reporting within
    `window_days` calendar days. Weekends are skipped (US issuers do not
    report then) to keep the request count down.
    """
    today = today or datetime.now(ET).date()
    out: dict[str, int] = {}
    hits = 0

    for offset in range(window_days + 1):
        day = today + timedelta(days=offset)
        if day.weekday() >= 5:
            continue
        for sym in _symbols_reporting_on(day):
            out.setdefault(sym, offset)
            hits += 1

    if not hits:
        log.warning(
            "Earnings calendar returned nothing — earnings veto is INACTIVE this run"
        )
    else:
        log.info(f"Earnings calendar: {len(out)} symbols reporting within {window_days}d")
    return out
