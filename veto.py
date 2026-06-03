import logging
from datetime import datetime, date, timedelta

import pytz
import yfinance as yf

import config

log = logging.getLogger(__name__)
ET = pytz.timezone("America/New_York")


def _earnings_within_window(symbol: str) -> tuple[bool, str]:
    """
    Returns (should_veto, reason_string).
    Vetoes if a known earnings date falls within EARNINGS_BUFFER_DAYS.
    """
    try:
        ticker = yf.Ticker(symbol)
        cal = ticker.calendar

        # yfinance returns a dict or DataFrame depending on version
        if cal is None:
            return False, ""

        if isinstance(cal, dict):
            dates = cal.get("Earnings Date", [])
        elif hasattr(cal, "T"):
            row = cal.T
            dates = row.get("Earnings Date", pd.Series()).tolist() if hasattr(row, "get") else []
        else:
            dates = []

        today = datetime.now(ET).date()

        for d in (dates if isinstance(dates, list) else [dates]):
            try:
                ed = d.date() if hasattr(d, "date") else date.fromisoformat(str(d)[:10])
                days_away = (ed - today).days
                if 0 <= days_away <= config.EARNINGS_BUFFER_DAYS:
                    return True, f"earnings in {days_away}d ({ed})"
            except Exception:
                continue

    except Exception as e:
        log.debug(f"Calendar check failed for {symbol}: {e}")

    return False, ""


def run_veto(candidates: list[str]) -> tuple[list[str], list[str]]:
    """
    Apply veto rules to the ranked candidate list.
    Returns (clean_list, vetoed_list).

    Rules (spec Section 5):
      - Veto: earnings within EARNINGS_BUFFER_DAYS
      - (LLM/news red-flag check placeholder — extend here)
    """
    clean, vetoed = [], []

    for sym in candidates:
        veto, reason = _earnings_within_window(sym)
        if veto:
            log.info(f"  VETO {sym}: {reason}")
            vetoed.append(sym)
        else:
            clean.append(sym)

    log.info(f"Veto layer: {len(vetoed)} vetoed, {len(clean)} clean")
    return clean, vetoed
