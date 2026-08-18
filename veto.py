import logging

import config
import earnings

log = logging.getLogger(__name__)


def _lookup(calendar: dict[str, int], symbol: str) -> int | None:
    """
    Match a candidate against the calendar. Vendors disagree on how to write
    class shares (BRK.B / BRK-B / BRK/B), and missing a match here would
    silently skip the veto for that name.
    """
    base = symbol.upper()
    for variant in (base, base.replace(".", "-"), base.replace(".", "/")):
        if variant in calendar:
            return calendar[variant]
    return None


def run_veto(candidates: list[str]) -> tuple[list[str], list[str]]:
    """
    Apply veto rules to the ranked candidate list.
    Returns (clean_list, vetoed_list), clean_list preserving rank order.

    Rules (spec Section 5):
      - Veto: earnings within EARNINGS_BUFFER_DAYS
      - (LLM/news red-flag check placeholder — extend here)
    """
    if not candidates:
        return [], []

    calendar = earnings.upcoming_earnings(config.EARNINGS_BUFFER_DAYS)

    clean, vetoed = [], []
    for sym in candidates:
        days_away = _lookup(calendar, sym)
        if days_away is not None:
            log.info(f"  VETO {sym}: earnings in {days_away}d")
            vetoed.append(sym)
        else:
            clean.append(sym)

    log.info(f"Veto layer: {len(vetoed)} vetoed, {len(clean)} clean")
    return clean, vetoed
