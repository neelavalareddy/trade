"""
Persisted risk state.

The drawdown circuit breaker measures equity against its running peak. Holding
that peak only in memory meant a crash-and-restart (which run_bot.bat does
automatically) reset the peak to the current, already-drawn-down equity — so a
bot that had fallen 19% would silently forget and never trip the halt.
"""

import json
import logging
import os
from datetime import date

log = logging.getLogger(__name__)

STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")

_DEFAULT = {
    "peak_equity": None,
    "halted": False,
    "derisked_at_peak": None,
    "last_rebalance": None,
}


def load() -> dict:
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        if not isinstance(e, FileNotFoundError):
            log.warning(f"State file unreadable ({e}) — starting fresh")
        return dict(_DEFAULT)
    merged = dict(_DEFAULT)
    merged.update({k: v for k, v in data.items() if k in _DEFAULT})
    return merged


def save(state: dict) -> None:
    try:
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump({k: state.get(k) for k in _DEFAULT}, f, indent=2)
    except OSError as e:
        log.error(f"Could not persist state: {e}")


def parse_date(value) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None
