"""
Tiny on-disk JSON cache.

Fundamental and calendar data changes at most once a day, but a rebalance
touches the same endpoints for hundreds of symbols. Caching by (key, day)
keeps a re-run cheap and keeps us well inside SEC/Nasdaq rate limits.
"""

import json
import logging
import os
from datetime import datetime

log = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def _path(key: str, day: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)
    return os.path.join(CACHE_DIR, f"{safe}__{day}.json")


def get(key: str, day: str | None = None):
    """Return cached value for today, or None on any miss."""
    day = day or datetime.now().strftime("%Y-%m-%d")
    try:
        with open(_path(key, day), "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def put(key: str, value, day: str | None = None) -> None:
    day = day or datetime.now().strftime("%Y-%m-%d")
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(_path(key, day), "w", encoding="utf-8") as f:
            json.dump(value, f)
    except OSError as e:
        log.debug(f"Cache write failed for {key}: {e}")


def purge_stale(keep_days: int = 3) -> int:
    """Delete cache files older than keep_days. Returns count removed."""
    if not os.path.isdir(CACHE_DIR):
        return 0
    cutoff = datetime.now().timestamp() - keep_days * 86400
    removed = 0
    for name in os.listdir(CACHE_DIR):
        p = os.path.join(CACHE_DIR, name)
        try:
            if os.path.getmtime(p) < cutoff:
                os.remove(p)
                removed += 1
        except OSError:
            continue
    return removed
