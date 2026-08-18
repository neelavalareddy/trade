"""
Offline tests for the SEC / Nasdaq / Wikipedia data layer. Every HTTP call is
stubbed — the suite must pass with no network.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
import datacache
import earnings
import fundamentals
import universe
import veto


@pytest.fixture(autouse=True)
def no_cache(monkeypatch, tmp_path):
    """Keep tests off the real cache directory and out of each other's way."""
    monkeypatch.setattr(datacache, "CACHE_DIR", str(tmp_path / "cache"))


# ── SEC fundamentals ───────────────────────────────────────────────────────

def test_recent_quarters_walks_backwards_from_the_last_completed_quarter():
    qs = fundamentals._recent_quarters(5, today=date(2026, 8, 18))
    assert qs == ["CY2026Q2", "CY2026Q1", "CY2025Q4", "CY2025Q3", "CY2025Q2"]


def test_recent_quarters_rolls_over_the_year_boundary():
    qs = fundamentals._recent_quarters(2, today=date(2026, 1, 15))
    assert qs == ["CY2025Q4", "CY2025Q3"]


def test_ttm_sums_exactly_four_quarters(monkeypatch):
    frames = {"CY2026Q2": 10.0, "CY2026Q1": 20.0, "CY2025Q4": 30.0,
              "CY2025Q3": 40.0, "CY2025Q2": 999.0}
    monkeypatch.setattr(fundamentals, "_frame",
                        lambda c, u, p: {1: frames[p]} if p in frames else {})
    ttm = fundamentals._ttm("X", "USD", list(frames))
    assert ttm[1] == pytest.approx(100.0)   # the 5th quarter is excluded


def test_ttm_drops_filers_with_partial_history(monkeypatch):
    monkeypatch.setattr(fundamentals, "_frame",
                        lambda c, u, p: {1: 10.0} if p == "CY2026Q2" else {})
    assert fundamentals._ttm("X", "USD", ["CY2026Q2", "CY2026Q1"]) == {}


def test_latest_instant_prefers_the_newest_period(monkeypatch):
    monkeypatch.setattr(fundamentals, "_frame",
                        lambda c, u, p: {1: 500.0} if p == "CY2026Q2I" else {1: 100.0})
    got = fundamentals._latest_instant("Assets", "USD", ["CY2026Q2", "CY2026Q1"])
    assert got[1] == 500.0


def test_first_available_falls_back_across_tags(monkeypatch):
    def fake_ttm(concept, unit, periods):
        return {1: 7.0} if concept == "TagB" else {}
    monkeypatch.setattr(fundamentals, "_ttm", fake_ttm)
    assert fundamentals._first_available(["TagA", "TagB"], "USD", [])[1] == 7.0


def test_fetch_fundamentals_maps_tickers_to_cik_values(monkeypatch):
    monkeypatch.setattr(fundamentals, "ticker_to_cik", lambda: {"AAA": 1, "BBB": 2})
    monkeypatch.setattr(fundamentals, "_ttm", lambda c, u, p: (
        {1: 400.0, 2: 100.0} if c == "GrossProfit"
        else {1: 8.0, 2: 2.0} if c == "EarningsPerShareDiluted" else {}
    ))
    monkeypatch.setattr(fundamentals, "_latest_instant", lambda c, u, p: {1: 1000.0, 2: 500.0})

    df = fundamentals.fetch_fundamentals(["AAA", "BBB", "UNKNOWN"])
    assert df.loc["AAA", "gross_profit_ttm"] == 400.0
    assert df.loc["BBB", "total_assets"] == 500.0
    assert np.isnan(df.loc["UNKNOWN", "eps_ttm"])


def test_fetch_fundamentals_degrades_to_all_nan_when_sec_is_down(monkeypatch):
    monkeypatch.setattr(fundamentals, "ticker_to_cik", lambda: {})
    df = fundamentals.fetch_fundamentals(["AAA", "BBB"])
    assert df.isna().all().all()
    assert list(df.columns) == ["gross_profit_ttm", "total_assets", "eps_ttm"]


# ── Earnings calendar + veto ───────────────────────────────────────────────

def test_upcoming_earnings_records_days_until_report(monkeypatch):
    today = date(2026, 8, 17)   # a Monday
    monkeypatch.setattr(earnings, "_symbols_reporting_on",
                        lambda d: ["AAA"] if d == date(2026, 8, 19) else [])
    got = earnings.upcoming_earnings(14, today=today)
    assert got == {"AAA": 2}


def test_upcoming_earnings_skips_weekends(monkeypatch):
    seen = []
    monkeypatch.setattr(earnings, "_symbols_reporting_on",
                        lambda d: seen.append(d) or [])
    earnings.upcoming_earnings(6, today=date(2026, 8, 17))
    assert all(d.weekday() < 5 for d in seen)


def test_upcoming_earnings_keeps_the_earliest_date_for_a_symbol(monkeypatch):
    monkeypatch.setattr(earnings, "_symbols_reporting_on", lambda d: ["AAA"])
    got = earnings.upcoming_earnings(5, today=date(2026, 8, 17))
    assert got["AAA"] == 0


def test_veto_removes_names_reporting_soon(monkeypatch):
    monkeypatch.setattr(veto.earnings, "upcoming_earnings", lambda days: {"BBB": 3})
    clean, vetoed = veto.run_veto(["AAA", "BBB", "CCC"])
    assert clean == ["AAA", "CCC"]
    assert vetoed == ["BBB"]


def test_veto_preserves_rank_order(monkeypatch):
    monkeypatch.setattr(veto.earnings, "upcoming_earnings", lambda days: {"C": 1})
    clean, _ = veto.run_veto(["A", "B", "C", "D"])
    assert clean == ["A", "B", "D"]


def test_veto_passes_everything_through_when_the_calendar_is_empty(monkeypatch):
    monkeypatch.setattr(veto.earnings, "upcoming_earnings", lambda days: {})
    clean, vetoed = veto.run_veto(["AAA", "BBB"])
    assert clean == ["AAA", "BBB"] and vetoed == []


def test_veto_on_an_empty_candidate_list_makes_no_network_call(monkeypatch):
    monkeypatch.setattr(veto.earnings, "upcoming_earnings",
                        lambda days: pytest.fail("should not be called"))
    assert veto.run_veto([]) == ([], [])


# ── Universe ───────────────────────────────────────────────────────────────

def test_universe_falls_back_when_wikipedia_is_unreachable(monkeypatch):
    import requests
    def boom(*a, **k):
        raise requests.RequestException("403")
    monkeypatch.setattr(universe.requests, "get", boom)
    assert universe.fetch_sp500_symbols() == universe._FALLBACK


def test_universe_rejects_a_truncated_wikipedia_table(monkeypatch):
    monkeypatch.setattr(universe.pd, "read_html",
                        lambda *a, **k: [pd.DataFrame({"Symbol": ["AAPL", "MSFT"]})])
    monkeypatch.setattr(universe.requests, "get",
                        lambda *a, **k: type("R", (), {"text": "<html></html>",
                                                       "raise_for_status": lambda s: None})())
    assert universe.fetch_sp500_symbols() == universe._FALLBACK


def test_universe_keeps_alpacas_dotted_class_shares(monkeypatch):
    """
    Alpaca rejects "BRK-B" outright, and it rejects the entire batch request
    with it, so a single rewritten ticker aborts the whole rebalance.
    """
    table = pd.DataFrame({"Symbol": [f"S{i}" for i in range(500)] + ["BRK.B", "BF.B", "AAPL"]})
    monkeypatch.setattr(universe.pd, "read_html", lambda *a, **k: [table])
    monkeypatch.setattr(universe.requests, "get",
                        lambda *a, **k: type("R", (), {"text": "<html></html>",
                                                       "raise_for_status": lambda s: None})())
    syms = universe.fetch_sp500_symbols()
    assert "BRK.B" in syms and "BF.B" in syms
    assert "BRK-B" not in syms


def test_fallback_universe_uses_alpaca_ticker_format():
    assert "BRK.B" in universe._FALLBACK
    assert not any("-" in s for s in universe._FALLBACK)


def test_sec_symbol_translates_class_shares():
    assert fundamentals.sec_symbol("BRK.B") == "BRK-B"
    assert fundamentals.sec_symbol("aapl") == "AAPL"


def test_fetch_fundamentals_finds_class_shares_under_the_sec_spelling(monkeypatch):
    monkeypatch.setattr(fundamentals, "ticker_to_cik", lambda: {"BRK-B": 42})
    monkeypatch.setattr(fundamentals, "_ttm", lambda c, u, p: {42: 5.0})
    monkeypatch.setattr(fundamentals, "_latest_instant", lambda c, u, p: {42: 100.0})
    df = fundamentals.fetch_fundamentals(["BRK.B"])
    assert df.loc["BRK.B", "total_assets"] == 100.0


@pytest.mark.parametrize("calendar_spelling", ["BRK.B", "BRK-B", "BRK/B"])
def test_veto_matches_class_shares_however_the_vendor_spells_them(
    monkeypatch, calendar_spelling
):
    monkeypatch.setattr(veto.earnings, "upcoming_earnings",
                        lambda days: {calendar_spelling: 2})
    clean, vetoed = veto.run_veto(["BRK.B", "AAPL"])
    assert vetoed == ["BRK.B"]
    assert clean == ["AAPL"]


# ── Cache ──────────────────────────────────────────────────────────────────

def test_cache_round_trips_a_value():
    datacache.put("k", {"a": 1})
    assert datacache.get("k") == {"a": 1}


def test_cache_misses_on_a_different_day():
    datacache.put("k", [1, 2], day="2026-01-01")
    assert datacache.get("k", day="2026-01-02") is None


def test_cache_miss_returns_none_not_an_error():
    assert datacache.get("never-written") is None


def test_cache_sanitises_keys_with_path_separators():
    datacache.put("a/b\\c", 1)
    assert datacache.get("a/b\\c") == 1
