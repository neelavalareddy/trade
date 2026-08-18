import pytest

import config
from conftest import make_position


def test_no_drawdown_on_a_rising_equity_curve(bot):
    assert bot.check_drawdown(100_000) == "OK"
    assert bot.check_drawdown(110_000) == "OK"
    assert bot.peak_equity == 110_000


def test_derisk_fires_at_the_configured_threshold(bot):
    bot.check_drawdown(100_000)
    just_above = 100_000 * (1 - config.DRAWDOWN_DERISK + 0.001)
    assert bot.check_drawdown(just_above) == "OK"
    at_threshold = 100_000 * (1 - config.DRAWDOWN_DERISK)
    assert bot.check_drawdown(at_threshold) == "DERISK"


def test_derisk_only_fires_once_per_drawdown_episode(bot):
    bot.check_drawdown(100_000)
    assert bot.check_drawdown(84_000) == "DERISK"
    # Still under water on the next cycle — must not trim again.
    assert bot.check_drawdown(84_000) == "OK"
    assert bot.check_drawdown(83_000) == "OK"


def test_a_new_high_water_mark_rearms_the_derisk_latch(bot):
    bot.check_drawdown(100_000)
    assert bot.check_drawdown(84_000) == "DERISK"
    bot.check_drawdown(120_000)                      # new peak
    assert bot.check_drawdown(100_000) == "DERISK"   # -16.7% from the new peak


def test_halt_fires_and_latches(bot):
    bot.check_drawdown(100_000)
    assert bot.check_drawdown(79_000) == "HALT"
    assert bot.halted is True


def test_halt_takes_priority_over_derisk(bot):
    bot.check_drawdown(100_000)
    assert bot.check_drawdown(100_000 * (1 - config.DRAWDOWN_HALT)) == "HALT"


def test_invariants_pass_for_a_normal_book(bot):
    bot.trading._positions = [make_position("AAA", qty=50, price=100.0)]
    bot.assert_invariants(100_000)


def test_invariants_reject_a_short(bot):
    bot.trading._positions = [make_position("AAA", qty=-10, price=100.0)]
    with pytest.raises(AssertionError, match="SHORT DETECTED"):
        bot.assert_invariants(100_000)


def test_invariants_reject_an_oversized_position(bot):
    cap = config.MAX_POSITION_PCT * config.POSITION_CAP_TOLERANCE
    oversized = int(100_000 * (cap + 0.02) / 100.0)
    bot.trading._positions = [make_position("AAA", qty=oversized, price=100.0)]
    with pytest.raises(AssertionError, match="POSITION CAP BREACH"):
        bot.assert_invariants(100_000)


def test_invariants_allow_drift_up_to_the_tolerance(bot):
    cap = config.MAX_POSITION_PCT * config.POSITION_CAP_TOLERANCE
    drifted = int(100_000 * (cap - 0.005) / 100.0)
    bot.trading._positions = [make_position("AAA", qty=drifted, price=100.0)]
    bot.assert_invariants(100_000)


def test_invariants_reject_non_positive_equity(bot):
    with pytest.raises(AssertionError, match="NON-POSITIVE EQUITY"):
        bot.assert_invariants(0.0)


def test_monitor_liquidates_on_halt(bot):
    bot.check_drawdown(100_000)
    bot.trading._equity = 70_000
    bot.trading._positions = [make_position("AAA")]
    bot.monitor()
    assert bot.trading.liquidated == 1


def test_monitor_trims_half_on_derisk(bot):
    bot.check_drawdown(100_000)
    bot.trading._equity = 84_000
    bot.trading._positions = [make_position("AAA", qty=20, price=100.0)]
    bot.monitor()
    assert len(bot.trading.orders) == 1
    assert int(bot.trading.orders[0].qty) == 10


def test_monitor_on_an_empty_book_places_no_orders(bot):
    bot.monitor()
    assert bot.trading.orders == []
