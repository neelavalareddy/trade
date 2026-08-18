"""
Alpaca Factor Bot
- Runs automatically during market hours (9:30am-4pm ET)
- Sleeps and waits outside market hours
- Monitors positions every 5 minutes
- Full rebalance every Wednesday at 11am ET

CLI:
  python bot.py                  run the scheduled loop
  python bot.py --dry-run        same, but log orders instead of submitting them
  python bot.py --rebalance-now  force one rebalance immediately, then exit
  python bot.py --monitor-once   one monitor pass, then exit
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime, date

import numpy as np
import pytz
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient

import config
import datacache
import prices
import state as state_store
from universe import build_universe
from factors import compute_factors, rank_factors
from veto import run_veto

# ── Setup ──────────────────────────────────────────────────────────────────
load_dotenv()
ET = pytz.timezone("America/New_York")

_console = logging.StreamHandler(sys.stdout)
# The Windows console defaults to cp1252 and mangles the box-drawing and dash
# characters used throughout these log lines.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler("bot.log", encoding="utf-8"),
        _console,
    ],
)
log = logging.getLogger(__name__)

DRY_RUN = False

trading: TradingClient | None = None
data: StockHistoricalDataClient | None = None

# ── State ──────────────────────────────────────────────────────────────────
peak_equity: float | None = None
halted: bool = False
derisked_at_peak: float | None = None
last_rebalance: date | None = None


def load_state() -> None:
    global peak_equity, halted, derisked_at_peak, last_rebalance
    s = state_store.load()
    peak_equity = s["peak_equity"]
    halted = bool(s["halted"])
    derisked_at_peak = s["derisked_at_peak"]
    last_rebalance = state_store.parse_date(s["last_rebalance"])
    if peak_equity:
        log.info(f"Restored state: peak equity ${peak_equity:,.0f}, halted={halted}")


def save_state() -> None:
    state_store.save({
        "peak_equity": peak_equity,
        "halted": halted,
        "derisked_at_peak": derisked_at_peak,
        "last_rebalance": last_rebalance.isoformat() if last_rebalance else None,
    })


def connect() -> None:
    """Build API clients. Exits with a clear message if credentials are absent."""
    global trading, data
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        log.critical(
            "ALPACA_API_KEY / ALPACA_SECRET_KEY not set. "
            "Copy .env.example to .env and fill in your paper-trading keys."
        )
        sys.exit(1)

    if config.MODE.upper() == "LIVE":
        log.critical("BOT_MODE=LIVE is not supported by this bot — refusing to start.")
        sys.exit(1)

    trading = TradingClient(key, secret, paper=True)
    data = StockHistoricalDataClient(key, secret)

    try:
        account = trading.get_account()
    except Exception as e:
        log.critical(f"Alpaca rejected the credentials: {e}")
        sys.exit(1)
    log.info(f"Connected to Alpaca paper account | equity ${float(account.equity):,.0f}")


# ── Helpers ────────────────────────────────────────────────────────────────

def get_equity() -> float:
    return float(trading.get_account().equity)

def get_positions() -> dict:
    return {p.symbol: p for p in trading.get_all_positions()}

def get_open_orders() -> list:
    try:
        return list(trading.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)
        ))
    except Exception as e:
        log.error(f"  Could not read open orders: {e}")
        return []


def market_is_open() -> bool:
    try:
        return trading.get_clock().is_open
    except Exception:
        return False

def minutes_to_close() -> float:
    try:
        clock = trading.get_clock()
        return (clock.next_close - clock.timestamp).total_seconds() / 60
    except Exception:
        return 999

def seconds_to_open() -> float:
    try:
        clock = trading.get_clock()
        return (clock.next_open - clock.timestamp).total_seconds()
    except Exception:
        return 3600


# ── Invariants (spec §0) ───────────────────────────────────────────────────

def assert_invariants(equity: float):
    if equity <= 0:
        raise AssertionError(f"NON-POSITIVE EQUITY: {equity}")
    cap = config.MAX_POSITION_PCT * config.POSITION_CAP_TOLERANCE
    for p in trading.get_all_positions():
        assert float(p.qty) > 0, f"SHORT DETECTED: {p.symbol}"
        pct = abs(float(p.market_value)) / equity
        assert pct <= cap, f"POSITION CAP BREACH: {p.symbol} at {pct:.1%} (cap {cap:.1%})"


# ── Drawdown circuit breaker (spec §6) ─────────────────────────────────────

def check_drawdown(equity: float) -> str:
    global peak_equity, halted, derisked_at_peak
    if peak_equity is None or equity > peak_equity:
        peak_equity = equity
        derisked_at_peak = None   # new high water mark resets the derisk latch
    dd = (equity - peak_equity) / peak_equity
    if dd <= -config.DRAWDOWN_HALT:
        log.critical(f"DRAWDOWN HALT: {dd:.1%} from peak ${peak_equity:,.0f} — liquidating")
        halted = True
        return "HALT"
    if dd <= -config.DRAWDOWN_DERISK:
        # Trim once per drawdown episode, not every 5-minute cycle.
        if derisked_at_peak == peak_equity:
            log.info(f"Drawdown {dd:.1%} — already derisked at this peak, holding")
            return "OK"
        log.warning(f"DRAWDOWN DERISK: {dd:.1%} — trimming positions")
        derisked_at_peak = peak_equity
        return "DERISK"
    return "OK"


# ── Orders ─────────────────────────────────────────────────────────────────

def limit_buy(symbol: str, qty: int, price: float):
    px = round(price * (1 + config.LIMIT_OFFSET_BPS / 10_000), 2)
    if DRY_RUN:
        log.info(f"  [DRY] BUY  {qty:>5} {symbol:<6} @ ${px:.2f}")
        return
    try:
        o = trading.submit_order(LimitOrderRequest(
            symbol=symbol, qty=qty,
            side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=px,
        ))
        log.info(f"  BUY  {qty:>5} {symbol:<6} @ ${px:.2f}  [{o.id}]")
    except Exception as e:
        log.error(f"  Buy failed {symbol}: {e}")

def limit_sell(symbol: str, qty: int, price: float, reason: str):
    px = round(price * (1 - config.LIMIT_OFFSET_BPS / 10_000), 2)
    if DRY_RUN:
        log.info(f"  [DRY] SELL {qty:>5} {symbol:<6} @ ${px:.2f}  [{reason}]")
        return
    try:
        o = trading.submit_order(LimitOrderRequest(
            symbol=symbol, qty=qty,
            side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=px,
        ))
        log.info(f"  SELL {qty:>5} {symbol:<6} @ ${px:.2f}  [{reason}]  [{o.id}]")
    except Exception as e:
        log.error(f"  Sell failed {symbol}: {e}")

def cancel_open_orders():
    """Stale DAY orders from an earlier cycle would double up on new targets."""
    if DRY_RUN:
        log.info("  [DRY] cancel all open orders")
        return
    try:
        trading.cancel_orders()
    except Exception as e:
        log.error(f"  Cancel open orders failed: {e}")

def liquidate_all():
    if DRY_RUN:
        log.info("  [DRY] close all positions")
        return
    try:
        trading.close_all_positions(cancel_orders=True)
    except Exception as e:
        log.error(f"  Liquidation failed: {e}")


# ── Position sizing ─────────────────────────────────────────────────────────

def compute_target_weights(ranked, final_set: list[str]) -> dict[str, float]:
    vols = {
        s: ranked.loc[s, "annual_vol"]
        for s in final_set
        if s in ranked.index
        and not np.isnan(ranked.loc[s, "annual_vol"])
        and ranked.loc[s, "annual_vol"] > 0
    }
    if not vols:
        return {}
    total = sum(1 / v for v in vols.values())
    raw   = {s: (1 / v) / total for s, v in vols.items()}
    n     = len(vols)
    avg_v = np.mean(list(vols.values()))
    scale = min(config.TARGET_PORTFOLIO_VOL / (avg_v / np.sqrt(n)), 1.0) if avg_v > 0 else 1.0
    return {s: min(w * scale, config.MAX_POSITION_PCT) for s, w in raw.items()}


# ── Intraday monitor (every 5 min during market hours) ─────────────────────

def monitor():
    """Quick check: drawdown, invariants, log portfolio status."""
    equity    = get_equity()
    positions = get_positions()
    dd        = check_drawdown(equity)

    if dd == "HALT":
        liquidate_all()
        save_state()
        return

    if dd == "DERISK":
        for sym, pos in positions.items():
            qty = max(1, int(float(pos.qty) * 0.5))
            limit_sell(sym, qty, float(pos.current_price), "derisk")
        save_state()
        return

    try:
        assert_invariants(equity)
    except AssertionError as e:
        log.critical(f"INVARIANT VIOLATION: {e}")

    # Log current P&L per position
    if positions:
        log.info(f"  Portfolio ${equity:,.0f} | {len(positions)} positions:")
        for sym, pos in positions.items():
            entry   = float(pos.avg_entry_price)
            current = float(pos.current_price)
            pnl_pct = (current - entry) / entry if entry else 0.0
            log.info(f"    {sym:<6}  entry=${entry:.2f}  now=${current:.2f}  pnl={pnl_pct:+.2%}")
    else:
        log.info(f"  Portfolio ${equity:,.0f} | No open positions")

    # DAY limit orders expire unfilled at the close and are not retried until
    # the next rebalance, so an order resting all session is worth seeing.
    resting = get_open_orders()
    if resting:
        log.info(f"  {len(resting)} unfilled order(s) resting:")
        for o in resting:
            log.info(f"    {str(o.side).split('.')[-1]:<4} {o.qty:>6} {o.symbol:<6} "
                     f"limit ${float(o.limit_price):.2f}")

    save_state()


# ── Weekly rebalance ────────────────────────────────────────────────────────

def rebalance():
    log.info("=" * 65)
    log.info(f"  REBALANCE START{'  [DRY RUN — no orders will be sent]' if DRY_RUN else ''}")
    log.info("=" * 65)

    equity = get_equity()

    try:
        assert_invariants(equity)
    except AssertionError as e:
        log.critical(f"INVARIANT VIOLATION — skipping rebalance: {e}")
        return

    dd = check_drawdown(equity)
    if dd == "HALT":
        liquidate_all()
        save_state()
        return
    if dd == "DERISK":
        for p in trading.get_all_positions():
            qty = max(1, int(float(p.qty) * 0.5))
            limit_sell(p.symbol, qty, float(p.current_price), "derisk")
        save_state()
        return

    # Build universe + bars
    universe, bars_df = build_universe(data)
    if not universe:
        log.error("Empty universe — aborting rebalance")
        return

    # Compute + rank factors
    factor_df = compute_factors(universe, bars_df)
    ranked    = rank_factors(factor_df)
    if ranked.empty:
        log.error("No ranked names — aborting rebalance")
        return
    log.info(f"Ranked {len(ranked)} names")

    cancel_open_orders()

    # Exit positions that fell below top 40%
    positions = get_positions()
    exiting = set()
    for sym, pos in positions.items():
        if sym not in ranked.index:
            limit_sell(sym, int(float(pos.qty)), float(pos.current_price), "not in universe")
            exiting.add(sym)
        elif ranked.loc[sym, "rank_pct"] > config.RANK_EXIT_PCT:
            rp = ranked.loc[sym, "rank_pct"]
            limit_sell(sym, int(float(pos.qty)), float(pos.current_price), f"rank exit {rp:.0%}")
            exiting.add(sym)

    # Veto layer
    candidates = ranked.head(config.CANDIDATE_POOL).index.tolist()
    log.info(f"Veto check on top {len(candidates)} candidates...")
    clean, vetoed = run_veto(candidates)
    final_set     = clean[: config.TARGET_MAX]

    if len(final_set) < config.TARGET_MIN:
        log.warning(f"Only {len(final_set)} clean names (min {config.TARGET_MIN})")

    log.info(f"Final set ({len(final_set)}): {final_set}")

    # Target weights. Names being sold above are treated as already gone, so a
    # rank-exit followed by a re-entry in the same cycle does not double-count.
    target_w  = compute_target_weights(ranked, final_set)
    current_w = {
        s: abs(float(p.market_value)) / equity
        for s, p in positions.items()
        if s not in exiting
    }

    # Price orders off the live IEX print, not the delayed daily bar.
    live = prices.latest_prices(data, final_set)

    # Place orders
    for sym in final_set:
        tw   = target_w.get(sym, 0.0)
        cw   = current_w.get(sym, 0.0)
        diff = tw - cw
        if abs(diff) < config.MIN_TRADE_PCT:
            continue
        price = live.get(sym)
        if not price:
            price = ranked.loc[sym, "last_price"] if sym in ranked.index else None
        if not price or np.isnan(price):
            continue
        qty = int((abs(diff) * equity) / price)
        if qty < 1:
            # The bot trades whole shares only, so a high-priced name whose
            # target weight is under one share is silently unbuyable.
            log.info(
                f"  SKIP {sym:<6} target {tw:.2%} of equity is under one share "
                f"at ${price:,.2f}"
            )
            continue
        if diff > 0:
            limit_buy(sym, qty, price)
        else:
            limit_sell(sym, qty, price, "trim overweight")

    log.info(f"Rebalance done | Equity ${equity:,.0f}")
    log.info("=" * 65)
    save_state()


def is_rebalance_time(now: datetime | None = None) -> bool:
    now = now or datetime.now(ET)
    return (
        now.weekday() == config.REBALANCE_WEEKDAY
        and now.hour == config.REBALANCE_HOUR
        and now.minute < config.REBALANCE_WINDOW
    )


# ── Main loop ───────────────────────────────────────────────────────────────

def run_loop():
    global last_rebalance

    log.info("=" * 65)
    log.info(f"  Alpaca Factor Bot  |  PAPER TRADING{'  |  DRY RUN' if DRY_RUN else ''}")
    log.info("  Active during market hours (9:30am-4:00pm ET)")
    log.info("  Rebalance: Wednesday 11:00am ET")
    log.info("=" * 65)

    while True:
        try:
            if halted:
                log.critical("BOT HALTED — fix the issue, delete state.json, and restart")
                time.sleep(3600)
                continue

            if not market_is_open():
                secs = seconds_to_open()
                hrs  = int(secs // 3600)
                mins = int((secs % 3600) // 60)
                log.info(f"Market closed — next open in {hrs}h {mins}m. Sleeping...")
                # Wake just before the bell; cap each nap at an hour so the
                # loop stays responsive. Never sleep a negative duration.
                time.sleep(max(30, min(secs - 30, 3600)))
                continue

            today = datetime.now(ET).date()

            # Wednesday 11am → full rebalance
            if is_rebalance_time() and last_rebalance != today:
                rebalance()
                last_rebalance = today
                save_state()
            else:
                # Every 5 minutes during market hours → monitor positions
                monitor()

            # Check if market is about to close
            if minutes_to_close() <= 1:
                log.info("Market closing — see you tomorrow")
                time.sleep(120)
                continue

        except KeyboardInterrupt:
            log.info("Stopped by user")
            save_state()
            break
        except Exception as e:
            log.error(f"Error: {e}", exc_info=True)

        time.sleep(300)  # 5 minute cycle


def main(argv: list[str] | None = None) -> int:
    global DRY_RUN, last_rebalance

    p = argparse.ArgumentParser(description="Alpaca factor bot (paper trading only)")
    p.add_argument("--dry-run", action="store_true",
                   help="run the full strategy but log orders instead of submitting them")
    p.add_argument("--rebalance-now", action="store_true",
                   help="force one rebalance immediately, then exit")
    p.add_argument("--monitor-once", action="store_true",
                   help="run one monitor pass, then exit")
    p.add_argument("--force", action="store_true",
                   help="allow --rebalance-now while the market is closed")
    args = p.parse_args(argv)

    DRY_RUN = args.dry_run
    load_state()
    connect()
    datacache.purge_stale()

    if args.rebalance_now:
        # Limit prices come from the last print. Submitting live orders while
        # the market is closed prices them off a stale close and queues them
        # into the next open, where an overnight gap can fill them well away
        # from the intended level.
        if not DRY_RUN and not args.force and not market_is_open():
            log.critical(
                "Market is closed — refusing to submit live orders priced off a "
                "stale close. Re-run during market hours, add --dry-run to see "
                "the intended orders, or --force to override."
            )
            return 1
        rebalance()
        last_rebalance = datetime.now(ET).date()
        save_state()
        return 0

    if args.monitor_once:
        monitor()
        return 0

    run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
