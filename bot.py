"""
Alpaca Factor Bot
- Runs automatically during market hours (9:30am-4pm ET)
- Sleeps and waits outside market hours
- Monitors positions every 5 minutes
- Full rebalance every Wednesday at 11am ET
"""

import os, time, logging
from datetime import datetime, date
import numpy as np, pytz
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient

import config
from universe import build_universe
from factors import compute_factors, rank_factors
from veto import run_veto

# ── Setup ──────────────────────────────────────────────────────────────────
load_dotenv()
ET = pytz.timezone("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler("bot.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

trading = TradingClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"), paper=True)
data    = StockHistoricalDataClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"))

# ── State ──────────────────────────────────────────────────────────────────
peak_equity: float | None = None
halted: bool              = False
last_rebalance: date | None = None


# ── Helpers ────────────────────────────────────────────────────────────────

def get_equity() -> float:
    return float(trading.get_account().equity)

def get_positions() -> dict:
    return {p.symbol: p for p in trading.get_all_positions()}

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
    for p in trading.get_all_positions():
        assert float(p.qty) > 0, f"SHORT DETECTED: {p.symbol}"
        pct = abs(float(p.market_value)) / equity
        assert pct <= 0.13, f"POSITION CAP BREACH: {p.symbol} at {pct:.1%}"


# ── Drawdown circuit breaker (spec §6) ─────────────────────────────────────

def check_drawdown(equity: float) -> str:
    global peak_equity, halted
    if peak_equity is None or equity > peak_equity:
        peak_equity = equity
    dd = (equity - peak_equity) / peak_equity
    if dd <= -config.DRAWDOWN_HALT:
        log.critical(f"DRAWDOWN HALT: {dd:.1%} from peak ${peak_equity:,.0f} — liquidating")
        halted = True
        return "HALT"
    if dd <= -config.DRAWDOWN_DERISK:
        log.warning(f"DRAWDOWN DERISK: {dd:.1%} — trimming positions")
        return "DERISK"
    return "OK"


# ── Orders ─────────────────────────────────────────────────────────────────

def limit_buy(symbol: str, qty: int, price: float):
    px = round(price * (1 + config.LIMIT_OFFSET_BPS / 10_000), 2)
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
    try:
        o = trading.submit_order(LimitOrderRequest(
            symbol=symbol, qty=qty,
            side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=px,
        ))
        log.info(f"  SELL {qty:>5} {symbol:<6} @ ${px:.2f}  [{reason}]  [{o.id}]")
    except Exception as e:
        log.error(f"  Sell failed {symbol}: {e}")


# ── Position sizing ─────────────────────────────────────────────────────────

def compute_target_weights(ranked, final_set: list[str]) -> dict[str, float]:
    vols = {
        s: ranked.loc[s, "annual_vol"]
        for s in final_set
        if s in ranked.index and not np.isnan(ranked.loc[s, "annual_vol"])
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
        trading.close_all_positions(cancel_orders=True)
        return

    if dd == "DERISK":
        for sym, pos in positions.items():
            qty = max(1, int(float(pos.qty) * 0.5))
            limit_sell(sym, qty, float(pos.current_price), "derisk")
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
            pnl_pct = (current - entry) / entry
            log.info(f"    {sym:<6}  entry=${entry:.2f}  now=${current:.2f}  pnl={pnl_pct:+.2%}")
    else:
        log.info(f"  Portfolio ${equity:,.0f} | No open positions")


# ── Weekly rebalance ────────────────────────────────────────────────────────

def rebalance():
    log.info("=" * 65)
    log.info("  REBALANCE START")
    log.info("=" * 65)

    equity = get_equity()

    try:
        assert_invariants(equity)
    except AssertionError as e:
        log.critical(f"INVARIANT VIOLATION — skipping rebalance: {e}")
        return

    dd = check_drawdown(equity)
    if dd == "HALT":
        trading.close_all_positions(cancel_orders=True)
        return
    if dd == "DERISK":
        for p in trading.get_all_positions():
            qty = max(1, int(float(p.qty) * 0.5))
            limit_sell(p.symbol, qty, float(p.current_price), "derisk")
        return

    # Build universe + bars
    universe, bars_df = build_universe(data)
    if not universe:
        log.error("Empty universe — aborting rebalance")
        return

    # Compute + rank factors
    factor_df = compute_factors(universe, bars_df)
    ranked    = rank_factors(factor_df)
    log.info(f"Ranked {len(ranked)} names")

    # Exit positions that fell below top 40%
    positions = get_positions()
    for sym, pos in positions.items():
        if sym not in ranked.index:
            limit_sell(sym, int(float(pos.qty)), float(pos.current_price), "not in universe")
        elif ranked.loc[sym, "rank_pct"] > config.RANK_EXIT_PCT:
            rp = ranked.loc[sym, "rank_pct"]
            limit_sell(sym, int(float(pos.qty)), float(pos.current_price), f"rank exit {rp:.0%}")

    # Veto layer
    candidates = ranked.head(config.CANDIDATE_POOL).index.tolist()
    log.info(f"Veto check on top {len(candidates)} candidates...")
    clean, vetoed = run_veto(candidates)
    final_set     = clean[: config.TARGET_MAX]

    if len(final_set) < config.TARGET_MIN:
        log.warning(f"Only {len(final_set)} clean names (min {config.TARGET_MIN})")

    log.info(f"Final set ({len(final_set)}): {final_set}")

    # Target weights
    target_w  = compute_target_weights(ranked, final_set)
    positions = get_positions()
    current_w = {s: abs(float(p.market_value)) / equity for s, p in positions.items()}

    # Place orders
    for sym in final_set:
        tw   = target_w.get(sym, 0.0)
        cw   = current_w.get(sym, 0.0)
        diff = tw - cw
        if abs(diff) < config.MIN_TRADE_PCT:
            continue
        price = ranked.loc[sym, "last_price"] if sym in ranked.index else None
        if not price or np.isnan(price):
            continue
        if diff > 0:
            qty = int((diff * equity) / price)
            if qty >= 1:
                limit_buy(sym, qty, price)
        else:
            qty = int((abs(diff) * equity) / price)
            if qty >= 1:
                limit_sell(sym, qty, price, "trim overweight")

    log.info(f"Rebalance done | Equity ${equity:,.0f}")
    log.info("=" * 65)


def is_rebalance_time() -> bool:
    now = datetime.now(ET)
    return (
        now.weekday() == config.REBALANCE_WEEKDAY
        and now.hour == config.REBALANCE_HOUR
        and now.minute < config.REBALANCE_WINDOW
    )


# ── Main loop ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("=" * 65)
    log.info("  Alpaca Factor Bot  |  PAPER TRADING")
    log.info("  Active during market hours (9:30am–4:00pm ET)")
    log.info("  Rebalance: Wednesday 11:00am ET")
    log.info("=" * 65)

    cycle = 0

    while True:
        try:
            if halted:
                log.critical("BOT HALTED — fix the issue and restart")
                time.sleep(3600)
                continue

            if not market_is_open():
                secs = seconds_to_open()
                hrs  = int(secs // 3600)
                mins = int((secs % 3600) // 60)
                log.info(f"Market closed — next open in {hrs}h {mins}m. Sleeping...")
                # Sleep until market open (minus 30s buffer), max 1 hour chunks
                time.sleep(min(secs - 30, 3600))
                continue

            today = datetime.now(ET).date()

            # Wednesday 11am → full rebalance
            if is_rebalance_time() and last_rebalance != today:
                rebalance()
                last_rebalance = today
            else:
                # Every 5 minutes during market hours → monitor positions
                monitor()

            # Check if market is about to close
            mtc = minutes_to_close()
            if mtc <= 1:
                log.info("Market closing — see you tomorrow")
                time.sleep(120)
                continue

        except KeyboardInterrupt:
            log.info("Stopped by user")
            break
        except Exception as e:
            log.error(f"Error: {e}")

        time.sleep(300)  # 5 minute cycle
