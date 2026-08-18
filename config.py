import os

MODE = os.getenv("BOT_MODE", "PAPER")  # PAPER | LIVE

# --- Universe ---
SP500_LIQUIDITY_DROP = 0.20    # drop bottom 20% by avg dollar volume
MIN_HISTORY_DAYS     = 252     # trading days

# Trading days per calendar day, used to size the bar request window. Asking
# for MIN_HISTORY_DAYS calendar days returns only ~70% as many bars, which is
# short of the momentum lookback and empties the universe.
CALENDAR_DAYS_PER_TRADING_DAY = 1.5

# The free Alpaca data plan rejects SIP queries inside the last 15 minutes.
DATA_DELAY_MINUTES = 20

# --- Factor weights ---
WEIGHTS = {
    "mom":     0.40,
    "quality": 0.20,
    "lowvol":  0.20,
    "value":   0.20,
}
WINSOR_CLIP = 3.0

# --- Selection ---
CANDIDATE_POOL = 20    # names passed to veto layer
TARGET_MIN     = 8
TARGET_MAX     = 15

# --- Position sizing ---
TARGET_PORTFOLIO_VOL = 0.12   # 12% annualized
MAX_POSITION_PCT     = 0.10   # hard cap: 10% per name (within 8-12% range)

# Positions drift above their target weight as prices move; the invariant check
# only fires once a name exceeds the target by this multiple.
POSITION_CAP_TOLERANCE = 1.3

# --- Risk ---
DRAWDOWN_HALT    = 0.20   # liquidate + halt at -20% from peak
DRAWDOWN_DERISK  = 0.15   # trim to 50% at -15%
RANK_EXIT_PCT    = 0.40   # sell held name if it falls below top 40%

# --- Veto ---
EARNINGS_BUFFER_DAYS = 14   # veto if earnings within this many days

# --- Execution ---
LIMIT_OFFSET_BPS  = 5    # 5 bps from last price for limit orders
MIN_TRADE_PCT     = 0.005  # ignore trades smaller than 0.5% of equity

# --- Schedule ---
REBALANCE_WEEKDAY = 2    # Wednesday (0=Mon, 4=Fri)
REBALANCE_HOUR    = 11   # 11am ET (mid-session)
REBALANCE_WINDOW  = 10   # minutes after the hour to accept as "rebalance time"
