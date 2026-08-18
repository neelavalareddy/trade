# Alpaca Factor Bot

A long-only, multi-factor equity strategy that trades the S&P 500 on an Alpaca
**paper** account, with a Flask dashboard for monitoring. The bot ranks the
index on four factors, filters the top names through a veto layer, sizes
positions by inverse volatility, and rebalances weekly.

Paper trading only — `bot.py` refuses to start if `BOT_MODE=LIVE`.

## How it works

**Universe.** The S&P 500 constituent list from Wikipedia (with a hardcoded
fallback), restricted to names with at least 252 daily bars, then trimmed of the
bottom 20% by 20-day average dollar volume.

**Factors.** Each name is scored on four factors, z-scored cross-sectionally and
winsorized at ±3σ:

| Factor  | Weight | Definition |
|---------|--------|------------|
| Momentum | 40% | 12-month return, skipping the most recent month |
| Quality  | 20% | TTM gross profit / total assets (Novy-Marx) |
| Low vol  | 20% | Inverse of 1-year realized volatility |
| Value    | 20% | TTM diluted EPS / price (earnings yield) |

Names missing a factor have the remaining weights renormalized rather than
having the gap filled with a zero z-score — a zero would score "no data" as
"exactly average" and let uncovered names outrank genuinely poor ones.

**Veto.** The top 20 candidates are checked against the Nasdaq earnings
calendar; anything reporting within 14 days is dropped.

**Sizing.** Survivors (8–15 names) are weighted inverse to their annualized
volatility, scaled toward a 12% portfolio vol target, and hard-capped at 10% of
equity per name. Gross exposure never exceeds 100% — the bot does not use
leverage and never shorts.

**Risk.** Equity is tracked against its running peak. At −15% the book is
trimmed by half (once per drawdown episode); at −20% everything is liquidated
and the bot halts. The peak is persisted to `state.json`, so a crash-restart
cannot reset the circuit breaker.

**Schedule.** Full rebalance Wednesday 11:00 ET. A monitor pass runs every five
minutes while the market is open; outside hours the bot sleeps until the bell.

## Data sources

| Data | Source | Notes |
|------|--------|-------|
| Daily bars | Alpaca SIP | delayed 20 min on the free plan |
| Execution prices | Alpaca IEX | live; used for limit prices |
| Account, orders | Alpaca | paper endpoint |
| Constituents | Wikipedia | needs a browser User-Agent; falls back to a static list |
| Fundamentals | SEC EDGAR XBRL `frames` | one request per concept for *all* filers |
| Earnings dates | Nasdaq calendar API | one request per date, not per symbol |

Fundamentals and the earnings calendar were previously read from yfinance,
which now returns HTTP 401 (`Invalid Crumb`) for both `Ticker.info` and
`Ticker.calendar`. Because those failures were swallowed, quality and value
came out entirely NaN and the earnings veto silently passed everything through.
Both are now sourced from official APIs, and responses are cached under
`.cache/` for the day.

SEC coverage across the S&P 500 is roughly 99% for total assets, 95% for
diluted EPS, and 59% for gross profit — the gap is mostly banks, insurers and
REITs, for which gross profit is not a meaningful line item. Those names simply
score on the factors they do have.

## Setup

```bash
pip install -r requirements-dev.txt
```

```bash
cp .env.example .env
```

Fill in your Alpaca **paper** keys and set `SEC_USER_AGENT` to a contact address
— SEC rate-limits clients that do not identify themselves.

## Running

Log every order the strategy would place, without sending any:

```bash
python bot.py --dry-run --rebalance-now
```

Start the scheduled loop:

```bash
python bot.py
```

Force one rebalance immediately, or take a single monitor pass:

```bash
python bot.py --rebalance-now
```

```bash
python bot.py --monitor-once
```

`--rebalance-now` refuses to submit live orders while the market is closed:
limit prices come from the last print, so orders sent after hours are priced
off a stale close and queue into the next open, where a gap can fill them well
away from the intended level. Add `--force` if you genuinely want that.

On Windows, `start.bat` runs the loop and restarts it if it exits.

## Dashboard

```bash
python dashboard.py
```

Serves at `http://localhost:5000`: equity, day P&L, open positions sorted by
return, market clock, and a tail of `bot.log`. `GET /api/health` verifies the
Alpaca credentials.

## Tests

```bash
python -m pytest
```

98 tests covering factor math, weight renormalization under partial coverage,
position sizing and caps, the drawdown state machine, the rebalance order path,
live-vs-delayed order pricing, the closed-market guard, and the
SEC/Nasdaq/Wikipedia parsers. Every HTTP call is stubbed, so the suite runs
offline and needs no credentials. CI runs it on Python 3.11 and 3.12.

## Layout

```
bot.py           scheduling, orders, risk checks, CLI
config.py        all tunable parameters
universe.py      S&P 500 constituents + liquidity screen
prices.py        live IEX prints for limit pricing
factors.py       factor computation and cross-sectional ranking
fundamentals.py  SEC EDGAR XBRL client
earnings.py      Nasdaq earnings calendar client
veto.py          candidate filtering
state.py         persisted drawdown state
datacache.py     day-scoped JSON cache
dashboard.py     Flask monitoring UI
```

## Caveats

This is a personal project for paper trading, not investment advice. The factor
definitions are standard but the parameters are not fit to anything — there is
no backtest in this repo.

Limit orders are placed 5 bps through the last trade and are good-for-day.
Orders that do not fill are reported by the monitor pass, expire at the close,
and are cancelled at the next rebalance — the bot does not chase or reprice
them, so a missed fill means no position in that name until the following
Wednesday.

The bot trades whole shares only. A name whose target weight is worth less than
one share is logged and skipped rather than rounded up past its weight; with a
$100k book this affects names above roughly $1,500 that also carry high
volatility. Alpaca supports fractional shares, but its documentation
contradicts itself on whether fractional *limit* orders are accepted, so the
whole-share path is what ships.
