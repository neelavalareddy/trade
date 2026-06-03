import logging
import numpy as np
import pandas as pd
import yfinance as yf

import config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual factor computations
# ---------------------------------------------------------------------------

def _momentum(prices: pd.Series) -> float:
    """12-month return skipping most recent month (avoids short-term reversal)."""
    if len(prices) < 260:
        return np.nan
    return float(prices.iloc[-22] / prices.iloc[-253] - 1)


def _lowvol(prices: pd.Series) -> float:
    """Inverse of 1-year realized volatility."""
    rets = prices.pct_change().dropna()
    if len(rets) < 200:
        return np.nan
    vol = rets.tail(252).std() * np.sqrt(252)
    return float(1 / vol) if vol > 0 else np.nan


def _annual_vol(prices: pd.Series) -> float:
    """Annualized daily vol — used for position sizing."""
    rets = prices.pct_change().dropna()
    if len(rets) < 20:
        return np.nan
    return float(rets.tail(252).std() * np.sqrt(252))


def _zscore_winsorize(s: pd.Series) -> pd.Series:
    mu, sigma = s.mean(), s.std()
    if sigma == 0:
        return pd.Series(0, index=s.index)
    z = (s - mu) / sigma
    return z.clip(-config.WINSOR_CLIP, config.WINSOR_CLIP)


# ---------------------------------------------------------------------------
# Fundamental data (quality + value) via yfinance
# ---------------------------------------------------------------------------

def _fetch_fundamentals(symbols: list[str]) -> pd.DataFrame:
    records = []
    for sym in symbols:
        quality, value = np.nan, np.nan
        try:
            info = yf.Ticker(sym).info
            gp = info.get("grossProfits") or info.get("grossProfit")
            ta = info.get("totalAssets")
            pe = info.get("trailingPE") or info.get("forwardPE")
            if gp and ta and ta > 0:
                quality = gp / ta
            if pe and pe > 0:
                value = 1.0 / pe   # earnings yield
        except Exception:
            pass
        records.append({"symbol": sym, "quality": quality, "value": value})
    return pd.DataFrame(records).set_index("symbol")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_factors(universe: list[str], bars_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by symbol with columns:
      mom, lowvol, quality, value, last_price, annual_vol
    """
    price_records = []
    for sym in universe:
        try:
            prices = bars_df.loc[sym]["close"]
            price_records.append({
                "symbol":     sym,
                "mom":        _momentum(prices),
                "lowvol":     _lowvol(prices),
                "last_price": float(prices.iloc[-1]),
                "annual_vol": _annual_vol(prices),
            })
        except Exception:
            continue

    df = pd.DataFrame(price_records).set_index("symbol")

    log.info(f"Fetching fundamental data for {len(df)} symbols (this takes ~1-2 min)...")
    fund = _fetch_fundamentals(df.index.tolist())
    df = df.join(fund)

    return df


def rank_factors(factor_df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score + winsorize each factor, combine into composite, rank.
    Returns factor_df augmented with *_z columns, composite, rank, rank_pct.
    """
    df = factor_df.copy()

    for col in ["mom", "quality", "lowvol", "value"]:
        valid = df[col].dropna()
        z     = _zscore_winsorize(valid)
        df[f"{col}_z"] = z.reindex(df.index)   # NaN for missing

    w = config.WEIGHTS
    df["composite"] = (
        w["mom"]     * df["mom_z"].fillna(0) +
        w["quality"] * df["quality_z"].fillna(0) +
        w["lowvol"]  * df["lowvol_z"].fillna(0) +
        w["value"]   * df["value_z"].fillna(0)
    )

    df["rank"]     = df["composite"].rank(ascending=False, method="min")
    df["rank_pct"] = df["rank"] / len(df)   # 0.0 = best, 1.0 = worst

    return df.sort_values("composite", ascending=False)
