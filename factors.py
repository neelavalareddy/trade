import logging

import numpy as np
import pandas as pd

import config
import fundamentals

log = logging.getLogger(__name__)

FACTORS = ["mom", "quality", "lowvol", "value"]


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
    vol = float(rets.tail(252).std() * np.sqrt(252))
    return vol if vol > 0 else np.nan


def _zscore_winsorize(s: pd.Series) -> pd.Series:
    mu, sigma = s.mean(), s.std()
    if not sigma or np.isnan(sigma) or sigma == 0:
        return pd.Series(0.0, index=s.index)
    z = (s - mu) / sigma
    return z.clip(-config.WINSOR_CLIP, config.WINSOR_CLIP)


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
        except KeyError:
            continue
        if prices.empty:
            continue
        price_records.append({
            "symbol":     sym,
            "mom":        _momentum(prices),
            "lowvol":     _lowvol(prices),
            "last_price": float(prices.iloc[-1]),
            "annual_vol": _annual_vol(prices),
        })

    if not price_records:
        log.error("No usable price series in universe")
        return pd.DataFrame(
            columns=FACTORS + ["last_price", "annual_vol"],
            index=pd.Index([], name="symbol"),
        )

    df = pd.DataFrame(price_records).set_index("symbol")

    fund = fundamentals.fetch_fundamentals(df.index.tolist())
    # A degraded fundamentals source may omit columns entirely; the factors
    # below must still resolve to NaN rather than raising.
    for col in ["gross_profit_ttm", "total_assets", "eps_ttm"]:
        if col not in fund.columns:
            fund[col] = np.nan
    df = df.join(fund)

    # Gross profitability (Novy-Marx): gross profit / total assets.
    with np.errstate(divide="ignore", invalid="ignore"):
        assets = df["total_assets"].where(df["total_assets"] > 0)
        df["quality"] = df["gross_profit_ttm"] / assets
        # Earnings yield — the inverse of P/E, defined for negative earnings too.
        price = df["last_price"].where(df["last_price"] > 0)
        df["value"] = df["eps_ttm"] / price

    return df


def rank_factors(factor_df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score + winsorize each factor, combine into composite, rank.
    Returns factor_df augmented with *_z columns, composite, rank, rank_pct.

    Missing factors are handled by renormalising the weights over the factors
    a name actually has, rather than substituting a zero z-score. Substituting
    zero would silently treat "no fundamental data" as "exactly average", which
    lets names with no SEC coverage outrank names with genuinely poor
    fundamentals.
    """
    df = factor_df.copy()

    if df.empty:
        for col in FACTORS:
            df[f"{col}_z"] = pd.Series(dtype=float)
        df["composite"] = pd.Series(dtype=float)
        df["rank"] = pd.Series(dtype=float)
        df["rank_pct"] = pd.Series(dtype=float)
        return df

    for col in FACTORS:
        source = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        valid = source.dropna()
        df[f"{col}_z"] = _zscore_winsorize(valid).reindex(df.index)

    w = config.WEIGHTS
    weighted = pd.DataFrame(
        {col: df[f"{col}_z"] * w[col] for col in FACTORS}, index=df.index
    )
    # Weight actually applied to each name, so partial coverage is rescaled.
    applied = pd.DataFrame(
        {col: df[f"{col}_z"].notna() * w[col] for col in FACTORS}, index=df.index
    ).sum(axis=1)

    df["factor_coverage"] = applied / sum(w.values())
    df["composite"] = (weighted.sum(axis=1) / applied.where(applied > 0)).fillna(0.0)

    df["rank"] = df["composite"].rank(ascending=False, method="min")
    df["rank_pct"] = df["rank"] / len(df)   # 0.0 = best, 1.0 = worst

    return df.sort_values("composite", ascending=False)
