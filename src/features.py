"""Indicator panels (date x ticker). All float32 DataFrames aligned to Close."""
import numpy as np
import pandas as pd

LIQ = {  # point-in-time liquidity filter
    "US": {"dv": 5e6, "px": 1.0},     # 50d avg $ volume >= US$5M, price >= $1
    "HK": {"dv": 1e7, "px": 1.0},     # 50d avg $ volume >= HK$10M, price >= HK$1
}
COST = {"US": 0.0015, "HK": 0.0035}   # round-trip cost incl. slippage (HK incl. 0.1% stamp duty each side)
INDEX = {"US": "SPY", "HK": "2800.HK"}


def ema(p, n):
    return p.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(p, n):
    return p.rolling(n, min_periods=n).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def sanitize(panels):
    """Fix common Yahoo data faults: missing opens, one-day price spikes, broken highs/lows."""
    O, H, L, C, V = (panels[k].copy() for k in ["Open", "High", "Low", "Close", "Volume"])
    r1 = C / C.shift(1)
    r2 = C.shift(-1) / C
    spike = ((r1 > 3) | (r1 < 1 / 3)) & ((r2 > 2.5) | (r2 < 0.4))   # jumps and immediately reverts
    for p in (O, H, L, C, V):
        p.mask(spike, inplace=True)
    O = O.where(O > 0, C.shift(1))
    H = np.fmax(H.where(H > 0), np.fmax(O, C))
    L = np.fmin(L.where(L > 0), np.fmin(O, C))
    O = O.clip(lower=L, upper=H)
    bad = ~(C > 0)
    for p in (O, H, L):
        p.mask(bad, inplace=True)
    return {"Open": O, "High": H, "Low": L, "Close": C, "Volume": V}


def build(panels, market):
    panels = sanitize(panels)
    O, H, L, C, V = (panels[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    idx = INDEX[market]
    F = {"O": O, "H": H, "L": L, "C": C, "V": V}
    dv = (C * V)
    F["DV50"] = sma(dv, 50)
    hist = C.notna().cumsum()
    liq = LIQ[market]
    F["LIQ"] = (F["DV50"] >= liq["dv"]) & (C >= liq["px"]) & (hist >= 260)
    if idx in F["LIQ"].columns:
        F["LIQ"][idx] = False
    for n in (50, 150, 200):
        F[f"SMA{n}"] = sma(C, n)
    for n in (9, 20, 21, 50, 200):
        F[f"EMA{n}"] = ema(C, n)
    F["HI52"] = H.rolling(252, min_periods=200).max()
    F["LO52"] = L.rolling(252, min_periods=200).min()
    F["V20"] = sma(V, 20)
    F["V50"] = sma(V, 50)
    tr = np.fmax(H - L, np.fmax((H - C.shift(1)).abs(), (L - C.shift(1)).abs()))
    F["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["ADR20"] = sma(H / L - 1, 20) * 100
    F["RSI14"] = rsi(C)
    for n in (21, 63, 126, 252):
        F[f"R{n}"] = C / C.shift(n) - 1
    score = 0.4 * F["R63"] + 0.2 * C / C.shift(126) + 0.2 * C / C.shift(189) + 0.2 * F["R252"]
    F["RS"] = (score.where(F["LIQ"]).rank(axis=1, pct=True) * 99).astype("float32")
    # market regime from index ETF
    if idx in C.columns:
        ic = C[idx]
        reg50 = (ic > ic.rolling(50).mean())
        reg200 = (ic > ic.rolling(200).mean())
    else:
        reg50 = reg200 = pd.Series(True, index=C.index)
    F["REG50"] = reg50
    F["REG200"] = reg200
    for k, v in F.items():
        if isinstance(v, pd.DataFrame) and v.dtypes.iloc[0] != bool:
            F[k] = v.astype("float32")
    return F


def bcast(series, like):
    """Broadcast a date-indexed boolean Series to a panel shaped like `like`."""
    return pd.DataFrame(np.repeat(series.values[:, None], like.shape[1], axis=1), index=like.index, columns=like.columns)
