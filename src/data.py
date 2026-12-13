"""Download daily OHLCV with yfinance and store as wide panels (date x ticker), float32 parquet."""
import os
import sys
import time
import numpy as np
import pandas as pd
import yfinance as yf

FIELDS = ["Open", "High", "Low", "Close", "Volume"]
INDEX = {"US": "SPY", "HK": "2800.HK"}


def _batch_download(tickers, start=None, period=None, batch=150, pause=1.5):
    frames = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        for attempt in range(4):
            try:
                df = yf.download(chunk, start=start, period=period, auto_adjust=True, actions=False,
                                 group_by="column", threads=True, progress=False, timeout=60)
                break
            except Exception as e:  # rate limit / network
                print("retry", i, attempt, e, file=sys.stderr)
                time.sleep(10 * (attempt + 1))
        else:
            continue
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, chunk[:1]])
        for f in FIELDS:
            if f in df.columns.get_level_values(0):
                frames[f].append(df[f])
        print(f"downloaded {min(i + batch, len(tickers))}/{len(tickers)}", flush=True)
        time.sleep(pause)
    out = {}
    for f in FIELDS:
        if frames[f]:
            p = pd.concat(frames[f], axis=1)
            p = p.loc[:, ~p.columns.duplicated()]
            p.index = pd.to_datetime(p.index).tz_localize(None).normalize()
            out[f] = p.sort_index().astype("float32")
    return out


def clean(panels):
    """Drop rows that are all NaN, zero-volume bars, and obviously broken prices."""
    c = panels["Close"]
    good_rows = c.notna().sum(axis=1) > max(5, 0.05 * c.shape[1])
    for f in FIELDS:
        panels[f] = panels[f].loc[good_rows]
    v = panels["Volume"]
    bad = (v <= 0) | v.isna()
    for f in ["Open", "High", "Low", "Close"]:
        p = panels[f].mask(bad)
        p = p.mask(p <= 0)
        panels[f] = p
    # High/Low sanity
    panels["High"] = np.fmax(panels["High"], np.fmax(panels["Open"], panels["Close"]))
    panels["Low"] = np.fmin(panels["Low"], np.fmin(panels["Open"], panels["Close"]))
    return panels


def save(panels, market, folder="data"):
    os.makedirs(folder, exist_ok=True)
    for f, p in panels.items():
        p.columns = [str(c) for c in p.columns]
        p.to_parquet(f"{folder}/{market}_{f}.parquet")


def load(market, folder="data"):
    return {f: pd.read_parquet(f"{folder}/{market}_{f}.parquet") for f in FIELDS}


def download_market(market, tickers, start=None, period=None):
    tick = list(dict.fromkeys(list(tickers) + [INDEX[market]]))
    panels = _batch_download(tick, start=start, period=period)
    return clean(panels)


if __name__ == "__main__":
    market = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "full"
    uni = pd.read_csv("data/universe_raw.csv")
    tick = uni.loc[uni.market == market, "yf"].tolist()
    if mode == "full":
        p = download_market(market, tick, start="2009-01-01")
    else:
        p = download_market(market, tick, period="2y")
    save(p, market)
    print(market, p["Close"].shape)
