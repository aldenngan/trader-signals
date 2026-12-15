"""Daily scan: apply each strategy (with optimised params) to recent data and write site JSON."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import data as D
import features as FT
import backtest as BT
from strategies import STRATEGIES, trend_template, jlaw_edges
from optimize import clean_json

LOOKBACK_TRADES = 260  # simulate positions opened during roughly the last year


def liquid_list(market):
    path = f"data/liquid_{market}.txt"
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6.5 * 86400:
        return [l.strip() for l in open(path) if l.strip()]
    return None


def drop_unfinished_bar(panels, market):
    """如果掃描喺開市時段跑（例如定時任務延遲），最後一條 K 線係未收市嘅即日數據 → 唔用佢，只用上一個收市日。"""
    from zoneinfo import ZoneInfo
    tz, close_hm = ("America/New_York", (16, 15)) if market == "US" else ("Asia/Hong_Kong", (16, 20))
    now = pd.Timestamp.now(tz=ZoneInfo(tz))
    last = panels["Close"].index[-1]
    if last.date() == now.date() and (now.hour, now.minute) < close_hm:
        print(f"{market}: drop unfinished bar {last.date()} (now {now:%H:%M} local)")
        return {k: v.iloc[:-1] for k, v in panels.items()}
    return panels


def main(market):
    t0 = time.time()
    uni = pd.read_csv("data/universe_raw.csv")
    uni = uni[uni.market == market]
    names = dict(zip(uni.yf, uni.name))
    tick = liquid_list(market) or uni.yf.tolist()
    panels = D.download_market(market, tick, period="2y")
    panels = drop_unfinished_bar(panels, market)
    F = FT.build(panels, market)
    C = F["C"]
    last = C.index[-1]
    # refresh liquid list (half the threshold so names near the line stay in)
    thr = FT.LIQ[market]["dv"] * 0.5
    liq = F["DV50"].iloc[-1]
    keep = sorted(liq[liq >= thr].index.tolist())
    with open(f"data/liquid_{market}.txt", "w") as f:
        f.write("\n".join(keep))
    res_path = f"results/{market}_results.json"
    res = json.load(open(res_path)) if os.path.exists(res_path) else {"strategies": {}}
    cost = FT.COST[market]
    start = C.index[max(0, len(C) - LOOKBACK_TRADES)]
    last_t = len(C) - 1
    out = {"market": market, "asof": last.strftime("%Y-%m-%d"), "generated": pd.Timestamp.utcnow().isoformat(),
           "universe": int(F["LIQ"].iloc[-1].sum()), "buy": [], "sell": [], "open": [], "watch": []}

    def info(tk, t=-1):
        j = C.columns.get_loc(tk)
        g = lambda k: float(F[k].iat[t, j]) if np.isfinite(F[k].iat[t, j]) else None
        return dict(ticker=tk, name=names.get(tk, ""), close=g("C"), rs=g("RS"), adr=g("ADR20"),
                    dv50=g("DV50"), chg=float(C.iat[t, j] / C.iat[t - 1, j] - 1) if C.iat[t - 1, j] > 0 else None)

    edges = jlaw_edges(F)
    for key, spec in STRATEGIES.items():
        r = res["strategies"].get(key)
        if not r:
            continue
        p = r["params"]
        st = spec["fn"](F, p)
        tr = BT.run(F, st, cost, start=start)
        sig_today = st["sig"].iloc[-1].fillna(False)
        for tk in sig_today[sig_today].index:
            j = C.columns.get_loc(tk)
            stop = float(st["stop"].iat[-1, j])
            c = float(C.iat[-1, j])
            floor = c * (1 - st["exit"]["max_stop"])
            stop = max(stop, floor) if stop < c else floor
            out["buy"].append(dict(info(tk), strategy=key, stop=stop, stop_pct=stop / c - 1,
                                   score=float(st["score"].iat[-1, j]) if np.isfinite(st["score"].iat[-1, j]) else None,
                                   edges=[k for k, e in edges.items() if bool(e.iat[-1, j])]))
        if len(tr):
            ex = tr[(tr.xt == last_t) & (~tr.open)]
            frac = float(st["exit"].get("turn_frac", 1.0))
            for row in ex.itertuples():
                why = BT.WHY.get(int(row.why), "離場")
                if int(row.why) == 6:
                    why = "📍拐點：過熱後轉弱，明日開市全走"
                out["sell"].append(dict(info(row.ticker), strategy=key, entry_date=row.entry_date.strftime("%Y-%m-%d"),
                                        ret=float(row.ret), hold=int(row.hold), frac=1.0, reason=why))
            # 拐點「賣一半」：今日收市出訊號，明日開市賣一半，其餘繼續持有（止蝕升到成本）
            if frac < 0.999:
                half = tr[tr.open & (tr.turn_t == last_t)]
                for row in half.itertuples():
                    ep = float(F["O"].iat[row.et, row.j])
                    out["sell"].append(dict(info(row.ticker), strategy=key, entry_date=row.entry_date.strftime("%Y-%m-%d"),
                                            ret=float(C.iat[-1, row.j] / ep - 1), hold=int(row.hold), frac=frac,
                                            reason=f"📍拐點：明日開市先賣 {int(round(frac * 100))}%，其餘止蝕升到成本"))
            op = tr[tr.open]
            for row in op.itertuples():
                ep = float(F["O"].iat[row.et, row.j])
                out["open"].append(dict(info(row.ticker), strategy=key, entry_date=row.entry_date.strftime("%Y-%m-%d"),
                                        entry=ep, stop=float(row.stop), ret=float(C.iat[-1, row.j] / ep - 1), hold=int(row.hold)))
    # watchlist: Minervini trend template + tight base within 5% of pivot (not yet broken out)
    H, L = F["H"], F["L"]
    pivot = H.rolling(30).max()
    r10 = (H.rolling(10).max() - L.rolling(10).min()) / C
    w = (trend_template(F, 80).iloc[-1] & (r10.iloc[-1] <= 0.10) & (C.iloc[-1] >= 0.95 * pivot.iloc[-1]) &
         (C.iloc[-1] < pivot.iloc[-1]) & F["LIQ"].iloc[-1]).fillna(False)
    for tk in w[w].index:
        j = C.columns.get_loc(tk)
        out["watch"].append(dict(info(tk), pivot=float(pivot.iat[-1, j]), dist=float(pivot.iat[-1, j] / C.iat[-1, j] - 1),
                                 tight=float(r10.iat[-1, j])))
    out["watch"] = sorted(out["watch"], key=lambda x: -(x["rs"] or 0))[:60]
    os.makedirs("docs/data", exist_ok=True)
    with open(f"docs/data/{market}_signals.json", "w") as f:
        json.dump(clean_json(out), f, ensure_ascii=False)
    if os.path.exists(res_path):
        with open(f"docs/data/{market}_results.json", "w") as f:
            json.dump(res, f, ensure_ascii=False)
    print(market, out["asof"], "buy", len(out["buy"]), "sell", len(out["sell"]), "open", len(out["open"]),
          "watch", len(out["watch"]), round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1])
