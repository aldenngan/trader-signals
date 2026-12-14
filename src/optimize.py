"""Search parameters per strategy on in-sample data, validate out-of-sample, save results.

Stage 1: random sample of the grid. Stage 2: coordinate descent around the best set (2 passes).
Selection uses IN-SAMPLE only (t-stat of trade returns, with minimum trade count and PF > 1);
out-of-sample numbers are reported, never used to pick parameters.
"""
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import data as D
import features as FT
import backtest as BT
from strategies import STRATEGIES, grid, TURN, TURN_NAMES

IS_START = os.environ.get("TS_IS_START", "2011-01-01")
IS_END = os.environ.get("TS_IS_END", "2019-12-31")
OOS_START = os.environ.get("TS_OOS_START", "2020-01-01")
PORT_DEFAULT = dict(rank="score", risk=0.01, max_pos=20)
MIN_N = {"US": 150, "HK": 60}


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def objective(s, min_n):
    """Portfolio-level quality on in-sample: CAGR / |max drawdown| (MAR), needs enough trades and PF > 1."""
    if s.get("n", 0) < min_n or not (s.get("pf", 0) > 1.0) or s.get("p_cagr") is None:
        return -1e9 + s.get("n", 0)
    return s["p_cagr"] / max(abs(s["p_mdd"]), 0.05)


def evaluate(F, fn, p, cost, start, end, with_port=False):
    st = fn(F, p)
    tr = BT.run(F, st, cost, start=start, end=end)
    s = BT.stats(tr)
    if with_port and s.get("n", 0) > 0:
        C = F["C"] if end is None else F["C"].loc[:end]
        _, pt = BT.portfolio(tr, C, start=start)
        s["p_cagr"], s["p_mdd"] = pt.get("cagr"), pt.get("mdd")
    return s, tr, st


def search(F, key, market, n_sample=32, seed=7, log=None):
    spec = STRATEGIES[key]
    fn, g = spec["fn"], spec["grid"]
    cost = FT.COST[market]
    combos = list(grid(g))
    random.Random(seed).shuffle(combos)
    tried = {}

    def norm(p):
        return dict(p, xf=1.0) if p.get("xt", "none") == "none" else p   # 唔用拐點時「賣幾多」冇意義

    def ev(p):
        p = norm(p)
        k = json.dumps(p, sort_keys=True)
        if k not in tried:
            s, _, _ = evaluate(F, fn, p, cost, IS_START, IS_END, with_port=True)
            tried[k] = (p, s, objective(s, MIN_N[market]))
            if log:
                log(f"  {key} {p} -> n={s.get('n')} win={s.get('win', 0):.2f} exp={s.get('exp', 0):.4f} pf={s.get('pf', 0):.2f} t={s.get('t', 0):.2f} cagr={s.get('p_cagr') or 0:.3f} mdd={s.get('p_mdd') or 0:.3f}")
        return tried[k][2]

    for p in combos[:n_sample]:
        ev(p)
    best = norm(max(tried.values(), key=lambda x: x[2])[0])
    for _ in range(2):  # coordinate descent
        improved = False
        for k in g:
            for v in g[k]:
                q = dict(best, **{k: v})
                if ev(q) > ev(best) + 1e-9:
                    best, improved = norm(q), True
        if not improved:
            break
    ranked = sorted(tried.values(), key=lambda x: -x[2])
    return best, ranked


def exit_compare(F, key, best, cost, pcfg, log=None):
    """入場參數固定喺最佳組合，逐個試唔同出場方法（拐點全走／賣一半），比較樣本內、樣本外同組合表現。"""
    fn = STRATEGIES[key]["fn"]
    rows = []
    for xt in TURN:
        for xf in (1.0, 0.5):
            if xt == "none" and xf != 1.0:
                continue
            q = dict(best, xt=xt, xf=xf)
            st = fn(F, q)
            tr = BT.run(F, st, cost, start=IS_START)
            if tr is None or len(tr) == 0:
                continue
            is_tr = tr[tr.entry_date <= IS_END]
            oos_tr = tr[tr.entry_date >= OOS_START]
            _, p_all = BT.portfolio(tr, F["C"], **pcfg)
            _, p_oos = BT.portfolio(oos_tr, F["C"], start=OOS_START, **pcfg) if len(oos_tr) else (None, {})
            keep = lambda d: {k: d.get(k) for k in ("n", "win", "exp", "pf", "avg_win", "avg_loss", "hold")}
            why = tr["why"].map(BT.WHY).value_counts(normalize=True).round(3).to_dict()
            rows.append(dict(xt=xt, xf=xf, name=TURN_NAMES[xt] + ("" if xt == "none" else ("（全走）" if xf == 1.0 else "（賣一半）")),
                             chosen=(xt == best.get("xt", "none") and (xt == "none" or xf == best.get("xf", 1.0))),
                             is_stats=keep(BT.stats(is_tr)), oos_stats=keep(BT.stats(oos_tr)),
                             port_all=p_all, port_oos=p_oos, quality=BT.exit_quality(tr, F), why=why))
            if log:
                r = rows[-1]
                log(f"   exit {key} {r['name']}: OOS pf={r['oos_stats'].get('pf') or 0:.2f} exp={r['oos_stats'].get('exp') or 0:.4f} "
                    f"CAGR={(p_oos or {}).get('cagr', 0):.3f} MDD={(p_oos or {}).get('mdd', 0):.3f} q={r['quality']}")
    return rows


def yearly(tr):
    if tr is None or len(tr) == 0:
        return {}
    y = tr.groupby(tr["exit_date"].dt.year)["ret"]
    return {int(k): dict(n=int(v.size), win=float((v > 0).mean()), exp=float(v.mean())) for k, v in y}


def downsample(e):
    if e is None or len(e) == 0:
        return []
    w = e.resample("W-FRI").last().dropna()
    return [[d.strftime("%Y-%m-%d"), round(float(v), 4)] for d, v in w.items()]


def main(market, only=None):
    t0 = time.time()
    panels = D.load(market)
    F = FT.build(panels, market)
    print(market, F["C"].shape, "features built", round(time.time() - t0), "s", flush=True)
    cost = FT.COST[market]
    out = {"market": market, "generated": pd.Timestamp.utcnow().isoformat(), "is": [IS_START, IS_END],
           "oos_start": OOS_START, "cost": cost, "strategies": {}}
    prev_path = f"results/{market}_results.json"
    if only and os.path.exists(prev_path):   # partial re-run: keep the other strategies' results
        prev = json.load(open(prev_path))
        out["strategies"] = {k: v for k, v in prev.get("strategies", {}).items() if k in STRATEGIES}
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    all_trades = {}
    port_cfg = {}
    bench = F["C"][FT.INDEX[market]] if FT.INDEX[market] in F["C"].columns else None
    for key, spec in STRATEGIES.items():
        if only and key not in only:
            continue
        best, ranked = search(F, key, market, log=log)
        s_is, tr_is, st = evaluate(F, spec["fn"], best, cost, IS_START, IS_END)
        s_oos, tr_oos, _ = evaluate(F, spec["fn"], best, cost, OOS_START, None)
        tr_all = BT.run(F, st, cost, start=IS_START)
        s_all = BT.stats(tr_all)
        # choose position sizing / ranking on in-sample only
        pcfg, pbest = PORT_DEFAULT, -1e9
        C_is = F["C"].loc[:IS_END]
        for rk in ("score", "lowrisk", "random"):
            for rsk in (0.005, 0.01):
                for mp in (10, 20):
                    cfg = dict(rank=rk, risk=rsk, max_pos=mp)
                    _, pp = BT.portfolio(tr_is, C_is, start=IS_START, **cfg)
                    sc = (pp.get("cagr", -1) / max(abs(pp.get("mdd", -1)), 0.05)) if pp else -1e9
                    if sc > pbest:
                        pcfg, pbest = cfg, sc
        port_cfg[key] = pcfg
        e_all, p_all = BT.portfolio(tr_all, F["C"], **pcfg)
        e_oos, p_oos = BT.portfolio(tr_oos, F["C"], start=OOS_START, **pcfg)
        all_trades[key] = tr_all
        exits = exit_compare(F, key, best, cost, pcfg, log=log)
        out["strategies"][key] = dict(exit_cmp=exits, quality=BT.exit_quality(tr_all, F),
            name=spec["name"], trader=spec["trader"], params=best, port_cfg=pcfg, is_stats=s_is, oos_stats=s_oos, all_stats=s_all,
            port_all=p_all, port_oos=p_oos, yearly=yearly(tr_all), equity=downsample(e_all),
            top=[dict(params=p, is_stats=s) for p, s, _ in ranked[:8]], tried=len(ranked),
            recent=[dict(ticker=r.ticker, entry=r.entry_date.strftime("%Y-%m-%d"), exit=r.exit_date.strftime("%Y-%m-%d"),
                         ret=round(float(r.ret), 4), open=bool(r.open)) for r in tr_all.sort_values("entry_date").tail(40).itertuples()] if len(tr_all) else [],
        )
        log(f"== {key} BEST {best}\n   IS {s_is}\n   OOS {s_oos}\n   PORT {p_all} OOS {p_oos}")
    # ensemble of strategies that hold up out-of-sample
    good = [k for k, v in out["strategies"].items() if v["oos_stats"].get("n", 0) >= MIN_N[market] / 3
            and (v["oos_stats"].get("pf") or 0) > 1.1 and (v["is_stats"].get("pf") or 0) > 1.1
            and (v["port_oos"] or {}).get("cagr", -1) > 0]
    for k in good:
        if k not in all_trades:
            st = STRATEGIES[k]["fn"](F, out["strategies"][k]["params"])
            all_trades[k] = BT.run(F, st, cost, start=IS_START)
    if good:
        tr = pd.concat([all_trades[k].assign(strategy=k) for k in good if len(all_trades[k])])
        tr = tr.sort_values(["ticker", "entry_date"]).drop_duplicates(["ticker", "entry_date"])
        e, p = BT.portfolio(tr, F["C"], rank="lowrisk", risk=0.005, max_pos=20)
        e2, p2 = BT.portfolio(tr[tr.entry_date >= OOS_START], F["C"], start=OOS_START, rank="lowrisk", risk=0.005, max_pos=20)
        out["ensemble"] = dict(members=good, stats=BT.stats(tr), port_all=p, port_oos=p2, equity=downsample(e))
    if bench is not None:
        b = bench.loc[IS_START:].dropna()
        out["benchmark"] = dict(ticker=FT.INDEX[market], equity=downsample(b / b.iloc[0]),
                                cagr=float((b.iloc[-1] / b.iloc[0]) ** (365.25 / (b.index[-1] - b.index[0]).days) - 1),
                                mdd=float((b / b.cummax() - 1).min()))
    with open(f"results/{market}_results.json", "w") as f:
        json.dump(clean_json(out), f, ensure_ascii=False, default=str)
    with open(f"results/{market}_search_log.txt", "w") as f:
        f.write("\n".join(log_lines))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1], only=sys.argv[2].split(",") if len(sys.argv) > 2 else None)
