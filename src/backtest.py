"""Trade simulation (numba), trade statistics and a simple portfolio simulation."""
import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _simulate(O, H, L, C, TR, has_trail, sig_t, sig_j, stop_px, cost, max_stop, tp_R, partial_R, partial_frac,
              time_days, time_gain, max_hold, last_t):
    T = O.shape[0]
    n = sig_t.shape[0]
    out_et = np.full(n, -1, np.int64)
    out_xt = np.full(n, -1, np.int64)
    out_ret = np.zeros(n, np.float64)
    out_r = np.zeros(n, np.float64)
    out_open = np.zeros(n, np.int8)
    out_stop = np.zeros(n, np.float64)
    out_risk = np.zeros(n, np.float64)
    busy_until = np.full(O.shape[1], -1, np.int64)
    for k in range(n):
        t0 = sig_t[k]
        j = sig_j[k]
        e = t0 + 1
        if e > last_t:
            continue
        if e <= busy_until[j]:
            continue
        ep = O[e, j]
        if not (ep > 0):
            continue
        st = stop_px[k]
        floor = ep * (1.0 - max_stop)
        if not (st > 0) or st >= ep or st < floor:
            st = max(floor, st) if (st > 0 and st < ep) else floor
        risk = ep - st
        if risk <= 0:
            continue
        rem = 1.0
        realized = 0.0
        took_partial = False
        xt = -1
        xp = 0.0
        still_open = False
        d = e
        while True:
            if d > last_t:
                xt = last_t
                xp = C[last_t, j]
                still_open = True
                break
            o = O[d, j]
            h = H[d, j]
            lo = L[d, j]
            c = C[d, j]
            if not (o > 0) or not (h > 0) or not (lo > 0):
                o = c
                h = c
                lo = c
            if not (c > 0):  # missing bar: carry on
                d += 1
                if d - e > max_hold + 20:
                    xt = d - 1
                    xp = C[d - 1, j] if C[d - 1, j] > 0 else ep
                    break
                continue
            # stop hit
            if lo <= st:
                px = st if (d == e or o > st) else o
                xt = d
                xp = px
                break
            # full target
            if tp_R > 0 and h >= ep + tp_R * risk:
                tgt = ep + tp_R * risk
                xt = d
                xp = tgt if o < tgt else o
                break
            # partial profit
            if partial_R > 0 and (not took_partial) and h >= ep + partial_R * risk:
                tgt = ep + partial_R * risk
                px = tgt if o < tgt else o
                realized += partial_frac * (px / ep - 1.0)
                rem -= partial_frac
                took_partial = True
                if st < ep:
                    st = ep  # move stop to break-even
            # close-based exits -> next open
            held = d - e + 1
            exit_next = False
            if has_trail and TR[d, j] > 0 and c < TR[d, j]:
                exit_next = True
            if time_days > 0 and held == time_days and c < ep * (1.0 + time_gain):
                exit_next = True
            if held >= max_hold:
                exit_next = True
            if exit_next:
                if d + 1 > last_t:
                    xt = d
                    xp = c
                    still_open = False
                else:
                    nx = O[d + 1, j]
                    xt = d + 1
                    xp = nx if nx > 0 else c
                break
            d += 1
        if not (xp > 0):
            xp = ep
        ret = realized + rem * (xp / ep - 1.0) - cost
        out_et[k] = e
        out_xt[k] = xt
        out_ret[k] = ret
        out_r[k] = ret / (risk / ep)
        out_open[k] = 1 if still_open else 0
        out_stop[k] = st
        out_risk[k] = risk / ep
        busy_until[j] = xt
    return out_et, out_xt, out_ret, out_r, out_open, out_stop, out_risk


def run(F, strat, cost, start=None, end=None):
    """Simulate all signals of one strategy output. Returns trades DataFrame."""
    C = F["C"]
    dates = C.index
    sig = strat["sig"]
    if not isinstance(sig, pd.DataFrame):
        return pd.DataFrame()
    sig = sig.fillna(False).values.astype(bool)
    if start is not None:
        sig[dates < pd.Timestamp(start)] = False
    last_t = len(dates) - 1
    if end is not None:
        last_t = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(end)), side="right") - 1)
        sig[last_t:] = False
    tt, jj = np.nonzero(sig.T)  # sorted by ticker then time
    sig_t, sig_j = jj.astype(np.int64), tt.astype(np.int64)
    if len(sig_t) == 0:
        return pd.DataFrame()
    stop = strat["stop"].values
    stop_px = stop[sig_t, sig_j].astype(np.float64)
    score = strat["score"].values[sig_t, sig_j].astype(np.float64) if strat.get("score") is not None else np.zeros(len(sig_t))
    tr = strat["trail"]
    has_trail = tr is not None
    TR = tr.values.astype(np.float64) if has_trail else np.zeros((1, 1))
    ex = strat["exit"]
    if "_arr" not in F:
        F["_arr"] = {k: np.ascontiguousarray(F[k].values, dtype=np.float64) for k in "OHLC"}
    A = F["_arr"]
    et, xt, ret, r, op, st, rk = _simulate(A["O"], A["H"], A["L"], A["C"], TR, has_trail, sig_t, sig_j, stop_px,
                                       cost, ex["max_stop"], ex["tp_R"], ex["partial_R"], ex["partial_frac"],
                                       ex["time_days"], ex["time_gain"], ex["max_hold"], last_t)
    m = et >= 0
    cols = C.columns.values
    df = pd.DataFrame({
        "ticker": cols[sig_j[m]], "j": sig_j[m], "sig_date": dates[sig_t[m]], "entry_date": dates[et[m]],
        "exit_date": dates[xt[m]], "et": et[m], "xt": xt[m], "ret": ret[m], "R": r[m], "open": op[m].astype(bool),
        "stop": st[m], "risk": rk[m], "score": score[m], "hold": (xt[m] - et[m] + 1),
    })
    return df


def stats(tr):
    if tr is None or len(tr) == 0:
        return dict(n=0)
    r = tr["ret"].values
    w = r[r > 0]
    l = r[r <= 0]
    gp, gl = w.sum(), -l.sum()
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    return dict(
        n=int(len(r)), win=float(len(w) / len(r)), avg_win=float(w.mean()) if len(w) else 0.0,
        avg_loss=float(l.mean()) if len(l) else 0.0, payoff=float(w.mean() / -l.mean()) if len(w) and len(l) and l.mean() < 0 else np.nan,
        exp=float(r.mean()), median=float(np.median(r)), pf=float(gp / gl) if gl > 0 else np.nan,
        avgR=float(tr["R"].mean()), hold=float(tr["hold"].mean()), t=float(r.mean() / sd * np.sqrt(len(r))) if sd and sd > 0 else 0.0,
        best=float(r.max()), worst=float(r.min()),
    )


def portfolio(tr, C, max_pos=20, start=None, risk=0.01, max_w=0.15, rank="score"):
    """Risk-based portfolio: each trade risks `risk` of equity (size = risk / stop distance, capped at max_w),
    at most `max_pos` positions, no leverage. Signals on the same day are taken in `rank` order.
    Marked to market daily on closes."""
    if tr is None or len(tr) == 0:
        return None, {}
    dates = C.index
    Cv = C.values
    tr = tr.copy()
    if rank == "score":
        tr["_k"] = -tr["score"]
    elif rank == "lowrisk":
        tr["_k"] = tr["risk"]
    else:
        tr["_k"] = np.random.default_rng(0).random(len(tr))
    tr = tr.sort_values(["et", "_k"])
    by_day = {}
    for row in tr.itertuples(index=False):
        by_day.setdefault(row.et, []).append(row)
    t0 = int(tr["et"].min()) if start is None else int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(start))))
    cash = 1.0
    pos = []
    eq = np.full(len(dates), np.nan)
    expo = np.zeros(len(dates))

    def mtm_value(pos, t):
        v = 0.0
        for (row, alloc) in pos:
            ce = Cv[row.et, row.j]
            ct = Cv[t, row.j]
            v += alloc * (ct / ce) if (ce > 0 and ct > 0) else alloc
        return v

    for t in range(t0, len(dates)):
        keep = []
        for (row, alloc) in pos:
            if row.xt == t:
                cash += alloc * (1 + (row.ret if np.isfinite(row.ret) else 0.0))
            else:
                keep.append((row, alloc))
        pos = keep
        equity = cash + mtm_value(pos, t - 1 if t > 0 else t)
        held = {p[0].j for p in pos}
        for row in by_day.get(t, []):
            if len(pos) >= max_pos or cash <= equity * 0.01:
                break
            if row.j in held:
                continue
            w = min(max_w, risk / row.risk) if row.risk > 0 else max_w
            alloc = min(cash, equity * w)
            cash -= alloc
            if row.xt == t:
                cash += alloc * (1 + (row.ret if np.isfinite(row.ret) else 0.0))
            else:
                pos.append((row, alloc))
                held.add(row.j)
        m = mtm_value(pos, t)
        eq[t] = cash + m
        expo[t] = m / eq[t] if eq[t] > 0 else 0
    e = pd.Series(eq, index=dates).dropna()
    if len(e) < 50:
        return e, {}
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = e.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 and e.iloc[-1] > 0 else -1.0
    dd = (e / e.cummax() - 1).min()
    dr = e.pct_change().dropna()
    sharpe = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else np.nan
    return e, dict(cagr=float(cagr), mdd=float(dd), sharpe=float(sharpe), total=float(e.iloc[-1] - 1),
                   exposure=float(np.nanmean(expo[t0:])))
