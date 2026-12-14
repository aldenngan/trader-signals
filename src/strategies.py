"""Rule-based strategies distilled from Minervini, Livermore, Martin Luk and J Law (M.E.T.A.).

Every strategy returns, for a parameter set:
  sig   : bool panel, True on the close where the setup triggers (entry = next day's open)
  stop  : initial stop price panel (valid on signal days)
  trail : panel; exit at next open once Close < trail (None = no trailing rule)
  exit  : dict of extra exit rules (tp_R, partial_R, partial_frac, time_days, time_gain, max_hold, max_stop)
  score : panel used to rank signals when there are more signals than portfolio slots
"""
import itertools
import numpy as np
from features import bcast


def _regime(F, mode):
    if mode == "none":
        return True
    s = F["REG50"] if mode == "50" else (F["REG200"] if mode == "200" else F["REG50"] & F["REG200"])
    return bcast(s, F["C"])


def trend_template(F, rs_min):
    C = F["C"]
    return ((C > F["SMA150"]) & (C > F["SMA200"]) & (F["SMA150"] > F["SMA200"]) &
            (F["SMA200"] > F["SMA200"].shift(21)) & (F["SMA50"] > F["SMA150"]) & (C > F["SMA50"]) &
            (C >= 1.3 * F["LO52"]) & (C >= 0.75 * F["HI52"]) & (F["RS"] >= rs_min))


def close_pos(F):
    rng = (F["H"] - F["L"]).replace(0, np.nan)
    return (F["C"] - F["L"]) / rng


# ---------------------------------------------------------------- Minervini
def minervini_vcp(F, p):
    C, H, L, V = F["C"], F["H"], F["L"], F["V"]
    n = p["base"]
    pivot = H.rolling(n).max().shift(1)
    blow = L.rolling(n).min().shift(1)
    depth = (pivot - blow) / pivot
    r10 = (H.rolling(10).max() - L.rolling(10).min()).shift(1) / C.shift(1)
    tight = r10 <= p["tight"]
    contraction = r10 < 0.5 * depth                      # last leg much tighter than whole base
    dryup = F["V20"].shift(1) < F["V50"].shift(1)        # volume drying up in the base
    brk = (C > pivot) & (V >= p["vol"] * F["V50"]) & (close_pos(F) >= 0.5)
    sig = (trend_template(F, p["rs"]) & (depth <= p["depth"]) & tight & contraction & dryup & brk &
           F["LIQ"] & _regime(F, p["reg"]))
    stop = np.fmax(L.rolling(10).min(), C * (1 - p["stop"]))
    trail = F["SMA50"] if p["trail"] == "sma50" else F["EMA21"]
    return dict(sig=sig, stop=stop, trail=trail,
                exit=dict(max_stop=p["stop"], time_days=0, time_gain=0, partial_R=p["pR"], partial_frac=0.5,
                          tp_R=0, max_hold=250), score=F["RS"])


MINERVINI_GRID = dict(base=[30, 50], depth=[0.25, 0.35], tight=[0.08, 0.12], vol=[1.4], rs=[70, 85],
                      stop=[0.08], trail=["sma50", "ema21"], pR=[0, 3], reg=["none", "50", "both"])


# ---------------------------------------------------------------- Livermore
def livermore_pivot(F, p):
    C, H, L, V = F["C"], F["H"], F["L"], F["V"]
    n = p["cons"]
    rng = (H.rolling(n).max() - L.rolling(n).min()).shift(1) / C.shift(1)
    lolr = (C > F["SMA200"]) & (F["SMA50"] > F["SMA200"])        # line of least resistance is up
    new_high = C > F["HI52"].shift(1)                             # pivotal point: through prior 52w high
    sig = lolr & new_high & (rng <= p["rng"]) & (V >= p["vol"] * F["V50"]) & F["LIQ"] & _regime(F, p["reg"])
    stop = np.fmax(L.rolling(n).min().shift(1), C * (1 - p["stop"]))
    trail = L.rolling(p["trailN"]).min().shift(1)                # natural reaction: close below N-day low
    return dict(sig=sig, stop=stop, trail=trail,
                exit=dict(max_stop=p["stop"], time_days=p["act"], time_gain=0.0, partial_R=0, partial_frac=0,
                          tp_R=0, max_hold=250), score=F["RS"])


LIVERMORE_GRID = dict(cons=[20, 40], rng=[0.12, 0.20], vol=[1.3, 1.8], stop=[0.06, 0.10], trailN=[20, 40],
                      act=[0, 5], reg=["none", "200", "both"])


# ---------------------------------------------------------------- Martin Luk
def luk_strong(F, p):
    return ((F["ADR20"] >= p["adr"]) & ((F["R63"] >= 0.3) | (F["R126"] >= 0.3) | (F["R21"] >= 0.3)) &
            (F["RS"] >= p["rs"]) & F["LIQ"])


def luk_breakout(F, p):
    C, H, L, V = F["C"], F["H"], F["L"], F["V"]
    conv = ((F["EMA9"] - F["EMA21"]).abs() / C).shift(1) <= 0.03
    up = (F["EMA21"] > F["EMA50"]) & (C > F["EMA50"])
    r3 = (H.rolling(3).max() - L.rolling(3).min()).shift(1) / C.shift(1) * 100
    tight = r3 <= p["tight"] * F["ADR20"].shift(1)
    brk = (C > H.rolling(p["lb"]).max().shift(1)) & (V >= 1.2 * F["V50"]) & (close_pos(F) >= 0.6)
    sig = luk_strong(F, p) & conv & up & tight & brk & _regime(F, p["reg"])
    stop = np.fmax(L, C * (1 - p["cap"]))                        # breakout-day low (capped)
    return dict(sig=sig, stop=stop, trail=F[p["trail"]],
                exit=dict(max_stop=p["cap"], time_days=0, time_gain=0, partial_R=p["pR"], partial_frac=0.33,
                          tp_R=0, max_hold=120), score=F["RS"])


LUK_BO_GRID = dict(adr=[3.5, 5], rs=[85, 95], tight=[1.5, 2.5], lb=[10, 20], cap=[0.05, 0.08],
                   trail=["EMA9", "EMA21"], pR=[0, 3], reg=["none", "50", "both"])


def luk_pullback(F, p):
    C, L, O = F["C"], F["L"], F["O"]
    ma = F[p["ma"]]
    trend = (F["EMA21"] > F["EMA50"]) & (F["EMA50"] > F["EMA50"].shift(10)) & (C > F["EMA50"])
    reclaim = (L < ma) & (C > ma) & (C > O) & (close_pos(F) >= 0.5) & (C.shift(1) > ma.shift(1) * 0.97)
    sig = luk_strong(F, p) & trend & reclaim & _regime(F, p["reg"])
    stop = np.fmax(L * 0.995, C * (1 - p["cap"]))
    return dict(sig=sig, stop=stop, trail=F[p["trail"]],
                exit=dict(max_stop=p["cap"], time_days=0, time_gain=0, partial_R=p["pR"], partial_frac=0.33,
                          tp_R=0, max_hold=120), score=F["RS"])


LUK_PB_GRID = dict(adr=[3.5, 5], rs=[80, 90], ma=["EMA9", "EMA21"], cap=[0.05, 0.08],
                   trail=["EMA9", "EMA21"], pR=[0, 3], reg=["none", "50", "both"])


def luk_ep(F, p):
    C, O, L, V = F["C"], F["O"], F["L"], F["V"]
    gap = O >= C.shift(1) * (1 + p["gap"])
    sig = (gap & (V >= p["vol"] * F["V50"]) & (C >= O) & (close_pos(F) >= 0.5) & F["LIQ"] &
           (C > F["SMA200"] if p["above200"] else True) & _regime(F, p["reg"]))
    stop = np.fmax(L, C * (1 - p["cap"]))
    return dict(sig=sig, stop=stop, trail=F[p["trail"]],
                exit=dict(max_stop=p["cap"], time_days=0, time_gain=0, partial_R=p["pR"], partial_frac=0.33,
                          tp_R=0, max_hold=120), score=V / F["V50"])


LUK_EP_GRID = dict(gap=[0.06, 0.10], vol=[2.5, 4], cap=[0.08, 0.12], trail=["EMA9", "EMA21"], pR=[0, 3],
                   above200=[False, True], reg=["none", "50", "both"])


# ---------------------------------------------------------------- J Law M.E.T.A.
def _meta_core(F):
    stack = (F["EMA20"] > F["EMA50"]) & (F["EMA50"] > F["EMA200"]) & (F["C"] > F["EMA50"])
    mom = (F["RSI14"] > 50) & (F["RSI14"] > F["RSI14"].shift(1))
    return stack & mom & F["LIQ"]


def meta_breakout(F, p):
    C, H = F["C"], F["H"]
    sig = (_meta_core(F) & (F["V"] > p["vol"] * F["V20"]) & (C > H.rolling(10).max().shift(1)) &
           (F["RS"] >= p["rs"]) & _regime(F, p["reg"]))
    stop = C - p["sl"] * F["ATR14"]
    return dict(sig=sig, stop=stop, trail=(F["EMA20"] if p["trail"] else None),
                exit=dict(max_stop=0.25, time_days=0, time_gain=0, partial_R=0, partial_frac=0,
                          tp_R=p["tp"] / p["sl"] if p["tp"] else 0, max_hold=120), score=F["RS"])


META_BO_GRID = dict(vol=[1.2], sl=[1.5, 2.0], tp=[3.0, 4.5, 0], trail=[False, True], rs=[0, 70], reg=["none", "50", "both"])


def meta_pullback(F, p):
    C, L = F["C"], F["L"]
    t20 = (L <= F["EMA20"] * 1.005) & (C > F["EMA20"])
    t50 = (L <= F["EMA50"] * 1.008) & (C > F["EMA50"])
    sig = _meta_core(F) & (t20 | t50) & (F["RS"] >= p["rs"]) & _regime(F, p["reg"])
    if p["vol"]:
        sig = sig & (F["V"] > 1.2 * F["V20"])
    stop = C - p["sl"] * F["ATR14"]
    return dict(sig=sig, stop=stop, trail=(F["EMA50"] if p["trail"] else None),
                exit=dict(max_stop=0.25, time_days=0, time_gain=0, partial_R=0, partial_frac=0,
                          tp_R=p["tp"] / p["sl"] if p["tp"] else 0, max_hold=120), score=F["RS"])


META_PB_GRID = dict(sl=[1.5, 2.0], tp=[3.0, 4.5, 0], trail=[False, True], rs=[0, 70], vol=[False, True],
                    reg=["none", "50", "both"])


def jlaw_edges(F):
    """Independent technical edges (J Law 多重優勢). Each is a bool panel."""
    C, H, L, V = F["C"], F["H"], F["L"], F["V"]
    r10 = (H.rolling(10).max() - L.rolling(10).min()).shift(1) / C.shift(1)
    return {
        "趨勢排列": (F["EMA20"] > F["EMA50"]) & (F["EMA50"] > F["EMA200"]) & (C > F["EMA20"]),
        "第二階段": trend_template(F, 0),
        "相對強度領先": F["RS"] >= 85,
        "接近52周高": C >= 0.9 * F["HI52"],
        "波幅收窄": r10 <= 0.10,
        "成交萎縮後": F["V20"].shift(1) < F["V50"].shift(1),
        "放量": V >= 1.5 * F["V50"],
        "動力": (F["RSI14"] > 55) & (F["RSI14"] > F["RSI14"].shift(1)),
        "強勢股": F["R63"] >= 0.25,
        "收市強": close_pos(F) >= 0.7,
        "大市順風": bcast(F["REG50"], C),
    }


def jlaw_multi_edge(F, p):
    C, H, L = F["C"], F["H"], F["L"]
    edges = jlaw_edges(F)
    score = sum(e.fillna(False).astype("int8") for e in edges.values())
    breakout = C > H.rolling(p["lb"]).max().shift(1)
    reclaim = (L < F["EMA21"]) & (C > F["EMA21"]) & (C > F["O"])
    trig = breakout | reclaim if p["trig"] == "both" else breakout
    sig = trig & (score >= p["k"]) & F["LIQ"] & _regime(F, p["reg"])
    stop = np.fmax(L.rolling(10).min(), C * (1 - p["stop"]))
    return dict(sig=sig, stop=stop, trail=F[p["trail"]],
                exit=dict(max_stop=p["stop"], time_days=0, time_gain=0, partial_R=p["pR"], partial_frac=0.5,
                          tp_R=0, max_hold=250), score=score.astype("float32") * 100 + F["RS"])


JLAW_ME_GRID = dict(k=[7, 8, 9, 10], lb=[10, 20], trig=["breakout", "both"], stop=[0.06, 0.08],
                    trail=["EMA21", "SMA50"], pR=[0, 3], reg=["none", "50", "both"])


def master_combo(F, p):
    """Confluence of the masters: a breakout trigger (M.E.T.A. 10-day breakout, Livermore 52w pivot or
    Minervini base pivot) that ALSO scores >= k J Law edges, in a healthy market."""
    C, H, L = F["C"], F["H"], F["L"]
    edges = jlaw_edges(F)
    score = sum(e.fillna(False).astype("int8") for e in edges.values())
    meta = _meta_core(F) & (F["V"] > 1.2 * F["V20"]) & (C > H.rolling(10).max().shift(1))
    liv = C > F["HI52"].shift(1)
    vcp = C > H.rolling(40).max().shift(1)
    trig = {"meta": meta, "any": meta | liv | vcp}[p["trig"]]
    sig = trig & (score >= p["k"]) & (F["RS"] >= p["rs"]) & F["LIQ"] & _regime(F, p["reg"])
    stop = C - p["sl"] * F["ATR14"] if p["stop"] == "atr" else np.fmax(L.rolling(10).min(), C * (1 - 0.08))
    trail = None if p["trail"] == "none" else F[p["trail"]]
    return dict(sig=sig, stop=stop, trail=trail,
                exit=dict(max_stop=0.12, time_days=0, time_gain=0, partial_R=p["pR"], partial_frac=0.33,
                          tp_R=0, max_hold=200), score=score.astype("float32") * 100 + F["RS"])


COMBO_GRID = dict(trig=["meta", "any"], k=[6, 7, 8, 9], rs=[70, 85], stop=["atr", "low10"], sl=[2.0, 2.5],
                  trail=["none", "SMA50", "EMA21"], pR=[0, 3], reg=["50", "both"])


# ---------------------------------------------------------------- 拐點出場（每套策略都可以揀）
TURN = {
    "none": (0, 0.0),        # 唔用拐點出場，只跟原本止蝕／追蹤線
    "ext25": (1, 0.25),      # 離 50 日線 +25% 過熱後，收市跌穿前日低
    "ext40": (1, 0.40),      # 離 50 日線 +40% 過熱後，收市跌穿前日低
    "rsi75": (2, 75.0),      # RSI(14) 去過 75 之後，收市跌穿 5 日線
    "climax30": (3, 0.30),   # 賺咗 30% 之後，出現入場以來最大單日升幅（高潮日）
}
TURN_NAMES = {"none": "唔用", "ext25": "離50日線+25%後跌穿前日低", "ext40": "離50日線+40%後跌穿前日低",
              "rsi75": "RSI>75後跌穿5日線", "climax30": "賺30%後高潮日"}
TURN_GRID = dict(xt=list(TURN), xf=[1.0, 0.5])


def with_turn(fn):
    def g(F, p):
        out = fn(F, p)
        m, thr = TURN[p.get("xt", "none")]
        out["exit"] = dict(out["exit"], turn_mode=m, turn_thr=thr, turn_frac=float(p.get("xf", 1.0)))
        return out
    g.__name__ = fn.__name__
    return g


STRATEGIES = {
    "master_combo": dict(fn=master_combo, grid=COMBO_GRID, name="⭐ 大師綜合（多重優勢突破）", trader="綜合"),
    "jlaw_multi_edge": dict(fn=jlaw_multi_edge, grid=JLAW_ME_GRID, name="J Law 多重優勢", trader="J Law"),
    "minervini_vcp": dict(fn=minervini_vcp, grid=MINERVINI_GRID, name="Minervini VCP 突破",
                          trader="Mark Minervini"),
    "livermore_pivot": dict(fn=livermore_pivot, grid=LIVERMORE_GRID, name="Livermore 關鍵點突破",
                            trader="Jesse Livermore"),
    "luk_breakout": dict(fn=luk_breakout, grid=LUK_BO_GRID, name="Martin Luk 收窄突破", trader="Martin Luk"),
    "luk_pullback": dict(fn=luk_pullback, grid=LUK_PB_GRID, name="Martin Luk 回調收復", trader="Martin Luk"),
    "luk_ep": dict(fn=luk_ep, grid=LUK_EP_GRID, name="Martin Luk 跳空 EP", trader="Martin Luk"),
    "meta_breakout": dict(fn=meta_breakout, grid=META_BO_GRID, name="J Law M.E.T.A. 突破", trader="J Law"),
    "meta_pullback": dict(fn=meta_pullback, grid=META_PB_GRID, name="J Law M.E.T.A. 回調", trader="J Law"),
}


for _spec in STRATEGIES.values():
    _spec["fn"] = with_turn(_spec["fn"])
    _spec["grid"] = dict(_spec["grid"], **TURN_GRID)


def grid(g):
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))
