"""Build the raw stock universe for US and HK (before liquidity filter)."""
import io
import re
import requests
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (trader-signals research bot)"}

BAD_NAME = re.compile(
    r"\b(warrant|warrants|unit|units|right|rights|preferred|pfd|depositary shares? representing|"
    r"notes? due|debenture|trust preferred|%|acquisition corp|spac)\b",
    re.I,
)


def us_universe():
    """Common stocks listed on NASDAQ / NYSE / NYSE American, excluding ETFs and test issues."""
    out = []
    t1 = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", headers=UA, timeout=60).text
    df1 = pd.read_csv(io.StringIO(t1), sep="|")
    df1 = df1[df1["Symbol"].notna() & ~df1["Symbol"].astype(str).str.startswith("File Creation")]
    df1 = df1[(df1["ETF"] == "N") & (df1["Test Issue"] == "N") & (df1["Financial Status"].isin(["N", "D"]) | df1["Financial Status"].isna())]
    for s, n in zip(df1["Symbol"], df1["Security Name"]):
        out.append((str(s), str(n)))
    t2 = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", headers=UA, timeout=60).text
    df2 = pd.read_csv(io.StringIO(t2), sep="|")
    df2 = df2[df2["ACT Symbol"].notna() & ~df2["ACT Symbol"].astype(str).str.startswith("File Creation")]
    df2 = df2[(df2["ETF"] == "N") & (df2["Test Issue"] == "N")]
    for s, n in zip(df2["ACT Symbol"], df2["Security Name"]):
        out.append((str(s), str(n)))
    rows = []
    for s, n in out:
        if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", s):
            continue  # skips warrants/units with $ ^ etc.
        if BAD_NAME.search(n):
            continue
        rows.append({"symbol": s, "yf": s.replace(".", "-"), "name": n.split(" - ")[0][:80], "market": "US"})
    return pd.DataFrame(rows).drop_duplicates("yf").reset_index(drop=True)


def hk_universe():
    """HKEX Main Board + GEM ordinary equities."""
    url = "https://www.hkex.com.hk/eng/services/trading/securities/securitieslists/ListOfSecurities.xlsx"
    raw = requests.get(url, headers=UA, timeout=120).content
    df = pd.read_excel(io.BytesIO(raw), header=2, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[df["Category"].str.strip() == "Equity"]
    sub = df["Sub-Category"].fillna("")
    df = df[sub.str.contains("Equity Securities", case=False)]
    rows = []
    for code, name in zip(df["Stock Code"], df["Name of Securities"]):
        c = int(str(code).strip())
        if c >= 10000:
            continue
        rows.append({"symbol": f"{c:04d}.HK", "yf": f"{c:04d}.HK", "name": str(name).strip()[:80], "market": "HK"})
    return pd.DataFrame(rows).drop_duplicates("yf").reset_index(drop=True)


if __name__ == "__main__":
    u = us_universe()
    h = hk_universe()
    print(len(u), len(h))
    pd.concat([u, h]).to_csv("data/universe_raw.csv", index=False)
