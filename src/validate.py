# 月底再平衡策略 — 樣本外驗證 (規格見 SPEC.md, 參數凍結, 不調整)
import sys; sys.stdout.reconfigure(encoding="utf-8")
# 股票腿: 倒數第 6 個交易日收盤, diff = 指數月初至今報酬 − 美 10 年債月初至今報酬 (−7 × Δ^TNX / 100)
#         diff > +2% 放空 / < −2% 做多, 持有到當月最後交易日收盤
# 債券腿: 倒數第 4 個交易日收盤做多, 持有到當月最後交易日收盤
# 檢定: 每筆交易報酬扣掉同長度區間的平均報酬 (市場漂移), 對超額報酬做 t 檢定
import sys, numpy as np, pandas as pd, yfinance as yf
from scipy import stats

EQ = ["^FTSE", "^FCHI", "^STOXX50E", "^GSPTSE", "^AXJO", "^HSI", "^TWII", "^KS11"]
BD = ["AGG", "BND", "LQD", "TIP", "BWX", "IGOV", "EMB"]

def close(tk, start="1995-01-01"):
    d = yf.download(tk, start=start, progress=False, auto_adjust=True)["Close"]
    return (d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d).dropna()

def pos_from_end(idx):
    ym = idx.to_period("M")
    return pd.Series(np.arange(len(idx)), index=idx).groupby(ym).transform(lambda s: s.max() - s)

def equity_leg(c, tnx):
    tnx = tnx.reindex(c.index).ffill()
    pe = pos_from_end(c.index); ym = c.index.to_period("M")
    ex = []
    drift = c.pct_change(5).mean()
    for m, g in c.groupby(ym):
        if len(g) < 10: continue
        p = pe[g.index]; d0 = g.index[p == 5]
        if len(d0) == 0: continue
        d0 = d0[0]; prev = c[c.index < g.index[0]]
        if prev.empty: continue
        base = prev.iloc[-1]; t0 = tnx[tnx.index < g.index[0]].iloc[-1]
        diff = (c[d0] / base - 1) - (-7 * (tnx[d0] - t0) / 100)
        if abs(diff) <= 0.02: continue
        sign = -1 if diff > 0 else 1
        r = g.iloc[-1] / c[d0] - 1
        ex.append(sign * (r - drift))
    return pd.Series(ex)

def bond_leg(c):
    pe = pos_from_end(c.index); ym = c.index.to_period("M")
    drift = c.pct_change(3).mean(); ex = []
    for m, g in c.groupby(ym):
        d0 = g.index[pe[g.index] == 3]
        if len(d0) == 0: continue
        ex.append(g.iloc[-1] / c[d0[0]] - 1 - drift)
    return pd.Series(ex)

def t(x): return stats.ttest_1samp(x, 0).statistic

if __name__ == "__main__":
    tnx = close("^TNX")
    rows = []
    for tk in EQ:
        x = equity_leg(close(tk), tnx); rows.append(("股票腿", tk, len(x), x.mean() * 100, t(x)))
    for tk in BD:
        x = bond_leg(close(tk, "2000-01-01")); rows.append(("債券腿", tk, len(x), x.mean() * 100, t(x)))
    df = pd.DataFrame(rows, columns=["腿", "市場", "筆數", "平均超額%", "t"])
    pd.set_option("display.width", 120); print(df.round(3).to_string(index=False))
    for leg in ["股票腿", "債券腿"]:
        s = df[df["腿"] == leg]; print(f"{leg}: {int((s.t > 0).sum())}/{len(s)} 為正, 平均 t = {s.t.mean():.2f}")
