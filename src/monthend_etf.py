# 月底再平衡策略 ETF 實作版 (規格同 SPEC_MONTHEND_REBAL.md, 不改參數) — 經濟估計, 非驗證 (美國資料探索期用過)
# 債券腿: 倒數第4交易日收盤買 TLT/IEF → 月底最後交易日收盤賣
# 股票腿: 倒數第6交易日收盤 diff = SPY月初至今 − (−7×Δ^TNX/100); diff>+2% 放空SPY / <−2% 做多 → 月底收盤平
# 成本: 0 手續費, 每邊 0.02% (價差+滑價, MOC 單); 空手時現金收 ^IRX (另報不含)
import numpy as np, pandas as pd, yfinance as yf
T = ["SPY", "TLT", "IEF", "^TNX", "^IRX"]
px = yf.download(T, start="1993-01-01", progress=False, auto_adjust=True)["Close"]
raw = yf.download(["TLT", "SPY"], start="2002-01-01", progress=False, auto_adjust=False)
C = 0.0002
px = px.dropna(subset=["SPY"]); days = px.index
ret = px[["SPY", "TLT", "IEF"]].pct_change()
rf = (px["^IRX"].ffill() / 100 / 252).shift(1).fillna(0)
ym = days.to_period("M"); pos_in_m = pd.Series(range(len(days)), index=days).groupby(ym).transform(lambda s: s.max() - s)  # 0 = 月底最後交易日
def leg_bond(tk):
    w = pd.Series(0.0, index=days)
    w[(pos_in_m <= 2).values] = 1.0                       # 持有到 T-2,T-1,T 三天的報酬 (T-3 收盤進)
    w[pd.isna(px[tk]).values] = 0
    return w
def leg_stock():
    w = pd.Series(0.0, index=days); tnx = px["^TNX"].ffill()
    for m, g in pd.Series(days, index=days).groupby(ym):
        if len(g) < 8: continue
        dsig = g.iloc[-6]; prev_end = days[days.get_loc(g.iloc[0]) - 1] if days.get_loc(g.iloc[0]) > 0 else None
        if prev_end is None: continue
        eq = px.at[dsig, "SPY"] / px.at[prev_end, "SPY"] - 1; bd = -7 * (tnx[dsig] - tnx[prev_end]) / 100
        diff = eq - bd; s = -1.0 if diff > 0.02 else (1.0 if diff < -0.02 else 0.0)
        if s: w[g.iloc[-5:].values] = s                   # 訊號日收盤進 → 後 5 日報酬
    return w
def pnl(w, tk, cash=True):
    r = w * ret[tk].fillna(0)
    trade = w.diff().abs().fillna(w.abs()); r -= trade * C
    if cash: r += (1 - w.abs()).clip(lower=0) * rf
    return r
def st(r):
    r = r.dropna(); yrs = len(r) / 252; ann = (1 + r).prod() ** (1 / yrs) - 1; vol = r.std() * np.sqrt(252)
    eq = (1 + r).cumprod(); mdd = (eq / eq.cummax() - 1).min()
    return f"年化 {ann*100:+.2f}% 波動 {vol*100:.1f}% Sharpe(超額) {((r - rf.reindex(r.index)).mean()*252)/vol:.2f} MDD {mdd*100:.1f}%"
wb, ws = leg_bond("TLT"), leg_stock()
legs = {"債 TLT": pnl(wb, "TLT", False), "債 IEF": pnl(leg_bond("IEF"), "IEF", False), "股 SPY多空": pnl(ws, "SPY", False),
        "股 SPY只做多": pnl(ws.clip(lower=0), "SPY", False)}
print("== 各腿, 不含閒置現金利息 (每1元資金全額下單)")
for k, r in legs.items():
    r = r[r.index >= ("2003-01-01" if k.startswith("債") else "1994-01-01")]
    print(f"{k:10s} 全期 {st(r)}\n{'':10s} 2003-18 {st(r['2003':'2018'])}\n{'':10s} 2019-26 {st(r['2019':])}")
# 每筆統計
for k, (w, tk) in {"債 TLT": (wb, "TLT"), "股 SPY多空": (ws, "SPY")}.items():
    r = (w * ret[tk]).groupby(ym).sum(); n = (w.abs().groupby(ym).sum() > 0); x = r[n] - (2 * C)
    x = x[x.index >= pd.Period("2003-01")]
    print(f"{k}: 每筆淨 {x.mean()*100:+.3f}% 勝率 {(x>0).mean():.0%} 筆數 {len(x)} (每年 {len(x)/ (len(x.index.year.unique())):.1f}) 最差 {x.min()*100:+.2f}% | 2019+ 每筆 {x[x.index>=pd.Period('2019-01')].mean()*100:+.3f}%")
# 組合: 1元資金 = 債腿1x + 股腿1x (月底最後3天重疊時槓桿2x), 閒置現金收T-bill
comb = (pnl(wb, "TLT", False) + pnl(ws, "SPY", False) + (1 - wb - ws.abs()).clip(lower=0) * rf)["2003":]
print("== 組合 (債TLT 1x + 股SPY多空 1x, 閒置收T-bill)")
print(f"全期 {st(comb)}\n2003-18 {st(comb['2003':'2018'])}\n2019-26 {st(comb['2019':])}")
yr = (1 + comb).groupby(comb.index.year).prod() - 1
print("逐年: " + " ".join(f"{y%100:02d}:{v*100:+.1f}" for y, v in yr.items()))
print("最大同時曝險(x資金):", (wb + ws.abs()).max())
# 除息日是否落在持有窗
for tk in ["TLT", "SPY"]:
    dv = raw["Dividends"][tk] if "Dividends" in raw else None
dvt = yf.Ticker("TLT").dividends; dvs = yf.Ticker("SPY").dividends
for tk, dv, w in [("TLT", dvt, wb), ("SPY", dvs, ws)]:
    dv.index = dv.index.tz_localize(None); hit = sum(1 for d in dv.index if d in w.index and w[d] != 0)
    print(f"{tk} 除息日落在持有窗: {hit}/{len(dv)} 次 (預扣稅只影響這些)")
pd.DataFrame({"comb": comb}).to_csv("monthend_etf_daily.csv")
