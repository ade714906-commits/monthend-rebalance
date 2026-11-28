# 美國月底再平衡策略 — 每月操作提示 (規格 SPEC_MONTHEND_REBAL.md; ETF 版 monthend_etf.py)
# 用法: python monthend_signal.py [--capital 10000] [--month 2026-10]
#   債券腿: 倒數第4個交易日收盤 買 TLT → 月底最後交易日收盤 賣 (MOC 收盤市價單)
#   股票腿: 倒數第6個交易日收盤 diff = SPY月初至今 − 美10年債月初至今(−7×Δ^TNX/100)
#           diff > +2% → 放空 SPY / diff < −2% → 買進 SPY / 其餘不做; 月底最後交易日收盤平倉
#   實務: 美股收盤=台灣凌晨 → 用「前一交易日收盤」試算 (延後一天回測 每筆+0.47% t2.72, 但2019後僅+0.18%),
#         |diff| 距 2% 不到 0.5% → 標示「邊界」, 最好在美股收盤前 15 分鐘再用即時價確認
import argparse, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, yfinance as yf, exchange_calendars as xc
ap = argparse.ArgumentParser(); ap.add_argument("--capital", type=float, default=10000); ap.add_argument("--month", default=None)
a = ap.parse_args()
ET, TW = ZoneInfo("America/New_York"), ZoneInfo("Asia/Taipei")
today = dt.date.today(); m = pd.Period(a.month) if a.month else pd.Period(today, "M")
cal = xc.get_calendar("XNYS")
ses = cal.sessions_in_range(m.start_time.date(), m.end_time.date())
prev_end = cal.previous_session(ses[0]).date()
d_stock, d_bond, d_last = ses[-6].date(), ses[-4].date(), ses[-1].date()
def tw(d, hh, mm):
    return dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=ET).astimezone(TW).strftime("%m/%d %H:%M")
print(f"===== {m} 美國月底策略  (資金 US${a.capital:,.0f}) =====")
print(f"上月最後交易日 {prev_end} | 本月最後交易日 {d_last}")
print(f"[股票腿] 訊號/進場日 {d_stock} 收盤 (MOC 最晚 台灣 {tw(d_stock, 15, 50)} 前送出) → {d_last} 收盤平倉 (台灣 {tw(d_last, 15, 50)} 前送 MOC)")
print(f"[債券腿] 進場日 {d_bond} 收盤 買 TLT (MOC 最晚 台灣 {tw(d_bond, 15, 50)} 前) → {d_last} 收盤賣 (台灣 {tw(d_last, 15, 50)} 前)")
px = yf.download(["SPY", "TLT", "^TNX"], start=str(prev_end - dt.timedelta(days=10)), progress=False, auto_adjust=False)["Close"].ffill()
px.index = px.index.date
last = px.index[-1]
def diff_at(d):
    s0, t0 = px.at[prev_end, "SPY"], px.at[prev_end, "^TNX"]
    return px.at[d, "SPY"] / s0 - 1, -7 * (px.at[d, "^TNX"] - t0) / 100
eq, bd = diff_at(last); diff = eq - bd
print(f"\n目前 (資料到 {last} 收盤): SPY 月初至今 {eq*100:+.2f}%  美10年債 {bd*100:+.2f}%  → diff {diff*100:+.2f}%")
sig = "放空 SPY" if diff > 0.02 else ("買進 SPY" if diff < -0.02 else "不做")
edge = abs(abs(diff) - 0.02) < 0.005
spy, tlt = px.at[last, "SPY"], px.at[last, "TLT"]
if today < d_stock:
    print(f"  若今天就是訊號日 → {sig}{' (邊界!)' if edge else ''}; 股票腿要等 {d_stock} 才定案 (前一交易日 {ses[-7].date()} 收盤後可先試算)")
elif today <= d_stock + dt.timedelta(days=1):
    print(f"  ▶ 股票腿: {sig}{'  ⚠️邊界, 收盤前用即時價再確認' if edge else ''}" + (f"  約 {int(a.capital // spy)} 股 (SPY {spy:.2f})" if sig != "不做" else ""))
else:
    print("  股票腿訊號日已過")
print(f"  ▶ 債券腿: {d_bond} 收盤買 TLT 約 {int(a.capital // tlt)} 股 (TLT {tlt:.2f}), {d_last} 收盤賣")
print("\n注意: 兩腿月底重疊時曝險最多 2 倍資金 (需保證金帳戶); 放空 SPY 也需要保證金帳戶。只做多者 diff>+2% 那次就不做。")
