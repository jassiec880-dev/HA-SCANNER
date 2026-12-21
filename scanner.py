import os
import time
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timezone, timedelta
from google import genai

# ================= 參數設定 =================
MIN_FIRST_LEG_BARS = 3      # 第一段至少連續幾支平均K陽燭
MIN_FIRST_LEG_GAIN = 0.05   # 第一段升幅至少 5%
MAX_PULLBACK_BARS = 5       # 唞氣陰燭最多幾支 (1至5支)
LOOKBACK_DAYS = 3           # 掃描最近 3 個交易日內轉第一支陽燭嘅股
MIN_PRICE = 10.0            # 股價至少 $10
MIN_AVG_VOL = 1_000_000     # 20日平均成交量至少 100萬股
MAX_AI_REVIEWS = 15         # 最多為頭 15 隻高分股生成 AI 點評

# 內置熱門美股池（確保就算抓唔到 Wikipedia 都有足夠活躍股掃描）
FALLBACK_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "NFLX",
    "PLTR", "APP", "RDDT", "HOOD", "SOFI", "RKLB", "ASTS", "LSCC", "SMCI", "ARM",
    "MRVL", "ALAB", "CRDO", "VST", "CEG", "NET", "CRWD", "PANW", "ZS", "OKTA",
    "SNOW", "DDOG", "MDB", "MSTR", "COIN", "HUT", "CLSK", "IREN", "MU", "QCOM",
    "INTC", "TXN", "AMAT", "LRCX", "KLAC", "ASML", "TSM", "ORCL", "CRM", "ADBE",
    "NOW", "INTU", "UBER", "ABNB", "SHOP", "SQ", "PYPL", "V", "MA", "JPM",
    "GS", "MS", "BAC", "WFC", "C", "BLK", "LLY", "UNH", "JNJ", "ABBV",
    "MRK", "PFE", "TMO", "ISRG", "COST", "WMT", "HD", "LOW", "MCD", "SBUX",
    "NKE", "DIS", "CMCSA", "T", "VZ", "XOM", "CVX", "COP", "SLB", "CAT",
    "DE", "GE", "HON", "BA", "LMT", "RTX", "NOC", "UPS", "FDX", "AXP"
]

def get_tickers():
    from io import StringIO
    tickers = set(FALLBACK_TICKERS)
    browser_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/",
    }

    # 1. 讀取標普 500 (S&P 500)
    sp500_url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
    try:
        sp500 = pd.read_csv(sp500_url)
        sp_list = sp500["Symbol"].dropna().astype(str).str.strip().str.upper().str.replace(".", "-", regex=False).tolist()
        tickers.update(sp_list)
        print(f"標普 500 載入: {len(sp_list)} 隻", flush=True)
    except Exception as e:
        print(f"標普 500 讀取失敗: {e}", flush=True)

    # 2. 讀取納指 100 (Nasdaq-100 / NQ)：先試 Nasdaq API
    nq_loaded = False
    try:
        nq_api = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
        resp = requests.get(nq_api, headers=browser_headers, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        data_node = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data_node, dict):
            data_node = {}
        inner_node = data_node.get("data") if isinstance(data_node.get("data"), dict) else {}
        rows = inner_node.get("rows") or data_node.get("rows") or []
        nq_list = [
            str(r["symbol"]).strip().upper().replace(".", "-")
            for r in rows
            if isinstance(r, dict) and r.get("symbol")
        ]
        if len(nq_list) >= 90:
            tickers.update(nq_list)
            nq_loaded = True
            print(f"納指 100 (Nasdaq API) 載入: {len(nq_list)} 隻", flush=True)
        else:
            print(f"納指 100 API 數量異常 ({len(nq_list)} 隻)，轉試後備來源", flush=True)
    except Exception as e:
        print(f"納指 100 API 讀取失敗: {e}，轉試後備來源", flush=True)

    # 3. 後備來源：Wikipedia 自動搵納指 100 表格
    if not nq_loaded:
        try:
            wiki_headers = {"User-Agent": "HA-Scanner/1.0 (https://github.com)"}
            resp = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=wiki_headers, timeout=15)
            resp.raise_for_status()
            tables = pd.read_html(StringIO(resp.text))
            for tbl in tables:
                col = next((c for c in ["Ticker", "Symbol"] if c in tbl.columns), None)
                if col and 90 <= len(tbl) <= 115:
                    nq_list = tbl[col].dropna().astype(str).str.strip().str.upper().str.replace(".", "-", regex=False).tolist()
                    tickers.update(nq_list)
                    nq_loaded = True
                    print(f"納指 100 (Wikipedia) 載入: {len(nq_list)} 隻", flush=True)
                    break
            if not nq_loaded:
                print("納指 100 Wikipedia 未搵到成分股表格", flush=True)
        except Exception as e:
            print(f"納指 100 Wikipedia 讀取失敗: {e}", flush=True)

    clean_tickers = sorted([t for t in tickers if t and t.replace("-", "").isalpha()])
    print(f"合併去重後準備掃描: {len(clean_tickers)} 隻", flush=True)
    return clean_tickers

def calc_heikin_ashi(df):
    ha = pd.DataFrame(index=df.index)
    o = df["Open"].values.flatten()
    h = df["High"].values.flatten()
    l = df["Low"].values.flatten()
    c = df["Close"].values.flatten()

    ha_close = (o + h + l + c) / 4.0
    ha_open = np.zeros(len(df))
    ha_open[0] = (o[0] + c[0]) / 2.0
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha["HA_Open"] = ha_open
    ha["HA_Close"] = ha_close
    ha["Is_Green"] = ha_close > ha_open
    return ha

def check_second_leg(df):
    if df is None or len(df) < 35:
        return None

    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    vol = df["Volume"].squeeze()

    ma20 = close.rolling(20).mean()
    avg_vol20 = vol.rolling(20).mean()

    if float(close.iloc[-1]) < MIN_PRICE or float(avg_vol20.iloc[-1]) < MIN_AVG_VOL:
        return None
    if float(close.iloc[-1]) < float(ma20.iloc[-1]):
        return None

    ha = calc_heikin_ashi(df)
    greens = ha["Is_Green"].values

    # 檢查最近 LOOKBACK_DAYS 日內有冇出現「尋日陰、當日轉第一支陽」
    trigger_offset = None
    for offset in range(LOOKBACK_DAYS):
        pos = len(greens) - 1 - offset
        if pos >= 10 and greens[pos] and not greens[pos - 1]:
            # 確保轉陽之後無再轉返陰
            if all(greens[pos:]):
                trigger_offset = offset
                break

    if trigger_offset is None:
        return None

    trigger_idx = len(greens) - 1 - trigger_offset

    # 往回數唞氣陰燭數量
    red_count = 0
    idx = trigger_idx - 1
    while idx >= 0 and not greens[idx]:
        red_count += 1
        idx -= 1

    if not (1 <= red_count <= MAX_PULLBACK_BARS):
        return None

    # 往回數第一段連陽數量
    first_leg_end = idx
    green_count = 0
    while idx >= 0 and greens[idx]:
        green_count += 1
        idx -= 1
    first_leg_start = idx + 1

    if green_count < MIN_FIRST_LEG_BARS:
        return None

    leg1_low = float(low.iloc[first_leg_start])
    leg1_high = float(high.iloc[first_leg_end])
    if leg1_low <= 0 or leg1_high <= leg1_low:
        return None

    leg1_gain = (leg1_high - leg1_low) / leg1_low
    if leg1_gain < MIN_FIRST_LEG_GAIN:
        return None

    pullback_low = float(low.iloc[first_leg_end + 1 : trigger_idx].min())
    retracement = (leg1_high - pullback_low) / (leg1_high - leg1_low)
    if retracement > 0.60:
        return None

    pb_vol = float(vol.iloc[first_leg_end + 1 : trigger_idx].mean())
    leg1_vol = float(vol.iloc[first_leg_start : first_leg_end + 1].mean())
    vol_shrink = pb_vol < leg1_vol
    vol_ratio_today = round(float(vol.iloc[-1] / avg_vol20.iloc[-1]), 2)
    dist_ma20 = round(float((close.iloc[-1] / ma20.iloc[-1] - 1) * 100), 1)

    timing_label = "今日轉陽 🔥" if trigger_offset == 0 else f"{trigger_offset}日前轉陽"
    score = round(leg1_gain * 100 + (15 if vol_shrink else 0) + (1 - retracement) * 20 + (10 if trigger_offset == 0 else 0), 1)

    return {
        "price": round(float(close.iloc[-1]), 2),
        "chg_pct": round(float((close.iloc[-1] / close.iloc[-2] - 1) * 100), 2),
        "leg1_bars": green_count,
        "leg1_gain": round(leg1_gain * 100, 1),
        "red_bars": red_count,
        "retracement_pct": round(retracement * 100, 1),
        "vol_shrink": "縮量唞氣 ✅" if vol_shrink else "正常量",
        "vol_ratio_today": vol_ratio_today,
        "dist_ma20": dist_ma20,
        "timing": timing_label,
        "score": score,
        "ai_comment": ""
    }

def get_ai_comment(client, item):
    prompt = f"""
你係一位專業美股動量波段交易員，熟悉「平均K線二段突破」玩法。
請根據以下數據，用香港廣東話寫一句精簡點評（35字以內，直接講形態靚唔靚、值唔值得留意、或者要小心啲乜）：

股票：{item['symbol']}（{item['timing']}）
現價：${item['price']} (最新交易日 {item['chg_pct']:+.2f}%)
第一段：連續 {item['leg1_bars']} 支平均K陽燭，升幅 +{item['leg1_gain']}%
中段回調：{item['red_bars']} 支陰燭，回吐第一段升幅嘅 {item['retracement_pct']}%，成交量：{item['vol_shrink']}
最新成交量：20日均量嘅 {item['vol_ratio_today']} 倍
距離20天線：{item['dist_ma20']:+.1f}%
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text.strip().replace("\n", " ")
    except Exception as e:
        print(f"{item['symbol']} AI 點評失敗: {e}")
        return ""

def generate_html(results, total_scanned):
    hk_time = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    cards_html = ""

    if not results:
        cards_html = "<p style='text-align:center;color:#9ca3af;margin-top:40px;'>近 3 日暫時未掃到符合條件嘅平均K線二段股。</p>"
    else:
        for i, item in enumerate(results, 1):
            sym = item["symbol"]
            chg_color = "#22c55e" if item["chg_pct"] >= 0 else "#ef4444"
            ai_box = f'<div class="ai-comment">🤖 <b>AI 點評：</b>{item["ai_comment"]}</div>' if item.get("ai_comment") else ""

            cards_html += f"""
            <div class="card">
                <div class="card-header">
                    <div>
                        <span class="rank">#{i}</span>
                        <span class="ticker">{sym}</span>
                        <span class="price">${item['price']}</span>
                        <span style="color:{chg_color};font-weight:bold;">({item['chg_pct']:+.2f}%)</span>
                    </div>
                    <div class="badges">
                        <span class="badge timing">{item['timing']}</span>
                        <span class="badge">第一段: {item['leg1_bars']}連陽 (+{item['leg1_gain']}%)</span>
                        <span class="badge">回調: {item['red_bars']}陰 ({item['vol_shrink']})</span>
                        <span class="badge score">評分 {item['score']}</span>
                    </div>
                </div>
                {ai_box}
                <div class="chart-box">
                    <div id="tv_{sym}" style="height:360px;"></div>
                    <script type="text/javascript">
                    new TradingView.widget({{
                        "autosize": true,
                        "symbol": "{sym}",
                        "interval": "D",
                        "timezone": "America/New_York",
                        "theme": "dark",
                        "style": "8",
                        "locale": "zh_TW",
                        "hide_top_toolbar": true,
                        "hide_legend": false,
                        "studies": ["BB@tv-basicstudies"],
                        "container_id": "tv_{sym}"
                    }});
                    </script>
                </div>
            </div>
            """

    html = f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>平均K線二段自動掃描</title>
    <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
    <style>
        body {{ background:#0f172a; color:#f8fafc; font-family:-apple-system,BlinkMacSystemFont,sans-serif; margin:0; padding:16px; }}
        h1 {{ text-align:center; font-size:22px; margin-bottom:4px; }}
        .sub {{ text-align:center; color:#94a3b8; font-size:13px; margin-bottom:20px; }}
        .card {{ background:#1e293b; border-radius:12px; padding:14px; margin-bottom:18px; max-width:900px; margin-left:auto; margin-right:auto; }}
        .card-header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; }}
        .rank {{ background:#3b82f6; color:#fff; padding:2px 8px; border-radius:6px; font-size:13px; margin-right:6px; }}
        .ticker {{ font-size:20px; font-weight:700; margin-right:8px; }}
        .price {{ font-size:16px; margin-right:4px; }}
        .badges {{ display:flex; flex-wrap:wrap; gap:6px; }}
        .badge {{ background:#334155; padding:4px 8px; border-radius:6px; font-size:12px; color:#e2e8f0; }}
        .badge.timing {{ background:#7c3aed; color:#fff; font-weight:bold; }}
        .badge.score {{ background:#059669; color:#fff; font-weight:bold; }}
        .ai-comment {{ background:#0f172a; border-left:3px solid #38bdf8; padding:8px 12px; border-radius:6px; font-size:14px; color:#e0f2fe; margin-bottom:12px; line-height:1.5; }}
        .chart-box {{ border-radius:8px; overflow:hidden; }}
    </style>
</head>
<body>
    <h1>📈 平均K線「二段」每日掃描</h1>
    <div class="sub">最後更新：{hk_time} ｜ 已掃描 {total_scanned} 隻美股 ｜ 篩選出 {len(results)} 隻</div>
    {cards_html}
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)

def main():
    tickers = get_tickers()
    print(f"開始掃描 {len(tickers)} 隻美股...", flush=True)

    data = yf.download(tickers, period="3mo", group_by="ticker", threads=True, progress=False)
    results = []
    valid_count = 0

    for sym in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if sym not in data.columns.get_level_values(0):
                    continue
                df = data[sym].dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            else:
                df = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

            if len(df) >= 35:
                valid_count += 1
                res = check_second_leg(df)
                if res:
                    res["symbol"] = sym
                    results.append(res)
        except Exception:
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    top_results = results[:25]

    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key and top_results:
        print(f"正在為頭 {min(len(top_results), MAX_AI_REVIEWS)} 隻股生成 AI 點評...", flush=True)
        client = genai.Client(api_key=api_key)
        for item in top_results[:MAX_AI_REVIEWS]:
            item["ai_comment"] = get_ai_comment(client, item)
            time.sleep(2)

    generate_html(top_results, valid_count)
    print(f"掃描完成！有效股數 {valid_count} 隻，搵到 {len(results)} 隻，已更新 index.html", flush=True)

if __name__ == "__main__":
    main()
