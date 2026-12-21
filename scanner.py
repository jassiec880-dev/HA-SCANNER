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
MIN_FIRST_LEG_GAIN = 0.04   # 第一段升幅至少 4%
MAX_PULLBACK_BARS = 5       # 唞氣陰燭最多幾支 (1至5支)
MIN_PRICE = 10.0            # 股價至少 $10
MIN_AVG_VOL = 1_000_000     # 20日平均成交量至少 100萬股
MAX_AI_REVIEWS = 15         # 最多為頭 15 隻高分股生成 AI 點評

CUSTOM_TICKERS = [
    "LSCC", "PLTR", "APP", "RDDT", "HOOD", "SOFI", "RKLB", "ASTS",
    "SMCI", "ARM", "AVGO", "MRVL", "ALAB", "CRDO", "VST", "CEG",
    "NET", "CRWD", "PANW", "ZS", "OKTA", "SNOW", "DDOG", "MDB",
    "MSTR", "COIN", "HUT", "CLSK", "IREN", "NVDA", "TSLA", "META"
]

def get_sp500_and_ndx100():
    tickers = set(CUSTOM_TICKERS)
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        sp500 = pd.read_html(requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers).text)[0]
        tickers.update(sp500["Symbol"].str.replace(".", "-", regex=False).tolist())
    except Exception as e:
        print(f"抓取 S&P 500 失敗: {e}")
    try:
        ndx = pd.read_html(requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers).text)[4]
        col = "Ticker" if "Ticker" in ndx.columns else "Symbol"
        tickers.update(ndx[col].str.replace(".", "-", regex=False).tolist())
    except Exception as e:
        print(f"抓取 Nasdaq 100 失敗: {e}")
    return sorted(list(tickers))

def calc_heikin_ashi(df):
    ha = pd.DataFrame(index=df.index)
    ha["HA_Close"] = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
    
    ha_open = np.zeros(len(df))
    ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha["HA_Close"].iloc[i - 1]) / 2.0
        
    ha["HA_Open"] = ha_open
    ha["HA_High"] = np.maximum.reduce([df["High"], ha["HA_Open"], ha["HA_Close"]])
    ha["HA_Low"] = np.minimum.reduce([df["Low"], ha["HA_Open"], ha["HA_Close"]])
    ha["Is_Green"] = ha["HA_Close"] > ha["HA_Open"]
    return ha

def check_second_leg(df):
    if len(df) < 35:
        return None
    
    close = df["Close"]
    vol = df["Volume"]
    ma20 = close.rolling(20).mean()
    avg_vol20 = vol.rolling(20).mean()

    if close.iloc[-1] < MIN_PRICE or avg_vol20.iloc[-1] < MIN_AVG_VOL:
        return None
    if close.iloc[-1] < ma20.iloc[-1]:
        return None

    ha = calc_heikin_ashi(df)
    greens = ha["Is_Green"].values

    if not (greens[-1] and not greens[-2]):
        return None

    red_count = 0
    idx = len(greens) - 2
    while idx >= 0 and not greens[idx]:
        red_count += 1
        idx -= 1
    
    if not (1 <= red_count <= MAX_PULLBACK_BARS):
        return None

    first_leg_end = idx
    green_count = 0
    while idx >= 0 and greens[idx]:
        green_count += 1
        idx -= 1
    first_leg_start = idx + 1

    if green_count < MIN_FIRST_LEG_BARS:
        return None

    leg1_low = df["Low"].iloc[first_leg_start]
    leg1_high = df["High"].iloc[first_leg_end]
    leg1_gain = (leg1_high - leg1_low) / leg1_low

    if leg1_gain < MIN_FIRST_LEG_GAIN:
        return None

    pullback_low = df["Low"].iloc[first_leg_end + 1 : -1].min()
    retracement = (leg1_high - pullback_low) / (leg1_high - leg1_low)
    if retracement > 0.55:
        return None

    pb_vol = vol.iloc[first_leg_end + 1 : -1].mean()
    leg1_vol = vol.iloc[first_leg_start : first_leg_end + 1].mean()
    vol_shrink = pb_vol < leg1_vol
    vol_ratio_today = round(float(vol.iloc[-1] / avg_vol20.iloc[-1]), 2)
    dist_ma20 = round(float((close.iloc[-1] / ma20.iloc[-1] - 1) * 100), 1)
    
    score = round(leg1_gain * 100 + (15 if vol_shrink else 0) + (1 - retracement) * 20, 1)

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
        "score": score,
        "ai_comment": ""
    }

def get_ai_comment(client, item):
    """用 Gemini 幫每隻股寫一句廣東話點評"""
    prompt = f"""
你係一位專業美股動量波段交易員，熟悉「平均K線二段突破」玩法。
請根據以下數據，用**香港廣東話**寫一句精簡點評（35字以內，唔好講廢話，直接講形態靚唔靚、值唔值得留意、或者要小心啲乜）：

股票：{item['symbol']}
現價：${item['price']} (今日 {item['chg_pct']:+.2f}%)
第一段：連續 {item['leg1_bars']} 支平均K陽燭，升幅 +{item['leg1_gain']}%
中段回調：{item['red_bars']} 支陰燭，回吐第一段升幅嘅 {item['retracement_pct']}%，成交量狀態：{item['vol_shrink']}
今日轉陽成交量：20日均量嘅 {item['vol_ratio_today']} 倍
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

def generate_html(results):
    hk_time = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    cards_html = ""
    
    if not results:
        cards_html = "<p style='text-align:center;color:#9ca3af;margin-top:40px;'>今日暫時未掃到符合條件嘅平均K線二段股。</p>"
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
        .badge.score {{ background:#059669; color:#fff; font-weight:bold; }}
        .ai-comment {{ background:#0f172a; border-left:3px solid #38bdf8; padding:8px 12px; border-radius:6px; font-size:14px; color:#e0f2fe; margin-bottom:12px; line-height:1.5; }}
        .chart-box {{ border-radius:8px; overflow:hidden; }}
    </style>
</head>
<body>
    <h1>📈 平均K線「二段」每日掃描</h1>
    <div class="sub">最後更新：{hk_time} ｜ 共篩選出 {len(results)} 隻</div>
    {cards_html}
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)

def main():
    tickers = get_sp500_and_ndx100()
    print(f"開始掃描 {len(tickers)} 隻美股...")
    
    data = yf.download(tickers, period="3mo", group_by="ticker", threads=True, progress=False)
    results = []

    for sym in tickers:
        try:
            df = data[sym].dropna()
            res = check_second_leg(df)
            if res:
                res["symbol"] = sym
                results.append(res)
        except Exception:
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    top_results = results[:25]

    # 如果有設定 GEMINI_API_KEY，就幫頭 15 隻生成廣東話點評
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key and top_results:
        print("正在生成 Gemini AI 廣東話點評...")
        client = genai.Client(api_key=api_key)
        for item in top_results[:MAX_AI_REVIEWS]:
            item["ai_comment"] = get_ai_comment(client, item)
            time.sleep(2)  # 稍微停頓避免觸發免費版頻率限制

    generate_html(top_results)
    print(f"掃描完成！搵到 {len(results)} 隻，已更新 index.html")

if __name__ == "__main__":
    main()
