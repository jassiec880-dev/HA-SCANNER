import os
import re
import json
import html
from io import StringIO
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

    trigger_offset = None
    for offset in range(LOOKBACK_DAYS):
        pos = len(greens) - 1 - offset
        if pos >= 10 and greens[pos] and not greens[pos - 1]:
            if all(greens[pos:]):
                trigger_offset = offset
                break

    if trigger_offset is None:
        return None

    trigger_idx = len(greens) - 1 - trigger_offset

    red_count = 0
    idx = trigger_idx - 1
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

def generate_ai_comments_batch(api_key, items):
    """自動向 Google 查詢目前可用嘅最新 Gemini 模型，一次過生成廣東話點評"""
    api_key = (api_key or "").strip()
    if not api_key:
        return "AI 未啟用（未偵測到 GEMINI_API_KEY）"
    if not items:
        return "AI 就緒"

    target_items = items[:MAX_AI_REVIEWS]
    lines = []
    for it in target_items:
        lines.append(
            f"- {it['symbol']} ({it['timing']}): 現價 ${it['price']} ({it['chg_pct']:+.2f}%), "
            f"第一段 {it['leg1_bars']}連陽 +{it['leg1_gain']}%, "
            f"回調 {it['red_bars']}陰 (回吐{it['retracement_pct']}%, {it['vol_shrink']}), "
            f"量比 {it['vol_ratio_today']}x, 距20MA {it['dist_ma20']:+.1f}%"
        )

    prompt = (
        "你係一位專業美股動量波段交易員，熟悉「平均K線二段突破」玩法。\n"
        "請針對以下每隻股票，用香港廣東話各寫一句精簡點評（每句 25–40 字，直接講形態靚唔靚、值唔值得留意、或者要小心啲乜）。\n"
        "請只輸出純 JSON 物件，key 係股票代號，value 係廣東話點評，唔好加任何額外解釋或標記。範例：\n"
        '{"CHTR": "第一段連陽勢頭強，縮量唞3日今日即轉陽，爆發力足值得盯實。"}\n\n'
        "股票數據：\n" + "\n".join(lines)
    )

    modes = [("AIStudio", False), ("Vertex", True)]
    fallback_models = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]
    exclude_keywords = ("embedding", "imagen", "veo", "tts", "audio", "image", "aqa", "robotics", "computer-use", "deep-research", "vision", "live", "native")
    errors = []

    for mode_name, use_vertex in modes:
        try:
            client = genai.Client(vertexai=True, api_key=api_key) if use_vertex else genai.Client(api_key=api_key)
        except Exception as e:
            errors.append(f"{mode_name}初始化失敗: {str(e)[:60]}")
            continue

        # 動態向 Google 查詢現時真正可用嘅模型清單
        dynamic_models = []
        try:
            for m in client.models.list():
                raw_name = getattr(m, "name", "") or ""
                short_name = raw_name.replace("models/", "").strip()
                lower_name = short_name.lower()
                if "gemini" not in lower_name or any(k in lower_name for k in exclude_keywords):
                    continue
                actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
                if actions and not any("generatecontent" in str(a).lower() for a in actions):
                    continue
                dynamic_models.append(short_name)
        except Exception as e:
            print(f"[{mode_name}] 查詢模型清單跳過: {e}", flush=True)

        # 優先排序：Flash 最新版 > 其他正式版 > 預覽版
        def model_priority(name):
            n = name.lower()
            is_flash = 0 if "flash" in n else 1
            is_latest = 0 if "latest" in n else 1
            is_exp = 1 if ("exp" in n or "preview" in n) else 0
            is_lite = 1 if "lite" in n else 0
            ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
            ver = -float(ver_match.group(1)) if ver_match else 0.0
            return (is_flash, is_latest, is_exp, ver, is_lite, n)

        dynamic_models = sorted(set(dynamic_models), key=model_priority)
        candidates = []
        for m in dynamic_models + fallback_models:
            if m not in candidates:
                candidates.append(m)

        print(f"[{mode_name}] 候選模型: {candidates[:8]}", flush=True)

        for model_name in candidates[:8]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                raw_text = (response.text or "").strip()
                match = re.search(r"\{[\s\S]*\}", raw_text)
                if not match:
                    raise ValueError("AI 回覆格式非 JSON")
                parsed = json.loads(match.group(0))
                parsed_upper = {str(k).upper().strip(): str(v).strip() for k, v in parsed.items()}

                filled = 0
                for it in target_items:
                    sym = it["symbol"].upper()
                    if sym in parsed_upper and parsed_upper[sym]:
                        it["ai_comment"] = parsed_upper[sym].replace("\n", " ")
                        filled += 1

                if filled > 0:
                    print(f"AI 點評成功 [{mode_name} / {model_name}]，已填寫 {filled} 隻", flush=True)
                    return f"🤖 AI 點評已啟用 ({model_name})"
            except Exception as e:
                safe_err = str(e).replace(api_key, "***")
                short_err = f"{mode_name}/{model_name}: {safe_err[:80]}"
                print(f"嘗試失敗 -> {short_err}", flush=True)
                if len(errors) < 2:
                    errors.append(short_err)

    return f"⚠️ AI 點評失敗（{' ｜ '.join(errors) if errors else '未知錯誤'}）"

def generate_html(results, total_scanned, ai_status):
    hk_now = datetime.now(timezone(timedelta(hours=8)))
    hk_time = hk_now.strftime("%Y-%m-%d %H:%M HKT")
    date_str = hk_now.strftime("%Y%m%d")
    cards_html = ""
    symbols = []
    today_syms = []
    recent_syms = []

    if not results:
        cards_html = "<p style='text-align:center;color:#9ca3af;margin-top:40px;'>近 3 日暫時未掃到符合條件嘅平均K線二段股。</p>"
    else:
        for i, item in enumerate(results, 1):
            sym = item["symbol"]
            tv_sym = sym.replace("-", ".")
            symbols.append(tv_sym)
            if "今日轉陽" in item.get("timing", ""):
                today_syms.append(tv_sym)
            else:
                recent_syms.append(tv_sym)

            chg_color = "#22c55e" if item["chg_pct"] >= 0 else "#ef4444"
            comment_safe = html.escape(item["ai_comment"]) if item.get("ai_comment") else ""
            ai_box = f'<div class="ai-comment">🤖 <b>AI 點評：</b>{comment_safe}</div>' if comment_safe else ""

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
                        <button class="btn-sm" onclick="renderOneChart('{tv_sym}', true)">🔄 重載圖表</button>
                        <a class="btn-sm" href="https://www.tradingview.com/chart/?symbol={tv_sym}" target="_blank" rel="noopener">TradingView ↗</a>
                    </div>
                </div>
                {ai_box}
                <div class="chart-box">
                    <div id="tv_{tv_sym}" data-sym="{tv_sym}" class="chart-slot">圖表排隊載入中...</div>
                </div>
            </div>
            """

    all_csv = ",".join(symbols)
    today_csv = ",".join(today_syms)
    txt_parts = []
    if today_syms:
        txt_parts.append("###今日轉陽," + ",".join(today_syms))
    if recent_syms:
        txt_parts.append("###近2日轉陽," + ",".join(recent_syms))
    tv_txt_content = ",".join(txt_parts)
    tv_filename = f"TV_HA_Scan_{date_str}.txt"

    tv_bar_html = ""
    if results:
        today_btn = (
            f'<button class="tv-btn tv-btn-hot" onclick="copyTvList(tvTodayCsv, this)">🔥 只複製今日轉陽 ({len(today_syms)}隻)</button>'
            if today_syms else ""
        )
        tv_bar_html = f"""
        <div class="tv-bar">
            <div class="tv-bar-title">⚡ TradingView 一鍵匯入清單（複製後喺 TV 觀察清單撳「+」貼上按 Enter 即加晒）</div>
            <input class="tv-input" type="text" readonly value="{html.escape(all_csv)}" onclick="this.select()">
            <div class="tv-actions">
                <button class="tv-btn tv-btn-primary" onclick="copyTvList(tvAllCsv, this)">📋 複製全部 ({len(symbols)}隻)</button>
                {today_btn}
                <button class="tv-btn tv-btn-dl" onclick="downloadTvTxt()">⬇️ 下載 TV 匯入檔 (.txt)</button>
            </div>
        </div>
        """

    status_safe = html.escape(ai_status)

    script_js = (
        """
    const chartSymbols = __SYMBOLS_JSON__;
    const tvAllCsv = __TV_ALL_JSON__;
    const tvTodayCsv = __TV_TODAY_JSON__;
    const tvTxtContent = __TV_TXT_JSON__;
    const tvFileName = __TV_FILENAME_JSON__;
    const loadedCharts = new Set();
    const queue = [];
    let isProcessing = false;

    function copyTvList(text, btn) {
        if (!text) return;
        const done = () => {
            const orig = btn.innerText;
            btn.innerText = "✅ 已複製！去 TV 貼上即可";
            setTimeout(() => { btn.innerText = orig; }, 2000);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
        } else {
            fallbackCopy(text, done);
        }
    }

    function fallbackCopy(text, cb) {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); } catch (e) {}
        document.body.removeChild(ta);
        cb();
    }

    function downloadTvTxt() {
        if (!tvTxtContent) return;
        const blob = new Blob([tvTxtContent], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = tvFileName;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    function renderOneChart(sym, force) {
        if (!force && loadedCharts.has(sym)) return;
        const container = document.getElementById("tv_" + sym);
        if (!container) return;
        if (typeof TradingView === "undefined") {
            container.style.lineHeight = "normal";
            container.innerHTML = "<div style='padding:150px 16px;text-align:center;color:#f87171;'>⚠️ 連唔到 TradingView（請檢查網絡／VPN，或撳右上角直接喺 TradingView 睇圖）</div>";
            return;
        }
        loadedCharts.add(sym);
        container.style.lineHeight = "normal";
        container.style.textAlign = "left";
        container.innerHTML = "";
        new TradingView.widget({
            "autosize": true,
            "symbol": sym,
            "interval": "D",
            "timezone": "America/New_York",
            "theme": "dark",
            "style": "8",
            "locale": "zh_TW",
            "hide_top_toolbar": true,
            "hide_legend": false,
            "studies": ["BB@tv-basicstudies"],
            "container_id": "tv_" + sym
        });
    }

    function processQueue() {
        if (isProcessing || queue.length === 0) return;
        isProcessing = true;
        const sym = queue.shift();
        renderOneChart(sym, false);
        setTimeout(() => {
            isProcessing = false;
            processQueue();
        }, 600);
    }

    function enqueueChart(sym) {
        if (loadedCharts.has(sym) || queue.includes(sym)) return;
        queue.push(sym);
        processQueue();
    }

    window.addEventListener("DOMContentLoaded", () => {
        if (!("IntersectionObserver" in window)) {
            chartSymbols.forEach((sym) => enqueueChart(sym));
            return;
        }
        const observer = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    const sym = entry.target.getAttribute("data-sym");
                    enqueueChart(sym);
                    observer.unobserve(entry.target);
                }
            });
        }, { rootMargin: "250px 0px" });

        chartSymbols.forEach((sym) => {
            const el = document.getElementById("tv_" + sym);
            if (el) observer.observe(el);
        });
    });
    """
        .replace("__SYMBOLS_JSON__", json.dumps(symbols, ensure_ascii=False))
        .replace("__TV_ALL_JSON__", json.dumps(all_csv, ensure_ascii=False))
        .replace("__TV_TODAY_JSON__", json.dumps(today_csv, ensure_ascii=False))
        .replace("__TV_TXT_JSON__", json.dumps(tv_txt_content, ensure_ascii=False))
        .replace("__TV_FILENAME_JSON__", json.dumps(tv_filename, ensure_ascii=False))
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>平均K線二段自動掃描</title>
    <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
    <style>
        body {{ background:#0f172a; color:#f8fafc; font-family:-apple-system,BlinkMacSystemFont,sans-serif; margin:0; padding:16px; }}
        h1 {{ text-align:center; font-size:22px; margin-bottom:4px; }}
        .sub {{ text-align:center; color:#94a3b8; font-size:13px; margin-bottom:16px; line-height:1.6; }}
        .tv-bar {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:12px 14px; margin:0 auto 20px auto; max-width:900px; }}
        .tv-bar-title {{ font-size:13px; color:#94a3b8; margin-bottom:8px; font-weight:600; }}
        .tv-input {{ width:100%; box-sizing:border-box; background:#0f172a; color:#38bdf8; border:1px solid #334155; border-radius:8px; padding:8px 10px; font-family:monospace; font-size:13px; margin-bottom:10px; }}
        .tv-actions {{ display:flex; flex-wrap:wrap; gap:8px; }}
        .tv-btn {{ border:none; color:#fff; padding:7px 12px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }}
        .tv-btn-primary {{ background:#2563eb; }}
        .tv-btn-primary:hover {{ background:#1d4ed8; }}
        .tv-btn-hot {{ background:#7c3aed; }}
        .tv-btn-hot:hover {{ background:#6d28d9; }}
        .tv-btn-dl {{ background:#059669; }}
        .tv-btn-dl:hover {{ background:#047857; }}
        .card {{ background:#1e293b; border-radius:12px; padding:14px; margin-bottom:18px; max-width:900px; margin-left:auto; margin-right:auto; }}
        .card-header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; }}
        .rank {{ background:#3b82f6; color:#fff; padding:2px 8px; border-radius:6px; font-size:13px; margin-right:6px; }}
        .ticker {{ font-size:20px; font-weight:700; margin-right:8px; }}
        .price {{ font-size:16px; margin-right:4px; }}
        .badges {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
        .badge {{ background:#334155; padding:4px 8px; border-radius:6px; font-size:12px; color:#e2e8f0; }}
        .badge.timing {{ background:#7c3aed; color:#fff; font-weight:bold; }}
        .badge.score {{ background:#059669; color:#fff; font-weight:bold; }}
        .btn-sm {{ background:#1d4ed8; color:#fff; border:none; padding:4px 8px; border-radius:6px; font-size:12px; cursor:pointer; text-decoration:none; }}
        .btn-sm:hover {{ background:#2563eb; }}
        .ai-comment {{ background:#0f172a; border-left:3px solid #38bdf8; padding:8px 12px; border-radius:6px; font-size:14px; color:#e0f2fe; margin-bottom:12px; line-height:1.5; }}
        .chart-box {{ border-radius:8px; overflow:hidden; background:#0f172a; }}
        .chart-slot {{ height:360px; width:100%; background:#0f172a; color:#64748b; font-size:14px; text-align:center; line-height:360px; }}
    </style>
</head>
<body>
    <h1>📈 平均K線「二段」每日掃描</h1>
    <div class="sub">最後更新：{hk_time} ｜ 已掃描 {total_scanned} 隻美股 ｜ 篩選出 {len(results)} 隻<br>{status_safe}</div>
    {tv_bar_html}
    {cards_html}
    <script>{script_js}</script>
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_doc)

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

    api_key = os.environ.get("GEMINI_API_KEY", "")
    ai_status = generate_ai_comments_batch(api_key, top_results)

    generate_html(top_results, valid_count, ai_status)
    print(f"掃描完成！有效股數 {valid_count} 隻，搵到 {len(results)} 隻，狀態：{ai_status}", flush=True)

if __name__ == "__main__":
    main()
