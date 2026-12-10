from __future__ import annotations

import io
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote_plus

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from dotenv import load_dotenv
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
WATCHLIST_FILE = APP_DIR / "watchlists.json"
JOURNAL_FILE = APP_DIR / "trading_journal.csv"
load_dotenv(APP_DIR / ".env")

st.set_page_config(
    page_title="MarketPilot V2 | NSE + BSE AI Trading Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- CONFIG -----------------------------
INDEX_URLS = {
    "Nifty 50": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "Nifty 100": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "Nifty 200": "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "Nifty 500": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
}
FALLBACK_NIFTY50 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "ITC", "SBIN",
    "BHARTIARTL", "LT", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "BAJFINANCE",
    "MARUTI", "SUNPHARMA", "TITAN", "ASIANPAINT", "HCLTECH", "WIPRO",
    "ULTRACEMCO", "NTPC", "POWERGRID", "ONGC", "TATAMOTORS", "TATASTEEL",
]
POSITIVE_WORDS = {
    "beats", "beat", "growth", "profit", "record", "strong", "surge", "rally",
    "upgrade", "buy", "order", "contract", "approval", "expansion", "positive",
    "bullish", "outperform", "dividend", "acquisition", "partnership",
}
NEGATIVE_WORDS = {
    "loss", "miss", "decline", "drop", "fall", "weak", "fraud", "probe",
    "downgrade", "sell", "debt", "default", "penalty", "ban", "negative",
    "bearish", "resignation", "crash", "warning", "litigation",
}

# ----------------------------- STYLE ------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --mp-bg:#f5f7fb; --mp-line:#e2e8f0; --mp-muted:#64748b; --mp-text:#172033; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f5f7fb; color:#172033; }
.block-container { padding:1.25rem 1rem 2rem; max-width:1650px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#172033; }
.hero { padding:1.35rem 1.55rem; border:1px solid #dbe5ef; border-radius:18px; background:linear-gradient(115deg,#fff,#edf7f4); margin-bottom:1rem; }
.hero-kicker { color:#087f5b; font-size:.76rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2.1rem; font-weight:700; margin:.3rem 0; }
.hero-sub { color:#526277; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e2e8f0; border-radius:13px; padding:10px 13px; }
div[data-testid="stExpander"] { border:1px solid #e2e8f0; border-radius:12px; background:#fff; }
.stButton>button[kind="primary"] { background:#0f9d75; color:#fff; border:0; font-weight:700; }
@media(max-width:760px) {
 .block-container {padding:.7rem .6rem 1.2rem;}
 .hero-title {font-size:1.5rem;}
 [data-testid="stHorizontalBlock"] {flex-wrap:wrap !important;}
 [data-testid="stHorizontalBlock"]>[data-testid="column"] {min-width:145px !important; flex:1 1 145px !important;}
}
</style>
""", unsafe_allow_html=True)

# ----------------------------- SECRETS ----------------------------
def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = os.getenv(name, default)
    return str(value or os.getenv(name, default) or "").strip()

# ----------------------------- WATCHLISTS -------------------------
def load_watchlists():
    try:
        data = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"My Watchlist": []}
    except (OSError, json.JSONDecodeError):
        return {"My Watchlist": []}

def save_watchlists(data):
    WATCHLIST_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_index_symbols(index_name: str):
    response = requests.get(
        INDEX_URLS[index_name],
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    col = next((c for c in frame.columns if c.strip().lower() == "symbol"), None)
    if not col:
        raise ValueError("NSE Indices CSV has no Symbol column.")
    values = frame[col].dropna().astype(str).str.strip().str.upper().tolist()
    return list(dict.fromkeys(x for x in values if x and x != "NAN"))

# ----------------------------- DATA --------------------------------
@st.cache_data(ttl=180, show_spinner=False)
def get_history(ticker: str, period: str, interval: str):
    df = yf.Ticker(ticker).history(
        period=period, interval=interval, auto_adjust=False, actions=False
    )
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).title() for c in df.columns]
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(df.columns):
        return pd.DataFrame()
    return df.dropna(subset=["Open", "High", "Low", "Close"])

def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
    return rsi

def add_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()
    df["RSI"] = calculate_rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Compare current candle volume with the PREVIOUS 20 completed candles.
    df["AvgVolume20Prev"] = volume.shift(1).rolling(20).mean()
    df["VolumeRatio"] = volume / df["AvgVolume20Prev"].replace(0, np.nan)
    df["High20Prev"] = high.shift(1).rolling(20).max()
    df["Low20Prev"] = low.shift(1).rolling(20).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # Bollinger Bands (20, 2)
    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    df["BB_Mid"] = mid
    df["BB_Upper"] = mid + 2 * std
    df["BB_Lower"] = mid - 2 * std

    # ADX (14), Wilder-style smoothed directional movement
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=df.index)
    atr_w = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr_w.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr_w.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["PlusDI"] = plus_di
    df["MinusDI"] = minus_di

    # Supertrend (10, 3). ATR is used as the volatility basis.
    st_period, multiplier = 10, 3.0
    st_atr = tr.ewm(alpha=1 / st_period, min_periods=st_period, adjust=False).mean()
    hl2 = (high + low) / 2
    upper = hl2 + multiplier * st_atr
    lower = hl2 - multiplier * st_atr
    final_upper = upper.copy()
    final_lower = lower.copy()
    for i in range(1, len(df)):
        if pd.isna(final_upper.iloc[i - 1]) or pd.isna(final_lower.iloc[i - 1]):
            continue
        final_upper.iloc[i] = (
            min(upper.iloc[i], final_upper.iloc[i - 1])
            if close.iloc[i - 1] <= final_upper.iloc[i - 1] else upper.iloc[i]
        )
        final_lower.iloc[i] = (
            max(lower.iloc[i], final_lower.iloc[i - 1])
            if close.iloc[i - 1] >= final_lower.iloc[i - 1] else lower.iloc[i]
        )
    st_line = pd.Series(index=df.index, dtype=float)
    st_dir = pd.Series(index=df.index, dtype=int)
    for i in range(len(df)):
        if i == 0 or pd.isna(st_atr.iloc[i]):
            st_line.iloc[i], st_dir.iloc[i] = np.nan, 0
        elif close.iloc[i] > final_upper.iloc[i - 1]:
            st_line.iloc[i], st_dir.iloc[i] = final_lower.iloc[i], 1
        elif close.iloc[i] < final_lower.iloc[i - 1]:
            st_line.iloc[i], st_dir.iloc[i] = final_upper.iloc[i], -1
        else:
            prev_dir = st_dir.iloc[i - 1]
            st_dir.iloc[i] = prev_dir
            st_line.iloc[i] = final_lower.iloc[i] if prev_dir >= 0 else final_upper.iloc[i]
    df["Supertrend"] = st_line
    df["Supertrend_Dir"] = st_dir

    # VWAP: session-reset VWAP for intraday; daily typical-price VWAP proxy for daily bars.
    typical = (high + low + close) / 3
    if isinstance(df.index, pd.DatetimeIndex) and len(df):
        # Intraday frames have multiple candles per calendar date; daily frames do not.
        date_keys = pd.Index(df.index.date)
        is_intraday = pd.Series(date_keys).duplicated().any()
    else:
        date_keys, is_intraday = None, False
    if is_intraday:
        cum_pv = (typical * volume).groupby(date_keys).cumsum()
        cum_vol = volume.groupby(date_keys).cumsum().replace(0, np.nan)
        df["VWAP"] = cum_pv / cum_vol
    else:
        # Daily bars only permit a cumulative typical-price/volume proxy, not true session VWAP.
        df["VWAP"] = (typical * volume).cumsum() / volume.cumsum().replace(0, np.nan)

    # Rolling support/resistance and Fibonacci retracement from prior 60 bars.
    df["Support20"] = low.shift(1).rolling(20).min()
    df["Resistance20"] = high.shift(1).rolling(20).max()
    swing_high = high.shift(1).rolling(60).max()
    swing_low = low.shift(1).rolling(60).min()
    df["Fib_382"] = swing_high - (swing_high - swing_low) * 0.382
    df["Fib_500"] = swing_high - (swing_high - swing_low) * 0.500
    df["Fib_618"] = swing_high - (swing_high - swing_low) * 0.618
    return df

def market_trend(exchange: str, mode: str):
    ticker = "^NSEI" if exchange == "NSE" else "^BSESN"
    period, interval = ("1mo", "15m") if mode == "Intraday" else ("1y", "1d")
    try:
        df = get_history(ticker, period, interval)
        if len(df) < 55:
            return "UNKNOWN", "Insufficient index candles"
        x = add_indicators(df)
        z = x.iloc[-1]
        if z["Close"] > z["EMA20"] > z["EMA50"]:
            return "BULLISH", "Index above EMA20 and EMA50"
        if z["Close"] < z["EMA20"] < z["EMA50"]:
            return "BEARISH", "Index below EMA20 and EMA50"
        return "NEUTRAL", "Index trend is mixed"
    except Exception as exc:
        return "UNKNOWN", f"Index filter unavailable: {exc}"

def analyze_stock(symbol, exchange, period, interval, mode, market_filter="UNKNOWN"):
    ticker = symbol.strip().upper()
    if ticker.endswith(".NS") or ticker.endswith(".BO"):
        ticker = ticker.rsplit(".", 1)[0]
    ticker += ".NS" if exchange == "NSE" else ".BO"
    try:
        raw = get_history(ticker, period, interval)
        if raw.empty or len(raw) < 60:
            return None, "Insufficient candles (minimum 60 required)."
        df = add_indicators(raw)
        latest = df.iloc[-1]
        needed = ["EMA20", "EMA50", "RSI", "ATR", "AvgVolume20Prev", "High20Prev", "MACD_Hist", "ADX"]
        if any(pd.isna(latest[k]) for k in needed):
            return None, "One or more indicators are not ready."
        close = float(latest["Close"])
        atr = float(latest["ATR"])
        if close <= 0 or atr <= 0:
            return None, "Invalid price or ATR."
        vol_ratio = float(latest["VolumeRatio"]) if pd.notna(latest["VolumeRatio"]) else 0.0
        rsi = float(latest["RSI"])
        ema20, ema50 = float(latest["EMA20"]), float(latest["EMA50"])
        prev_high = float(latest["High20Prev"])
        support = float(latest["Support20"]) if pd.notna(latest["Support20"]) else float(df["Low"].tail(20).min())
        resistance = float(latest["Resistance20"]) if pd.notna(latest["Resistance20"]) else prev_high
        stop = min(close - 1.5 * atr, support - 0.15 * atr)
        if stop <= 0 or stop >= close:
            stop = close - 1.5 * atr
        risk_per_share = close - stop
        target1, target2 = close + 2 * risk_per_share, close + 3 * risk_per_share
        rr1 = (target1 - close) / risk_per_share if risk_per_share else 0

        score_parts = {}
        score_parts["Trend"] = (2.0 if close > ema20 > ema50 else 1.0 if close > ema20 else 0.0, 2.0)
        score_parts["RSI"] = (1.0 if 52 <= rsi <= 72 else 0.0, 1.0)
        score_parts["Volume"] = (1.5 if vol_ratio >= 1.4 else 0.75 if vol_ratio >= 1.1 else 0.0, 1.5)
        score_parts["20-bar breakout"] = (2.0 if close > prev_high else 0.0, 2.0)
        score_parts["MACD"] = (1.0 if latest["MACD_Hist"] > 0 and latest["MACD_Hist"] > df["MACD_Hist"].iloc[-2] else 0.0, 1.0)
        score_parts["Supertrend"] = (0.75 if latest["Supertrend_Dir"] == 1 else 0.0, 0.75)
        score_parts["ADX"] = (0.75 if latest["ADX"] >= 20 and latest["PlusDI"] > latest["MinusDI"] else 0.0, 0.75)
        score_parts["VWAP"] = (0.5 if close > latest["VWAP"] else 0.0, 0.5)
        score_parts["Risk/reward"] = (1.5 if rr1 >= 2 else 0.0, 1.5)
        score = round(sum(v[0] for v in score_parts.values()), 1)
        max_score = sum(v[1] for v in score_parts.values())
        # Normalize to 10 points.
        score = round(score / max_score * 10, 1) if max_score else 0
        bullish_alignment = close > ema20 > ema50
        volume_confirmed = vol_ratio >= 1.3
        breakout = close > prev_high
        if score >= 8 and bullish_alignment and volume_confirmed and breakout and market_filter == "BULLISH" and rr1 >= 2:
            signal = "BUY SETUP"
        elif score >= 5:
            signal = "WATCH"
        else:
            signal = "AVOID"

        # Multi-timeframe: intraday setup must also agree with daily trend.
        daily_confirmation = "N/A"
        if mode == "Intraday":
            try:
                daily = get_history(ticker, "6mo", "1d")
                if len(daily) >= 55:
                    daily = add_indicators(daily)
                    d = daily.iloc[-1]
                    daily_confirmation = "BULLISH" if d["Close"] > d["EMA20"] > d["EMA50"] else "NOT BULLISH"
                else:
                    daily_confirmation = "UNAVAILABLE"
            except Exception:
                daily_confirmation = "UNAVAILABLE"
            if daily_confirmation != "BULLISH" and signal == "BUY SETUP":
                signal = "WATCH"

        reasons = {
            "Trend": f"{score_parts['Trend'][0]:g}/2; EMA20/50 trend check",
            "RSI": f"RSI {rsi:.1f}",
            "Volume": f"{vol_ratio:.2f}x previous 20-candle average",
            "Breakout": "Above prior 20-candle high" if breakout else "No confirmed breakout",
            "MACD": "Positive and strengthening" if score_parts["MACD"][0] else "Not bullish",
            "Supertrend": "Bullish" if latest["Supertrend_Dir"] == 1 else "Bearish/neutral",
            "ADX": f"ADX {latest['ADX']:.1f}; +DI {latest['PlusDI']:.1f}; -DI {latest['MinusDI']:.1f}",
            "VWAP": "Price above VWAP" if close > latest["VWAP"] else "Price at/below VWAP",
            "Risk/reward": "Target 1 set at 1:2" if rr1 >= 2 else "Risk/reward calculation unavailable",
        }
        return {
            "Symbol": symbol.upper(), "Ticker": ticker, "Price": round(close, 2),
            "RSI": round(rsi, 2), "EMA20": round(ema20, 2), "EMA50": round(ema50, 2),
            "Volume": int(latest["Volume"]), "Volume Ratio": round(vol_ratio, 2),
            "MACD": round(float(latest["MACD"]), 4), "ADX": round(float(latest["ADX"]), 2),
            "VWAP": round(float(latest["VWAP"]), 2) if pd.notna(latest["VWAP"]) else np.nan,
            "Supertrend": round(float(latest["Supertrend"]), 2) if pd.notna(latest["Supertrend"]) else np.nan,
            "Score": score, "Signal": signal, "Entry": round(close, 2),
            "Stop Loss": round(stop, 2), "Target 1": round(target1, 2),
            "Target 2": round(target2, 2), "Support": round(support, 2),
            "Resistance": round(resistance, 2), "Risk Reward": round(rr1, 2),
            "Market Trend": market_filter, "Daily Confirmation": daily_confirmation,
            "Mode": mode, "Breakdown": reasons, "Chart": df,
            "Market Explanation": f"Broad market: {market_filter}; Daily confirmation: {daily_confirmation}",
        }, None
    except Exception as exc:
        return None, f"Analysis failed: {exc}"

# ----------------------------- NEWS --------------------------------
def fetch_news(symbol: str, limit: int = 8):
    clean = symbol.upper().replace(".NS", "").replace(".BO", "")
    url = (
        "https://news.google.com/rss/search?q="
        + quote_plus(f"{clean} share stock India")
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        response.raise_for_status()
        import xml.etree.ElementTree as ET
        root = ET.fromstring(response.content)
        items = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                items.append({"title": title, "link": link, "published": pub})
        return items
    except Exception:
        return []

def news_sentiment(news_items):
    if not news_items:
        return "UNAVAILABLE", 0, "No recent headlines retrieved."
    pos = neg = 0
    for item in news_items:
        words = set(re.findall(r"[a-z]+", item["title"].lower()))
        pos += len(words & POSITIVE_WORDS)
        neg += len(words & NEGATIVE_WORDS)
    score = pos - neg
    label = "POSITIVE" if score > 0 else "NEGATIVE" if score < 0 else "NEUTRAL"
    return label, score, f"Keyword-based headline indicator only (positive hits {pos}, negative hits {neg}); not a trained NLP model."

# ----------------------------- CHART / AI -------------------------
def make_chart_image(result) -> Image.Image:
    """Create an OHLC candlestick image for Gemini (not just a close-price line)."""
    from matplotlib.patches import Rectangle
    import matplotlib.dates as mdates
    df = result["Chart"].tail(80).copy()
    x = mdates.date2num(pd.to_datetime(df.index).to_pydatetime())
    fig, ax = plt.subplots(figsize=(12, 6))
    if len(x) > 1:
        candle_width = max((x[1] - x[0]) * 0.62, 0.0005)
    else:
        candle_width = 0.6
    for xpos, (_, row) in zip(x, df.iterrows()):
        up = float(row["Close"]) >= float(row["Open"])
        color = "#15966b" if up else "#d9485f"
        ax.vlines(xpos, float(row["Low"]), float(row["High"]), color=color, linewidth=1)
        bottom = min(float(row["Open"]), float(row["Close"]))
        height = max(abs(float(row["Close"]) - float(row["Open"])), 0.001)
        ax.add_patch(Rectangle((xpos - candle_width / 2, bottom), candle_width, height,
                               facecolor=color, edgecolor=color, linewidth=.6))
    for col, label, width in [("EMA20", "EMA20", 1.0), ("EMA50", "EMA50", 1.0), ("VWAP", "VWAP", .9)]:
        if col in df:
            ax.plot(x, df[col].values, label=label, linewidth=width)
    ax.set_title(f"{result['Ticker']} | {result['Mode']} | OHLC Candlestick")
    ax.set_ylabel("Price")
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    ax.grid(alpha=.2)
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def gemini_analysis(result, news_items, sentiment):
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        return None, "GEMINI_API_KEY not configured in .env or Streamlit Secrets."
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        chart_img = make_chart_image(result)
        news_text = "\n".join(
            f"- {x['title']} ({x['published']}) {x['link']}" for x in news_items
        ) or "No headlines retrieved."
        prompt = f"""
You are an educational Indian equity technical-analysis assistant.
Write the report in Gujarati. Use only the supplied facts and chart.
Do not invent prices, news, indicators, fundamentals or order-book data.
Do not guarantee returns and do not tell the user to execute a trade.

STOCK: {result['Ticker']}
MODE: {result['Mode']}
LAST PRICE: {result['Price']}
EMA20: {result['EMA20']} | EMA50: {result['EMA50']}
RSI14: {result['RSI']}
MACD: {result['MACD']}
ADX: {result['ADX']}
VWAP: {result['VWAP']}
VOLUME RATIO: {result['Volume Ratio']}
SUPPORT: {result['Support']} | RESISTANCE: {result['Resistance']}
ENTRY REFERENCE: {result['Entry']}
STOP LOSS: {result['Stop Loss']}
TARGET 1 (1:2): {result['Target 1']}
TARGET 2 (1:3): {result['Target 2']}
RULE-BASED SCORE: {result['Score']}/10
RULE-BASED SIGNAL: {result['Signal']}
BROAD MARKET: {result['Market Trend']}
DAILY CONFIRMATION: {result['Daily Confirmation']}
HEADLINE SENTIMENT LABEL: {sentiment}

HEADLINES:
{news_text}

Prepare:
1. Executive summary and chart/price-action reading.
2. EMA, RSI, MACD, VWAP, Supertrend and ADX interpretation.
3. Breakout strength / false-breakout risks.
4. Support and resistance, clearly stating these are calculated reference levels.
5. News sentiment; distinguish actual headline facts from keyword sentiment.
6. Entry, stop-loss, Target 1 and Target 2 using the supplied levels only.
7. Risk/reward and position-sizing caution.
8. Bullish factors, bearish factors and final cautious view.
9. Beginner-friendly explanation.
If chart levels conflict with supplied calculated levels, explain the conflict; do not silently replace prices.
"""
        response = client.models.generate_content(
            model=get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=[chart_img, prompt],
        )
        return response.text or "Gemini returned an empty response.", None
    except Exception as exc:
        return None, f"Gemini request failed: {exc}"

# ----------------------------- TELEGRAM ---------------------------
def send_telegram(text: str, image: Image.Image | None = None):
    token = get_secret("TELEGRAM_BOT_TOKEN")
    chat_id = get_secret("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False, "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env or Streamlit Secrets."
    api = f"https://api.telegram.org/bot{token}/"
    try:
        if image is not None:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            buf.seek(0)
            response = requests.post(
                api + "sendPhoto",
                data={"chat_id": chat_id, "caption": text[:1000]},
                files={"photo": ("chart.png", buf, "image/png")},
                timeout=25,
            )
        else:
            response = requests.post(
                api + "sendMessage",
                data={"chat_id": chat_id, "text": text[:4000]},
                timeout=20,
            )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            return False, str(payload)
        return True, "Telegram alert sent."
    except Exception as exc:
        return False, f"Telegram error: {exc}"

# ----------------------------- BACKTEST ---------------------------
def backtest_symbol(symbol, exchange, period="1y"):
    ticker = symbol.upper().replace(".NS", "").replace(".BO", "") + (".NS" if exchange == "NSE" else ".BO")
    raw = get_history(ticker, period, "1d")
    if raw.empty or len(raw) < 100:
        return None, "Insufficient daily history for backtest."
    df = add_indicators(raw).dropna(subset=["EMA20", "EMA50", "RSI", "ATR", "AvgVolume20Prev", "High20Prev"]).copy()
    trades = []
    # Signal at close t; enter at next session open to avoid same-close look-ahead.
    for i in range(60, len(df) - 1):
        row = df.iloc[i]
        signal = (
            row["Close"] > row["EMA20"] > row["EMA50"]
            and row["Close"] > row["High20Prev"]
            and row["VolumeRatio"] >= 1.3
            and 52 <= row["RSI"] <= 72
            and row["MACD_Hist"] > 0
        )
        if not signal:
            continue
        entry = float(df.iloc[i + 1]["Open"])
        atr = float(row["ATR"])
        stop = entry - 1.5 * atr
        target = entry + 2 * (entry - stop)
        exit_price, exit_date, reason = None, None, "End of test window"
        # 10-session maximum holding period; if both stop/target in same bar, conservative stop-first.
        for j in range(i + 1, min(i + 11, len(df))):
            bar = df.iloc[j]
            if float(bar["Low"]) <= stop:
                exit_price, exit_date, reason = stop, df.index[j], "Stop loss"
                break
            if float(bar["High"]) >= target:
                exit_price, exit_date, reason = target, df.index[j], "Target 1 (2R)"
                break
        if exit_price is None:
            j = min(i + 10, len(df) - 1)
            exit_price, exit_date = float(df.iloc[j]["Close"]), df.index[j]
        pnl_pct = (exit_price / entry - 1) * 100
        trades.append({
            "Entry date": df.index[i + 1], "Exit date": exit_date,
            "Entry": round(entry, 2), "Exit": round(exit_price, 2),
            "P/L %": round(pnl_pct, 2), "Exit reason": reason,
        })
    if not trades:
        return pd.DataFrame(), "No trades generated by the test rules."
    out = pd.DataFrame(trades)
    out["Win"] = out["P/L %"] > 0
    return out, None

# ----------------------------- RENDER HELPERS ---------------------
def money(value):
    return f"₹{value:,.2f}"

def render_chart(result, key):
    df = result["Chart"].tail(160)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
        close=df["Close"], name="Price"
    ))
    for col, name in [("EMA20", "EMA 20"), ("EMA50", "EMA 50"), ("VWAP", "VWAP"),
                      ("Supertrend", "Supertrend"), ("BB_Upper", "Bollinger Upper"),
                      ("BB_Lower", "Bollinger Lower")]:
        if col in df:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, mode="lines"))
    fig.add_hline(y=result["Support"], line_dash="dot", annotation_text="Support")
    fig.add_hline(y=result["Resistance"], line_dash="dot", annotation_text="Resistance")
    fig.update_layout(
        title=f"{result['Ticker']} · {result['Mode']}",
        template="plotly_white", height=520, xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, use_container_width=True, key=key)
    cols = [c for c in [
        "Open", "High", "Low", "Close", "Volume", "EMA20", "EMA50", "RSI",
        "MACD", "MACD_Signal", "ADX", "VWAP", "Supertrend", "ATR",
        "BB_Upper", "BB_Lower", "Fib_382", "Fib_500", "Fib_618",
    ] if c in df.columns]
    with st.expander("View indicator values"):
        st.dataframe(df[cols].tail(100).round(3), use_container_width=True, height=420)

def render_result(result, prefix):
    c = st.columns(5)
    c[0].metric("Last price", money(result["Price"]))
    c[1].metric("RSI (14)", f"{result['RSI']:.1f}")
    c[2].metric("Technical score", f"{result['Score']:.1f}/10")
    c[3].metric("Signal", result["Signal"])
    c[4].metric("Risk / reward", f"1:{result['Risk Reward']:.2f}")
    t = st.columns(4)
    t[0].metric("Entry reference", money(result["Entry"]))
    t[1].metric("Stop loss", money(result["Stop Loss"]))
    t[2].metric("Target 1 · 1:2", money(result["Target 1"]))
    t[3].metric("Target 2 · 1:3", money(result["Target 2"]))
    st.caption(
        f"Market: {result['Market Trend']} · Daily confirmation: {result['Daily Confirmation']} · "
        f"Support: {money(result['Support'])} · Resistance: {money(result['Resistance'])}"
    )
    st.markdown("**Score / indicator checks**")
    st.write(" · ".join(f"**{k}:** {v}" for k, v in result["Breakdown"].items()))
    render_chart(result, prefix)

# ----------------------------- SIDEBAR ----------------------------
st.sidebar.header("Market settings")
exchange = st.sidebar.selectbox("Exchange", ["NSE", "BSE"])
mode = st.sidebar.radio("Trading mode", ["Swing", "Intraday"], horizontal=True)
period, interval = ("1y", "1d") if mode == "Swing" else ("1mo", "15m")
universe = st.sidebar.selectbox("Stock universe", ["Nifty 50", "Nifty 100", "Nifty 200", "Nifty 500", "My Watchlist"])
watchlists = load_watchlists()
if "My Watchlist" not in watchlists:
    watchlists["My Watchlist"] = []
watchlist_name = st.sidebar.selectbox("Watchlist name", list(watchlists.keys()))
with st.sidebar.expander("Manage watchlists"):
    new_name = st.text_input("Create watchlist")
    if st.button("Add watchlist"):
        if new_name.strip() and new_name.strip() not in watchlists:
            watchlists[new_name.strip()] = []
            save_watchlists(watchlists)
            st.rerun()
    watch_text = st.text_area("Symbols (one per line)", "\n".join(watchlists.get(watchlist_name, [])))
    if st.button("Save watchlist symbols"):
        watchlists[watchlist_name] = list(dict.fromkeys(
            x.strip().upper().replace(".NS", "").replace(".BO", "")
            for x in watch_text.replace(",", "\n").splitlines() if x.strip()
        ))
        save_watchlists(watchlists)
        st.success("Watchlist saved.")
try:
    if universe == "My Watchlist":
        symbols = watchlists.get(watchlist_name, [])
    else:
        symbols = fetch_index_symbols(universe)
    universe_note = f"{len(symbols)} symbols loaded."
except Exception as exc:
    symbols = FALLBACK_NIFTY50 if universe == "Nifty 50" else []
    universe_note = f"Index constituent download failed: {exc}"
    if symbols:
        universe_note += " Using limited fallback Nifty 50 list."
st.sidebar.caption(universe_note)
st.sidebar.caption("Yahoo Finance data can be delayed, incomplete or rate-limited.")
auto_telegram = st.sidebar.checkbox("Send Telegram alert for BUY SETUP results", value=False)
scan_clicked = st.sidebar.button("▶ Run scanner", type="primary", disabled=not symbols, use_container_width=True)

# ----------------------------- APP HEADER ------------------------
st.markdown("""
<div class="hero">
 <div class="hero-kicker">Market research · Technical analysis · Risk planning</div>
 <div class="hero-title">MarketPilot V2 / AI Trading Analyzer</div>
 <div class="hero-sub">NSE + BSE scanner · multi-indicator analysis · news · Gemini chart reading · alerts · backtesting</div>
</div>
""", unsafe_allow_html=True)
st.warning(
    "આ ટૂલ શૈક્ષણિક વિશ્લેષણ અને સંભવિત સેટઅપ માટે છે. Yahoo Finance ડેટા exchange-live feed નથી. "
    "આ એપ કોઈ broker order place કરતી નથી. AI score નફાની probability નથી."
)

tab_scan, tab_single, tab_risk, tab_backtest, tab_journal, tab_guide = st.tabs([
    "📊 Market Scanner", "🔎 Single Stock + AI", "🧮 Risk Calculator",
    "🧪 Backtesting", "📒 Trading Journal", "ℹ️ Guide & Setup",
])

# ----------------------------- SCANNER ----------------------------
if "scan_results" not in st.session_state:
    st.session_state.scan_results = []
if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []

with tab_scan:
    st.subheader("Bulk breakout and momentum scanner")
    st.caption(f"{exchange} · {universe} · {mode} · {universe_note}")
    if scan_clicked:
        st.session_state.scan_results = []
        st.session_state.scan_errors = []
        broad, broad_reason = market_trend(exchange, mode)
        st.session_state.market_filter = broad
        progress = st.progress(0.0, text="Starting scan…")
        for i, symbol in enumerate(symbols):
            progress.progress((i + 1) / len(symbols), text=f"Scanning {symbol} ({i+1}/{len(symbols)})")
            result, error = analyze_stock(symbol, exchange, period, interval, mode, broad)
            if result:
                st.session_state.scan_results.append(result)
            else:
                st.session_state.scan_errors.append((symbol, error))
        progress.empty()
        st.success(f"Scan complete: {len(st.session_state.scan_results)} analyzed; {len(st.session_state.scan_errors)} skipped. Market filter: {broad}. {broad_reason}")
        if auto_telegram:
            buy_results = [r for r in st.session_state.scan_results if r["Signal"] == "BUY SETUP"]
            if buy_results:
                lines = ["MarketPilot BUY SETUP scan alerts (rule-based; verify before acting):"]
                for r in buy_results[:20]:
                    lines.append(
                        f"{r['Ticker']} | Score {r['Score']}/10 | Entry {r['Entry']} | "
                        f"SL {r['Stop Loss']} | T1 {r['Target 1']} | T2 {r['Target 2']}"
                    )
                ok, note = send_telegram("\n".join(lines))
                st.success(note) if ok else st.warning(note)
            else:
                st.info("No BUY SETUP results; no Telegram alert sent.")
    results = st.session_state.scan_results
    if results:
        table = pd.DataFrame([{k: v for k, v in r.items() if k not in {"Chart", "Breakdown"}} for r in results])
        f1, f2 = st.columns(2)
        signals = f1.multiselect("Signal filter", ["BUY SETUP", "WATCH", "AVOID"], default=["BUY SETUP", "WATCH", "AVOID"])
        minimum = f2.slider("Minimum score", 0.0, 10.0, 0.0, 0.5)
        shown = table[table["Signal"].isin(signals) & (table["Score"] >= minimum)].sort_values("Score", ascending=False)
        a,b,c,d = st.columns(4)
        a.metric("Analyzed", len(table))
        b.metric("BUY SETUP", int((table["Signal"] == "BUY SETUP").sum()))
        c.metric("WATCH", int((table["Signal"] == "WATCH").sum()))
        d.metric("Average score", f"{table['Score'].mean():.1f}/10")
        display = ["Symbol", "Price", "Score", "Signal", "RSI", "Volume Ratio", "Entry", "Stop Loss", "Target 1", "Target 2", "Risk Reward", "Daily Confirmation"]
        st.dataframe(shown[display], use_container_width=True, hide_index=True)
        st.download_button(
            "Download scan results CSV",
            shown.to_csv(index=False).encode("utf-8"),
            file_name=f"{exchange}_{universe.replace(' ','_')}_{mode.lower()}_scan.csv",
            mime="text/csv",
        )
        result_map = {r["Symbol"]: r for r in results}
        for _, row in shown.iterrows():
            r = result_map[row["Symbol"]]
            with st.expander(f"{r['Symbol']} · {r['Signal']} · {r['Score']}/10 · {money(r['Price'])}"):
                render_result(r, f"scan_{r['Symbol']}")
                with st.expander("Gemini chart + news analysis"):
                    if st.button("Generate AI report", key=f"scan_ai_{r['Symbol']}"):
                        news_for_stock = fetch_news(r["Symbol"])
                        sentiment_for_stock, _, _ = news_sentiment(news_for_stock)
                        with st.spinner(f"Gemini is analyzing {r['Symbol']}…"):
                            report, report_error = gemini_analysis(r, news_for_stock, sentiment_for_stock)
                        if report:
                            st.session_state[f"scan_ai_report_{r['Symbol']}"] = report
                        else:
                            st.error(report_error)
                    saved_report = st.session_state.get(f"scan_ai_report_{r['Symbol']}")
                    if saved_report:
                        st.markdown(saved_report)
    else:
        st.info("Select exchange and universe in the sidebar, then run the scanner.")
    if st.session_state.scan_errors:
        with st.expander(f"Skipped symbols ({len(st.session_state.scan_errors)})"):
            st.dataframe(pd.DataFrame(st.session_state.scan_errors, columns=["Symbol", "Reason"]), use_container_width=True, hide_index=True)

# ----------------------------- SINGLE STOCK -----------------------
with tab_single:
    st.subheader("Single-stock technical and AI analysis")
    col1, col2 = st.columns([2, 1])
    single_symbol = col1.text_input("Symbol without .NS / .BO", "RELIANCE", key="deep_symbol").strip().upper()
    ai_enabled = col2.checkbox("Generate Gemini report after analysis", value=False)
    if st.button("Analyze selected stock", type="primary", key="analyze_single") and single_symbol:
        broad, _ = market_trend(exchange, mode)
        with st.spinner(f"Loading {single_symbol}…"):
            one, err = analyze_stock(single_symbol, exchange, period, interval, mode, broad)
        if one:
            st.session_state.single_result = one
            st.session_state.single_news = fetch_news(single_symbol)
            st.session_state.single_ai = None
        else:
            st.session_state.single_result = None
            st.error(err)
    one = st.session_state.get("single_result")
    if one:
        render_result(one, "single")
        news = st.session_state.get("single_news", [])
        sentiment, sent_score, sent_note = news_sentiment(news)
        st.markdown("### Recent news and headline sentiment")
        st.write(f"**Sentiment:** {sentiment} · Score {sent_score}. {sent_note}")
        if news:
            for item in news:
                st.markdown(f"- [{item['title']}]({item['link']})  \n  <small>{item['published']}</small>", unsafe_allow_html=True)
        else:
            st.info("No news headlines were retrieved.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Generate Gemini chart + news analysis", type="primary"):
                with st.spinner("Sending indicator chart and news to Gemini…"):
                    report, err = gemini_analysis(one, news, sentiment)
                if report:
                    st.session_state.single_ai = report
                else:
                    st.error(err)
        with c2:
            if st.button("Send Telegram alert"):
                image = make_chart_image(one)
                msg = (
                    f"{one['Ticker']} · {one['Mode']}\nSignal: {one['Signal']} · Score: {one['Score']}/10\n"
                    f"Entry: {one['Entry']} | SL: {one['Stop Loss']}\n"
                    f"T1: {one['Target 1']} | T2: {one['Target 2']}\n"
                    f"News sentiment: {sentiment}"
                )
                ok, note = send_telegram(msg, image)
                st.success(note) if ok else st.error(note)
        if st.session_state.get("single_ai"):
            st.markdown("### Gemini AI report")
            st.markdown(st.session_state.single_ai)

# ----------------------------- RISK CALCULATOR --------------------
with tab_risk:
    st.subheader("Position sizing with both risk and capital constraints")
    st.caption("Long cash-equity example only. Brokerage, taxes, slippage and liquidity impact are excluded.")
    a,b,c = st.columns(3)
    capital = a.number_input("Available trading capital (₹)", min_value=1000.0, value=100000.0, step=5000.0)
    risk_pct = b.number_input("Maximum capital risk per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    entry = c.number_input("Entry price (₹)", min_value=0.05, value=500.0, step=1.0)
    d,e = st.columns(2)
    stop = d.number_input("Stop-loss price (₹)", min_value=0.01, value=485.0, step=1.0)
    rr = e.selectbox("Reward / risk target", [2.0, 2.5, 3.0], index=0)
    if st.button("Calculate quantity", type="primary"):
        if stop >= entry:
            st.error("For a long position, stop-loss must be below entry.")
        else:
            risk_budget = capital * risk_pct / 100
            risk_per_share = entry - stop
            qty_by_risk = int(risk_budget // risk_per_share)
            qty_by_capital = int(capital // entry)
            qty = min(qty_by_risk, qty_by_capital)
            if qty <= 0:
                st.error("Capital is insufficient for even one share at this entry price.")
            else:
                investment = qty * entry
                planned_loss = qty * risk_per_share
                target = entry + rr * risk_per_share
                x1,x2,x3,x4 = st.columns(4)
                x1.metric("Quantity", f"{qty:,}")
                x2.metric("Investment", money(investment))
                x3.metric("Planned max loss", money(planned_loss))
                x4.metric("Target price", money(target))
                st.caption(
                    f"Risk budget: {money(risk_budget)} · Risk-limited quantity: {qty_by_risk:,} · "
                    f"Capital-limited quantity: {qty_by_capital:,} · Remaining capital: {money(capital-investment)}"
                )

# ----------------------------- BACKTEST ---------------------------
with tab_backtest:
    st.subheader("Historical strategy backtest")
    st.warning("Backtest uses daily Yahoo Finance OHLCV, enters at next session open, assumes stop is hit first if target and stop occur in the same candle, and excludes brokerage/taxes/slippage. Past performance does not predict future results.")
    bt_symbol = st.text_input("Stock symbol for backtest (without suffix)", "RELIANCE", key="bt_symbol").strip().upper()
    bt_period = st.selectbox("History period", ["6mo", "1y", "2y", "5y"], index=1)
    if st.button("Run backtest", type="primary"):
        with st.spinner("Testing historical signals…"):
            bt, err = backtest_symbol(bt_symbol, exchange, bt_period)
        if bt is None:
            st.error(err)
        elif bt.empty:
            st.info(err or "No trades.")
        else:
            wins = int(bt["Win"].sum())
            win_rate = wins / len(bt) * 100
            gross_return = (1 + bt["P/L %"] / 100).prod() - 1
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Trades", len(bt))
            c2.metric("Win rate", f"{win_rate:.1f}%")
            c3.metric("Compound return", f"{gross_return*100:.2f}%")
            c4.metric("Average trade", f"{bt['P/L %'].mean():.2f}%")
            st.dataframe(bt.drop(columns=["Win"]), use_container_width=True, hide_index=True)
            st.download_button("Download backtest CSV", bt.drop(columns=["Win"]).to_csv(index=False).encode("utf-8"), file_name=f"{bt_symbol}_backtest.csv", mime="text/csv")

# ----------------------------- TRADING JOURNAL --------------------
with tab_journal:
    st.subheader("Trading journal")
    st.caption("Manual record keeping only; no broker orders are placed.")
    with st.form("journal_form"):
        j1,j2,j3 = st.columns(3)
        jdate = j1.date_input("Trade date", value=datetime.now().date())
        jsymbol = j2.text_input("Symbol", "RELIANCE").upper()
        jside = j3.selectbox("Side", ["BUY", "SELL"])
        j4,j5,j6 = st.columns(3)
        jentry = j4.number_input("Entry", min_value=0.0, value=0.0)
        jexit = j5.number_input("Exit", min_value=0.0, value=0.0)
        jqty = j6.number_input("Quantity", min_value=0, value=0, step=1)
        jnote = st.text_input("Notes")
        save_trade = st.form_submit_button("Save journal entry")
    if save_trade:
        if jentry <= 0 or jexit <= 0 or jqty <= 0 or not jsymbol.strip():
            st.error("Enter valid symbol, entry, exit and quantity.")
        else:
            pnl = (jexit - jentry) * jqty * (1 if jside == "BUY" else -1)
            row = pd.DataFrame([{
                "Date": jdate.isoformat(), "Symbol": jsymbol, "Side": jside,
                "Entry": jentry, "Exit": jexit, "Quantity": jqty, "P/L": round(pnl, 2), "Notes": jnote,
            }])
            if JOURNAL_FILE.exists():
                old = pd.read_csv(JOURNAL_FILE)
                row = pd.concat([old, row], ignore_index=True)
            row.to_csv(JOURNAL_FILE, index=False)
            st.success(f"Journal entry saved. Approximate P/L: {money(pnl)}")
    if JOURNAL_FILE.exists():
        journal = pd.read_csv(JOURNAL_FILE)
        st.dataframe(journal, use_container_width=True, hide_index=True)
        st.metric("Recorded net P/L (before costs)", money(float(journal["P/L"].sum())))
        st.download_button("Download journal CSV", journal.to_csv(index=False).encode("utf-8"), file_name="trading_journal.csv", mime="text/csv")

# ----------------------------- GUIDE ------------------------------
with tab_guide:
    st.subheader("Feature coverage and operating notes")
    st.markdown("""
**Implemented in this version**
- NSE Nifty 50/100/200/500 constituent scanner and user watchlists.
- NSE/BSE ticker selection through Yahoo Finance symbols (`.NS` / `.BO`).
- Swing daily and Intraday 15-minute analysis.
- EMA 20/50/200, RSI 14, MACD, ATR, previous-20-candle volume comparison and breakout.
- VWAP, Supertrend, ADX, Bollinger Bands, rolling support/resistance and Fibonacci reference levels.
- Rule-based technical score, broad-market filter and daily trend confirmation for intraday signals.
- Entry reference, ATR/support-based stop, Target 1 at 1:2 and Target 2 at 1:3.
- Google News RSS headlines and a transparent keyword-based sentiment indicator.
- Optional Gemini chart-image + headline + indicator analysis.
- Telegram alert with chart image.
- Risk calculator constrained by both risk budget and available capital.
- Historical daily backtest and downloadable results.
- Manual trading journal and CSV export.

**Not implemented / external integration required**
- Zerodha Kite Connect live feed, account holdings, order placement or portfolio sync.
- WhatsApp alerts (Telegram is implemented).
- Fully trained NLP news sentiment; current sentiment is a simple keyword count and may misclassify context.
- Institutional-grade backtest with survivorship-bias-free constituents, corporate-action validation, slippage, brokerage, taxes, partial fills and walk-forward testing.
- Fully reliable exchange-live intraday feed. Yahoo intraday data is not guaranteed real time.
- Auto-trading / auto-execution. This app deliberately does not place orders.

**Important calculation notes**
- VWAP is session-reset for intraday bars. For daily bars it is a typical-price/volume cumulative proxy, not exchange tick VWAP.
- Support/resistance and Fibonacci levels are mechanical lookback references, not guaranteed price barriers.
- Backtest is a simple educational simulation, not a validated strategy.
- Scores are normalized rule-based points, not probabilities of profit.
""")
    st.markdown("### API configuration")
    st.code(
        "GEMINI_API_KEY=your_google_ai_studio_key\n"
        "GEMINI_MODEL=gemini-2.5-flash\n"
        "TELEGRAM_BOT_TOKEN=your_telegram_bot_token\n"
        "TELEGRAM_CHAT_ID=your_telegram_chat_id",
        language="bash",
    )
    st.markdown("### Install dependencies")
    st.code(
        "pip install streamlit yfinance pandas numpy plotly requests python-dotenv "
        "google-genai matplotlib pillow",
        language="bash",
    )
    st.markdown("### Run")
    st.code("streamlit run app.py", language="bash")

st.divider()
st.caption(f"MarketPilot V2 · NSE + BSE · Generated {datetime.now().strftime('%d %b %Y %H:%M')} · No broker execution")
