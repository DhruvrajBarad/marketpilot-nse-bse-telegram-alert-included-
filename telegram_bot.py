from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "seen_state.json"
WATCHLIST_FILE = ROOT / "bot_watchlist.txt"
TZ = ZoneInfo(os.getenv("MARKETPILOT_TIMEZONE", "Asia/Kolkata"))
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "Mozilla/5.0 MarketPilotBot/1.0"})

NEWS_QUERIES = {
    "breaking": 'India stock market breaking news OR NSE OR BSE OR SEBI OR RBI',
    "company": 'Nifty 500 India listed company shares earnings order results acquisition',
    "sector": 'India stock market sector news banking IT pharma auto energy metals policy',
    "global": 'global markets Wall Street Federal Reserve China crude oil dollar bond yields',
}
IMPORTANT_TERMS = {
    "block deal", "bulk deal", "fraud", "insolvency", "default", "resigns", "resignation",
    "ceo exits", "ceo resigns", " sebi", "rbi", "ban", "penalty", "investigation",
    "regulatory action", "order win", "major order", "results", "earnings", "guidance",
    "merger", "acquisition", "buyback", "delisting", "downgrade", "rating cut", "crash",
    "surge", "record high", "record low", "rate cut", "rate hike", "geopolitical", "war",
    "sanction", "tariff", "default risk", "profit warning", "plant shutdown", "fire",
}
BREAKING_TERMS = {"breaking", "emergency", "crash", "fraud", "default", "resigns", "resignation",
                  "ban", "penalty", "investigation", "regulatory action", "war", "sanction"}


def load_state():
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("news", {})
            data.setdefault("technical", {})
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"news": {}, "technical": {}}


def save_state(state):
    # Keep state bounded so the Git commit remains small.
    cutoff = (datetime.now(timezone.utc) - timedelta(days=10)).timestamp()
    state["news"] = {k: v for k, v in state.get("news", {}).items()
                     if float(v.get("seen", 0)) >= cutoff}
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def send_telegram(message: str):
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID GitHub Actions secret.")
    # Telegram text messages are limited to 4096 characters.
    for start in range(0, len(message), 3900):
        part = message[start:start + 3900]
        response = HTTP.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                             data={"chat_id": CHAT_ID, "text": part, "disable_web_page_preview": True},
                             timeout=25)
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram API error: {payload}")
        time.sleep(0.4)


def read_watchlist():
    symbols = []
    if WATCHLIST_FILE.exists():
        for line in WATCHLIST_FILE.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip().upper().replace(" ", "")
            if not line:
                continue
            if not line.endswith((".NS", ".BO")):
                line += ".NS"
            symbols.append(line)
    return list(dict.fromkeys(symbols))[:100]


def get_nifty500_tickers():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    try:
        r = HTTP.get(url, timeout=25)
        r.raise_for_status()
        frame = pd.read_csv(pd.io.common.StringIO(r.text))
        col = next((c for c in frame.columns if c.strip().lower() == "symbol"), None)
        if not col:
            raise ValueError("Symbol column not found in Nifty 500 constituent file")
        return [str(x).strip().upper() + ".NS" for x in frame[col].dropna().tolist()
                if str(x).strip() and str(x).strip().lower() != "nan"]
    except Exception as exc:
        print(f"WARNING: Nifty 500 list unavailable: {exc}")
        return []


def parse_pubdate(raw):
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def fetch_rss(query, limit=12):
    url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = HTTP.get(url, timeout=18)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        out = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            published = (item.findtext("pubDate") or "").strip()
            if title and link:
                out.append({"title": title, "link": link, "published": published,
                            "published_dt": parse_pubdate(published)})
        return out
    except Exception as exc:
        print(f"WARNING: RSS query failed ({query[:55]}): {exc}")
        return []


def fetch_news():
    results = []
    for category, query in NEWS_QUERIES.items():
        for item in fetch_rss(query, limit=12):
            item["category"] = category
            results.append(item)
        time.sleep(0.25)
    # Extra focused company queries for the personal watchlist only (cap at 12 symbols).
    for ticker in read_watchlist()[:12]:
        symbol = ticker.rsplit(".", 1)[0]
        for item in fetch_rss(f'"{symbol}" stock India company', limit=4):
            item["category"] = "company"
            results.append(item)
        time.sleep(0.15)
    unique = {}
    for item in results:
        key = item["link"] or item["title"]
        unique[key] = item
    return list(unique.values())


def is_important(title):
    low = " " + title.lower() + " "
    return any(term in low for term in IMPORTANT_TERMS)


def is_breaking(title):
    low = " " + title.lower() + " "
    return any(term in low for term in BREAKING_TERMS)


def gemini_summary(item):
    if not GEMINI_KEY:
        return ""
    try:
        from google import genai
        client = genai.Client(api_key=GEMINI_KEY)
        prompt = (
            "Summarize this Indian-market news headline in Gujarati in 2-3 short sentences. "
            "Do not add facts not present in the headline. Explain possible market relevance as a possibility, "
            "not certainty. Clearly say the full article should be checked. Headline: " + item["title"]
        )
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return (response.text or "").strip()
    except Exception as exc:
        print(f"WARNING: Gemini summary skipped: {exc}")
        return ""


def process_news(state):
    now = datetime.now(timezone.utc)
    fresh = []
    for item in fetch_news():
        # Ignore stale RSS items; allow 30h to tolerate feed publication/time-zone quirks.
        if item["published_dt"] < now - timedelta(hours=30):
            continue
        key = hashlib.sha256((item["link"] or item["title"]).encode("utf-8")).hexdigest()
        if key in state["news"]:
            continue
        important = is_important(item["title"])
        breaking = is_breaking(item["title"])
        item["important"] = important
        item["breaking"] = breaking
        # Breaking headlines are sent under breaking; other categories remain selected.
        item["_dedupe_key"] = key
        fresh.append(item)
    if not fresh:
        print("No new headlines.")
        return
    # Avoid an oversized flood: prioritize breaking and important items, then newest.
    fresh.sort(key=lambda x: (x["breaking"], x["important"], x["published_dt"]), reverse=True)
    selected = fresh[:14]
    for item in selected:
        state["news"][item["_dedupe_key"]] = {"seen": now.timestamp(), "title": item["title"][:180]}
    lines = ["📡 MARKETPILOT · MARKET NEWS UPDATE", f"Time: {datetime.now(TZ):%d %b %Y, %I:%M %p IST}", ""]
    summaries_left = 4
    for item in selected:
        category = "BREAKING" if item["breaking"] else item["category"].upper()
        lines.append(f"[{category}] {item['title']}")
        lines.append(f"Published: {item['published'] or 'time not supplied'}")
        lines.append(item["link"])
        if item["important"] and summaries_left > 0 and GEMINI_KEY:
            summary = gemini_summary(item)
            if summary:
                lines.append("Gemini context: " + summary)
            summaries_left -= 1
        lines.append("")
    lines.append("Note: News-feed headlines are preliminary. Verify important events using official NSE/BSE/company disclosures.")
    send_telegram("\n".join(lines))
    print(f"Sent {len(selected)} news headlines.")


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    value = 100 - 100 / (1 + rs)
    return value.mask((loss == 0) & (gain > 0), 100).mask((gain == 0) & (loss > 0), 0)


def get_field(frame, ticker):
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            vals = frame.columns.get_level_values(level)
            if ticker in vals:
                sub = frame.xs(ticker, axis=1, level=level, drop_level=True)
                if isinstance(sub.columns, pd.MultiIndex):
                    sub.columns = sub.columns.get_level_values(0)
                return sub
        return pd.DataFrame()
    return frame.copy() if len(frame.columns) else pd.DataFrame()


def evaluate_technical(df):
    if df.empty:
        return None
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 55:
        return None
    close, high, volume = df["Close"], df["High"], df["Volume"].fillna(0)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    r = rsi(close)
    avgvol = volume.shift(1).rolling(20).mean()
    vol_ratio = volume / avgvol.replace(0, np.nan)
    prior_high = high.shift(1).rolling(20).max()
    z = df.iloc[-1]
    vals = [ema20.iloc[-1], ema50.iloc[-1], r.iloc[-1], vol_ratio.iloc[-1], prior_high.iloc[-1]]
    if any(pd.isna(x) for x in vals):
        return None
    price = float(z["Close"])
    bullish = price > float(ema20.iloc[-1]) > float(ema50.iloc[-1])
    breakout = price > float(prior_high.iloc[-1])
    vol_ok = float(vol_ratio.iloc[-1]) >= 1.3
    rsi_ok = 52 <= float(r.iloc[-1]) <= 75
    score = (2 if bullish else 0) + (2 if breakout else 0) + (1.5 if vol_ok else 0) + (1 if rsi_ok else 0)
    if bullish and breakout and vol_ok and rsi_ok and score >= 6:
        return {"price": price, "rsi": float(r.iloc[-1]), "volume_ratio": float(vol_ratio.iloc[-1]),
                "score": score, "bar_time": str(df.index[-1])}
    return None


def process_technical(state):
    now_local = datetime.now(TZ)
    # Avoid scanning intraday candles outside the NSE cash-market session.
    if now_local.weekday() >= 5 or not (now_local.replace(hour=9, minute=15).time() <= now_local.time() <= now_local.replace(hour=15, minute=30).time()):
        print("Outside NSE market hours; technical scan skipped.")
        return
    tickers = list(dict.fromkeys(get_nifty500_tickers() + read_watchlist()))
    if not tickers:
        print("No symbols available for technical scan.")
        return
    alerts = []
    # Batch requests reduce request count versus one HTTP call per stock.
    for start in range(0, len(tickers), 40):
        batch = tickers[start:start + 40]
        try:
            data = yf.download(batch, period="5d", interval="15m", group_by="ticker",
                               auto_adjust=False, progress=False, threads=True, timeout=35)
        except Exception as exc:
            print(f"WARNING: price batch failed: {exc}")
            continue
        for ticker in batch:
            try:
                frame = get_field(data, ticker)
                if frame.empty:
                    continue
                result = evaluate_technical(frame)
                if result:
                    previous = state["technical"].get(ticker, {})
                    # Alert once on transition into a qualifying setup; allow re-alert after setup resets.
                    if not previous.get("active", False):
                        alerts.append((ticker, result))
                    state["technical"][ticker] = {"active": True, "bar_time": result["bar_time"]}
                else:
                    state["technical"][ticker] = {"active": False, "bar_time": ""}
            except Exception as exc:
                print(f"WARNING: {ticker} technical evaluation skipped: {exc}")
        time.sleep(0.5)
    if alerts:
        alerts.sort(key=lambda x: x[1]["score"], reverse=True)
        lines = ["📈 MARKETPILOT · NEW TECHNICAL SETUPS", f"{datetime.now(TZ):%d %b %Y, %I:%M %p IST}",
                 "Rule-based 15-minute candle scan; verify price and liquidity before acting.", ""]
        for ticker, x in alerts[:25]:
            lines.append(f"{ticker} | Price {x['price']:.2f} | Score {x['score']:.1f}/6.5 | RSI {x['rsi']:.1f} | Volume {x['volume_ratio']:.2f}x")
        lines.append("Technical filters: EMA20 > EMA50, prior 20-bar breakout, volume expansion and RSI confirmation.")
        send_telegram("\n".join(lines))
        print(f"Sent {len(alerts)} technical setup alerts.")
    else:
        print("No new technical setups.")


def main():
    if not TOKEN or not CHAT_ID:
        raise SystemExit("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID. Add them as GitHub Actions secrets.")
    state = load_state()
    # News still runs on each scheduled execution; technical checks only during market hours.
    process_news(state)
    process_technical(state)
    save_state(state)


if __name__ == "__main__":
    main()
