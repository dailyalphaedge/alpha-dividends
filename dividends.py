"""
Alpha Dividends data builder
- Reads tickers.csv (ticker,name,dow)
- Pulls price + dividend history from Yahoo Finance (yfinance)
- Writes docs/dividends.json (the only file the blog pages read)

Safety: if too many tickers fail, the script stops WITHOUT overwriting
the previous good dividends.json.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

TICKER_FILE = "tickers.csv"
OUT_FILE = os.path.join("docs", "dividends.json")
MAX_FAIL_RATIO = 0.30  # stop if more than 30% of tickers fail


def load_tickers(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = (r.get("ticker") or "").strip()
            if not t or t.startswith("#"):
                continue
            rows.append({
                "ticker": t,
                "name": (r.get("name") or t).strip(),
                "dow": (r.get("dow") or "").strip().upper() == "Y",
            })
    return rows


def strip_tz(index):
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    return idx


def build_row(info):
    t = info["ticker"]
    tk = yf.Ticker(t)

    hist = tk.history(period="1y", auto_adjust=False)
    hist = hist.dropna(subset=["Close"])
    if len(hist) < 30:
        raise ValueError("not enough price data")

    close = hist["Close"]
    price = float(close.iloc[-1])
    high52 = float(close.max())
    price_date = strip_tz(hist.index)[-1].strftime("%Y-%m-%d")

    drawdown = (price / high52 - 1) * 100
    ret_1w = (price / float(close.iloc[-6]) - 1) * 100
    ret_1m = (price / float(close.iloc[-22]) - 1) * 100 if len(close) >= 22 else None

    row = {
        "ticker": t,
        "name": info["name"],
        "dow": info["dow"],
        "price": round(price, 2),
        "high52": round(high52, 2),
        "drawdown_pct": round(drawdown, 2),
        "ret_1w": round(ret_1w, 2),
        "ret_1m": round(ret_1m, 2) if ret_1m is not None else None,
        "div_ttm": 0.0,
        "yield_pct": 0.0,
        "last_ex_date": None,
        "last_div": None,
        "payments_ttm": 0,
        "streak": 0,
        "cagr5": None,
        "price_date": price_date,
    }

    divs = tk.dividends
    if divs is not None and len(divs) > 0:
        divs = divs.copy()
        divs.index = strip_tz(divs.index)
        divs = divs[divs > 0]

    if divs is not None and len(divs) > 0:
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=365)
        recent = divs[divs.index > cutoff]
        ttm = float(recent.sum())

        row["div_ttm"] = round(ttm, 4)
        row["yield_pct"] = round(ttm / price * 100, 2) if ttm > 0 else 0.0
        row["last_ex_date"] = divs.index[-1].strftime("%Y-%m-%d")
        row["last_div"] = round(float(divs.iloc[-1]), 4)
        row["payments_ttm"] = int(len(recent))

        # Dividend growth (calendar-year totals, last full year = this year - 1)
        annual = divs.groupby(divs.index.year).sum()
        ly = datetime.now().year - 1

        streak = 0
        y = ly
        while (y in annual.index) and ((y - 1) in annual.index) and annual[y] > annual[y - 1] * 1.0001:
            streak += 1
            y -= 1
        row["streak"] = streak

        if (ly in annual.index) and ((ly - 5) in annual.index) and annual[ly - 5] > 0:
            row["cagr5"] = round(((annual[ly] / annual[ly - 5]) ** (1 / 5) - 1) * 100, 2)

    return row


def main():
    tickers = load_tickers(TICKER_FILE)
    print(f"{len(tickers)} tickers loaded")

    ok, failed = [], []
    for info in tickers:
        t = info["ticker"]
        row = None
        for attempt in (1, 2):
            try:
                row = build_row(info)
                break
            except Exception as e:
                print(f"  {t}: attempt {attempt} failed: {e}")
                time.sleep(2)
        if row:
            ok.append(row)
        else:
            failed.append(t)
        time.sleep(0.4)

    print(f"OK: {len(ok)}  Failed: {len(failed)} {failed}")

    if len(failed) > len(tickers) * MAX_FAIL_RATIO:
        print("Too many failures. Keeping the previous dividends.json.")
        sys.exit(1)

    ok.sort(key=lambda r: r["yield_pct"], reverse=True)

    out = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "price_date": max(r["price_date"] for r in ok),
        "count": len(ok),
        "failed": failed,
        "stocks": ok,
    }

    os.makedirs("docs", exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
