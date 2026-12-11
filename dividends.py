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
from datetime import date, datetime, timedelta, timezone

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


def regular_last(values):
    """Last regular payment of a year (ignores an obvious one-off special dividend)."""
    vals = [float(v) for v in values]
    if len(vals) >= 3:
        prev = sorted(vals[:-1])
        med = prev[len(prev) // 2]
        if med > 0 and vals[-1] > 1.5 * med:
            return vals[-2]
    return vals[-1]


def repair_rates(rate):
    """
    Fix one-year data glitches in Yahoo history: a single year whose rate dips (or spikes)
    and then returns to the old level. A real dividend cut does not bounce back, so it is kept.
    Returns the list of repaired years.
    """
    fixed = []
    for y in sorted(rate):
        if ((y - 1) in rate) and ((y + 1) in rate):
            a = rate[y - 1]
            b = rate[y]
            c = rate[y + 1]
            if a > 0:
                dip = (b < 0.6 * a) and (c >= 0.9 * a)
                spike = (b > 1.6 * a) and (c < 1.2 * a)
                if dip or spike:
                    rate[y] = (a + c) / 2
                    fixed.append(y)
    return fixed


def growth_stats(divs, this_year):
    """
    divs: pandas Series of per-share dividends (index = ex-dates, values > 0)
    Returns (freq, streak, cagr5, capped, first_year, brk, fixed).
    brk = [[year, rate], ...] for the years around the year the streak stopped (diagnostics), or None.
    capped = True when the streak reached the start of Yahoo's history (true streak may be longer).
    Method: for each calendar year, annual rate = last regular payment x payments per year.
    This avoids errors from payment dates drifting across year boundaries.
    """
    ly = this_year - 1
    counts = divs.groupby(divs.index.year).size()
    recent = counts[(counts.index <= ly) & (counts.index > ly - 5)]
    if len(recent) == 0:
        return None, 0, None, False, None, None, []
    med = float(recent.median())
    freq = min([1, 2, 4, 12], key=lambda f: abs(f - med))

    rate = {}
    for year, grp in divs.groupby(divs.index.year):
        rate[year] = regular_last(grp.values) * freq

    fixed = repair_rates(rate)

    streak = 0
    y = ly
    while (y in rate) and ((y - 1) in rate) and rate[y] > rate[y - 1] * 1.0001:
        streak += 1
        y -= 1

    brk = None
    if (y in rate) and ((y - 1) in rate):
        brk = [[yy, round(rate[yy], 4)] for yy in range(y - 2, y + 2) if yy in rate]

    capped = (y in rate) and ((y - 1) not in rate) and streak > 0
    first_year = min(rate) if len(rate) > 0 else None

    cagr5 = None
    if (ly in rate) and ((ly - 5) in rate) and rate[ly - 5] > 0:
        cagr5 = round(((rate[ly] / rate[ly - 5]) ** (1 / 5) - 1) * 100, 2)

    return freq, streak, cagr5, capped, first_year, brk, fixed


def find_next_ex(tk, last_ex, freq):
    """
    Next ex-dividend date.
    1) Yahoo calendar date, if it is in the future  -> status "yahoo"
    2) Otherwise last ex-date + typical interval     -> status "estimate"
    Returns (date_string or None, status or None). Never raises.
    """
    today = datetime.now().date()
    last_d = last_ex.date()

    try:
        cal = tk.calendar
        d = cal.get("Ex-Dividend Date") if isinstance(cal, dict) else None
        if d is not None:
            if hasattr(d, "date"):
                d = d.date()
            if isinstance(d, date) and d >= today and d > last_d:
                return d.strftime("%Y-%m-%d"), "yahoo"
    except Exception:
        pass

    if freq:
        step = timedelta(days=round(365 / freq))
        d = last_d + step
        n = 0
        while d < today and n < 60:
            d += step
            n += 1
        return d.strftime("%Y-%m-%d"), "estimate"

    return None, None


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
        "next_ex_date": None,
        "next_ex_status": None,
        "last_div": None,
        "payments_ttm": 0,
        "freq": None,
        "streak": 0,
        "cagr5": None,
        "streak_capped": False,
        "div_since": None,
        "streak_break": None,
        "data_fix": [],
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

        # Dividend growth (see growth_stats)
        freq, streak, cagr5, capped, first_year, brk, fixed = growth_stats(divs, datetime.now().year)
        row["freq"] = freq
        row["streak"] = streak
        row["cagr5"] = cagr5
        row["streak_capped"] = capped
        row["div_since"] = first_year
        row["streak_break"] = brk
        row["data_fix"] = fixed

        # Next ex-dividend date (Yahoo if available, otherwise estimated)
        row["next_ex_date"], row["next_ex_status"] = find_next_ex(tk, divs.index[-1], freq)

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
    print("next_ex: yahoo =", sum(1 for r in ok if r["next_ex_status"] == "yahoo"),
          " estimate =", sum(1 for r in ok if r["next_ex_status"] == "estimate"))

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
