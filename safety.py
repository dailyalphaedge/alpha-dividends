"""
Alpha Dividends - Safety Analyzer data builder
- Reads tickers.csv (same file as dividends.py)
- Pulls payout ratio, FCF coverage, debt level from Yahoo Finance (yfinance)
- Writes docs/safety.json

Safety: if too many tickers fail, the script stops WITHOUT overwriting
the previous good safety.json.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

import yfinance as yf

TICKER_FILE = "tickers.csv"
OUT_FILE = os.path.join("docs", "safety.json")
MAX_FAIL_RATIO = 0.30

# ---- Signal thresholds (edit here only) ----
PAYOUT_NORMAL = (0.60, 0.80)       # payout ratio: (good, caution) - lower is better
PAYOUT_UTILITY = (0.75, 0.90)
COVER_RULE = (1.5, 1.0)            # FCF coverage: (good, caution) - higher is better
LEV_NORMAL = (2.0, 3.5)            # net debt / EBITDA: (good, caution)
LEV_HEAVY = (5.5, 7.0)             # REIT, utility, midstream
POINTS = {"good": 2, "caution": 1, "risk": 0}
SAFE_MIN = 1.5                     # average score >= this -> Safe
WATCH_MIN = 0.5                    # average score >= this -> Watch, else Risk

FINANCIAL_OVERRIDE = {"AXP", "GS", "MS"}   # financials the industry name does not catch
UNRATED = {"BX", "KKR", "APO", "ARES"}     # alternative asset managers: dividend = distributable earnings, ratios do not apply

# Which metrics count for each kind of company
USED = {
    "normal": ["payout", "cover", "debt"],
    "reit": ["cover", "debt"],
    "midstream": ["cover", "debt"],
    "utility": ["payout", "debt"],
    "financial": ["payout"],
    "unrated": [],
}


def load_tickers(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = (r.get("ticker") or "").strip()
            if not t or t.startswith("#"):
                continue
            rows.append({"ticker": t, "name": (r.get("name") or t).strip()})
    return rows


def row_values(df, names):
    """{column: value} for the first matching line item; empty dict if missing."""
    if df is None or df.empty:
        return {}
    for n in names:
        if n in df.index:
            s = df.loc[n]
            return {c: float(v) for c, v in s.items() if v == v}
    return {}


def latest(df, names):
    vals = row_values(df, names)
    if not vals:
        return None
    return vals[max(vals)]  # newest column


def grade_low(v, rule):
    """Lower is better. rule = (good, caution)."""
    if v is None:
        return None
    if v <= rule[0]:
        return "good"
    if v <= rule[1]:
        return "caution"
    return "risk"


def grade_high(v, rule):
    """Higher is better. rule = (good, caution)."""
    if v is None:
        return None
    if v >= rule[0]:
        return "good"
    if v >= rule[1]:
        return "caution"
    return "risk"


def classify(t, info):
    if t in UNRATED:
        return "unrated"
    if t in FINANCIAL_OVERRIDE:
        return "financial"
    industry = info.get("industry") or ""
    sector = info.get("sector") or ""
    if "REIT" in industry:
        return "reit"
    if "Bank" in industry or "Insurance" in industry:
        return "financial"
    if sector == "Utilities":
        return "utility"
    if "Midstream" in industry:
        return "midstream"
    return "normal"


def build_row(item):
    t = item["ticker"]
    tk = yf.Ticker(t)
    info = tk.info or {}
    if not info:
        raise ValueError("no info")

    kind = classify(t, info)
    cf, inc, bs = tk.cashflow, tk.financials, tk.balance_sheet

    # 1) Payout ratio (dividend rate / EPS). Trailing EPS; if it is missing or <= 0,
    #    fall back to forward EPS (one-off losses can push trailing EPS below zero).
    div_rate = info.get("dividendRate")
    eps = info.get("trailingEps")
    payout_basis = "trailing"
    fwd = info.get("forwardEps")
    if (eps is None or eps <= 0) and fwd is not None and fwd > 0:
        eps = fwd
        payout_basis = "forward"
    payout = None
    payout_note = None
    if div_rate and eps is not None:
        if eps > 0:
            payout = div_rate / eps
        else:
            payout_note = "EPS is negative"

    # 2) FCF coverage: up to 3 latest fiscal years pooled (smooths one-off years)
    fcf_by = row_values(cf, ["Free Cash Flow"])
    div_by = row_values(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"])
    common = sorted(set(fcf_by) & set(div_by), reverse=True)[:3]
    cover = cover_latest = None
    if common:
        tot_div = sum(abs(div_by[c]) for c in common)
        if tot_div > 0:
            cover = sum(fcf_by[c] for c in common) / tot_div
            d0 = abs(div_by[common[0]])
            cover_latest = fcf_by[common[0]] / d0 if d0 > 0 else None

    # 3) Debt level
    total_debt = latest(bs, ["Total Debt"])
    cash = latest(bs, ["Cash And Cash Equivalents"])
    ebitda = latest(inc, ["EBITDA", "Normalized EBITDA"])
    nd_ebitda = None
    if total_debt is not None and cash is not None and ebitda and ebitda > 0:
        nd_ebitda = (total_debt - cash) / ebitda
    de = info.get("debtToEquity")

    fy_end = None
    if bs is not None and not bs.empty:
        fy_end = max(bs.columns).strftime("%Y-%m-%d")

    # Signals
    payout_rule = PAYOUT_UTILITY if kind == "utility" else PAYOUT_NORMAL
    lev_rule = LEV_NORMAL if kind in ("normal", "financial") else LEV_HEAVY
    sig = {
        "payout": grade_low(payout, payout_rule),
        "cover": grade_high(cover, COVER_RULE),
        "debt": grade_low(nd_ebitda, lev_rule),
    }
    if payout_note and sig["payout"] is None:
        sig["payout"] = "risk"
    # Earnings cover the dividend well -> weak FCF may just reflect heavy investment
    if kind == "normal" and sig["payout"] == "good" and sig["cover"] == "risk":
        sig["cover"] = "caution"

    used = USED[kind]
    scores = [POINTS[sig[k]] for k in used if sig[k]]
    min_needed = 1 if kind == "financial" else 2
    if len(scores) < min_needed:
        overall = "N/A"
    else:
        avg = sum(scores) / len(scores)
        overall = "Safe" if avg >= SAFE_MIN else ("Watch" if avg >= WATCH_MIN else "Risk")
        # Dividend covered by neither earnings nor cash -> always Risk
        if kind == "normal" and sig["payout"] == "risk" and sig["cover"] == "risk":
            overall = "Risk"
    if kind == "unrated":
        overall = "Unrated"
    if not div_rate:
        overall = "No dividend"

    def r(v, d=2):
        return round(v, d) if v is not None else None

    return {
        "ticker": t,
        "name": item["name"],
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "kind": kind,
        "payout_ratio": r(payout),
        "payout_basis": payout_basis,
        "payout_note": payout_note,
        "fcf_cover": r(cover),
        "fcf_cover_latest": r(cover_latest),
        "fcf_years": len(common),
        "net_debt_ebitda": r(nd_ebitda),
        "debt_to_equity": r(de),
        "signals": sig,
        "overall": overall,
        "fiscal_year_end": fy_end,
    }


def main():
    tickers = load_tickers(TICKER_FILE)
    print(f"{len(tickers)} tickers loaded")

    ok, failed = [], []
    for item in tickers:
        t = item["ticker"]
        row = None
        for attempt in (1, 2):
            try:
                row = build_row(item)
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
    counts, kinds = {}, {}
    for r in ok:
        counts[r["overall"]] = counts.get(r["overall"], 0) + 1
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("overall:", counts)
    print("kinds:", kinds)

    if len(failed) > len(tickers) * MAX_FAIL_RATIO:
        print("Too many failures. Keeping the previous safety.json.")
        sys.exit(1)

    order = {"Risk": 0, "Watch": 1, "Safe": 2, "Unrated": 3, "N/A": 4, "No dividend": 5}
    ok.sort(key=lambda r: (order[r["overall"]], r["ticker"]))

    out = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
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
