"""Data layer for the Intraday Jumps project (separate from D:\\Stocks_Groww).

Daily candles : Yahoo Finance (adjusted), every NSE 'EQ' series stock, 2017 -> today  -> data/daily.parquet
5-min candles : Upstox public historical-candle API (data from Jan 2022, one month per request),
                fetched with the official upstox-python-sdk, throttled to stay under the documented
                rate limit (2,000 requests / 30 min)                                  -> data/m5/<SYMBOL>.parquet

    .venv\\Scripts\\python.exe jumps_data.py daily            # (re)download daily history
    .venv\\Scripts\\python.exe jumps_data.py m5 2025-01       # 5-min candles back to that month for the universe
"""
from __future__ import annotations

import calendar
import gzip
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
M5 = DATA / "m5"
GLITCH = 0.22


def instruments() -> pd.DataFrame:
    j = json.load(gzip.open(DATA / "NSE.json.gz"))
    df = pd.DataFrame([x for x in j if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ"])
    return df[["trading_symbol", "instrument_key", "isin", "name", "tick_size"]].rename(
        columns={"trading_symbol": "symbol"}).drop_duplicates("symbol").set_index("symbol")


# ------------------------------------------------------------------ daily (Yahoo)
def download_daily(start="2017-01-01"):
    import yfinance as yf
    syms = sorted(instruments().index)
    parts = []
    for i in range(0, len(syms), 50):
        chunk = syms[i:i + 50]
        raw = yf.download([s + ".NS" for s in chunk], start=start, interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for s in chunk:
            try:
                d = raw[s + ".NS"].dropna(how="any")
            except KeyError:
                continue
            if len(d) < 60:
                continue
            d = d[["Open", "High", "Low", "Close", "Volume"]].copy()
            d.columns = list("OHLCV")
            d.index = pd.to_datetime(d.index).tz_localize(None)
            d["sym"] = s
            parts.append(d.reset_index(names="date"))
        print(f"  daily {min(i + 50, len(syms))}/{len(syms)}", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(DATA / "daily.parquet")
    print("saved", len(out), "rows,", out.sym.nunique(), "stocks,", out.date.min().date(), "->", out.date.max().date())


def daily_panels(drop_today=True) -> dict:
    df = pd.read_parquet(DATA / "daily.parquet")
    if drop_today:
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        if now.hour < 16:
            df = df[df.date < now.tz_localize(None).normalize()]
    P = {k: df.pivot(index="date", columns="sym", values=k) for k in "OHLCV"}
    P["raw"] = {k: P[k].copy() for k in "OHLC"}          # real prices, before glitch removal (for display / orders)
    # remove impossible one-day jumps (unadjusted corporate actions / bad ticks)
    r = P["C"].pct_change(fill_method=None)
    bad = r.abs() > GLITCH
    k = (1 + r).where(bad, 1.0).fillna(1.0).cumprod()
    for c in "OHLC":
        P[c] = P[c] / k
    P["bad"] = bad
    return P


# ------------------------------------------------------------------ 5-minute (Upstox)
_last = [0.0]
_lock = threading.Lock()


def _throttle(min_gap=0.93):
    """Global spacing between request starts (thread-safe): about 1.07 requests/second, under 2,000 per 30 minutes."""
    with _lock:
        wait = _last[0] + min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()


def fetch_m5(instrument_key: str, year: int, month: int, api=None) -> pd.DataFrame | None:
    import upstox_client
    api = api or upstox_client.HistoryV3Api()
    last = calendar.monthrange(year, month)[1]
    to, frm = f"{year}-{month:02d}-{last:02d}", f"{year}-{month:02d}-01"
    for attempt in range(4):
        _throttle()
        try:
            r = api.get_historical_candle_data1(instrument_key, "minutes", "5", to, frm)
            c = r.data.candles or []
            if not c:
                return pd.DataFrame(columns=list("OHLCV"))
            d = pd.DataFrame(c, columns=["ts", "O", "H", "L", "C", "V", "oi"]).drop(columns="oi")
            d["ts"] = pd.to_datetime(d.ts).dt.tz_localize(None)
            return d.set_index("ts").sort_index()
        except Exception as e:                                   # 429 or transient: back off
            code = getattr(e, "status", None)
            if code == 429:
                time.sleep(60 * (attempt + 1))
            elif code in (400, 404):
                return pd.DataFrame(columns=list("OHLCV"))
            else:
                time.sleep(5 * (attempt + 1))
    return None


def fetch_today(instrument_key: str, api=None) -> pd.DataFrame:
    """Today's 1-minute candles so far (for the live session)."""
    import upstox_client
    api = api or upstox_client.HistoryV3Api()
    _throttle(0.25)
    r = api.get_intra_day_candle_data(instrument_key, "minutes", "1")
    d = pd.DataFrame(r.data.candles or [], columns=["ts", "O", "H", "L", "C", "V", "oi"]).drop(columns="oi")
    d["ts"] = pd.to_datetime(d.ts).dt.tz_localize(None)
    return d.set_index("ts").sort_index()


def load_m5(sym: str) -> pd.DataFrame | None:
    f = M5 / f"{sym}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def download_m5(plan: list[tuple[str, int, int]]):
    """plan: (symbol, year, month) triples, newest first. Resumable: finished months are recorded per symbol."""
    import upstox_client
    api = upstox_client.HistoryV3Api()
    ins = instruments()
    M5.mkdir(parents=True, exist_ok=True)
    done_f = DATA / "m5_done.json"
    done = set(json.loads(done_f.read_text())) if done_f.exists() else set()
    todo = [p for p in plan if f"{p[0]}|{p[1]}-{p[2]:02d}" not in done and p[0] in ins.index]
    print(f"m5: {len(todo)} requests to make ({len(plan) - len(todo)} already done)", flush=True)
    buf: dict[str, list] = {}
    t0 = time.time()

    def one(p):
        s_, y, m = p
        return p, fetch_m5(ins.at[s_, "instrument_key"], y, m, api)

    with ThreadPoolExecutor(3) as ex:                   # latency is ~2 s per call; the throttle sets the real pace
        for n, ((s_, y, m), d) in enumerate(ex.map(one, todo), 1):
            if d is not None:
                buf.setdefault(s_, []).append(d)
                done.add(f"{s_}|{y}-{m:02d}")
            if n % 150 == 0 or n == len(todo):
                for sym, parts in buf.items():
                    old = load_m5(sym)
                    allp = [x for x in ([old] if old is not None else []) + parts if len(x)]
                    if allp:
                        x = pd.concat(allp)
                        x[~x.index.duplicated()].sort_index().to_parquet(M5 / f"{sym}.parquet")
                buf = {}
                done_f.write_text(json.dumps(sorted(done)))
                print(f"  m5 {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "daily":
        download_daily()
    elif sys.argv[1] == "m5":
        from jumps_universe import m5_plan
        download_m5(m5_plan(sys.argv[2]))
