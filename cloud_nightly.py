r"""Cloud nightly retraining (GitHub Actions, user request 14 Dec 2026). PAPER / RESEARCH ONLY, read-only token.

1. data/m1_recent.parquet (rolling 1-minute bars: ts naive IST, sym, O, H, L, C, V; downloaded from the repo's
   'model-data' release) + today's 1-minute bars for every stock in it (Upstox intraday candle API, official SDK,
   one request per stock, throttled) -> keep the last KEEP trading days.
2. Writes data/m1/<SYM>.parquet per stock and runs exit_study.py (trigger history with outcomes).
3. Re-fits the FOLLOW / FADE models (scr_nightly.retrain, no waiting); previous models kept in data/scr_models_bak/.
If any step fails, the models are left unchanged.
Usage: python cloud_nightly.py
"""
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
KEEP = 30


def main():
    import bot_feed as BF
    import jumps_data as J
    import scr_nightly as N
    day = dt.datetime.now(IST).date()
    f = ROOT / "data" / "m1_recent.parquet"
    M = pd.read_parquet(f)
    syms = sorted(M.sym.unique())
    N.log(f"rolling history: {len(M):,} bars, {len(syms)} stocks, {M.ts.dt.date.nunique()} days up to {M.ts.max()}")
    if day.weekday() < 5 and pd.Timestamp(day) > M.ts.max().normalize():
        ins = J.instruments()
        keys = {s: ins.at[s, "instrument_key"] for s in syms if s in ins.index}
        t0 = time.time()
        cut = int(dt.datetime.combine(day, dt.time(15, 31), IST).timestamp())
        got = BF.backfill(keys, before_ts=cut, throttle=0.25)
        parts = []
        for s, d in got.items():
            if d.empty:
                continue
            d = d.copy()
            d["ts"] = pd.to_datetime(d.ts, unit="s", utc=True).dt.tz_convert(IST).dt.tz_localize(None)
            d["sym"] = s
            parts.append(d[["ts", "sym", "O", "H", "L", "C", "V"]])
        if parts:
            T = pd.concat(parts, ignore_index=True)
            T = T[T.ts.dt.date == day]
            M = pd.concat([M, T], ignore_index=True).drop_duplicates(["sym", "ts"]).sort_values(["sym", "ts"])
            N.log(f"added today {day}: {len(T):,} bars for {T.sym.nunique()} stocks ({time.time() - t0:.0f}s)")
        else:
            N.log(f"no bars for {day} (holiday?)")
    days = sorted(M.ts.dt.normalize().unique())[-KEEP:]
    M = M[M.ts.dt.normalize() >= days[0]]
    for c in "OHLCV":
        M[c] = M[c].astype("float32")
    M["sym"] = M.sym.astype("category")
    M.to_parquet(f, compression="zstd")
    out = ROOT / "data" / "m1"
    out.mkdir(parents=True, exist_ok=True)
    for s, g in M.groupby("sym", observed=True):
        g.set_index("ts")[["O", "H", "L", "C", "V"]].astype("float64").to_parquet(out / f"{s}.parquet")
    N.log(f"kept {len(days)} days ({pd.Timestamp(days[0]).date()}..{pd.Timestamp(days[-1]).date()}), wrote data/m1 for {M.sym.nunique()} stocks")
    N.retrain(str(day), wait=False)


if __name__ == "__main__":
    main()
