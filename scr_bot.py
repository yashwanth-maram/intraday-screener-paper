r"""Whole-market screener-trader v2 (user request 14 Dec 2026). PAPER ONLY - no orders, read-only Upstox token.

SCAN   every 10 s: full quotes for ALL NSE EQ stocks (~2,560, 6 requests; ETFs/funds removed): last price, day
       volume, VWAP, day OHLC, total buy vs sell quantity, 5-level book. 1-minute bars are built from the snapshots
       (the 250 most-traded stocks are warmed with today's bars; a bar cache makes restarts instant).
ENTRY  (exactly):
       1. TRIGGER - any stock whose last price moved >= 1.0% (up or down) versus its price 5 minutes ago
          (the user's intraday screener), checked on EVERY snapshot, 09:20-14:50,
          with >= Rs 2 crore traded today and price >= Rs 20; one trigger per stock per 10 minutes.
       2. SIDE - the scalp model (data/scalp_model.txt) gives a confidence P(win) for BUY and for SHORT
          (follow or fade the move); the higher one is taken.
       3. MAIN book: if flat, the trigger with the highest confidence >= main_p (paper/scr_config.json) that is not
          vetoed (>= veto share of the 30 most similar past signals lost) is entered AT ONCE at the snapshot price
          +- 0.05% slippage, Rs 50,000 (Rs 10,000 x 5). One trade at a time.
          SHADOW book: every trigger is also paper-traded (one per stock) to measure what really works.
EXIT   (exactly, checked on every 10-s snapshot): stop -0.7% from entry; once +1.0% is reached the stop moves to +0.6%
       (profit locked) and then trails 0.5% below the best price; take profit at +3.0%; time exit after 15 minutes;
       everything flat at 15:14. Groww charges on both legs.
UI     http://127.0.0.1:8780 - live every 2 s: KPIs, the open MAIN trade with live P&L between its stop and +3%
       target, live 5-minute movers, open/closed trades, equity curves, accuracy (confusion matrix, confidence bands).
Usage: python scr_bot.py
"""
import datetime as dt
import json
import os
import pickle
import re
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import scalp_model as SM  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
POLL_S, MOVE5, COOLDOWN_S, WARM_N = 10, 0.010, 600, 250
MAIN_P, SHADOW_P, VETO = 0.35, 0.0, 0.90
CFG = ROOT / "paper" / "scr_config.json"
FUND = re.compile(r"ETF|BEES|NIFTY|SENSEX|GOLD|SILVER|LIQUID|INDEX|FUND|\bMF\b|BHARAT 22|CPSE", re.I)
CLOCK = float(os.environ.get("SCR_CLOCK", "2.0"))   # this PC runs ~2 s behind real time; 0 on GitHub (NTP clocks)
STOP_AT = os.environ.get("SCR_STOP", "")            # cloud: "14:30" = hand over to the second job (positions kept)
HOLIDAYS = {"2026-12-25", "2027-01-26"}   # add NSE 2027 holidays from the official NSE list
RULES = ("ENTRY: any NSE stock moving >= 1% up or down in 5 min (checked every 10 s), >= min_cr crore traded, price >= 20, "
         "not circuit-locked; two models score FOLLOW vs FADE the move; MAIN enters at once if flat and the better "
         "confidence >= main_p (one trade at a time, Rs 50,000 = 10k x 5). EXIT: take profit at +tp_pct AT ONCE, "
         "stop -stop_pct, max max_min minutes; new entries until entries_until, all flat at flat_at (all in paper/scr_config.json, live).")


def settings():
    try:
        c = json.loads(CFG.read_text(encoding="utf-8"))
        return float(c.get("main_p", MAIN_P)), float(c.get("shadow_p", SHADOW_P)), float(c.get("veto", VETO))
    except Exception:
        return MAIN_P, SHADOW_P, VETO


def min_cr():
    """Liquidity floor in Rs crore traded today (paper/scr_config.json 'min_cr', live; 14 Dec 2026: 2 -> 1)."""
    try:
        return float(json.loads(CFG.read_text(encoding="utf-8")).get("min_cr", 1.0))
    except Exception:
        return 1.0


def main_max():
    """How many MAIN positions at once, each Rs 50,000 (Rs 10,000 x 5): user, 14 Dec 2026 -> 4 (live)."""
    try:
        return int(json.loads(CFG.read_text(encoding="utf-8")).get("main_max", 4))
    except Exception:
        return 4


def book_ok(al):
    """MAIN order-book filter. book_mode 'abs' (14 Dec 2026, 197 live trades: confidence >= 0.45 and |book| >= 0.3 -> 67%
    win, +Rs 170, n=15; neutral books lost most) or 'side' (book on our side >= book_min)."""
    try:
        mode = json.loads(CFG.read_text(encoding="utf-8")).get("book_mode", "abs")
    except Exception:
        mode = "abs"
    return abs(al) >= book_min() if mode == "abs" else al >= book_min()


def book_min():
    """MAIN needs the order book on its side: (buy qty - sell qty)/(total) x side >= book_min (live; 14 Dec 2026:
    trades with the book >= +0.3 on our side won 48% / +Rs 138 on 21 live trades, the rest lost)."""
    try:
        return float(json.loads(CFG.read_text(encoding="utf-8")).get("book_min", 0.3))
    except Exception:
        return 0.3


def session():
    """Entry window end and flat time (paper/scr_config.json, live). Groww squares off intraday at 15:20."""
    d = dict(entries_until="14:50", flat_at="15:14")
    try:
        c = json.loads(CFG.read_text(encoding="utf-8"))
        d.update({k: c[k] for k in d if k in c})
    except Exception:
        pass
    if d["flat_at"] > "15:19":
        d["flat_at"] = "15:19"
    return d


def exits():
    """Live exit settings (paper/scr_config.json): tp_pct, stop_pct, trail, max_min."""
    d = dict(tp_pct=1.0, stop_pct=1.0, trail=False, max_min=15.0)
    try:
        c = json.loads(CFG.read_text(encoding="utf-8"))
        d.update({k: c[k] for k in d if k in c})
    except Exception:
        pass
    d["trail"] = bool(d["trail"])
    return d


def circuit_locked(x):
    """At an upper/lower price band (2/5/10/20%): last price = day high (or low) within 0.1% of a band from
    yesterday's close, and nothing on the other side of the book. Such a stock cannot be entered realistically."""
    if not x.pc or not x.ltp:
        return False
    ch = x.ltp / x.pc - 1
    near = min(abs(abs(ch) - b) for b in (0.02, 0.05, 0.10, 0.20)) <= 0.001
    if not near:
        return False
    if ch > 0:
        return x.ltp >= (x.dhi or 0) * 0.999 and x.aq5 == 0
    return x.ltp <= (x.dlo or 9e9) * 1.001 and x.bq5 == 0


def clean(o):
    """Browser-safe JSON: NaN / infinity -> null (14 Dec 2026: old trade rows had NaN fields and the page went blank)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, (np.floating,)):
        f = float(o)
        return None if f != f or f in (float("inf"), float("-inf")) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def now():
    return dt.datetime.now(IST) + dt.timedelta(seconds=CLOCK)


class Stock:
    __slots__ = ("bars", "cur", "cur_m", "last_vol", "pc", "dopen", "dhi", "dlo", "vwap", "turn", "tbq", "tsq",
                 "bq5", "aq5", "ltp", "hist", "last_sig")

    def __init__(self):
        self.bars = deque(maxlen=40)            # finished minute bars: (m, O, H, L, C, V)
        self.cur, self.cur_m, self.last_vol = None, None, None
        self.pc = self.dopen = self.dhi = self.dlo = self.vwap = self.ltp = None
        self.turn = self.tbq = self.tsq = self.bq5 = self.aq5 = 0.0
        self.hist = deque(maxlen=50)            # (epoch, last price) of the last ~8 minutes of snapshots
        self.last_sig = 0.0


class Bot:
    def __init__(self):
        import jumps_data as J
        self.day = now().date()
        self.out = ROOT / "paper" / str(self.day)
        self.out.mkdir(parents=True, exist_ok=True)
        ins = J.instruments()
        ins = ins[~ins.name.astype(str).str.contains(FUND) & ~ins.index.str.contains(FUND)]
        self.keys = dict(zip(ins.index, ins.instrument_key))
        self.sym_of = {k: s for s, k in self.keys.items()}
        blk = pd.read_csv(ROOT / "data" / "groww_blocklist.csv", comment="#")
        today = pd.Timestamp(self.day)
        lowered = {r.sym for r in blk.itertuples() if pd.Timestamp(r[2]) <= today <= pd.Timestamp(r[3]) and float(r[4]) < 5}
        self.ok5x = {s for s in self.keys if s not in lowered}        # Groww: 5x on almost every stock (user, 14 Dec)
        self.st = {s: Stock() for s in self.keys}
        import lightgbm as lgb
        # 14 Dec 2026 (v3): models trained on THIS trigger (>= 1% in 5 min) and THIS exit (exit_study.py, TP1S1):
        # P(win) if we FOLLOW the move and if we FADE it; the higher one picks the side.
        meta = json.loads((ROOT / "data" / "scr_models.json").read_text(encoding="utf-8"))
        self.feats = meta["feats"]
        self.m_follow = lgb.Booster(model_file=str(ROOT / "data" / "scr_follow.txt"))
        self.m_fade = lgb.Booster(model_file=str(ROOT / "data" / "scr_fade.txt"))
        H = pd.read_parquet(ROOT / "data" / "exit_study_rows.parquet")
        hX = H[self.feats].to_numpy(float)
        self.hYf, self.hYd = (H.F_TP1S1 > 0).to_numpy(), (H.D_TP1S1 > 0).to_numpy()
        self.mu, self.sd = np.nanmean(hX, 0), np.nanstd(hX, 0) + 1e-9
        self.hZ = np.nan_to_num((hX - self.mu) / self.sd)
        self.mains, self.shadow, self.closed = {}, {}, []      # MAIN: up to main_max parallel (user, 14 Dec)
        self.signals, self.movers = deque(maxlen=80), []
        self.log_lines, self.status = deque(maxlen=40), "starting"
        self.last_poll, self.polls, self.errors, self.poll_ms, self.quoted = "-", 0, 0, 0, 0
        self.err_t = deque(maxlen=500)
        self.lock = threading.RLock()
        self.log(f"PAPER ONLY. v2: {len(self.keys)} NSE EQ stocks, trigger = 1% in 5 min, scan every {POLL_S} s")

    def log(self, msg):
        line = f"{now():%H:%M:%S} {msg}"
        self.log_lines.append(line)
        print(line, flush=True)
        with open(self.out / "scr_events.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ data
    def warm(self):
        """Bars: from the cache if it is fresh (instant restart), else today's bars for the WARM_N most-traded."""
        self.status = "warming: quotes"
        self.poll(build=False)
        cache = self.out / "scr_bars.pkl"
        if cache.exists() and time.time() - cache.stat().st_mtime < 900:
            data = pickle.loads(cache.read_bytes())
            for s, bars in data.items():
                if s in self.st:
                    self.st[s].bars.extend(bars)
            self.log(f"bars reloaded from cache for {len(data)} stocks (no download)")
            return
        if now().strftime("%H:%M") < "09:16":
            self.log("started before the open: no bars to download yet, they will be built from the snapshots")
            return
        import bot_feed as BF
        top = sorted([s for s, x in self.st.items() if x.turn >= 5e7], key=lambda s: -self.st[s].turn)[:WARM_N]
        self.status = f"warming: today's bars for the {len(top)} most-traded stocks"
        self.log(self.status)
        cut = int(now().replace(second=0, microsecond=0).timestamp())
        got = BF.backfill({s: self.keys[s] for s in top}, before_ts=cut, throttle=0.25)
        for s, d in got.items():
            for ts, o, h, l, c, v in d.itertuples(index=False):
                self.st[s].bars.append((dt.datetime.fromtimestamp(ts, IST).strftime("%H:%M"), o, h, l, c, v))
        self.log(f"warm-up done: {sum(len(d) for d in got.values()):,} bars for {len(got)} stocks")

    def save_bars(self):
        data = {s: list(x.bars) for s, x in self.st.items() if x.bars}
        tmp = self.out / "scr_bars.pkl.tmp"
        tmp.write_bytes(pickle.dumps(data))
        tmp.replace(self.out / "scr_bars.pkl")

    def poll(self, build=True):
        import upstox_client
        import bot_feed as BF
        import jumps_data as J
        api = upstox_client.MarketQuoteV3Api(BF.api_client())
        keys = list(self.keys.values())
        t0 = time.time()
        t = now()
        m, ep = t.strftime("%H:%M"), t.timestamp()
        n = 0
        for i in range(0, len(keys), 500):
            J._throttle(0.2)
            try:
                r = api.get_full_market_quote_v3(instrument_key=",".join(keys[i:i + 500]), _request_timeout=(5, 15))
            except Exception as e:
                self.errors += 1
                self.err_t.append(time.time())
                self.log(f"quote request failed: {str(e)[:120]}")
                continue
            for _k, q in (r.data or {}).items():
                q = q.to_dict() if hasattr(q, "to_dict") else q
                s = self.sym_of.get(q.get("instrument_token") or q.get("instrument_key"))
                if s is None:
                    continue
                x = self.st[s]
                px, vol = float(q.get("last_price") or 0), float(q.get("volume") or 0)
                if px <= 0:
                    continue
                n += 1
                o = q.get("ohlc") or {}
                x.ltp, x.vwap = px, float(q.get("average_price") or px)
                x.pc = px - float(q.get("net_change") or 0)
                x.dopen, x.dhi, x.dlo = float(o.get("open") or px), float(o.get("high") or px), float(o.get("low") or px)
                x.turn = vol * x.vwap
                x.tbq, x.tsq = float(q.get("total_buy_quantity") or 0), float(q.get("total_sell_quantity") or 0)
                dp = q.get("depth") or {}
                x.bq5 = sum(float(z.get("quantity") or 0) for z in (dp.get("buy") or []))
                x.aq5 = sum(float(z.get("quantity") or 0) for z in (dp.get("sell") or []))
                x.hist.append((ep, px))
                if not build:
                    x.last_vol = vol
                    continue
                dv = max(0.0, vol - x.last_vol) if x.last_vol is not None else 0.0
                x.last_vol = vol
                if x.cur_m != m:
                    if x.cur is not None:
                        x.bars.append(tuple([x.cur_m] + x.cur))
                    x.cur, x.cur_m = [px, px, px, px, dv], m
                else:
                    c = x.cur
                    c[1], c[2], c[3], c[4] = max(c[1], px), min(c[2], px), px, c[4] + dv
        self.polls += 1
        self.quoted, self.poll_ms = n, int(1000 * (time.time() - t0))
        self.last_poll = t.strftime("%H:%M:%S")
        return m

    # ------------------------------------------------------------------ screener + model
    def move5(self, x, ep):
        """Move vs the price 5 minutes ago: snapshot history, else the minute bar 5 minutes back."""
        old = [p for (e, p) in x.hist if ep - 330 <= e <= ep - 285]
        if old:
            return x.ltp / old[0] - 1
        if len(x.bars) >= 5:
            return x.ltp / x.bars[-5][4] - 1
        return None

    def scan(self):
        t = now()
        ep, hm = t.timestamp(), t.strftime("%H:%M")
        movers, trig = [], []
        if not ("09:20" <= hm <= session()["flat_at"]):
            self.movers = []
            return []
        entries_open = hm <= session()["entries_until"]     # user 14 Dec: learning -> entries until 15:15 (live config)
        min_turn = min_cr() * 1e7
        for s in self.ok5x:
            x = self.st[s]
            if not x.ltp or x.ltp < 20 or x.turn < min_turn:
                continue
            if circuit_locked(x):                       # e.g. SKMEGGPROD +4.99% at its 5% band: no fill possible
                continue
            r5 = self.move5(x, ep)
            if r5 is None or abs(r5) < MOVE5:
                continue
            movers.append((s, r5))
            if not entries_open or ep - x.last_sig < COOLDOWN_S or len(x.bars) < 6:
                continue
            x.last_sig = ep
            B = list(x.bars) + ([tuple([x.cur_m] + x.cur)] if x.cur else [])
            C = np.array([b[4] for b in B], float); V = np.array([b[5] for b in B], float)
            Hs = np.array([b[2] for b in B], float); Ls = np.array([b[3] for b in B], float)
            C[-1] = x.ltp
            mv = 1 if r5 > 0 else -1
            mi = (int(hm[:2]) - 9) * 60 + int(hm[3:]) - 15
            fin = list(x.bars)                                   # finished bars (the history features used them)
            Vf = np.array([b[5] for b in fin], float)
            v30 = Vf[-31:-1].mean() if len(Vf) > 1 else np.nan
            last = fin[-1] if fin else None
            rng = np.mean([(b[2] - b[3]) / b[4] for b in fin[-15:] if b[4] > 0]) if fin else np.nan
            feat = dict(r5=100 * r5 * mv, r1=100 * (C[-1] / C[-2] - 1) * mv if len(C) > 1 else np.nan,
                        r15=100 * (C[-1] / C[-16] - 1) * mv if len(C) > 15 else np.nan,
                        day_move=100 * (x.ltp / x.pc - 1) * mv if x.pc else np.nan,
                        gap=100 * (x.dopen / x.pc - 1) * mv if x.pc else np.nan,
                        vwap=100 * (x.ltp / x.vwap - 1) * mv if x.vwap else np.nan,
                        from_high=100 * (x.ltp / x.dhi - 1) if x.dhi else np.nan,
                        from_low=100 * (x.ltp / x.dlo - 1) if x.dlo else np.nan, rng1=100 * rng,
                        vol_surge=Vf[-1] / v30 if len(Vf) and v30 and v30 > 0 else np.nan,
                        vol5=Vf[-5:].sum() / (5 * v30) if len(Vf) and v30 and v30 > 0 else np.nan,
                        tod=mi, turn_cr=x.turn / 1e7,
                        clv=(last[4] - last[3]) / (last[2] - last[3]) if last and last[2] > last[3] else 0.5)
            xv = np.array([[feat[k] for k in self.feats]], dtype=float)
            pf, pd_ = float(self.m_follow.predict(xv)[0]), float(self.m_fade.predict(xv)[0])
            if pf >= pd_:
                p, side, how, hy = pf, mv, "follow", self.hYf
            else:
                p, side, how, hy = pd_, -mv, "fade", self.hYd
            z = np.nan_to_num((xv[0] - self.mu) / self.sd)
            nn = np.argpartition(np.sqrt(((self.hZ - z) ** 2).sum(1)), 30)[:30]
            loss_share = float(1 - hy[nn].mean())
            book = (x.tbq - x.tsq) / (x.tbq + x.tsq) if x.tbq + x.tsq > 0 else 0.0
            trig.append(dict(sym=s, hm=t.strftime("%H:%M:%S"), side=side, how=how, pf=round(pf, 3), pd=round(pd_, 3),
                             p=round(p, 3), r5=round(100 * r5, 2),
                             veto=bool(loss_share >= settings()[2]), loss_share=round(loss_share, 2),
                             book=round(book, 2), ltp=x.ltp, day=round(100 * (x.ltp / x.pc - 1), 2) if x.pc else None,
                             turn_cr=round(x.turn / 1e7, 1)))
        movers.sort(key=lambda z: -abs(z[1]))
        self.movers = [dict(sym=s, r5=round(100 * r, 2), ltp=self.st[s].ltp,
                            day=round(100 * (self.st[s].ltp / self.st[s].pc - 1), 2) if self.st[s].pc else None,
                            turn_cr=round(self.st[s].turn / 1e7, 1)) for s, r in movers[:30]]
        return trig

    # ------------------------------------------------------------------ trades
    def open_trade(self, c, book):
        x = self.st[c["sym"]]
        return dict(book=book, sym=c["sym"], side=c["side"], p=c["p"], signal_hm=c["hm"],
                    entry_hm=now().strftime("%H:%M:%S"), entry=x.ltp * (1 + c["side"] * SM.SLIP), ref=x.ltp,
                    best=x.ltp, locked=False, stop=x.ltp * (1 - c["side"] * exits()["stop_pct"] / 100), t0=time.time(),
                    book_imb=c["book"], r5=c["r5"], how=c.get("how"))

    def manage(self, t):
        """Exit rule from paper/scr_config.json (live): take profit at +tp_pct AT ONCE (user, 14 Dec: 'if we get
        enough profit then close'), stop -stop_pct, max_min minutes; trail=true restores the old lock-and-trail."""
        x = self.st[t["sym"]]
        px, side, ref = x.ltp, t["side"], t["ref"]
        if px is None:
            return None
        ex = exits()
        t["stop"] = t["stop"] if t["locked"] else ref * (1 - side * ex["stop_pct"] / 100)
        if (px <= t["stop"]) if side > 0 else (px >= t["stop"]):
            t["fill"] = t["stop"]          # 14 Dec 2026: a stop-loss order fills at the stop, not at the next 10-s snapshot
            return "LOCK" if t["locked"] else "STOP"
        if not ex["trail"]:
            tgt = ref * (1 + side * ex["tp_pct"] / 100)
            if (px >= tgt) if side > 0 else (px <= tgt):
                t["fill"] = tgt            # a target (limit) order fills at the target
                return f"TP{ex['tp_pct']:g}"
        else:
            if (px >= ref * (1 + SM.CAP)) if side > 0 else (px <= ref * (1 - SM.CAP)):
                t["fill"] = ref * (1 + side * SM.CAP)
                return "TARGET3"
            t["best"] = max(t["best"], px) if side > 0 else min(t["best"], px)
            if not t["locked"] and ((t["best"] >= ref * (1 + SM.LOCK_AT)) if side > 0 else (t["best"] <= ref * (1 - SM.LOCK_AT))):
                t["locked"] = True
            if t["locked"]:
                tr, lk = t["best"] * (1 - side * SM.TRAIL), ref * (1 + side * SM.LOCK)
                t["stop"] = max(tr, lk) if side > 0 else min(tr, lk)
        if time.time() - t["t0"] >= ex["max_min"] * 60:
            return f"TIME{ex['max_min']:g}"
        if now().strftime("%H:%M") >= session()["flat_at"]:
            return "EOD"
        return None

    def close_trade(self, t, why):
        from costs import intraday
        x = self.st[t["sym"]]
        px = (t.get("fill") or x.ltp or t["ref"]) * (1 - t["side"] * SM.SLIP)
        qty = int(50_000 // t["entry"])
        buy, sell = (t["entry"], px) if t["side"] > 0 else (px, t["entry"])
        net = (sell - buy) * qty - intraday(buy * qty, sell * qty)
        r = dict(book=t["book"], sym=t["sym"], side="BUY" if t["side"] > 0 else "SHORT", p=t["p"],
                 signal_hm=t["signal_hm"], entry_hm=t["entry_hm"], exit_hm=now().strftime("%H:%M:%S"),
                 entry=round(t["entry"], 2), exit=round(px, 2), reason=why, book_imb=t.get("book_imb"),
                 r5=t.get("r5"), net_rs=round(net, 1))
        self.closed.append(r)
        f = self.out / "scr_trades.csv"
        row = pd.DataFrame([r])
        if f.exists():                                     # keep the file's existing column layout
            row = row.reindex(columns=pd.read_csv(f, nrows=0).columns)
        row.to_csv(f, mode="a", header=not f.exists(), index=False)
        if t["book"] == "MAIN":
            self.log(f"MAIN EXIT {r['side']} {r['sym']} {r['entry_hm']}->{r['exit_hm']} {why} net Rs {net:+.0f}")

    def step(self):
        for s_ in list(self.mains):
            why = self.manage(self.mains[s_])
            if why:
                self.close_trade(self.mains.pop(s_), why)
        for s in list(self.shadow):
            why = self.manage(self.shadow[s])
            if why:
                self.close_trade(self.shadow.pop(s), why)
        trig = self.scan()
        if trig:
            pd.DataFrame(trig).to_csv(self.out / "scr_signals2.csv", mode="a",
                                      header=not (self.out / "scr_signals2.csv").exists(), index=False)
        main_p, shadow_p, _v = settings()
        for c in sorted(trig, key=lambda c: -c["p"]):
            self.signals.appendleft(c)
            quality = c["p"] >= main_p and not c["veto"] and book_ok(c["side"] * c["book"])
            if quality and len(self.mains) < main_max() and c["sym"] not in self.mains:
                self.mains[c["sym"]] = self.open_trade(c, "MAIN")
                self.log(f"MAIN ENTRY {'BUY' if c['side'] > 0 else 'SHORT'} {c['sym']} at {c['ltp']:.2f} "
                         f"({c.get('how')}: moved {c['r5']:+.2f}% in 5 min, confidence {c['p']:.2f}, book "
                         f"{c['side'] * c['book']:+.2f} on our side)")
            elif c["sym"] not in self.shadow and c["sym"] not in self.mains:
                # 14 Dec 2026 (user): SHADOW = quality signals beyond the MAIN slots; weak signals -> RESEARCH log
                self.shadow[c["sym"]] = self.open_trade(c, "SHADOW" if quality else "RESEARCH")

    # ------------------------------------------------------------------ state for the UI
    def _view(self, t):
        x = self.st[t["sym"]]
        qty = int(50_000 // t["entry"])
        ref, side = t["ref"], t["side"]
        return dict(sym=t["sym"], side="BUY" if side > 0 else "SHORT", entry=round(t["entry"], 2), last=x.ltp, qty=qty,
                    pnl_rs=round((x.ltp - t["entry"]) * qty * side) if x.ltp else None,
                    pnl_pct=round(100 * side * (x.ltp / t["entry"] - 1), 2) if x.ltp else None,
                    stop=round(t["stop"], 2), lock_at=round(ref * (1 + side * exits()["tp_pct"] / 100), 2),
                    target=round(ref * (1 + side * (SM.CAP if exits()["trail"] else exits()["tp_pct"] / 100)), 2), how=t.get("how"), locked=t["locked"], since=t["entry_hm"], p=t["p"],
                    left_s=max(0, int(SM.MAXB * 60 - (time.time() - t["t0"]))), r5=t.get("r5"))

    def stats(self):
        C = pd.DataFrame(self.closed)
        main_p, shadow_p, veto = settings()
        out = dict(day=str(self.day), status=self.status, last_poll=self.last_poll, polls=self.polls, errors=self.errors,
                   errors_10m=sum(1 for e in self.err_t if time.time() - e < 600),
                   entries_open=now().strftime("%H:%M") <= session()["entries_until"], session=session(),
                   poll_ms=self.poll_ms, quoted=self.quoted, rules=RULES, settings=dict(main_p=main_p, veto=veto, **exits(), min_cr=min_cr(), book_min=book_min(), main_max=main_max()),
                   main=(self._view(next(iter(self.mains.values()))) if self.mains else None), mains=[self._view(t) for t in self.mains.values()],
                   shadow_open=sorted([dict(self._view(t), book=t["book"]) for t in self.shadow.values()], key=lambda v: -(v["pnl_rs"] or 0)),
                   signals=list(self.signals)[:30], movers=self.movers, log=list(self.log_lines)[-14:])
        if len(C) and "book_imb" in C:
            al = np.where(C.side == "BUY", C.book_imb, -C.book_imb)
            ok = (C.p >= main_p) & np.array([book_ok(v) if v == v else False for v in al])
            C.loc[(C.book == "SHADOW") & ~ok, "book"] = "RESEARCH"     # weak signals from before the split
        for b in ("MAIN", "SHADOW", "RESEARCH"):
            d = C[C.book == b] if len(C) else C
            if not len(d):
                continue
            win = d.net_rs > 0
            pred = d.p >= 0.5
            d = d.assign(cum=d.net_rs.cumsum())
            out[b] = dict(trades=len(d), net=round(d.net_rs.sum()), avg=round(d.net_rs.mean()), win_pct=round(100 * win.mean()),
                          confusion=dict(TP=int((pred & win).sum()), FP=int((pred & ~win).sum()),
                                         FN=int((~pred & win).sum()), TN=int((~pred & ~win).sum())),
                          bands=[dict(band=str(k), n=int(len(g)), win=round(100 * (g.net_rs > 0).mean()), avg=round(g.net_rs.mean()))
                                 for k, g in d.groupby(pd.cut(d.p, [0, 0.3, 0.35, 0.4, 0.45, 0.5, 1.0]), observed=True)],
                          reasons=d.reason.value_counts().to_dict(),
                          sides={k: dict(n=int(len(g)), avg=round(g.net_rs.mean())) for k, g in d.groupby("side")},
                          best=d.groupby("sym").net_rs.sum().sort_values(ascending=False).head(5).round(0).to_dict(),
                          worst=d.groupby("sym").net_rs.sum().sort_values().head(5).round(0).to_dict(),
                          curve=[[r.exit_hm[:5], round(r.cum)] for r in d.itertuples()],
                          closed=d.tail(15).iloc[::-1].drop(columns="cum").to_dict("records"))
        return out

    def save_open(self):
        tmp = self.out / "scr_open.json.tmp"
        tmp.write_text(json.dumps(dict(mains=self.mains, shadow=self.shadow), default=str), encoding="utf-8")
        tmp.replace(self.out / "scr_open.json")

    def restore(self):
        f = self.out / "scr_open.json"
        if f.exists():
            S = json.loads(f.read_text(encoding="utf-8"))
            self.mains = S.get("mains") or ({S["main"]["sym"]: S["main"]} if S.get("main") else {})
            self.shadow = S.get("shadow") or {}
            for t in list(self.mains.values()) + list(self.shadow.values()):
                t["t0"] = float(t["t0"])
            self.log(f"RESTART: reloaded main {len(self.mains)} + shadow {len(self.shadow)} open paper trades")
        t = self.out / "scr_trades.csv"
        if t.exists():
            self.closed = pd.read_csv(t).to_dict("records")

    def watchdog(self):
        warned = False
        while True:
            time.sleep(10)
            age = time.time() - getattr(self, "_last_ok", time.time())
            if age > 60 and not warned:
                self.log(f"WARNING: no snapshot for {age:.0f} s")
                warned = True
            elif age <= 60:
                warned = False

    def run(self):
        d = now()
        if d.weekday() >= 5 or str(d.date()) in HOLIDAYS:
            self.log(f"{d.date()} is not a trading day (weekend / NSE holiday): nothing to do")
            return
        self.restore()
        self.warm()
        self.status = "live"
        self._last_ok = time.time()
        threading.Thread(target=self.watchdog, daemon=True).start()
        last_save = 0.0
        end = min("15:20", STOP_AT) if STOP_AT else "15:20"
        while now().strftime("%H:%M") <= end:
            t = time.time()
            try:
                with self.lock:
                    self.poll()
                    self.step()
                    self.save_open()
                    self._last_ok = time.time()
                    if time.time() - last_save > 60:
                        self.save_bars()
                        last_save = time.time()
                    self.status = "live" if now().strftime("%H:%M") < session()["flat_at"] else "closing"
                    (self.out / "scr_state.json").write_text(json.dumps(clean(self.stats()), default=str), encoding="utf-8")
            except Exception:
                self.errors += 1
                self.log("loop error: " + traceback.format_exc().splitlines()[-1][:200])
            time.sleep(max(0.5, POLL_S - (time.time() - t)))
        if STOP_AT and STOP_AT < session()["flat_at"]:
            with self.lock:
                self.save_open()
                self.save_bars()
            self.log(f"HANDOVER at {STOP_AT}: {len(self.mains)} main + {len(self.shadow)} shadow open trades saved for the next job")
            return
        with self.lock:
            for s_ in list(self.mains):
                self.close_trade(self.mains.pop(s_), "EOD")
            for s in list(self.shadow):
                self.close_trade(self.shadow.pop(s), "EOD")
            self.save_open()
            self.status = "day finished"
            (self.out / "scr_state.json").write_text(json.dumps(clean(self.stats()), default=str), encoding="utf-8")
        self.log("day finished")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Live screener trader - PAPER</title><style>
:root{--bg:#0e1117;--card:#161b22;--line:#262c36;--txt:#e6edf3;--mut:#8b949e;--g:#3fb950;--r:#f85149;--y:#d29922;--b:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:13px/1.4 Segoe UI,Arial,sans-serif}
.top{display:flex;align-items:center;gap:14px;padding:10px 16px;background:#7d1a1a;font-weight:600}
.top .live{width:10px;height:10px;border-radius:50%;background:var(--g);box-shadow:0 0 8px var(--g);animation:p 1.2s infinite}
@keyframes p{50%{opacity:.3}}.rules{padding:8px 16px;color:var(--mut);border-bottom:1px solid var(--line);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:12px;padding:12px 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;overflow:hidden}
.k{grid-column:span 2}.k .v{font-size:22px;font-weight:700}.k .l{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.5px}
.w6{grid-column:span 6}.w4{grid-column:span 4}.w8{grid-column:span 8}.w12{grid-column:span 12}
h3{margin:0 0 8px;font-size:13px;color:var(--b);text-transform:uppercase;letter-spacing:.6px}
table{width:100%;border-collapse:collapse}td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--mut);font-weight:600;font-size:11px}.g{color:var(--g);font-weight:600}.r{color:var(--r);font-weight:600}.m{color:var(--mut)}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11px;font-weight:700}.buy{background:#123d22;color:var(--g)}.sell{background:#4a1616;color:var(--r)}
.bar{position:relative;height:26px;background:#21262d;border-radius:6px;margin:8px 0}.bar .z{position:absolute;top:0;bottom:0}
.bar .dot{position:absolute;top:-3px;width:4px;height:32px;background:#fff;border-radius:2px}
.big{font-size:28px;font-weight:800}.cm td{text-align:center;font-size:14px}svg{width:100%;height:120px}
</style></head><body>
<div class="top"><span class="live"></span><span>PAPER ONLY - no real orders</span><span id="st" class="m"></span></div>
<div class="rules" id="rules"></div><div class="grid" id="g">loading...</div><script>
const R=v=>v==null?'-':((v>=0?'+':'-')+'₹'+Math.abs(Math.round(v)).toLocaleString('en-IN'));const C=v=>v==null?'':(v>=0?'g':'r');
const E=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const P=s=>`<span class="pill ${s==='BUY'||s>0?'buy':'sell'}">${s==='BUY'||s>0?'BUY':'SHORT'}</span>`;
function curve(pts,col){if(!pts||pts.length<2)return '<div class="m">no closed trades yet</div>';const ys=pts.map(p=>p[1]);const mn=Math.min(0,...ys),mx=Math.max(0,...ys),h=110,w=600;
const sx=i=>i*w/(pts.length-1),sy=y=>h-(y-mn)/(mx-mn||1)*h;return `<svg viewBox="0 -5 ${w} ${h+10}" preserveAspectRatio="none"><line x1="0" x2="${w}" y1="${sy(0)}" y2="${sy(0)}" stroke="#30363d"/><polyline fill="none" stroke="${col}" stroke-width="2" points="${pts.map((p,i)=>sx(i)+','+sy(p[1])).join(' ')}"/></svg><div class="m">${pts[0][0]} … ${pts[pts.length-1][0]}</div>`}
function book(n,b,col){if(!b)return `<div class="card w6"><h3>${n}</h3><div class="m">no closed trades yet</div></div>`;const c=b.confusion;
return `<div class="card w6"><h3>${n}: ${b.trades} trades · <span class="${C(b.net)}">${R(b.net)}</span> · ${R(b.avg)}/trade · win ${b.win_pct}%</h3>${curve(b.curve,col)}
<table class="cm"><tr><th></th><th>really won</th><th>really lost</th></tr><tr><th>model said win (≥0.5)</th><td class="g">${c.TP}</td><td class="r">${c.FP}</td></tr><tr><th>model said lose</th><td class="g">${c.FN}</td><td class="r">${c.TN}</td></tr></table>
<table><tr><th>confidence</th><th>trades</th><th>win</th><th>avg</th></tr>${b.bands.map(x=>`<tr><td>${x.band}</td><td>${x.n}</td><td>${x.win}%</td><td class="${C(x.avg)}">${R(x.avg)}</td></tr>`).join('')}</table>
<div class="m">exits ${E(JSON.stringify(b.reasons))} · sides ${E(Object.entries(b.sides).map(([k,v])=>k+' '+v.n+' '+R(v.avg)).join(', '))}</div>
<div class="m">best ${E(Object.entries(b.best).map(([k,v])=>k+' '+R(v)).join(', '))} · worst ${E(Object.entries(b.worst).map(([k,v])=>k+' '+R(v)).join(', '))}</div></div>`}
async function t(){let s;try{s=await(await fetch('state.json',{cache:'no-store'})).json()}catch(x){document.getElementById('st').textContent='bot not answering';return}
document.getElementById('st').textContent=`${s.status} · last scan ${s.last_poll} · ${s.quoted} stocks in ${s.poll_ms} ms · scans ${s.polls} · errors last 10 min ${s.errors_10m} (today ${s.errors}) · ${s.entries_open?'new entries OPEN until '+s.session.entries_until:'new entries CLOSED (after '+s.session.entries_until+'), exits run to '+s.session.flat_at}`;
document.getElementById('rules').textContent=s.rules;const m=s.main,M=s.MAIN||{},S=s.SHADOW||{},RS=s.RESEARCH||{};let h='';const ms=s.mains||[];if(!s.entries_open)h+=`<div class="card w12" style="border-color:#d29922"><b style="color:#d29922">NEW ENTRIES CLOSED</b> <span class="m">- new trades are taken 09:20-${s.session.entries_until} only and all positions close at ${s.session.flat_at}, before Groww's 15:20 square-off. Open trades are still managed. Trading resumes at 09:20 on the next market day.</span></div>`;
h+=`<div class="card k"><div class="l">Main P&L today</div><div class="v ${C(M.net)}">${R(M.net??0)}</div></div><div class="card k"><div class="l">Main trades / win</div><div class="v">${M.trades??0} · ${M.win_pct??0}%</div></div>
<div class="card k"><div class="l">Main open (${ms.length}/${s.settings.main_max})</div><div class="v ${C(ms.reduce((a,b)=>a+(b.pnl_rs||0),0))}">${ms.length?R(ms.reduce((a,b)=>a+(b.pnl_rs||0),0)):'flat'}</div></div><div class="card k"><div class="l">Shadow (quality) P&L</div><div class="v ${C(S.net)}">${R(S.net??0)}</div></div>
<div class="card k"><div class="l">Shadow trades / win</div><div class="v">${S.trades??0} · ${S.win_pct??0}%</div></div><div class="card k"><div class="l">Research log (rejected)</div><div class="v ${C(RS.net)}">${R(RS.net??0)}</div><div class="m">${RS.trades??0} trades · win ${RS.win_pct??0}% · not your P&L</div></div>`;
for(const m of ms){const lo=Math.min(m.stop,m.target,m.last,m.entry),hi=Math.max(m.stop,m.target,m.last,m.entry),x=v=>((v-lo)/(hi-lo||1)*100).toFixed(1);
h+=`<div class="card w6"><h3>Main position · ₹50,000 (₹10,000 × 5)</h3><div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap">
<div>${P(m.side)} <span class="big">${E(m.sym)}</span> <span class="m">${E(m.how||'')}</span></div><div class="big ${C(m.pnl_rs)}">${R(m.pnl_rs)} <span style="font-size:15px">(${m.pnl_pct}%)</span></div></div>
<div>entry <b>${m.entry}</b> · now <b>${m.last}</b> · stop <b class="r">${m.stop}</b> · target <b class="g">${m.target}</b> · ${Math.floor(m.left_s/60)}:${String(m.left_s%60).padStart(2,'0')} left · conf ${m.p}</div>
<div class="bar"><div class="z" style="left:${x(Math.min(m.stop,m.entry))}%;width:${Math.abs(x(m.entry)-x(m.stop))}%;background:#4a1616"></div><div class="z" style="left:${x(Math.min(m.entry,m.target))}%;width:${Math.abs(x(m.target)-x(m.entry))}%;background:#123d22"></div><div class="dot" style="left:${x(m.last)}%"></div></div></div>`}
if(!ms.length)h+=`<div class="card w12"><h3>Main positions</h3><span class="m">flat · up to ${s.settings.main_max} at once; entry needs confidence ≥ ${s.settings.main_p} and an order book with conviction (|buyers − sellers| ≥ ${s.settings.book_min} of the book)</span></div>`;
h+=`<div class="card w6"><h3>Live screener · moved ≥1% in the last 5 minutes</h3><table><tr><th>stock</th><th>5 min</th><th>day</th><th>price</th><th>₹ cr today</th></tr>${s.movers.map(x=>`<tr><td>${E(x.sym)}</td><td class="${C(x.r5)}">${x.r5>0?'+':''}${x.r5}%</td><td class="${C(x.day)}">${x.day}%</td><td>${x.ltp}</td><td>${x.turn_cr}</td></tr>`).join('')||'<tr><td class="m" colspan=5>none right now</td></tr>'}</table></div>`;
h+=`<div class="card w6"><h3>Signals (model decision)</h3><table><tr><th>time</th><th>stock</th><th>5 min</th><th>side</th><th>conf</th><th>similar lost</th><th>book</th><th></th></tr>${s.signals.map(c=>`<tr><td class="m">${c.hm}</td><td>${E(c.sym)}</td><td class="${C(c.r5)}">${c.r5}%</td><td>${P(c.side)}</td><td>${c.p}</td><td>${Math.round(100*c.loss_share)}%</td><td class="${C(c.book)}">${c.book}</td><td>${c.veto?'<span class="r">veto</span>':''}</td></tr>`).join('')}</table></div>`;
h+=book('Main book (up to 4 at once)',s.MAIN,'#3fb950')+book('Shadow book (quality signals beyond the 4 MAIN slots)',s.SHADOW,'#58a6ff')+book('Research log: REJECTED weak signals (not your P&L, kept for learning)',s.RESEARCH,'#8b949e');
h+=`<div class="card w12"><h3>Open shadow + research trades (${s.shadow_open.length})</h3><table><tr><th>book</th><th>stock</th><th>side</th><th>entry</th><th>now</th><th>P&L</th><th>%</th><th>stop</th><th>conf</th><th>left</th></tr>${s.shadow_open.map(o=>`<tr><td class="m">${o.book}</td><td>${E(o.sym)}</td><td>${P(o.side)}</td><td>${o.entry}</td><td>${o.last}</td><td class="${C(o.pnl_rs)}">${R(o.pnl_rs)}</td><td class="${C(o.pnl_pct)}">${o.pnl_pct}%</td><td>${o.stop}${o.locked?' 🔒':''}</td><td>${o.p}</td><td>${Math.floor(o.left_s/60)}m</td></tr>`).join('')}</table></div>`;
const cl=[...((s.MAIN||{}).closed||[]),...((s.SHADOW||{}).closed||[])].sort((a,b)=>a.exit_hm<b.exit_hm?1:-1).slice(0,25);
h+=`<div class="card w12"><h3>Closed trades</h3><table><tr><th>book</th><th>stock</th><th>side</th><th>conf</th><th>in</th><th>out</th><th>entry</th><th>exit</th><th>why</th><th>net</th></tr>${cl.map(r=>`<tr><td>${r.book}</td><td>${E(r.sym)}</td><td>${P(r.side)}</td><td>${r.p}</td><td class="m">${r.entry_hm}</td><td class="m">${r.exit_hm}</td><td>${r.entry}</td><td>${r.exit}</td><td>${r.reason}</td><td class="${C(r.net_rs)}">${R(r.net_rs)}</td></tr>`).join('')}</table></div>`;
h+=`<div class="card w12"><h3>Log</h3>${s.log.slice().reverse().map(l=>'<div class="m">'+E(l)+'</div>').join('')}</div>`;document.getElementById('g').innerHTML=h}
t();setInterval(t,2000)</script></body></html>"""


def serve(bot, port=8780):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/state.json"):
                f = bot.out / "scr_state.json"
                body, ct = (f.read_bytes() if f.exists() else b"{}"), "application/json"
            else:
                body, ct = PAGE.encode("utf-8"), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    b = Bot()
    serve(b)
    b.run()
