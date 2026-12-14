r"""Live 1-minute bars for the paper bot (Master Prompt v2, 10.2). PAPER ONLY: the token is the read-only Analytics
Token (it cannot trade) and this project has no order code.

LiveFeed: Upstox Market Data Feed V3 through the official SDK, mode "full". Facts from the official docs and the live
test of 11 Dec 2026: each message carries the last price, 5-level depth and the FINISHED 1-minute candle "I1" of the
minute that just ended (it arrives about 1.2 s after that minute ends and matched Upstox's 1-minute history 19/19);
stocks that do not trade send nothing; every message has the exchange time (currentTs), used as the clock because this
PC's clock was about 1.8 s slow.
ReplayFeed: plays a past day from data/m1 through the same interface, to test the bot outside market hours.
backfill(): today's finished 1-minute candles so far from Upstox's intraday candle API (after a start or a reconnect).
"""
import datetime as dt
import statistics
import threading
import time
from collections import deque
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def token():
    """Read-only Upstox Analytics Token: secrets/ on this PC, or the UPSTOX_TOKEN environment variable (GitHub secret)."""
    import os
    f = ROOT / "secrets" / "upstox_analytics_token.txt"
    return f.read_text().strip() if f.exists() else os.environ["UPSTOX_TOKEN"].strip()


def api_client():
    import upstox_client
    cfg = upstox_client.Configuration()
    cfg.access_token = token()
    return upstox_client.ApiClient(cfg)


def label(ts):
    """Epoch seconds of a minute start -> (date, 'HH:MM') in IST."""
    t = dt.datetime.fromtimestamp(ts, IST)
    return t.date(), t.strftime("%H:%M")


def minute_ts(day, hm):
    return int(dt.datetime.combine(day, dt.time(int(hm[:2]), int(hm[3:])), IST).timestamp())


class LiveFeed:
    def __init__(self, keys_by_sym):
        self.sym_of = {k: s for s, k in keys_by_sym.items()}
        self.keys = list(keys_by_sym.values())
        self.lock = threading.Lock()
        self.bars, self.quote, self.ltp = {}, {}, {}
        self.offset = deque(maxlen=600)
        self.msgs, self.last_msg, self.connected = 0, 0.0, False
        self.events = deque(maxlen=300)
        self.streamer = None
        self.last_reconnect = 0.0          # last time the SDK said it is retrying by itself

    def _event(self, kind, *args):
        self.events.append((self.now(), kind, " ".join(str(a) for a in args)[:200]))
        if kind == "open":
            self.connected = True
        elif kind in ("close", "autoReconnectStopped"):
            self.connected = False
        elif kind == "reconnecting":
            self.last_reconnect = time.time()

    def start(self):
        import upstox_client
        self.streamer = upstox_client.MarketDataStreamerV3(api_client(), self.keys, "full")
        for ev in ("open", "close", "error", "reconnecting", "autoReconnectStopped"):
            self.streamer.on(ev, lambda *a, ev=ev: self._event(ev, *a))
        st = self.streamer                                   # 14 Dec 2026: the SDK turns every message into a dict
        st.handle_message = lambda ws, msg: self._on_pb(st.decode_protobuf(msg))   # (MessageToDict, slow Python):
        # with 761 stocks it fell ~60 s behind. Read the decoded protobuf (C, upb) directly instead; same values.
        self.streamer.auto_reconnect(True, 10, 12)          # the SDK retries every 10 s, 12 times (2 minutes)
        self.streamer.connect()

    def _close_old(self):
        """Close the current connection completely, its own retry loop included (Upstox allows 2 connections per
        user; on 11 Dec 2026 leftover retry loops plus new connections were refused with 403 Forbidden)."""
        s = self.streamer
        if s is None:
            return
        s.enable_auto_reconnect = False
        try:
            s.disconnect()
        except Exception:
            pass

    def restart(self):
        """Watchdog: close the old connection, then open exactly one new one."""
        self._close_old()
        self._event("watchdog_restart")
        self.start()

    def stop(self):
        self._close_old()

    def backfill(self, keys_by_sym, before_ts):
        return backfill(keys_by_sym, before_ts)

    def _off(self):
        return statistics.median(self.offset) if self.offset else 0.0

    def now(self):
        """Exchange time in epoch seconds (this PC's clock corrected by the feed's own timestamps)."""
        return time.time() + self._off()

    def _on_pb(self, m):
        """Fast path: the decoded FeedResponse protobuf, read field by field (same values as _on_msg's dict)."""
        pc = time.time()
        with self.lock:
            self.msgs += 1
            self.last_msg = pc
            if m.currentTs:
                self.offset.append(m.currentTs / 1000 - pc)
            ex = pc + self._off()
            for k, f in m.feeds.items():
                sym = self.sym_of.get(k)
                if sym is None:
                    continue
                ff = f.fullFeed
                if ff.HasField("marketFF"):
                    x = ff.marketFF
                    lvl = x.marketLevel.bidAskQuote
                    if len(lvl):
                        self.quote[sym] = (float(lvl[0].bidP), float(lvl[0].askP), ex,
                                           float(sum(q.bidQ for q in lvl)), float(sum(q.askQ for q in lvl)),
                                           float(x.tbq), float(x.tsq))
                elif ff.HasField("indexFF"):
                    x = ff.indexFF
                else:
                    continue
                if x.HasField("ltpc") and x.ltpc.ltp:
                    self.ltp[sym] = float(x.ltpc.ltp)
                for o in x.marketOHLC.ohlc:
                    if o.interval != "I1":
                        continue
                    ts = int(o.ts) // 1000
                    vals = [float(o.open), float(o.high), float(o.low), float(o.close), float(o.vol)]
                    v = self.bars.get((sym, ts))
                    if v is None:
                        self.bars[(sym, ts)] = vals + [ex]
                    else:
                        v[:5] = vals

    def _on_msg(self, m):
        pc = time.time()
        with self.lock:
            self.msgs += 1
            self.last_msg = pc
            cts = m.get("currentTs")
            if cts:
                self.offset.append(int(cts) / 1000 - pc)
            ex = pc + self._off()
            for k, f in (m.get("feeds") or {}).items():
                sym = self.sym_of.get(k)
                if sym is None:
                    continue
                ff = f.get("fullFeed") or {}
                x = ff.get("marketFF") or ff.get("indexFF") or {}
                lvl = (x.get("marketLevel") or {}).get("bidAskQuote") or []
                if lvl:                                         # best bid/ask, time, then the book (LAB features):
                    bq = sum(float(l.get("bidQ", 0) or 0) for l in lvl)     # 5-level bid quantity
                    aq = sum(float(l.get("askQ", 0) or 0) for l in lvl)     # 5-level ask quantity
                    self.quote[sym] = (float(lvl[0].get("bidP", 0) or 0), float(lvl[0].get("askP", 0) or 0), ex,
                                       bq, aq, float(x.get("tbq", 0) or 0), float(x.get("tsq", 0) or 0))
                lt = (x.get("ltpc") or {}).get("ltp")
                if lt is not None:
                    self.ltp[sym] = float(lt)
                for o in (x.get("marketOHLC") or {}).get("ohlc") or []:
                    if o.get("interval") != "I1":
                        continue
                    ts = int(o["ts"]) // 1000
                    vals = [float(o.get("open", 0) or 0), float(o.get("high", 0) or 0), float(o.get("low", 0) or 0),
                            float(o.get("close", 0) or 0), float(o.get("vol", 0) or 0)]
                    v = self.bars.get((sym, ts))
                    if v is None:
                        self.bars[(sym, ts)] = vals + [ex]
                    else:
                        v[:5] = vals

    def have(self, ts):
        """Stocks whose bar of minute ts is already here (nothing is removed)."""
        with self.lock:
            return {s for (s, t) in self.bars if t == ts}

    def inject(self, rows):
        """Re-fetched bars {(sym, ts): [O, H, L, C, V]} for minutes not yet taken; a bar the feed already has wins."""
        with self.lock:
            ex = time.time() + self._off()
            for k, v in rows.items():
                if k not in self.bars:
                    self.bars[k] = list(v[:5]) + [ex]

    def take(self, ts):
        """Remove and return the bars of minute ts ({sym: [O, H, L, C, V, first_seen]}) and any older late bars."""
        with self.lock:
            cur, late = {}, []
            for (sym, t) in [k for k in self.bars if k[1] <= ts]:
                v = self.bars.pop((sym, t))
                if t == ts:
                    cur[sym] = v
                else:
                    late.append((t, sym, v))
            return cur, sorted(late)

    def health(self):
        with self.lock:
            return dict(connected=self.connected, messages=self.msgs,
                        last_message_age_s=round(time.time() - self.last_msg, 1) if self.last_msg else None,
                        clock_offset_s=round(self._off(), 2), quotes=len(self.quote),
                        events=[(label(int(t))[1], k, x) for t, k, x in list(self.events)[-8:]])


class ReplayFeed:
    """A past day from data/m1, played as if live. speed = minutes per real second (0 = as fast as possible)."""

    def __init__(self, keys_by_sym, day, speed=0.0, src=ROOT / "data" / "m1", drop=None):
        self.day, self.speed = day, speed
        self.last_reconnect = 0.0
        self.bars, self.quote, self.ltp, self.events = {}, {}, {}, deque(maxlen=50)
        a, z = pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(days=1)
        for sym in keys_by_sym:
            f = Path(src) / f"{sym}.parquet"
            if not f.exists():
                continue
            b = pd.read_parquet(f, filters=[("ts", ">=", a), ("ts", "<", z)])
            for t, r in zip(b.index, b.itertuples()):
                ts = int(t.tz_localize(IST).timestamp())
                self.bars[(sym, ts)] = [r.O, r.H, r.L, r.C, float(r.V), ts + 61.2]
                self.quote[sym] = (r.C * 0.9997, r.C * 1.0003, ts + 61.2)
        self.full = {k: list(v) for k, v in self.bars.items()}     # what an intraday back-fill would return
        if drop:                                                   # test: minutes that never arrive (a data gap)
            a_, z_ = minute_ts(day, drop[0]), minute_ts(day, drop[1])
            for k in [k for k in self.bars if a_ <= k[1] <= z_]:
                del self.bars[k]
        self.t_start = minute_ts(day, "09:15")
        self.connected, self.msgs, self.last_msg = True, len(self.bars), time.time()

    def start(self):
        self.t0 = time.time()

    def restart(self):
        pass

    def stop(self):
        pass

    def now(self):
        if not self.speed:
            return 4e9
        return self.t_start + (time.time() - self.t0) * 60 * self.speed

    def take(self, ts):
        cur = {s: self.bars.pop((s, t)) for (s, t) in [k for k in self.bars if k[1] == ts]}
        return cur, []

    def have(self, ts):
        return {s for (s, t) in self.bars if t == ts}

    def inject(self, rows):
        for k, v in rows.items():
            if k not in self.bars:
                self.bars[k] = list(v[:5]) + [k[1] + 61.2]

    def backfill(self, keys_by_sym, before_ts):
        out = {}
        for (s, t), v in self.full.items():
            if t < before_ts:
                out.setdefault(s, []).append((t, *v[:5]))
        return {s: pd.DataFrame(sorted(r), columns=["ts", "O", "H", "L", "C", "V"]) for s, r in out.items()}

    def health(self):
        return dict(connected=True, messages=self.msgs, last_message_age_s=0.0, clock_offset_s=0.0, quotes=len(self.quote),
                    events=[("--:--", "replay", f"replaying {self.day}")])


_REQ = deque()                 # request times of this process (Upstox: <= 2,000 per 30 minutes)
BUDGET_30MIN = 1600            # leaves room for one other small job (e.g. a 361-stock history download)


def _budget():
    """Wait until this process has made fewer than BUDGET_30MIN requests in the last 30 minutes."""
    while True:
        now = time.time()
        while _REQ and _REQ[0] < now - 1800:
            _REQ.popleft()
        if len(_REQ) < BUDGET_30MIN:
            _REQ.append(now)
            return
        time.sleep(max(1.0, _REQ[0] + 1800 - now))


def backfill(keys_by_sym, before_ts, throttle=0.25):
    """Today's finished 1-minute candles before minute `before_ts`, for every stock: {sym: DataFrame(ts, O..V)}."""
    import upstox_client
    import jumps_data as J
    api = upstox_client.HistoryV3Api()
    out = {}
    for sym, key in keys_by_sym.items():
        for attempt in range(3):
            _budget()
            J._throttle(throttle)
            try:
                r = api.get_intra_day_candle_data(key, "minutes", "1", _request_timeout=(5, 15))
                d = pd.DataFrame(r.data.candles or [], columns=["ts", "O", "H", "L", "C", "V", "oi"]).drop(columns="oi")
                d["ts"] = pd.to_datetime(d.ts).map(lambda x: int(x.timestamp()))
                out[sym] = d[d.ts < before_ts].sort_values("ts")
                break
            except Exception as e:
                if getattr(e, "status", None) in (400, 404):
                    break
                time.sleep(2 * (attempt + 1))
    return out
