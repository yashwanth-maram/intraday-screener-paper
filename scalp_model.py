r"""Scalp model for the user's own trading rules (14 Dec 2026). PAPER / RESEARCH ONLY.

User's rules: Rs 10,000 x 5 = Rs 50,000 per trade, ONE trade at a time, BUY or SHORT, short holds:
  take profit around +1% (= +5% on capital); if it keeps running, keep it and close around +2-3%.
Exit rule used everywhere (fixed in advance):
  entry   next bar open after the signal bar (+ 0.05% slippage per side, Groww charges)
  stop    -0.7% from entry
  at +1.0% the stop moves to +0.6% (profit locked), then trails 0.5% below the best price; hard exit at +3.0%
  time    15 minutes at most; flat by 15:14
  same bar touches stop and target -> stop first (conservative)
Candidates (screener-like, both sides): at a bar close 09:20-14:50, |1-min move| >= 0.5% or |3-min move| >= 1.0%,
  volume of the bar >= 2x its last-30-bar average, at least Rs 2 crore traded so far today.
  Each candidate is a BUY row and a SHORT row; the model learns which side works.
Features (all also computable live from 20-second quote snapshots): 1/3/5/15-min moves, day move, gap, distance
  from VWAP, from day high/low, volume surge 1/3 bars, minutes since open, range of the last 15 min, position in it.
  Direction-aligned (multiplied by the side) so one model serves both sides.
Model: LightGBM classifier P(net > 0); trained on all days but the last 7, tested on the last 7 unseen days.
Reports AUC, accuracy, confusion matrix, precision/recall by confidence, Rs per trade per confidence band, and a
one-trade-at-a-time simulation (highest confidence when flat) on the unseen days.
Usage: python scalp_model.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
SIZE, SLIP = 50_000, 0.0005
STOP, LOCK_AT, LOCK, TRAIL, CAP, MAXB = 0.007, 0.010, 0.006, 0.005, 0.030, 15
FEATS = ["a_r1", "a_r3", "a_r5", "a_r15", "a_day", "a_gap", "a_vwap", "a_hi", "a_lo", "vs1", "vs3", "tod", "rng15",
         "pos15"]


def _low():
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def simulate(side, i0, O, H, L, C, n_end):
    """Enter at O[i0]; returns (exit price, bars, reason) under the fixed exit rule."""
    e = O[i0]
    stop = e * (1 - side * STOP)
    best = e
    locked = False
    for j in range(i0, min(n_end, i0 + MAXB)):
        hi, lo = H[j], L[j]
        adverse = lo if side > 0 else hi
        if (adverse <= stop) if side > 0 else (adverse >= stop):
            px = stop if j == i0 else (min(stop, O[j]) if side > 0 else max(stop, O[j]))
            return px, j - i0 + 1, "LOCK" if locked else "STOP"
        fav = hi if side > 0 else lo
        if (fav >= e * (1 + CAP)) if side > 0 else (fav <= e * (1 - CAP)):
            return e * (1 + side * CAP), j - i0 + 1, "CAP3"
        best = max(best, fav) if side > 0 else min(best, fav)
        if not locked and ((best >= e * (1 + LOCK_AT)) if side > 0 else (best <= e * (1 - LOCK_AT))):
            locked = True
        if locked:
            trail = best * (1 - side * TRAIL)
            lockp = e * (1 + side * LOCK)
            stop = max(trail, lockp) if side > 0 else min(trail, lockp)
    j = min(n_end, i0 + MAXB) - 1
    return C[j], j - i0 + 1, "TIME"


def net_rs(side, e, px):
    from costs import intraday
    qty = int(SIZE // e)
    buy, sell = (e, px) if side > 0 else (px, e)
    return (sell - buy) * qty - intraday(buy * qty, sell * qty) - SLIP * (buy + sell) * qty


def features_from_series(C, V, Hs, Ls, i, dopen, pc, cumpv, cumv, dhi, dlo, mi):
    """Features at bar i from arrays of closes/volumes/highs/lows (oldest first) + day facts; side-free."""
    c = C[i]

    def ret(k):
        return 100 * (c / C[i - k] - 1) if i - k >= 0 and C[i - k] > 0 else np.nan
    v30 = np.mean(V[max(0, i - 30):i]) if i > 0 else np.nan
    h15, l15 = np.max(Hs[max(0, i - 14):i + 1]), np.min(Ls[max(0, i - 14):i + 1])
    vw = cumpv / cumv if cumv > 0 else c
    return dict(r1=ret(1), r3=ret(3), r5=ret(5), r15=ret(15), day=100 * (c / pc - 1) if pc else np.nan,
                gap=100 * (dopen / pc - 1) if pc else np.nan, vwap=100 * (c / vw - 1), hi=100 * (c / dhi - 1),
                lo=100 * (c / dlo - 1), vs1=V[i] / v30 if v30 and v30 > 0 else np.nan,
                vs3=np.mean(V[max(0, i - 2):i + 1]) / v30 if v30 and v30 > 0 else np.nan, tod=mi / 375,
                rng15=100 * (h15 / l15 - 1) if l15 > 0 else np.nan, pos15=(c - l15) / (h15 - l15) if h15 > l15 else 0.5)


def align(f, side):
    return dict(a_r1=side * f["r1"], a_r3=side * f["r3"], a_r5=side * f["r5"], a_r15=side * f["r15"],
                a_day=side * f["day"], a_gap=side * f["gap"], a_vwap=side * f["vwap"],
                a_hi=f["hi"] if side > 0 else -f["lo"], a_lo=f["lo"] if side > 0 else -f["hi"],
                vs1=f["vs1"], vs3=f["vs3"], tod=f["tod"], rng15=f["rng15"],
                pos15=f["pos15"] if side > 0 else 1 - f["pos15"])


def stock(path):
    d = pd.read_parquet(path)
    hm = d.index.strftime("%H:%M")
    d = d[(hm >= "09:15") & (hm <= "15:14")]
    out, pc = [], None
    for day, g in d.groupby(d.index.date):
        O, H, L, C, V = (g[k].to_numpy(float) for k in "OHLCV")
        t = g.index.strftime("%H:%M").to_numpy()
        n = len(C)
        if n < 300:
            pc = C[-1] if n else pc
            continue
        tp = (H + L + C) / 3
        cumpv, cumv = np.cumsum(tp * V), np.cumsum(V)
        dhi, dlo = np.maximum.accumulate(H), np.minimum.accumulate(L)
        tv = np.cumsum(C * V)
        last = -99
        for i in range(5, n - 2):
            if not ("09:20" <= t[i] <= "14:50") or tv[i] < 2e7 or i - last < 3:
                continue
            r1 = C[i] / C[i - 1] - 1
            r3 = C[i] / C[i - 3] - 1
            if not (abs(r1) >= 0.005 or abs(r3) >= 0.010):
                continue
            v30 = V[max(0, i - 30):i].mean()
            if not (v30 > 0 and V[i] >= 2 * v30):
                continue
            last = i
            mi = (int(t[i][:2]) - 9) * 60 + int(t[i][3:]) - 15
            f = features_from_series(C, V, H, L, i, O[0], pc, cumpv[i], cumv[i], dhi[i], dlo[i], mi)
            for side in (1, -1):
                px, bars, why = simulate(side, i + 1, O, H, L, C, n)
                r = dict(sym=path.stem, day=str(day), hm=t[i], side=side, mv=100 * (r1 if abs(r1) >= 0.005 else r3),
                         bars=bars, why=why, net=net_rs(side, O[i + 1], px))
                r.update(align(f, side))
                out.append(r)
        pc = C[-1]
    return out


def main():
    paths = sorted((ROOT / "data" / "m1").glob("*.parquet"))
    with ProcessPoolExecutor(4, initializer=_low) as ex:
        rows = [r for part in ex.map(stock, paths, chunksize=10) for r in part]
    D = pd.DataFrame(rows)
    D = D[D.day >= "2026-11-13"].reset_index(drop=True)        # same window for all 761 stocks
    D["win"] = (D.net > 0).astype(int)
    D.to_parquet(ROOT / "data" / "scalp_rows.parquet")
    import lightgbm as lgb
    from sklearn.metrics import confusion_matrix, roc_auc_score
    days = sorted(D.day.unique())
    test = set(days[-7:])
    tr, te = D[~D.day.isin(test)], D[D.day.isin(test)].copy()
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)
    m.fit(tr[FEATS], tr.win)
    te["p"] = m.predict_proba(te[FEATS])[:, 1]
    out = []
    P = out.append
    P("SCALP MODEL - user's rules (Rs 50,000, stop -0.7%, lock at +1% -> +0.6%, trail 0.5%, cap +3%, max 15 min)")
    P(f"{len(D):,} candidate rows ({len(D) // 2:,} screener signals x BUY/SHORT), {D.sym.nunique()} stocks, {len(days)} days "
      f"{days[0]}..{days[-1]}; train {len(days) - 7} days, TEST (unseen) {min(test)}..{max(test)}")
    P(f"Base rates: BUY rows win {100 * D[D.side > 0].win.mean():.0f}% avg Rs {D[D.side > 0].net.mean():+.0f}; "
      f"SHORT rows win {100 * D[D.side < 0].win.mean():.0f}% avg Rs {D[D.side < 0].net.mean():+.0f}; exit reasons "
      f"{(D.why.value_counts(normalize=True) * 100).round(0).to_dict()}")
    auc = roc_auc_score(te.win, te.p)
    P(f"UNSEEN DAYS: AUC {auc:.3f} (0.5 = coin flip)")
    for thr in (0.5, 0.55, 0.6, 0.65, 0.7):
        pred = (te.p >= thr).astype(int)
        cm = confusion_matrix(te.win, pred, labels=[0, 1])
        tn, fp, fn, tp_ = cm.ravel()
        acc = (tp_ + tn) / cm.sum()
        prec = tp_ / (tp_ + fp) if tp_ + fp else float("nan")
        rec = tp_ / (tp_ + fn) if tp_ + fn else float("nan")
        s = te[te.p >= thr]
        P(f"  confidence >= {thr:.2f}: trades {len(s):5d}  accuracy {100 * acc:4.1f}%  precision (wins among taken) "
          f"{100 * prec:4.1f}%  recall {100 * rec:4.1f}%  avg Rs {s.net.mean() if len(s) else float('nan'):+6.0f}  "
          f"confusion [[TN {tn} FP {fp}] [FN {fn} TP {tp_}]]")
    te["band"] = pd.cut(te.p, [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
    g = te.groupby("band", observed=True).agg(n=("net", "size"), win_pct=("win", lambda x: 100 * x.mean()),
                                               avg_rs=("net", "mean"))
    P("Confidence bands on unseen days (calibration: does higher confidence win more?):")
    P("  " + g.round(1).to_string().replace("\n", "\n  "))
    for thr in (0.55, 0.6, 0.65):
        res = []
        for d, g2 in te[te.p >= thr].sort_values(["day", "hm", "p"], ascending=[True, True, False]).groupby("day"):
            free = "00:00"
            for _, r in g2.iterrows():
                if r.hm < free:
                    continue
                res.append((d, r.net))
                h, mi = int(r.hm[:2]), int(r.hm[3:]) + int(r.bars) + 1
                free = f"{h + mi // 60:02d}:{mi % 60:02d}"
        R = pd.DataFrame(res, columns=["day", "net"])
        if len(R):
            bd = R.groupby("day").net.sum()
            P(f"ONE TRADE AT A TIME (confidence >= {thr}): {len(R)} trades on {R.day.nunique()} days, avg Rs {R.net.mean():+.0f}, "
              f"win {100 * (R.net > 0).mean():.0f}%, total Rs {R.net.sum():+,.0f}, days positive {int((bd > 0).sum())}/{len(bd)}, "
              f"per day {', '.join(f'{x:+.0f}' for x in bd.values)}")
    imp = pd.Series(m.feature_importances_, index=FEATS).sort_values(ascending=False)
    P("Model leans on: " + ", ".join(f"{k} {v}" for k, v in imp.head(8).items()))
    m.fit(D[FEATS], D.win)                                         # final model on all days, for the live screener
    m.booster_.save_model(str(ROOT / "data" / "scalp_model.txt"))
    txt = "\n".join(out)
    (ROOT / "reports" / "scalp_model.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
