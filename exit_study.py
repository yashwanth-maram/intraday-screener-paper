r"""Exit study + signal mining for the live screener trigger (user request 14 Dec 2026). PAPER / RESEARCH ONLY.

Trigger = the live scr_bot rule: a stock's 1-minute close is >= 1% above or below its close 5 minutes earlier,
09:20-14:50, >= Rs 1 crore traded so far today, price >= 20, at most one trigger per stock per 10 minutes.
Both sides are simulated: FOLLOW (trade in the direction of the 5-minute move) and FADE (against it).
Entry at the next 1-minute bar's open; Rs 50,000; Groww charges + 0.05% slippage per side; stop first when a bar
touches both; flat by 15:14. Exit variants:
  TRAIL   stop 0.7%, at +1% lock +0.6% then trail 0.5%, cap 3%, 15 min   (the live rule until now)
  TP1     take profit +1.0% at once, stop 0.7%, 15 min
  TP075   take profit +0.75%, stop 0.7%, 15 min
  TP05    take profit +0.5%, stop 0.5%, 15 min
  TP1S1   take profit +1.0%, stop 1.0%, 15 min
  VOL     stop = max(0.7%, 1.5 x avg 1-min range of the last 15 bars), take profit = max(1%, 2 x that), 15 min
Then signal mining on the unseen last 7 days: which numbers known at the trigger separate wins from losses
(quintile tables + LightGBM importance), model confidence bands, confusion matrix, one-trade-at-a-time result.
Usage: python exit_study.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
SIZE, SLIP = 50_000, 0.0005
VARIANTS = ["TRAIL", "TP1", "TP075", "TP05", "TP1S1", "VOL"]


def _low():
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def sim(side, i0, O, H, L, C, n, stop_p, tp_p, trail, maxb=15):
    e = O[i0]
    stop = e * (1 - side * stop_p)
    best, locked = e, False
    for j in range(i0, min(n, i0 + maxb)):
        adv = L[j] if side > 0 else H[j]
        if (adv <= stop) if side > 0 else (adv >= stop):
            return stop if j == i0 else (min(stop, O[j]) if side > 0 else max(stop, O[j]))
        fav = H[j] if side > 0 else L[j]
        if not trail:
            if (fav >= e * (1 + tp_p)) if side > 0 else (fav <= e * (1 - tp_p)):
                return e * (1 + side * tp_p)
            continue
        if (fav >= e * 1.03) if side > 0 else (fav <= e * 0.97):
            return e * (1 + side * 0.03)
        best = max(best, fav) if side > 0 else min(best, fav)
        if not locked and ((best >= e * 1.01) if side > 0 else (best <= e * 0.99)):
            locked = True
        if locked:
            tr, lk = best * (1 - side * 0.005), e * (1 + side * 0.006)
            stop = max(tr, lk) if side > 0 else min(tr, lk)
    return C[min(n, i0 + maxb) - 1]


def net(side, e, px):
    from costs import intraday
    q = int(SIZE // e)
    b, s = (e, px) if side > 0 else (px, e)
    return (s - b) * q - intraday(b * q, s * q) - SLIP * (b + s) * q


def stock(path):
    d = pd.read_parquet(path)
    d = d[d.index >= "2026-11-12"]
    hm = d.index.strftime("%H:%M")
    d = d[(hm >= "09:15") & (hm <= "15:14")]
    out, pc = [], None
    for day, g in d.groupby(d.index.date):
        O, H, L, C, V = (g[k].to_numpy(float) for k in "OHLCV")
        t = g.index.strftime("%H:%M").to_numpy()
        n = len(C)
        if n < 300 or str(day) < "2026-11-13":
            pc = C[-1] if n else pc
            continue
        tv = np.cumsum(C * V)
        cumpv, cumv = np.cumsum((H + L + C) / 3 * V), np.cumsum(V)
        dhi, dlo = np.maximum.accumulate(H), np.minimum.accumulate(L)
        last = -99
        for i in range(15, n - 2):
            if not ("09:20" <= t[i] <= "14:50") or tv[i] < 1e7 or C[i] < 20 or i - last < 10:
                continue
            r5 = C[i] / C[i - 5] - 1
            if abs(r5) < 0.01:
                continue
            last = i
            mv = 1 if r5 > 0 else -1
            rng = np.mean((H[i - 14:i + 1] - L[i - 14:i + 1]) / C[i - 14:i + 1])
            v30 = V[max(0, i - 30):i].mean()
            f = dict(sym=path.stem, day=str(day), hm=t[i], mv=mv, r5=100 * r5 * mv, r1=100 * (C[i] / C[i - 1] - 1) * mv,
                     r15=100 * (C[i] / C[i - 15] - 1) * mv, day_move=100 * (C[i] / pc - 1) * mv if pc else np.nan,
                     gap=100 * (O[0] / pc - 1) * mv if pc else np.nan,
                     vwap=100 * (C[i] / (cumpv[i] / cumv[i]) - 1) * mv if cumv[i] > 0 else np.nan,
                     from_high=100 * (C[i] / dhi[i] - 1), from_low=100 * (C[i] / dlo[i] - 1), rng1=100 * rng,
                     vol_surge=V[i] / v30 if v30 > 0 else np.nan, vol5=V[i - 4:i + 1].sum() / (5 * v30) if v30 > 0 else np.nan,
                     tod=(int(t[i][:2]) - 9) * 60 + int(t[i][3:]) - 15, turn_cr=tv[i] / 1e7,
                     clv=(C[i] - L[i]) / (H[i] - L[i]) if H[i] > L[i] else 0.5)
            for side, tag in ((mv, "F"), (-mv, "D")):            # F = follow the move, D = fade it
                e = O[i + 1]
                vs, vt = max(0.007, 1.5 * rng), max(0.01, 2 * rng)
                for name, sp, tp, tr in (("TRAIL", 0.007, 0.03, True), ("TP1", 0.007, 0.01, False),
                                         ("TP075", 0.007, 0.0075, False), ("TP05", 0.005, 0.005, False),
                                         ("TP1S1", 0.01, 0.01, False), ("VOL", vs, vt, False)):
                    f[f"{tag}_{name}"] = net(side, e, sim(side, i + 1, O, H, L, C, n, sp, tp, tr))
            out.append(f)
        pc = C[-1]
    return out


def main():
    paths = sorted((ROOT / "data" / "m1").glob("*.parquet"))
    with ProcessPoolExecutor(4, initializer=_low) as ex:
        rows = [r for part in ex.map(stock, paths, chunksize=10) for r in part]
    D = pd.DataFrame(rows)
    D.to_parquet(ROOT / "data" / "exit_study_rows.parquet")
    days = sorted(D.day.unique())
    out = []
    P = out.append
    P(f"EXIT STUDY - trigger >= 1% in 5 min (live rule), {len(D):,} triggers, {D.sym.nunique()} stocks, {len(days)} days "
      f"{days[0]}..{days[-1]}; Rs 50,000, charges + 0.05% slippage per side")
    P(f"{'exit':6s} | {'FOLLOW the move':38s} | {'FADE the move':38s}")
    for v in VARIANTS:
        cells = []
        for tag in ("F", "D"):
            x = D[f"{tag}_{v}"]
            bd = D.groupby("day")[f"{tag}_{v}"].sum()
            cells.append(f"win {100 * (x > 0).mean():3.0f}% avg Rs {x.mean():+5.0f} days+ {int((bd > 0).sum()):2d}/{len(bd)}")
        P(f"{v:6s} | {cells[0]:38s} | {cells[1]:38s}")
    best = max(((v, t) for v in VARIANTS for t in ("F", "D")), key=lambda k: D[f"{k[1]}_{k[0]}"].mean())
    col = f"{best[1]}_{best[0]}"
    P(f"\nBest on average: {('FOLLOW' if best[1] == 'F' else 'FADE')} with {best[0]} (Rs {D[col].mean():+.0f}/trade)")
    feats = ["r5", "r1", "r15", "day_move", "gap", "vwap", "from_high", "from_low", "rng1", "vol_surge", "vol5", "tod",
             "turn_cr", "clv"]
    P(f"\nWHICH NUMBERS MATTER for {col} (quintiles of each number: [range] win% avg Rs; all days):")
    for k in feats:
        q = pd.qcut(D[k].rank(method="first"), 5, labels=False)
        g = D.groupby(q)[col].agg(["mean", lambda x: 100 * (x > 0).mean()])
        lo, hi = D.groupby(q)[k].min(), D.groupby(q)[k].max()
        P(f"  {k:10s} " + "  ".join(f"[{lo[i]:.2g}..{hi[i]:.2g}] {g.iloc[i, 1]:.0f}% {g.iloc[i, 0]:+.0f}" for i in range(len(g))))
    import lightgbm as lgb
    from sklearn.metrics import confusion_matrix, roc_auc_score
    test = set(days[-7:])
    tr, te = D[~D.day.isin(test)], D[D.day.isin(test)].copy()
    res = {}
    for tag in ("F", "D"):
        c = f"{tag}_{best[0]}"
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)
        m.fit(tr[feats], (tr[c] > 0).astype(int))
        te[f"p_{tag}"] = m.predict_proba(te[feats])[:, 1]
        res[tag] = (m, roc_auc_score(te[c] > 0, te[f"p_{tag}"]))
    P(f"\nMODEL ON UNSEEN DAYS {min(test)}..{max(test)} ({len(te):,} triggers), exit {best[0]}:")
    for tag in ("F", "D"):
        m, auc = res[tag]
        c = f"{tag}_{best[0]}"
        P(f"  {('FOLLOW' if tag == 'F' else 'FADE')}: AUC {auc:.3f}; importance: " +
          ", ".join(k for k, _ in sorted(zip(feats, m.feature_importances_), key=lambda z: -z[1])[:6]))
        for thr in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
            s = te[te[f"p_{tag}"] >= thr]
            if not len(s):
                continue
            cm = confusion_matrix(te[c] > 0, te[f"p_{tag}"] >= thr, labels=[False, True]).ravel()
            bd = s.groupby("day")[c].sum()
            P(f"    confidence >= {thr:.2f}: {len(s):5d} trades  precision {100 * (s[c] > 0).mean():3.0f}%  avg Rs {s[c].mean():+5.0f}  "
              f"days+ {int((bd > 0).sum())}/{len(bd)}  confusion TN {cm[0]} FP {cm[1]} FN {cm[2]} TP {cm[3]}")
    te["side"] = np.where(te.p_F >= te.p_D, "F", "D")
    te["pb"] = te[["p_F", "p_D"]].max(1)
    te["res"] = np.where(te.side == "F", te[f"F_{best[0]}"], te[f"D_{best[0]}"])
    for thr in (0.5, 0.55, 0.6):
        s = te[te.pb >= thr].sort_values(["day", "hm", "pb"], ascending=[True, True, False])
        taken, free = [], {}
        for r in s.itertuples():
            if r.hm < free.get(r.day, "00:00"):
                continue
            taken.append((r.day, r.res))
            h, mi = int(r.hm[:2]), int(r.hm[3:]) + 16
            free[r.day] = f"{h + mi // 60:02d}:{mi % 60:02d}"
        T = pd.DataFrame(taken, columns=["day", "net"])
        if len(T):
            bd = T.groupby("day").net.sum()
            P(f"  ONE TRADE AT A TIME, best side, confidence >= {thr}: {len(T)} trades, avg Rs {T.net.mean():+.0f}, "
              f"win {100 * (T.net > 0).mean():.0f}%, total Rs {T.net.sum():+,.0f}, days+ {int((bd > 0).sum())}/{len(bd)}")
    txt = "\n".join(out)
    (ROOT / "reports" / "exit_study.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
