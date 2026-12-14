r"""Nightly job for the screener-trader (user request 14 Dec 2026). PAPER / RESEARCH ONLY.

1. SCORECARD of the day from paper/<day>/scr_trades.csv, per book (MAIN, SHADOW = quality beyond the MAIN slots,
   RESEARCH = rejected weak signals; old all-signal SHADOW rows that fail today's filter count as RESEARCH):
   trades, wins, win %, net Rs after charges + slippage, avg, stops, targets; confusion matrix (model said win =
   confidence >= 0.5) and confidence bands -> reports/scr_daily.csv (one row per book per day) + reports/scr_day_<day>.txt
2. RETRAIN (this PC only, not with --scorecard-only): waits until 16:20 (the main paper bot's nightly reconcile adds
   today's 1-minute bars to data/m1), re-runs exit_study.py and re-fits the FOLLOW / FADE models for the live exit;
   previous models kept in data/scr_models_bak/<day>/.
Usage: python scr_nightly.py [YYYY-MM-DD] [--scorecard-only]
"""
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
FEATS = ["r5", "r1", "r15", "day_move", "gap", "vwap", "from_high", "from_low", "rng1", "vol_surge", "vol5", "tod", "turn_cr", "clv"]


def log(msg):
    line = f"{dt.datetime.now(IST):%Y-%m-%d %H:%M:%S} nightly: {msg}"
    print(line, flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "scr_nightly.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def scorecard(day):
    f = ROOT / "paper" / day / "scr_trades.csv"
    if not f.exists():
        log(f"{day}: no trades file")
        return
    T = pd.read_csv(f, on_bad_lines="skip")
    c = json.loads((ROOT / "paper" / "scr_config.json").read_text(encoding="utf-8"))
    main_p, bmin, mode = float(c.get("main_p", 0.45)), float(c.get("book_min", 0.3)), c.get("book_mode", "abs")
    al = np.where(T.side == "BUY", T.book_imb, -T.book_imb)
    ok = pd.Series((T.p >= main_p) & ((np.abs(al) >= bmin) if mode == "abs" else (al >= bmin)), index=T.index).fillna(False)
    T.loc[(T.book == "SHADOW") & ~ok, "book"] = "RESEARCH"
    rows, lines = [], [f"SCREENER-TRADER DAY {day} (paper; net after Groww charges + 0.05% slippage per side, Rs 50,000 a trade)"]
    for b in ("MAIN", "SHADOW", "RESEARCH"):
        d = T[T.book == b]
        if not len(d):
            continue
        w = d.net_rs > 0
        pr = d.p >= 0.5
        rows.append(dict(day=day, book=b, trades=len(d), wins=int(w.sum()), win_pct=round(100 * w.mean(), 1),
                         net_rs=round(d.net_rs.sum()), avg_rs=round(d.net_rs.mean()), stops=int((d.reason == "STOP").sum()),
                         targets=int(d.reason.astype(str).str.startswith("TP").sum())))
        lines.append(f"\n{b}: {len(d)} trades, {int(w.sum())} won ({100 * w.mean():.0f}%), net Rs {d.net_rs.sum():+,.0f}, "
                     f"avg {d.net_rs.mean():+.0f}; exits {d.reason.value_counts().to_dict()}")
        lines.append(f"  confusion (model said win = confidence >= 0.5): TP {int((pr & w).sum())} FP {int((pr & ~w).sum())} "
                     f"FN {int((~pr & w).sum())} TN {int((~pr & ~w).sum())}")
        g = d.groupby(pd.cut(d.p, [0, 0.3, 0.35, 0.4, 0.45, 0.5, 1.0]), observed=True).net_rs
        lines.append("  confidence bands: " + " | ".join(f"{k} n{len(v)} win {100 * (v > 0).mean():.0f}% avg {v.mean():+.0f}"
                                                         for k, v in g))
        lines.append(f"  best {d.groupby('sym').net_rs.sum().nlargest(5).round(0).to_dict()}")
        lines.append(f"  worst {d.groupby('sym').net_rs.sum().nsmallest(5).round(0).to_dict()}")
    out = ROOT / "reports" / "scr_daily.csv"
    R = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        R = pd.concat([old[old.day != day], R], ignore_index=True)
    R.to_csv(out, index=False)
    (ROOT / "reports" / f"scr_day_{day}.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"{day}: scorecard written; " + "; ".join(f"{r['book']} {r['trades']} trades {r['win_pct']}% Rs {r['net_rs']:+}" for r in rows))


def retrain(day, wait=True):
    import lightgbm as lgb
    until = dt.datetime.now(IST).replace(hour=16, minute=20, second=0, microsecond=0)
    while wait and dt.datetime.now(IST) < until:
        time.sleep(30)
    log("rebuilding the trigger history (exit_study.py) ...")
    r = subprocess.run([sys.executable, "-u", str(ROOT / "exit_study.py")], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=3600)
    if r.returncode != 0:
        log("exit_study.py failed, models NOT changed: " + (r.stderr or "")[-400:])
        return
    D = pd.read_parquet(ROOT / "data" / "exit_study_rows.parquet")
    bak = ROOT / "data" / "scr_models_bak" / day
    bak.mkdir(parents=True, exist_ok=True)
    for n in ("scr_follow.txt", "scr_fade.txt", "scr_models.json"):
        if (ROOT / "data" / n).exists():
            shutil.copy(ROOT / "data" / n, bak / n)
    for tag, name in (("F", "follow"), ("D", "fade")):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)
        m.fit(D[FEATS], (D[f"{tag}_TP1S1"] > 0).astype(int))
        m.booster_.save_model(str(ROOT / "data" / f"scr_{name}.txt"))
    meta = dict(feats=FEATS, exit="TP1S1: take +1% at once, stop -1%, 15 min",
                trained_on=f"{D.day.min()}..{D.day.max()}, {len(D)} triggers, {D.day.nunique()} days",
                retrained=f"{dt.datetime.now(IST):%Y-%m-%d %H:%M}", previous_models=str(bak))
    (ROOT / "data" / "scr_models.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"models retrained on {meta['trained_on']}; previous kept in {bak}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    day = args[0] if args else str(dt.datetime.now(IST).date())
    try:
        scorecard(day)
    except Exception as e:
        log(f"scorecard failed: {e}")
    if "--scorecard-only" not in sys.argv:
        try:
            retrain(day)
        except Exception as e:
            log(f"retrain failed, models unchanged: {e}")


if __name__ == "__main__":
    main()
