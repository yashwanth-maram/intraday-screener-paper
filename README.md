# Intraday screener-trader — PAPER ONLY

A whole-market NSE intraday **paper** trader. It never places real orders: it uses a **read-only** Upstox analytics
token (kept in an encrypted GitHub secret), and the code contains no order functions (`tests/test_no_orders.py` runs
before every session). Results are simulated and **unproven**; this is not investment advice.

**How it runs:** GitHub Actions, Mon–Fri. `part1` ~08:45–14:30 IST and `part2` 14:30–15:21 IST (open paper positions
are handed over). Each day's trades, log and scorecard are committed to `results/<date>/`; `reports/scr_daily.csv`
collects the daily scorecards.

**Rules** (all in `paper/scr_config.json`):
- Scan: every NSE stock every 10 s (Upstox full quotes).
- Trigger: a stock moves ≥ 1% up or down in 5 minutes, ≥ ₹1 crore traded, price ≥ ₹20, not circuit-locked.
- Two LightGBM models score *follow* vs *fade* the move; the better side is taken.
- MAIN: up to 4 positions at once, ₹50,000 each (₹10,000 × 5), only when confidence ≥ 0.45 and the order book
  shows conviction (|buyers − sellers| ≥ 0.3 of the book). SHADOW: quality signals beyond the MAIN slots.
  RESEARCH: every weaker signal, tracked separately for learning.
- Exit: take profit at +1% at once, stop −1%, at most 15 minutes, all flat at 15:19.
- Net results include Groww intraday charges and 0.05% slippage per side.
