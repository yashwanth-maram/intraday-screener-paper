"""Groww intraday (MIS) equity charges, NSE (groww.in/pricing, checked Nov 2026)."""
BROKERAGE_PCT, BROKERAGE_CAP, BROKERAGE_MIN = 0.001, 20.0, 5.0
STT_SELL, EXCH, SEBI, IPFT, STAMP_BUY, GST = 0.00025, 0.0000297, 0.000001, 0.000001, 0.00003, 0.18


def _brk(v: float) -> float:
    return max(BROKERAGE_MIN, min(BROKERAGE_CAP, BROKERAGE_PCT * v)) if v > 0 else 0.0


def intraday(buy_value: float, sell_value: float) -> float:
    """Total charges for one intraday round trip (long or short: STT on the sell leg, stamp on the buy leg)."""
    brk = _brk(buy_value) + _brk(sell_value)
    t = buy_value + sell_value
    other = (EXCH + SEBI + IPFT) * t
    return brk + other + STT_SELL * sell_value + STAMP_BUY * buy_value + GST * (brk + other)


if __name__ == "__main__":
    for v in (2_500, 5_000, 10_000, 50_000):
        c = intraday(v, v)
        print(f"Rs {v:>6,} position: charges Rs {c:6.2f} = {c / v:.3%} of position")
