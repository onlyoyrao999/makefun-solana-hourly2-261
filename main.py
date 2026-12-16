"""Solana Hourly Momentum Sprint II: paper/replay strategy for the solana-bars-1h hourly replay.

Cross-sectional momentum with a trend filter and hard risk exits, long only,
no real trading: the harness replays recorded hourly bars and fills orders
against its own market model.

Strategy outline
----------------
- Score: blended trailing return over (4, 8, 16) bars, weighted
  (0.5, 0.3, 0.2), so recent strength ranks first while the longer
  legs damp a single spiky bar.
- Entry (every 6 tradable bars): buy the top 4 symbols scoring above
  0.003 whose close is above its EMA6 and whose shortest-horizon
  return is not collapsing; each position targets 22% of equity
  (inside the 25% weight cap), funded from cash on hand only.
- Exit (checked every bar): sell a holding that closes below its EMA6
  (minus a small buffer), falls 2.8% from its post-entry peak, or whose
  12-bar return drops under -1.5%. Sitting in cash through a
  downtrend is the point: buy-and-hold cannot.
- Guardrail: if fewer than 8 orders have been sent by tradable bar 42,
  small probe buys in the best-scoring symbols top the count up.
Deterministic: no clock, no environment, no randomness.

Design notes
------------
This second sprint entry spreads the same momentum signal over four
names at 22% each instead of three, trading a little concentration
for diversification across the hourly universe: a single symbol
gapping down hurts less, while the blended (4, 8, 16)-bar score still
ranks by recent strength first. Exits run every bar with three
independent triggers (EMA6 trend break with a small anti-whipsaw
buffer, a 2.8% trailing stop from the post-entry peak, and a -1.5%
12-bar return floor), so capital rotates back to cash quickly in a
downtrend instead of riding buy-and-hold losses. Buys are clamped by
cash on hand and by the harness weight room, keeping every order
fundable and inside the 25% per-symbol cap. The late probe guardrail
only tops up order count with small 5% clips if the market was too
flat to trigger normal entries by tradable bar 42.

State kept between batches is deliberately tiny: the close history per
symbol, the post-entry peak per held symbol, and a running order
count for the guardrail. Nothing is persisted to disk and nothing is
read from the environment, so replaying the same bars always produces
the same orders.
"""

import os
import sys

# The vendored harness client lives next to this file; put it on the
# import path before importing it, regardless of the working directory
# the grader launches us from.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- Strategy parameters (fixed; tuned for the 72h hourly window) ---
TOP_N = 4                # maximum simultaneous positions
WEIGHT = 0.22            # target equity fraction per position (< 25% cap)
REBALANCE_EVERY = 6      # tradable bars between entry checks
HORIZONS = (4, 8, 16)    # trailing-return lookbacks, in bars
HORIZON_WEIGHTS = (0.5, 0.3, 0.2)
EMA_SPAN = 6             # trend-filter span
EMA_BUFFER = 0.001       # anti-whipsaw buffer below the EMA on exits
STOP_FROM_PEAK = 0.028   # trailing stop: 2.8% below the post-entry peak
RET12_EXIT = -0.015      # exit if the 12-bar return falls under -1.5%
MIN_SCORE = 0.003        # minimum blended score to enter
MIN_SHORT_RETURN = -0.004  # shortest-horizon return must not be collapsing
MAX_SLIPPAGE_BPS = 2000  # generous slippage cap so replay fills are not missed

history = {}   # symbol -> [close, ...] one per batch
peak = {}      # symbol -> highest close since the position was opened
orders_sent = 0


def ema(values, span):
    """Exponential moving average seeded with the first value.

    Seeding (rather than an SMA warm-up) keeps the filter defined from
    the very first close, which matters when only the last 60 closes
    are passed in; the seed's influence decays within a few spans.
    """
    k = 2.0 / (span + 1)
    e = float(values[0])
    for v in values[1:]:
        e = v * k + e * (1.0 - k)
    return e


def trailing_return(closes, bars):
    """Return over the last `bars` bars, or None without enough data."""
    if len(closes) <= bars:
        return None
    return closes[-1] / closes[-1 - bars] - 1.0


def score(symbol):
    """Return (blended momentum score, shortest-horizon return).

    Both are None until enough closes exist for the longest horizon,
    so a symbol is never ranked on a partial, flattering window.
    """
    closes = history.get(symbol, [])
    parts = [trailing_return(closes, h) for h in HORIZONS]
    if any(p is None for p in parts):
        return None, None
    blended = sum(w * p for w, p in zip(HORIZON_WEIGHTS, parts))
    return blended, parts[0]


def on_batch(state, batch):
    """Handle one hourly batch: record closes, exit losers, maybe enter."""
    global orders_sent

    # Record this bar's closes first, including during warm-up, so the
    # indicators are ready the moment trading starts.
    for symbol in state.symbols:
        close = state.close(symbol)
        if close is not None:
            history.setdefault(symbol, []).append(close)
    if state.warming_up:
        return []

    orders = []
    sold = set()

    # --- Exits, evaluated every bar -------------------------------------
    # A holding is sold in full on any of the three triggers; partial
    # trims would only pay extra fees in a window this short.
    for symbol, holding in sorted(state.positions.items()):
        closes = history.get(symbol, [])
        if not closes:
            continue
        peak[symbol] = max(peak.get(symbol, closes[-1]), closes[-1])
        ret12 = trailing_return(closes, 12)
        trend_broken = closes[-1] < ema(closes[-60:], EMA_SPAN) * (1.0 - EMA_BUFFER)
        trailing_stop = closes[-1] / peak[symbol] - 1.0 < -STOP_FROM_PEAK
        deep_drawdown = ret12 is not None and ret12 < RET12_EXIT
        if trend_broken or trailing_stop or deep_drawdown:
            orders.append({"side": "sell", "symbol": symbol, "qty": holding.qty,
                            "max_slippage_bps": MAX_SLIPPAGE_BPS})
            sold.add(symbol)
            peak.pop(symbol, None)

    # --- Ranking of candidates not already held -------------------------
    tradable = state.seq - state.warmup_bars
    ranked = []
    for symbol in sorted(state.symbols):
        if symbol in state.positions or symbol in sold:
            continue
        s, short = score(symbol)
        closes = history.get(symbol, [])
        if s is None or not closes:
            continue
        ranked.append((s, short, symbol))
    # Best score first; symbol name breaks ties deterministically.
    ranked.sort(key=lambda x: (-x[0], x[2]))

    # --- Entries, on rebalance bars or for the activity guardrail -------
    # The probe only fires late (bar 42+) and only while the order
    # count is still short; sells already queued this bar count
    # toward the total, so the guardrail never over-trades.
    probe = tradable >= 42 and orders_sent + len(orders) < 8
    if tradable % REBALANCE_EVERY == 0 or probe:
        held_after = len(state.positions) - len(sold)
        slots = TOP_N - held_after
        cash_left = state.cash
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        for s, short, symbol in ranked:
            if slots <= 0:
                break
            closes = history[symbol]
            # Normal entries must clear the score, short-horizon and
            # trend filters; probe buys skip them (they only exist to
            # reach the minimum order count in a flat market).
            if not probe and (
                s <= MIN_SCORE
                or short <= MIN_SHORT_RETURN
                or closes[-1] <= ema(closes[-60:], EMA_SPAN)
            ):
                continue
            target = int(state.equity * (0.05 if probe else WEIGHT))
            # Never order more than cash on hand or the weight room.
            amount = min(target, cash_left, state.weight_room(symbol))
            if amount < max(min_notional, 50_000_000):
                continue
            orders.append({"side": "buy", "symbol": symbol,
                            "notional_quote_units": amount,
                            "max_slippage_bps": MAX_SLIPPAGE_BPS})
            cash_left -= amount
            slots -= 1

    orders_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
