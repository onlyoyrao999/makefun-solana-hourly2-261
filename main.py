"""Solana Hourly Momentum Sprint II: paper/replay strategy for the solana-bars-1h hourly replay.

Cross-sectional momentum with a trend filter and hard risk exits, long only,
no real trading: the harness replays recorded hourly bars and fills orders
against its own market model.

- Score: blended trailing return over (4, 8, 16) bars (weights (0.5, 0.3, 0.2)).
- Entry (every 6 tradable bars): buy the top 4 symbols scoring above
  0.003 whose close is above its EMA6 and whose shortest-horizon
  return is not collapsing; each position targets 22% of equity
  (inside the 25% weight cap), funded from cash on hand only.
- Exit (checked every bar): sell a holding that closes below its EMA6
  (minus a small buffer), falls 2.8% from its post-entry peak, or whose
  12-bar return drops under -1.5%. Sitting in cash through a
  downtrend is the point: buy-and-hold cannot.
- Guardrail: if fewer than 8 orders have been sent by tradable bar 42, small
  probe buys in the best-scoring symbols top the count up.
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
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

TOP_N = 4
WEIGHT = 0.22
REBALANCE_EVERY = 6
HORIZONS = (4, 8, 16)
HORIZON_WEIGHTS = (0.5, 0.3, 0.2)
EMA_SPAN = 6
EMA_BUFFER = 0.001
STOP_FROM_PEAK = 0.028
RET12_EXIT = -0.015
MIN_SCORE = 0.003
MIN_SHORT_RETURN = -0.004
MAX_SLIPPAGE_BPS = 2000

history = {}   # symbol -> [close, ...] one per batch
peak = {}      # symbol -> highest close since the position was opened
orders_sent = 0


def ema(values, span):
    k = 2.0 / (span + 1)
    e = float(values[0])
    for v in values[1:]:
        e = v * k + e * (1.0 - k)
    return e


def trailing_return(closes, bars):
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
    return sum(w * p for w, p in zip(HORIZON_WEIGHTS, parts)), parts[0]


def on_batch(state, batch):
    global orders_sent
    for symbol in state.symbols:
        close = state.close(symbol)
        if close is not None:
            history.setdefault(symbol, []).append(close)
    if state.warming_up:
        return []

    orders = []
    sold = set()
    for symbol, holding in sorted(state.positions.items()):
        closes = history.get(symbol, [])
        if not closes:
            continue
        peak[symbol] = max(peak.get(symbol, closes[-1]), closes[-1])
        ret12 = trailing_return(closes, 12)
        if (
            closes[-1] < ema(closes[-60:], EMA_SPAN) * (1.0 - EMA_BUFFER)
            or closes[-1] / peak[symbol] - 1.0 < -STOP_FROM_PEAK
            or (ret12 is not None and ret12 < RET12_EXIT)
        ):
            orders.append({"side": "sell", "symbol": symbol, "qty": holding.qty,
                            "max_slippage_bps": MAX_SLIPPAGE_BPS})
            sold.add(symbol)
            peak.pop(symbol, None)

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
    ranked.sort(key=lambda x: (-x[0], x[2]))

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
            if not probe and (
                s <= MIN_SCORE
                or short <= MIN_SHORT_RETURN
                or closes[-1] <= ema(closes[-60:], EMA_SPAN)
            ):
                continue
            target = int(state.equity * (0.05 if probe else WEIGHT))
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
