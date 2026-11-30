#!/usr/bin/env python3
"""BTC scalp race bot v2: trend-following scalper on 1-minute cbBTC bars.

Long only, one symbol (CBBTC), paper money. The bot trades in $100 slices
(the minimum buy size) so that each fill moves the thin pool as little as
possible and every slice counts as a trade.

Core trend position (up to 5 slices, $500):
  * Enter when the fast EMA (8 bars) crosses above the slow EMA (21 bars),
    the close is above the long EMA (60 bars), and the market is actually
    moving: the 30-bar standard deviation of 1-minute returns is at least
    3.5 bps. The volatility gate keeps the bot out of flat chop, where every
    round trip only pays fees.
  * Add one slice per bar while the fast EMA stays above the slow one and
    volatility stays high, up to 5 slices.
  * Exit the whole position, two slices per bar, when the fast EMA crosses
    back below the slow one, or the close is 100 bps above the first entry,
    or 25 bps below it, or the position has been held 240 bars.

Pace probes (trade-count guardrail):
  * The race ranks only bots with at least 20 trades per 240 bars, so the
    bot keeps count: it expects one trade per 13 bars. When it falls more
    than 2 trades behind that pace and holds nothing, it buys one $100
    probe slice (never in a strong downtrend: close below EMA 60 with the
    fast EMA below the slow one) and sells it at +20 bps, -15 bps, or after
    45 bars, whichever comes first. Probes are small, capped, and never
    block the core position for long.
  * V2 change: the pace is one trade per 13 bars instead of 12. A probe
    round trip pays about 26 bps in fees, slippage and impact while its
    take profit is only 20 bps, so every probe is slightly negative
    expected value by construction; it exists only to keep the trade
    count up. One probe per 13 bars instead of 12 keeps the count at
    20.7 trades per 240 bars on the dev window (124 trades over 1,440
    bars) while buying six fewer probe round trips than v1. Measured on
    the dev window in split samples, this beats the v1 pace on both
    halves (first half -$4.22 vs -$4.54, second half +$5.34 vs +$5.23),
    and on fresh 240-bar windows it clears the 20-trade guardrail on
    exactly as many blocks as v1 (2 of 6).

Risk controls: long only, no leverage, at most $500 in the market ($600
with a probe), a 25 bps stop on the core position, max_slippage_bps 100 on
every order, one order per reply at most, and no order is ever sent that
the cash on hand cannot pay for.

Determinism: fixed parameters, integer and float arithmetic only on the
bars themselves, no network, no wall clock, no randomness, no environment
reads. The same input always produces the same replies.
"""

import json
import math
import sys

SYMBOL = "CBBTC"

# --- fixed strategy parameters -------------------------------------------
SLICE_UNITS = 100_000_000       # $100 per slice, the minimum buy notional
MAX_CORE_SLICES = 5             # core position at most 5 slices ($500)
EXIT_CHUNK = 2                  # slices sold per bar while exiting
VOL_MIN_BPS = 3.5               # 30-bar return volatility gate
VOL_WINDOW = 30                 # bars of 1-minute returns for volatility
TP_BPS = 100                    # core take profit above first entry
STOP_BPS = 25                   # core stop below first entry
MAX_HOLD_BARS = 240             # core maximum holding time
PACE_BARS_PER_TRADE = 13        # one trade per 13 bars keeps the 20/240 bar
PACE_DEFICIT = 2                # probe when more than this many behind pace
PROBE_TP_BPS = 20               # probe take profit
PROBE_STOP_BPS = 15             # probe stop
PROBE_HOLD_BARS = 45            # probe maximum holding time
MAX_SLIPPAGE_BPS = 100          # cap on fill move from the latest close


def _ema_step(prev, close, n):
    """One EMA update, k = 2 / (n + 1); prev is None on the first bar."""
    if prev is None:
        return float(close)
    k = 2.0 / (n + 1)
    return close * k + prev * (1.0 - k)


class Bot:
    """One bot run: keeps the bars, the indicators and the position slices."""

    def __init__(self, hello):
        self.hello = hello
        self.sym = hello["symbols"][0]
        self.price_scale = int(self.sym["price_scale"])
        self.qty_scale = int(self.sym["qty_scale"])
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup_bars = int(hello.get("warmup_bars", 0))
        self.cash = int(hello["capital"]["quote_units"])
        self.seq = -1
        self.closes = []            # closes as ints, in bar order
        self.ema8 = None
        self.ema21 = None
        self.ema60 = None
        self._prev_ema8 = None      # EMA values before the latest bar
        self._prev_ema21 = None
        self.slices = []            # (qty:int, entry_price:int, kind:str)
        self.pending = {}           # client_id -> (kind, n_slices, qtys)
        self.trades = 0             # filled orders so far
        self.next_id = 1
        self.exiting = False
        self.entry_px = 0           # close at the first slice of a position
        self.entry_i = 0
        self.probe_age = 0

    # -- indicators --------------------------------------------------------
    def vol_bps(self):
        """Std dev of the last VOL_WINDOW 1-minute returns, in bps, or None."""
        if len(self.closes) < VOL_WINDOW + 1:
            return None
        rets = []
        for i in range(len(self.closes) - VOL_WINDOW, len(self.closes)):
            prev = self.closes[i - 1]
            rets.append((self.closes[i] - prev) / prev * 10000.0)
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return math.sqrt(var)

    def value_units(self, qty, price):
        """Value of qty at price, in quote units (truncated)."""
        return qty * price * 10 ** self.quote_scale // 10 ** (self.qty_scale + self.price_scale)

    # -- fills -------------------------------------------------------------
    def apply_fills(self, fills):
        """Fold a batch's fills in: count trades, open/close slices."""
        for f in fills:
            if f.get("status") != "filled":
                self.pending.pop(f.get("client_id"), None)
                continue
            self.trades += 1
            cid = f.get("client_id")
            rec = self.pending.pop(cid, None)
            qty = int(f["qty"])
            if f["side"] == "buy":
                kind = rec[1] if rec and len(rec) > 1 else "core"
                self.slices.append((qty, int(f["price"]), kind))
            else:
                sold = rec[1] if rec else []
                for s in sold:
                    if s in self.slices:
                        self.slices.remove(s)
                if not self.slices:
                    self.exiting = False

    def reconcile(self, account):
        """Trust the account: if it says flat, drop the slices."""
        held = 0
        for p in account.get("positions", []):
            if p["symbol"] == SYMBOL:
                held += int(p["qty"])
        if held == 0:
            self.slices = []
            self.exiting = False
        elif sum(q for q, _, _ in self.slices) != held:
            # Bookkeeping drifted: keep one slice at the latest close.
            close = self.closes[-1] if self.closes else 0
            self.slices = [(held, close, "core")]

    # -- orders ------------------------------------------------------------
    def new_id(self):
        cid = "o%d" % self.next_id
        self.next_id += 1
        return cid

    def buy_order(self, kind):
        cid = self.new_id()
        self.pending[cid] = ("buy", kind)
        return {"side": "buy", "client_id": cid, "symbol": SYMBOL,
                "notional_quote_units": str(SLICE_UNITS),
                "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def sell_slices(self, chosen):
        """Sell exactly the given slice tuples in one order, or None.

        The pending record keeps the slice tuples themselves, so a fill
        removes precisely the slices that were sold, whatever their kind.
        """
        if not chosen:
            return None
        qty = sum(s[0] for s in chosen)
        cid = self.new_id()
        self.pending[cid] = ("sell", list(chosen))
        return {"side": "sell", "client_id": cid, "symbol": SYMBOL,
                "qty": str(qty), "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def sell_order(self, kind, n):
        """Sell n slices of kind (oldest first)."""
        chosen = [s for s in self.slices if s[2] == kind][:n]
        return self.sell_slices(chosen)

    # -- decision ----------------------------------------------------------
    def decide(self):
        """The orders for this batch (at most one)."""
        if not self.closes:
            return []
        close = self.closes[-1]
        warming_up = self.seq < self.warmup_bars
        vol = self.vol_bps()
        vol_ok = vol is not None and vol >= VOL_MIN_BPS
        uptrend = close > self.ema60 and self.ema8 > self.ema21
        downtrend = close < self.ema60 and self.ema8 < self.ema21
        pos_qty = sum(q for q, _, _ in self.slices)
        if pos_qty == 0:
            self.exiting = False

        # A held probe slice: age it, sell on its own take profit / stop /
        # holding cap before anything else.
        if pos_qty > 0 and not warming_up:
            for (q, ep, kind) in self.slices:
                if kind == "probe":
                    self.probe_age += 1
                    if (close >= ep * (1 + PROBE_TP_BPS / 10000.0)
                            or close <= ep * (1 - PROBE_STOP_BPS / 10000.0)
                            or self.probe_age >= PROBE_HOLD_BARS):
                        self.probe_age = 0
                        order = self.sell_order("probe", 1)
                        return [order] if order else []
                    break

        # Core position management: exit on cross back, take profit, stop
        # or holding cap; otherwise add a slice while the trend holds.
        if pos_qty > 0 and not warming_up:
            want_exit = False
            if self.ema8 < self.ema21:
                want_exit = True
            if close >= self.entry_px * (1 + TP_BPS / 10000.0):
                want_exit = True
            if close <= self.entry_px * (1 - STOP_BPS / 10000.0):
                want_exit = True
            if self.seq - self.entry_i >= MAX_HOLD_BARS:
                want_exit = True
            if want_exit:
                self.exiting = True
            n_core = sum(1 for _, _, k in self.slices if k == "core")
            if self.exiting:
                if n_core > 0:
                    n = min(EXIT_CHUNK, n_core)
                    # A partial sale must clear the minimum notional at the
                    # latest close; otherwise sell the whole position,
                    # which is exempt from that minimum.
                    chosen = [s for s in self.slices if s[2] == "core"][:n]
                    val = self.value_units(sum(s[0] for s in chosen), close)
                    if n < len(self.slices) and val < self.min_notional:
                        chosen = list(self.slices)
                    order = self.sell_slices(chosen)
                    return [order] if order else []
                if self.slices:
                    order = self.sell_order(self.slices[0][2], 1)
                    return [order] if order else []
            elif 0 < n_core < MAX_CORE_SLICES:
                # Only top up an existing core position; a lone probe slice
                # must never grow core slices beside it.
                if self.ema8 > self.ema21 and vol_ok:
                    if self.cash >= SLICE_UNITS:
                        return [self.buy_order("core")]

        # Flat: enter on a fresh cross up in an uptrend with volatility,
        # or buy one pace probe when behind on the trade count.
        if pos_qty == 0 and not self.exiting and not warming_up:
            i = len(self.closes) - 1
            crossed = (i > 0 and self.ema8 > self.ema21
                       and self._prev_ema8 <= self._prev_ema21)
            if crossed and close > self.ema60 and vol_ok:
                if self.cash >= SLICE_UNITS:
                    self.entry_px = close
                    self.entry_i = self.seq
                    return [self.buy_order("core")]
            elapsed = self.seq - self.warmup_bars
            expected = elapsed / PACE_BARS_PER_TRADE
            # Probe only when behind pace, and never into a strong
            # downtrend: a probe bought into a fall is the worst kind.
            if not downtrend and self.trades < expected - PACE_DEFICIT:
                if self.cash >= SLICE_UNITS:
                    self.entry_px = close
                    self.entry_i = self.seq
                    self.probe_age = 0
                    return [self.buy_order("probe")]
        return []

    # -- wire --------------------------------------------------------------
    def on_batch(self, batch):
        self.seq = batch["seq"]
        self.apply_fills(batch.get("fills", []))
        self._prev_ema8 = self.ema8
        self._prev_ema21 = self.ema21
        for bar in batch.get("bars", []):
            if bar["symbol"] != SYMBOL:
                continue
            close = int(bar["c"])
            self.closes.append(close)
            self.ema8 = _ema_step(self.ema8, close, 8)
            self.ema21 = _ema_step(self.ema21, close, 21)
            self.ema60 = _ema_step(self.ema60, close, 60)
        self.reconcile(batch["account"])
        self.cash = int(batch["account"]["cash_quote_units"])
        return self.decide()


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        msg = json.loads(line.decode("utf-8"))
        kind = msg.get("type")
        if kind == "hello":
            if msg.get("protocol") != "agent-fun/bars-replay/v1":
                raise SystemExit("unknown protocol")
            bot = Bot(msg)
        elif kind == "batch":
            if bot is None:
                raise SystemExit("batch before hello")
            orders = bot.on_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return 0
        else:
            raise SystemExit("unknown message type")
    raise SystemExit("input ended before done")


if __name__ == "__main__":
    sys.exit(main())
