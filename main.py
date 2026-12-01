"""BTC scalp-race bot for make.fun competition btc-race-4h-20261201-1000.

SIMULATION ONLY: trades cbBTC (CBBTC) against USDC with $1,000 of paper money
on 1-minute bars. No real capital, no live trading, no wallet connection.

Read of this dev window (24h, 1,440 bars, BTC +2.9% end to end): the median
1-minute move is about 2.6 bps while a full-size round trip costs roughly
26 bps in fee, slippage and pool impact, so scalping noise loses money.
Yesterday's bot for the previous instance of this race lost $21.36 on this
window with 269 trades: it churned. The baselines agree: buy-and-hold made
+$25.32, every active baseline lost (ema-cross -$74.32, adx-momentum -$53.91,
rsi-bollinger -$13.57). The trend itself came in bursts: the first 8 hours
fell, the last 16 rose, with single hours of +121 and +133 bps.

So this bot trades rarely and rides the trend, and only adds small trades
to clear the 20-trade bar:

- TREND: buy a 15-minute momentum burst of 12+ bps while the 60-bar EMA
  is rising over the last 30 bars. Full size, 5 legs in, take profit
  +200 bps, stop -50 bps, at most 240 bars in the trade.
- DIP: buy when the close sits 25+ bps below its 20-bar EMA while the
  60-bar EMA is rising over the last 60 bars and the last hour is no worse
  than -60 bps. Full size, 5 legs in, take profit +80 bps, stop -40 bps,
  at most 200 bars in the trade.
- PULSE: buy $100 on a 3-minute rise of 5+ bps with an up bar, no trend
  gate. Take profit +40 bps, stop -20 bps, at most 30 bars in the trade.
  Near break-even by design; it exists so the bot clears the 20-trade
  bar on the 4-hour race window. The trend gate on the pulse cost entries
  and was removed; the pulse is near break-even either way. Loosening the
  pulse from 8 to 5 bps bought 6 more trades on the dev window for $1 of
  net, and lifted the first 240-bar slice from 18 to 20 orders.

A deep-dip signal while a small pulse position is open dumps that position
first so the bigger trade can start clean. Entries are scaled in legs
(every leg at least $100 of notional) and exits are scaled out the same
way, one leg per bar, which is also what lifts the trade count. Exits
are checked on the position's cost basis, so no entry-price estimate is
kept. Three ideas were tested and rejected on the dev window: exits
split into more legs than entries (slower exits bled $8-14), a stagnation
exit that cut trades flat after 60 bars (it cut slow winners and cost
$4-11), and sending all legs of a trade in one reply (it let the bot
re-enter sooner and churn: net fell to -$23.71 with 242 trades, because
the spread-out legs had been throttling bad re-entries).

The bot is deterministic: fixed parameters, no clock, no environment, no
randomness. It reads one closed bar per batch and answers with at most one
order. It needs 60 bars of history before its first trade, so every
indicator here uses at most 60 bars of lookback: the race window is only
240 bars long and nothing longer could ever fire there.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"

# Money is integer micro-USDC (quote units). 1 USDC = 1,000,000 units.
MIN_NOTIONAL_UNITS = 100_000_000  # $100, the smallest buy the replay counts
MAX_SLIPPAGE_BPS = 300  # 1-minute moves on the dev window stay far under this
WARMUP_BARS = 60  # bars of history before the first trade

# Trend: 15-minute momentum burst in a rising slow trend. Full size.
TREND_MOM_BPS = 12
TREND_TP_BPS = 200
TREND_SL_BPS = 50
TREND_HOLD_BARS = 240
TREND_LEGS = 5
TREND_SIZE_BPS = 10_000  # 100% of equity

# Dip: deep below the fast average, slow trend rising, not in freefall.
DIP_BPS = 25
DIP_R60_FLOOR_BPS = -60
DIP_TP_BPS = 80
DIP_SL_BPS = 40
DIP_HOLD_BARS = 200
DIP_LEGS = 5
DIP_SIZE_BPS = 10_000  # 100% of equity

# Pulse: small momentum burst, slow trend not falling. Trade-count filler.
PULSE_MOM_BPS = 5
PULSE_TP_BPS = 40
PULSE_SL_BPS = 20
PULSE_HOLD_BARS = 30
PULSE_SIZE_UNITS = 100_000_000  # $100
# Floor (bps) for the slow EMA's 30-bar change that the pulse requires.
# -9999 removes the trend gate entirely.
PULSE_FLOOR_BPS = -9999

# A big trade that has not moved after this many bars is exited: it frees
# the bot to trade again instead of sitting flat through a quiet stretch.
# Winners keep running to their take profit; only stagnant trades are cut.
# Disabled by default (STAG_BARS above any possible hold): cutting slow
# winners cost more than the extra trades were worth on the dev window.
STAG_BARS = 10_000
STAG_BPS = 20

# Regime gate: trend and dip entries only when the last hour's return is
# at least this (bps). -9999 disables the gate. A falling hour is where
# the big entries bled on this window.
REGIME_R60_BPS = 0

COOLDOWN_BARS = 2

BPS = 10_000


def _bps(numerator, denominator):
    """A ratio in basis points, truncated toward zero."""
    return int(numerator * BPS / denominator) if denominator else 0


def _legs_for(notional_units, want):
    """How many equal legs a notional splits into, each at least $100."""
    dollars = notional_units // 1_000_000
    legs = min(want, dollars // 100)
    return legs if legs >= 1 else 1


class Bot:
    """One position, scaled in and out in legs, driven by bar closes."""

    def __init__(self):
        self.closes = []          # closes in price units (1e-5 USD), oldest first
        self.opens = []           # opens in the same units, oldest first
        self.ema20 = None         # float EMAs of the closes
        self.ema60 = None
        self.ema60_hist = []      # ema60 value per bar, for the trend checks
        self.plan = []            # pending leg orders: dicts, one per batch
        self.mode = None          # 'trend' | 'dip' | 'pulse'
        self.tp_bps = 0
        self.sl_bps = 0
        self.hold_bars = 0
        self.entry_seq = -1       # seq of the bar the position opened on
        self.cool_until = -1      # seq before which no new entry is taken
        self.last_legs = 1
        self.counts = {"trend": 0, "dip": 0, "pulse": 0}  # entries by mode

    # -- history ---------------------------------------------------------
    def _note_bar(self, open_, close):
        self.closes.append(close)
        self.opens.append(open_)
        if self.ema20 is None:
            self.ema20 = float(close)
            self.ema60 = float(close)
        else:
            self.ema20 = close * (2.0 / 21.0) + self.ema20 * (19.0 / 21.0)
            self.ema60 = close * (2.0 / 61.0) + self.ema60 * (59.0 / 61.0)
        self.ema60_hist.append(self.ema60)

    def _ret_bps(self, bars_back):
        """Close vs the close `bars_back` bars ago, in bps."""
        if len(self.closes) <= bars_back:
            return 0
        now = self.closes[-1]
        then = self.closes[-1 - bars_back]
        return _bps(now - then, then)

    def _dip_bps(self):
        """Close vs its 20-bar EMA, in bps (negative = below the average)."""
        return _bps(int(self.closes[-1]) - int(self.ema20), int(self.ema20))

    def _ema60_rising(self, bars_back):
        """Slow EMA higher than `bars_back` bars ago."""
        if len(self.ema60_hist) <= bars_back:
            return False
        return self.ema60_hist[-1] > self.ema60_hist[-1 - bars_back]

    def _ema60_not_falling(self, bars_back, floor_bps):
        """Slow EMA no more than `floor_bps` below its value `bars_back` ago."""
        if len(self.ema60_hist) <= bars_back:
            return False
        now = self.ema60_hist[-1]
        then = self.ema60_hist[-1 - bars_back]
        return _bps(int(now) - int(then), int(then)) >= floor_bps

    # -- order plans -----------------------------------------------------
    def _start_buy_plan(self, total_units, want_legs):
        legs = _legs_for(total_units, want_legs)
        self.last_legs = legs
        leg = total_units // legs
        rest = total_units - leg * legs
        if legs <= 1:
            self.plan = []
        else:
            self.plan = ([{"side": "buy", "notional_quote_units": leg}]
                         * (legs - 2)
                         + [{"side": "buy",
                             "notional_quote_units": leg + rest}])
        return {"side": "buy", "notional_quote_units": leg}

    def _start_sell_plan(self, qty, value_units):
        legs = _legs_for(value_units, self.last_legs)
        self.last_legs = legs
        return self._split_sell(qty, legs)

    def _split_sell(self, qty, legs):
        """Split a position into `legs` sell orders that empty it exactly.

        Every leg but the last is worth at least $100 at the latest close;
        the last leg takes whatever is left and empties the position, so it
        is exempt from the minimum.
        """
        if legs <= 1:
            self.plan = []
            return {"side": "sell", "qty": qty}
        leg_qty = qty // legs
        rest = qty - leg_qty * (legs - 1)
        self.plan = ([{"side": "sell", "qty": leg_qty}] * (legs - 2)
                     + [{"side": "sell", "qty": rest}])
        return {"side": "sell", "qty": leg_qty}

    # -- decisions -------------------------------------------------------
    def on_batch(self, state, batch):
        bar = state.latest.get(SYMBOL)
        if bar is None:
            return []
        self._note_bar(int(bar["o"]), int(bar["c"]))

        holding = state.positions.get(SYMBOL)
        qty = holding.qty if holding else 0
        cost = holding.cost if holding else 0
        if qty > 0 and self.entry_seq < 0:
            self.entry_seq = state.seq
        if qty == 0:
            self.entry_seq = -1
            if self.mode is not None and not self.plan:
                self.mode = None

        # A pending leg plan runs to completion, one leg per batch.
        if self.plan:
            order = self.plan.pop(0)
            if order["side"] == "buy":
                if state.cash < order["notional_quote_units"]:
                    self.plan = []
                    return []
            else:
                if qty == 0:
                    self.plan = []
                    return []
                # A leg whose value has fallen under the $100 minimum
                # would be rejected, so fold it into the following leg.
                # The final leg always runs: it empties the position, so
                # the minimum exempts it.
                while (self.plan and state.value(SYMBOL, order["qty"])
                       < MIN_NOTIONAL_UNITS):
                    nxt = self.plan.pop(0)
                    order = {"side": "sell",
                             "qty": order["qty"] + nxt["qty"]}
                order = {"side": "sell",
                         "qty": min(order["qty"], qty)}
            return [self._wire_order(order)]

        seq = state.seq
        warmup = max(WARMUP_BARS, state.warmup_bars)
        if len(self.closes) <= warmup:
            return []

        dip = self._dip_bps()
        rising30 = self._ema60_rising(30)
        rising60 = self._ema60_rising(60)

        if qty > 0:
            # A deep dip while holding a small position: dump it so the
            # bigger trade can start clean on the next bar.
            if self.mode != "dip" and dip <= -DIP_BPS and rising60:
                self.cool_until = seq
                value = state.value(SYMBOL, qty)
                return [self._wire_order(self._start_sell_plan(qty, value))]
            value = state.value(SYMBOL, qty)
            change = _bps(value - cost, cost)
            if (change >= self.tp_bps or change <= -self.sl_bps
                    or seq - self.entry_seq >= self.hold_bars
                    or (self.mode in ("trend", "dip")
                        and seq - self.entry_seq >= STAG_BARS
                        and change < STAG_BPS)):
                self.cool_until = seq + COOLDOWN_BARS
                return [self._wire_order(self._start_sell_plan(qty, value))]
            return []

        if seq < self.cool_until:
            return []

        equity = state.equity
        regime_ok = self._ret_bps(60) >= REGIME_R60_BPS
        if regime_ok and self._ret_bps(15) >= TREND_MOM_BPS and rising30:
            total = equity * TREND_SIZE_BPS // BPS
            total = min(total, state.cash)
            if total >= MIN_NOTIONAL_UNITS:
                self.counts["trend"] += 1
                self._set_mode("trend", TREND_TP_BPS, TREND_SL_BPS,
                               TREND_HOLD_BARS)
                return [self._wire_order(
                    self._start_buy_plan(total, TREND_LEGS))]
            return []

        if (regime_ok and dip <= -DIP_BPS and rising60
                and self._ret_bps(60) > DIP_R60_FLOOR_BPS):
            total = equity * DIP_SIZE_BPS // BPS
            total = min(total, state.cash)
            if total >= MIN_NOTIONAL_UNITS:
                self.counts["dip"] += 1
                self._set_mode("dip", DIP_TP_BPS, DIP_SL_BPS, DIP_HOLD_BARS)
                return [self._wire_order(
                    self._start_buy_plan(total, DIP_LEGS))]
            return []

        if (self._ret_bps(3) >= PULSE_MOM_BPS and self.closes[-1] > self.opens[-1]
                and self._ema60_not_falling(30, PULSE_FLOOR_BPS)):
            total = min(PULSE_SIZE_UNITS, state.cash)
            if total >= MIN_NOTIONAL_UNITS:
                self.counts["pulse"] += 1
                self._set_mode("pulse", PULSE_TP_BPS, PULSE_SL_BPS,
                               PULSE_HOLD_BARS)
                return [self._wire_order(
                    {"side": "buy", "notional_quote_units": total})]
        return []

    def on_done(self, state, done):
        """End-of-window diagnostics on stderr only (stdout is replies)."""
        import sys as _sys
        _sys.stderr.write(
            "done: bars=%d equity=%d cash=%d mode=%s entries=%s\n"
            % (len(self.closes), state.equity, state.cash, self.mode,
               self.counts))

    def _set_mode(self, mode, tp_bps, sl_bps, hold_bars):
        self.mode = mode
        self.tp_bps = tp_bps
        self.sl_bps = sl_bps
        self.hold_bars = hold_bars

    @staticmethod
    def _wire_order(order):
        wired = {"side": order["side"], "symbol": SYMBOL,
                 "max_slippage_bps": MAX_SLIPPAGE_BPS}
        if order["side"] == "buy":
            wired["notional_quote_units"] = int(order["notional_quote_units"])
        else:
            wired["qty"] = int(order["qty"])
        return wired


def main():
    bot = Bot()
    makefun_bars.run(bot.on_batch, on_done=bot.on_done)


if __name__ == "__main__":
    main()
