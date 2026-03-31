#!/usr/bin/env python3
"""
Forex Strategy Tournament — Live Auto-Trading Bot
Reads deployment_config.json and auto-trades shortlisted strategies via OANDA API.

Usage:
    python live_trader.py              # Live trading (paper-size positions)
    python live_trader.py --dry-run    # Signal generation only, no orders
"""
import sys
import os
import json
import time
import math
import logging
from datetime import datetime, timedelta
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from pathlib import Path
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import config
from regime.detector import calculate_adx, calculate_atr

# ── Logging ──────────────────────────────────────────────────────
LOG_DIR = Path(config.RESULTS_DIR)
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "live_trader.log"),
    ],
)
log = logging.getLogger("live_trader")


# ═════════════════════════════════════════════════════════════════
#  OANDA TRADING CLIENT
# ═════════════════════════════════════════════════════════════════
class OANDATrader:
    """OANDA v3 REST API client for trading."""

    def __init__(self, api_key: str = None, account_id: str = None,
                 base_url: str = None):
        self.api_key = api_key or config.OANDA_API_KEY
        self.account_id = account_id or config.OANDA_ACCOUNT_ID
        self.base_url = base_url or config.OANDA_BASE_URL

    def _request(self, method: str, endpoint: str,
                 body: dict = None) -> dict:
        url = f"{self.base_url}/v3/{endpoint}"
        data = json.dumps(body).encode() if body else None

        req = Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.api_key}")
        req.add_header("Content-Type", "application/json")

        try:
            with urlopen(req) as resp:
                return json.loads(resp.read().decode())
        except HTTPError as e:
            error_body = e.read().decode()
            log.error(f"OANDA API {method} {endpoint}: {e.code} - {error_body}")
            raise

    # ── Account ──────────────────────────────────────────────────
    def get_account_summary(self) -> dict:
        data = self._request("GET", f"accounts/{self.account_id}/summary")
        return data.get("account", {})

    def get_equity(self) -> float:
        summary = self.get_account_summary()
        return float(summary.get("NAV", 0))

    # ── Candles ──────────────────────────────────────────────────
    def get_candles(self, pair: str, granularity: str,
                    count: int = 200) -> pd.DataFrame:
        params = f"granularity={granularity}&price=BA&count={count}"
        data = self._request(
            "GET", f"instruments/{pair}/candles?{params}"
        )
        candles = [c for c in data.get("candles", [])
                   if c.get("complete", False)]

        if not candles:
            return pd.DataFrame()

        records = []
        for c in candles:
            bid = c.get("bid", {})
            ask = c.get("ask", {})
            records.append({
                "time": c["time"],
                "Open": (float(bid["o"]) + float(ask["o"])) / 2,
                "High": (float(bid["h"]) + float(ask["h"])) / 2,
                "Low": (float(bid["l"]) + float(ask["l"])) / 2,
                "Close": (float(bid["c"]) + float(ask["c"])) / 2,
                "Spread": float(ask["c"]) - float(bid["c"]),
                "Volume": c.get("volume", 0),
            })

        df = pd.DataFrame(records)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time").sort_index()
        return df

    # ── Orders ───────────────────────────────────────────────────
    def place_market_order(self, pair: str, units: int,
                            sl_price: float = None,
                            tp_price: float = None) -> dict:
        order = {
            "order": {
                "type": "MARKET",
                "instrument": pair,
                "units": str(units),
                "timeInForce": "FOK",
                "positionFill": "DEFAULT",
            }
        }

        if sl_price:
            order["order"]["stopLossOnFill"] = {
                "price": f"{sl_price:.5f}",
                "timeInForce": "GTC",
            }
        if tp_price:
            order["order"]["takeProfitOnFill"] = {
                "price": f"{tp_price:.5f}",
                "timeInForce": "GTC",
            }

        result = self._request(
            "POST", f"accounts/{self.account_id}/orders", order
        )
        log.info(f"ORDER PLACED: {pair} {units} units | SL={sl_price} TP={tp_price}")
        return result

    # ── Trade management ─────────────────────────────────────────
    def get_open_trades(self) -> list:
        data = self._request("GET", f"accounts/{self.account_id}/openTrades")
        return data.get("trades", [])

    def update_trade_sl(self, trade_id: str, sl_price: float) -> dict:
        body = {
            "stopLoss": {
                "price": f"{sl_price:.5f}",
                "timeInForce": "GTC",
            }
        }
        return self._request(
            "PUT",
            f"accounts/{self.account_id}/trades/{trade_id}/orders",
            body
        )

    def close_trade(self, trade_id: str) -> dict:
        return self._request(
            "PUT",
            f"accounts/{self.account_id}/trades/{trade_id}/close",
            {"units": "ALL"}
        )

    def get_trade(self, trade_id: str) -> dict:
        data = self._request(
            "GET", f"accounts/{self.account_id}/trades/{trade_id}"
        )
        return data.get("trade", {})


# ═════════════════════════════════════════════════════════════════
#  SIGNAL ENGINE
# ═════════════════════════════════════════════════════════════════
class SignalEngine:
    """Compute indicators and generate signals for each strategy."""

    def compute_signal(self, strategy_config: dict,
                        df: pd.DataFrame) -> dict:
        """
        Returns: {signal: 1/-1/0, sl_price, tp_price, reason}
        """
        sid = strategy_config["strategy_id"]
        params = strategy_config.get("parameters", {})
        exit_variant = strategy_config.get("exit_variant", "fixed_tp")

        if len(df) < 60:
            return {"signal": 0, "reason": "insufficient_data"}

        atr = calculate_atr(df, 14)
        current_atr = atr.iloc[-1]
        if pd.isna(current_atr) or current_atr <= 0:
            return {"signal": 0, "reason": "invalid_atr"}

        close = df["Close"].iloc[-1]

        # Dispatch by strategy ID
        if sid == 2:  # EMA Cross 20/50 + ADX
            signal = self._ema_cross_adx(df, params)
        elif sid == 4:  # Double EMA + ATR Trail
            signal = self._ema_cross(df, params)
        elif sid == 5:  # Donchian Breakout + ADX
            signal = self._donchian_breakout(df, params)
        elif sid == 8:  # Stochastic Range
            signal = self._stochastic_range(df, params)
        else:
            return {"signal": 0, "reason": f"unknown_strategy_{sid}"}

        if signal == 0:
            return {"signal": 0, "reason": "no_signal"}

        # Calculate SL/TP
        sl_mult = params.get("atr_sl_mult", 2.0)
        tp_mult = params.get("atr_tp_mult", 2.5)
        trail_mult = params.get("trail_atr_mult", params.get("atr_trail_mult", 2.0))

        if signal == 1:  # Long
            sl_price = close - sl_mult * current_atr
            tp_price = close + tp_mult * current_atr if exit_variant == "fixed_tp" else None
        else:  # Short
            sl_price = close + sl_mult * current_atr
            tp_price = close - tp_mult * current_atr if exit_variant == "fixed_tp" else None

        return {
            "signal": signal,
            "sl_price": round(sl_price, 5),
            "tp_price": round(tp_price, 5) if tp_price else None,
            "trail_mult": trail_mult if exit_variant == "trailing_stop" else None,
            "current_atr": current_atr,
            "entry_price": close,
            "reason": f"signal_{'long' if signal == 1 else 'short'}",
        }

    def _ema_cross_adx(self, df, params) -> int:
        fast_period = params.get("fast_ema", 20)
        slow_period = params.get("slow_ema", 50)
        adx_threshold = params.get("adx_threshold", 20)

        fast_ema = df["Close"].ewm(span=fast_period, adjust=False).mean()
        slow_ema = df["Close"].ewm(span=slow_period, adjust=False).mean()
        adx = calculate_adx(df, 14)

        if pd.isna(adx.iloc[-1]) or adx.iloc[-1] < adx_threshold:
            return 0

        # Crossover detection
        if fast_ema.iloc[-1] > slow_ema.iloc[-1] and fast_ema.iloc[-2] <= slow_ema.iloc[-2]:
            return 1
        if fast_ema.iloc[-1] < slow_ema.iloc[-1] and fast_ema.iloc[-2] >= slow_ema.iloc[-2]:
            return -1
        return 0

    def _ema_cross(self, df, params) -> int:
        fast_period = params.get("fast_ema", 12)
        slow_period = params.get("slow_ema", 26)

        fast_ema = df["Close"].ewm(span=fast_period, adjust=False).mean()
        slow_ema = df["Close"].ewm(span=slow_period, adjust=False).mean()

        if fast_ema.iloc[-1] > slow_ema.iloc[-1] and fast_ema.iloc[-2] <= slow_ema.iloc[-2]:
            return 1
        if fast_ema.iloc[-1] < slow_ema.iloc[-1] and fast_ema.iloc[-2] >= slow_ema.iloc[-2]:
            return -1
        return 0

    def _donchian_breakout(self, df, params) -> int:
        period = params.get("period", 20)
        adx_threshold = params.get("adx_threshold", 20)

        adx = calculate_adx(df, 14)
        if pd.isna(adx.iloc[-1]) or adx.iloc[-1] < adx_threshold:
            return 0

        upper = df["High"].rolling(period).max().shift(1)
        lower = df["Low"].rolling(period).min().shift(1)

        if df["Close"].iloc[-1] > upper.iloc[-1]:
            return 1
        if df["Close"].iloc[-1] < lower.iloc[-1]:
            return -1
        return 0

    def _stochastic_range(self, df, params) -> int:
        k_period = params.get("k_period", 14)
        d_period = params.get("d_period", 3)
        adx_ceiling = params.get("adx_ceiling", 25)
        oversold = params.get("stoch_oversold", 20)
        overbought = params.get("stoch_overbought", 80)

        adx = calculate_adx(df, 14)
        if pd.isna(adx.iloc[-1]) or adx.iloc[-1] > adx_ceiling:
            return 0  # Only trade in ranging markets

        lowest = df["Low"].rolling(k_period).min()
        highest = df["High"].rolling(k_period).max()
        k = 100 * (df["Close"] - lowest) / (highest - lowest + 1e-10)
        d = k.rolling(d_period).mean()

        # %K crosses above %D from oversold
        if (k.iloc[-1] > d.iloc[-1] and k.iloc[-2] <= d.iloc[-2]
                and k.iloc[-2] < oversold):
            return 1
        # %K crosses below %D from overbought
        if (k.iloc[-1] < d.iloc[-1] and k.iloc[-2] >= d.iloc[-2]
                and k.iloc[-2] > overbought):
            return -1
        return 0


# ═════════════════════════════════════════════════════════════════
#  POSITION MANAGER
# ═════════════════════════════════════════════════════════════════
class PositionManager:
    """Track open positions, manage trailing stops, time stops."""

    def __init__(self):
        self.positions = {}  # tag -> position_info
        self.trade_log = []

    def register_trade(self, tag: str, trade_id: str, strategy_config: dict,
                        signal_result: dict, units: int):
        self.positions[tag] = {
            "trade_id": trade_id,
            "strategy_id": strategy_config["strategy_id"],
            "pair": strategy_config["pair"],
            "timeframe": strategy_config["timeframe"],
            "direction": "long" if signal_result["signal"] == 1 else "short",
            "entry_price": signal_result["entry_price"],
            "sl_price": signal_result["sl_price"],
            "tp_price": signal_result.get("tp_price"),
            "trail_mult": signal_result.get("trail_mult"),
            "current_atr": signal_result["current_atr"],
            "best_price": signal_result["entry_price"],
            "entry_time": datetime.utcnow().isoformat(),
            "bars_held": 0,
            "units": units,
        }
        log.info(f"POSITION OPENED: {tag} | {self.positions[tag]}")

    def update_positions(self, trader: OANDATrader, candle_data: dict):
        """Check all open positions for trailing stop updates and time stops."""
        closed = []

        for tag, pos in self.positions.items():
            pair = pos["pair"]
            tf = pos["timeframe"]

            # Get current data
            df = candle_data.get((pair, tf))
            if df is None or df.empty:
                continue

            pos["bars_held"] += 1
            current_price = df["Close"].iloc[-1]

            # Time stop: close if not in profit after 20 bars
            time_stop_bars = 20
            if pos["bars_held"] >= time_stop_bars:
                if pos["direction"] == "long" and current_price <= pos["entry_price"]:
                    log.info(f"TIME STOP: {tag} — not profitable after {pos['bars_held']} bars")
                    self._close_position(trader, tag, pos, "time_stop")
                    closed.append(tag)
                    continue
                elif pos["direction"] == "short" and current_price >= pos["entry_price"]:
                    log.info(f"TIME STOP: {tag} — not profitable after {pos['bars_held']} bars")
                    self._close_position(trader, tag, pos, "time_stop")
                    closed.append(tag)
                    continue

            # Trailing stop update
            if pos["trail_mult"]:
                atr = calculate_atr(df, 14)
                current_atr = atr.iloc[-1]
                if pd.isna(current_atr):
                    continue

                trail_dist = pos["trail_mult"] * current_atr

                if pos["direction"] == "long":
                    if df["High"].iloc[-1] > pos["best_price"]:
                        pos["best_price"] = df["High"].iloc[-1]
                    new_sl = pos["best_price"] - trail_dist
                    if new_sl > pos["sl_price"]:
                        pos["sl_price"] = new_sl
                        try:
                            trader.update_trade_sl(pos["trade_id"], new_sl)
                            log.info(f"TRAILING SL UPDATED: {tag} -> {new_sl:.5f}")
                        except Exception as e:
                            log.error(f"Failed to update SL for {tag}: {e}")

                elif pos["direction"] == "short":
                    if df["Low"].iloc[-1] < pos["best_price"]:
                        pos["best_price"] = df["Low"].iloc[-1]
                    new_sl = pos["best_price"] + trail_dist
                    if new_sl < pos["sl_price"]:
                        pos["sl_price"] = new_sl
                        try:
                            trader.update_trade_sl(pos["trade_id"], new_sl)
                            log.info(f"TRAILING SL UPDATED: {tag} -> {new_sl:.5f}")
                        except Exception as e:
                            log.error(f"Failed to update SL for {tag}: {e}")

        for tag in closed:
            del self.positions[tag]

    def _close_position(self, trader: OANDATrader, tag: str,
                         pos: dict, reason: str):
        try:
            result = trader.close_trade(pos["trade_id"])
            log.info(f"POSITION CLOSED: {tag} | reason={reason}")

            self.trade_log.append({
                "tag": tag,
                "strategy_id": pos["strategy_id"],
                "pair": pos["pair"],
                "direction": pos["direction"],
                "entry_price": pos["entry_price"],
                "entry_time": pos["entry_time"],
                "exit_time": datetime.utcnow().isoformat(),
                "exit_reason": reason,
                "bars_held": pos["bars_held"],
            })
        except Exception as e:
            log.error(f"Failed to close {tag}: {e}")

    def sync_with_broker(self, trader: OANDATrader):
        """Check broker for trades that were closed by SL/TP."""
        try:
            open_trades = trader.get_open_trades()
            open_ids = {t["id"] for t in open_trades}

            closed = []
            for tag, pos in self.positions.items():
                if pos["trade_id"] not in open_ids:
                    log.info(f"TRADE CLOSED BY BROKER: {tag} (SL/TP hit)")
                    self.trade_log.append({
                        "tag": tag,
                        "strategy_id": pos["strategy_id"],
                        "pair": pos["pair"],
                        "direction": pos["direction"],
                        "entry_price": pos["entry_price"],
                        "entry_time": pos["entry_time"],
                        "exit_time": datetime.utcnow().isoformat(),
                        "exit_reason": "sl_tp_hit",
                        "bars_held": pos["bars_held"],
                    })
                    closed.append(tag)

            for tag in closed:
                del self.positions[tag]

        except Exception as e:
            log.error(f"Failed to sync with broker: {e}")

    def save_trade_log(self):
        if self.trade_log:
            df = pd.DataFrame(self.trade_log)
            path = LOG_DIR / "live_trades.csv"
            df.to_csv(path, index=False)
            log.info(f"Trade log saved: {path} ({len(self.trade_log)} trades)")

    @property
    def open_count(self):
        return len(self.positions)

    def has_position_for(self, pair: str, strategy_id: int) -> bool:
        for pos in self.positions.values():
            if pos["pair"] == pair and pos["strategy_id"] == strategy_id:
                return True
        return False


# ═════════════════════════════════════════════════════════════════
#  KILL SWITCH MONITOR
# ═════════════════════════════════════════════════════════════════
class KillSwitchMonitor:
    """Monitor live performance and pause strategies if thresholds breached."""

    def __init__(self, initial_equity: float, kill_config: dict):
        self.initial_equity = initial_equity
        self.peak_equity = initial_equity
        self.config = kill_config
        self.paused_strategies = set()
        self.trade_results = []

    def check(self, current_equity: float, trade_log: list) -> list:
        """Return list of triggered alerts."""
        alerts = []

        # Track peak equity
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity

        # Max drawdown check
        dd = (current_equity - self.peak_equity) / self.peak_equity
        max_dd_threshold = self.config.get("max_dd_multiplier", 1.5) * -0.05
        if dd < max_dd_threshold:
            alerts.append(f"KILL: Drawdown {dd:.1%} exceeds threshold {max_dd_threshold:.1%}")

        # Single trade loss check
        max_single_loss = self.config.get("single_trade_max_loss", 0.03)
        for trade in trade_log[-5:]:  # check recent trades
            pnl_pct = trade.get("pnl_pct", 0)
            if pnl_pct < -max_single_loss:
                alerts.append(
                    f"KILL: Single trade loss {pnl_pct:.1%} exceeds {max_single_loss:.0%}"
                )

        return alerts

    def is_paused(self, strategy_id: int) -> bool:
        return strategy_id in self.paused_strategies

    def pause_strategy(self, strategy_id: int, reason: str):
        self.paused_strategies.add(strategy_id)
        log.warning(f"STRATEGY PAUSED: ID {strategy_id} — {reason}")


# ═════════════════════════════════════════════════════════════════
#  POSITION SIZING
# ═════════════════════════════════════════════════════════════════
def calculate_units(equity: float, risk_pct: float, sl_pips: float,
                     pair: str) -> int:
    """Calculate position size in units."""
    if sl_pips <= 0:
        return 0

    risk_amount = equity * risk_pct
    pip_val = config.pip_size(pair)  # value of 1 pip per unit
    raw_units = risk_amount / (sl_pips * pip_val)
    units = int(math.floor(raw_units / config.LOT_ROUNDING) * config.LOT_ROUNDING)

    if units < config.MIN_LOT_SIZE:
        return config.MIN_LOT_SIZE  # minimum lot

    return units


# ═════════════════════════════════════════════════════════════════
#  MAIN BOT LOOP
# ═════════════════════════════════════════════════════════════════
def load_deployment_config() -> dict:
    path = Path(config.RESULTS_DIR) / "deployment_config.json"
    if not path.exists():
        log.error(f"No deployment config found at {path}")
        log.error("Run backtest_runner.py first to generate shortlisted strategies.")
        sys.exit(1)

    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Forex Live Trading Bot")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate signals without placing orders")
    parser.add_argument("--interval", type=int, default=300,
                        help="Check interval in seconds (default: 300 = 5 min)")
    args = parser.parse_args()

    # Load config
    deploy = load_deployment_config()
    strategies = deploy.get("strategies", [])
    kill_config = deploy.get("kill_switches", {})

    if not strategies:
        log.error("No strategies in deployment config.")
        sys.exit(1)

    log.info("=" * 60)
    log.info("FOREX LIVE TRADING BOT")
    log.info(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
    log.info(f"Strategies: {len(strategies)}")
    log.info(f"Check interval: {args.interval}s")
    log.info("=" * 60)

    for s in strategies:
        log.info(f"  {s['strategy_name']} | {s['pair']} {s['timeframe']} | {s['exit_variant']}")

    # Initialize components
    trader = OANDATrader()
    signal_engine = SignalEngine()
    position_manager = PositionManager()

    # Get initial equity
    try:
        initial_equity = trader.get_equity()
        log.info(f"Account equity: ${initial_equity:,.2f}")
    except Exception as e:
        log.error(f"Failed to get account info: {e}")
        initial_equity = config.INITIAL_EQUITY
        log.info(f"Using default equity: ${initial_equity:,.2f}")

    kill_monitor = KillSwitchMonitor(initial_equity, kill_config)

    # Track last processed candle to avoid duplicate signals
    last_candle_time = {}

    log.info("\nBot running. Press Ctrl+C to stop.\n")

    cycle = 0
    while True:
        try:
            cycle += 1
            now = datetime.utcnow()

            # Fetch candle data for all strategy pairs/timeframes
            candle_data = {}
            pairs_tfs = set()
            for s in strategies:
                pairs_tfs.add((s["pair"], s["timeframe"]))

            for pair, tf in pairs_tfs:
                granularity = config.OANDA_GRANULARITY.get(tf, tf)
                try:
                    df = trader.get_candles(pair, granularity, count=200)
                    if not df.empty:
                        candle_data[(pair, tf)] = df
                except Exception as e:
                    log.error(f"Failed to fetch {pair} {tf}: {e}")

            # Sync positions with broker (check for SL/TP fills)
            if not args.dry_run:
                position_manager.sync_with_broker(trader)

            # Process each strategy
            for s in strategies:
                sid = s["strategy_id"]
                pair = s["pair"]
                tf = s["timeframe"]
                key = (pair, tf)

                # Skip paused strategies
                if kill_monitor.is_paused(sid):
                    continue

                # Skip if already have a position for this strategy/pair
                if position_manager.has_position_for(pair, sid):
                    continue

                # Skip if max positions reached
                if position_manager.open_count >= config.MAX_CONCURRENT_POSITIONS:
                    continue

                # Get candle data
                df = candle_data.get(key)
                if df is None or df.empty:
                    continue

                # Check if we have a new candle (avoid duplicate signals)
                latest_time = df.index[-1]
                tag_key = f"{sid}_{pair}_{tf}"
                if tag_key in last_candle_time and last_candle_time[tag_key] == latest_time:
                    continue
                last_candle_time[tag_key] = latest_time

                # Generate signal
                result = signal_engine.compute_signal(s, df)

                if result["signal"] == 0:
                    continue

                # We have a signal!
                direction = "LONG" if result["signal"] == 1 else "SHORT"
                log.info(
                    f"\n{'='*50}\n"
                    f"SIGNAL: {direction} {pair} | {s['strategy_name']}\n"
                    f"  Price: {result['entry_price']:.5f}\n"
                    f"  SL: {result['sl_price']:.5f}\n"
                    f"  TP: {result.get('tp_price', 'trailing')}\n"
                    f"  ATR: {result['current_atr']:.5f}\n"
                    f"{'='*50}"
                )

                if args.dry_run:
                    log.info("  [DRY RUN] Order not placed.")
                    continue

                # Calculate position size
                try:
                    equity = trader.get_equity()
                except Exception:
                    equity = initial_equity

                sl_dist_pips = abs(result["entry_price"] - result["sl_price"]) / config.pip_size(pair)
                units = calculate_units(
                    equity, config.PER_POSITION_RISK_PCT,
                    sl_dist_pips, pair
                )

                if result["signal"] == -1:
                    units = -units  # negative = short

                # Place order
                try:
                    order_result = trader.place_market_order(
                        pair, units,
                        sl_price=result["sl_price"],
                        tp_price=result.get("tp_price"),
                    )

                    # Extract trade ID from response
                    fill = order_result.get("orderFillTransaction", {})
                    trade_ids = fill.get("tradeOpened", {}).get("tradeID")
                    if not trade_ids:
                        # Try alternate response format
                        trades_opened = fill.get("tradesOpened", [])
                        trade_ids = trades_opened[0]["tradeID"] if trades_opened else None

                    if trade_ids:
                        tag = f"{sid}_{pair}_{now.strftime('%Y%m%d_%H%M')}"
                        position_manager.register_trade(
                            tag, trade_ids, s, result, abs(units)
                        )
                    else:
                        log.warning(f"Order filled but no trade ID found: {order_result}")

                except Exception as e:
                    log.error(f"ORDER FAILED: {e}")

            # Update trailing stops on open positions
            if not args.dry_run:
                position_manager.update_positions(trader, candle_data)

            # Kill switch check
            if not args.dry_run:
                try:
                    current_equity = trader.get_equity()
                    alerts = kill_monitor.check(
                        current_equity, position_manager.trade_log
                    )
                    for alert in alerts:
                        log.error(f"🚨 {alert}")
                except Exception:
                    pass

            # Save trade log periodically
            if cycle % 12 == 0:  # every ~hour at 5min intervals
                position_manager.save_trade_log()

            # Status
            if cycle % 6 == 0:  # every ~30 min
                log.info(
                    f"[Cycle {cycle}] Open positions: {position_manager.open_count} | "
                    f"Total trades: {len(position_manager.trade_log)} | "
                    f"Time: {now.strftime('%H:%M UTC')}"
                )

            # Sleep until next check
            time.sleep(args.interval)

        except KeyboardInterrupt:
            log.info("\nShutting down...")
            position_manager.save_trade_log()
            log.info("Trade log saved. Goodbye.")
            break
        except Exception as e:
            log.error(f"Unexpected error: {e}", exc_info=True)
            time.sleep(30)  # wait before retry


if __name__ == "__main__":
    main()
