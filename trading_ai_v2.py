#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trading AI v2 — paper trading only (NO real exchange orders).

Migration from original script.py:
  * Keep script in the SAME directory as your existing ai_storage/.
  * It reads the original: ppo_trading_model.zip, normalizer_stats.npz,
    experience_log.json, live_portfolio.json, news_brain.json.
  * Original accumulated_candles.npz WITHOUT timestamps is preserved,
    NOT treated as deduplicated history. New history: candles_v2.npz.
  * Existing portfolio, open legacy futures, counters, old pending orders,
    and both historical and unfinished experience summaries are retained.
  * First run creates backups of every legacy file in ai_storage/backup_v2_*.
  * Model input 645 and output 6 are preserved to load legacy PPO weights.

Requirements: Python 3.10+, numpy, pandas, ccxt, ta, gymnasium,
              torch, stable-baselines3.
Install yourself: python -m pip install -r requirements_trading_v2.txt

NOT audited for real-money trading; OHLC simulation cannot model actual fills,
liquidity, latency, funding, or exchange-specific futures margin/liquidations.
"""
from __future__ import annotations

import argparse
import copy
import json
import hashlib
import math
import re
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym, spaces = None, None

PAIRS = ("BTC/USDT", "ETH/USDT")
TIMEFRAME = "15m"
PERIOD_SEC = 900
LOOKBACK = 20
CANDLE_LIMIT = 500
CYCLES_PER_TRAIN = 10
NEWS_EVERY_N_BATCHES = 3
TRAIN_STEPS = 2048
OBS_DIM = 645  # 2 assets x 20 x 16 + 5 portfolio features
FEATURES = (
    "open_rel", "high_rel", "low_rel", "close_rel", "vol_rel",
    "rsi_norm", "macd_rel", "macd_sig_rel", "macd_hist_rel",
    "bb_width", "bb_pctb", "ema20_rel", "ema50_rel",
    "atr_pct", "realized_vol", "volume_ratio",
)
INITIAL_BALANCE = 10_000.0
MAKER_FEE = 0.0002  # Assumption for passive spot limit orders
TAKER_FEE = 0.0006  # Assumption for futures open/close & protective exits
MIN_ORDER_USD = 25.0
SIGNAL_THRESHOLD = 0.38
FUTURES_TRIGGER = 0.68
MAX_ASSET_EXPOSURE = 0.12
MAX_TOTAL_EXPOSURE = 0.20
MAX_FUTURES_NOTIONAL = 0.05
MAX_ORDER_FRACTION = 0.20
STOP_LOSS_PCT = 0.02
DAILY_LOSS_LIMIT = 0.03
MAX_PEAK_DRAWDOWN = 0.20
MAX_CANDLES_STORED = 20000
TRAIN_SPLIT = 0.80
MIN_TRAIN_CANDLES = 150
MIN_VAL_CANDLES = 50
ALLOW_NEW_BANK_LOANS = False
ENABLE_NEWS_AS_FEATURE = False  # Historical as-of timestamps are not available.

BASE_DIR = Path(__file__).resolve().parent / "ai_storage"
MODEL_PATH = BASE_DIR / "ppo_trading_model"
NORM_PATH = BASE_DIR / "normalizer_stats.npz"
PORTFOLIO_PATH = BASE_DIR / "live_portfolio.json"
EXPERIENCE_PATH = BASE_DIR / "experience_log.json"
LEGACY_CANDLES = BASE_DIR / "accumulated_candles.npz"
CANDLES_V2 = BASE_DIR / "candles_v2.npz"
NEWS_PATH = BASE_DIR / "news_brain.json"
MIGRATION_MARKER = BASE_DIR / ".v2_backup_complete"


def ts_utc(t: Any) -> pd.Timestamp:
    return pd.Timestamp(t).tz_localize("UTC") if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t).tz_convert("UTC")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def finite(x: Any, fallback: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return copy.deepcopy(default)
    try:
        with path.open("r", encoding="utf-8") as f:
            value = json.load(f)
        if not isinstance(value, dict):
            raise ValueError("JSON root must be an object")
        return value
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Cannot read {path}. It has NOT been overwritten: {e}") from e


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def backup_legacy_files() -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    if MIGRATION_MARKER.exists():
        return
    paths = [MODEL_PATH.with_suffix(".zip"), NORM_PATH, PORTFOLIO_PATH,
             EXPERIENCE_PATH, LEGACY_CANDLES, NEWS_PATH]
    existing = [p for p in paths if p.exists()]
    dst = BASE_DIR / ("backup_v2_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    dst.mkdir(exist_ok=False)
    for p in existing:
        shutil.copy2(p, dst / p.name)
    MIGRATION_MARKER.write_text(f"{dst.name}\n{now_utc()}\n", encoding="utf-8")
    print(f"[Backup] {len(existing)} old files copied to {dst}")
    if LEGACY_CANDLES.exists():
        print("[Migration] Old accumulated_candles.npz preserved; it has no timestamps. "
              "New training uses candles_v2.npz populated from exchange timestamps.")


def default_portfolio() -> dict:
    return {
        "cash": INITIAL_BALANCE, "debt": 0.0, "loans_taken": 0, "loans_repaid": 0,
        "inventory": {s: 0.0 for s in PAIRS},
        "avg_entry_price": {s: 0.0 for s in PAIRS},
        "futures_positions": {
            s: {"side": "БЕЗ СТАВКИ", "qty": 0.0, "entry_price": 0.0, "margin_usd": 0.0}
            for s in PAIRS
        },
        "peak_value": INITIAL_BALANCE,
        "total_realized_pnl": 0.0, "total_fees": 0.0,
        "buy_trades": 0, "sell_trades": 0, "winning_sells": 0,
        "pending_orders": {}, "last_candle_ts": None,
        "risk_day": None, "risk_day_start_equity": None,
        "risk_block_new_positions": False,
        "schema_version": 2,
    }


def load_portfolio() -> dict:
    d = default_portfolio()
    old = read_json(PORTFOLIO_PATH, {})
    d.update(old)
    for k in ("inventory", "avg_entry_price", "futures_positions"):
        if not isinstance(d.get(k), dict):
            raise ValueError(f"Invalid portfolio.{k}; refusing to replace old file")
    for s in PAIRS:
        d["inventory"].setdefault(s, 0.0)
        d["avg_entry_price"].setdefault(s, 0.0)
        d["futures_positions"].setdefault(s, default_portfolio()["futures_positions"][s])
    if not isinstance(d.get("pending_orders"), dict):
        raise ValueError("Invalid pending_orders")
    d["schema_version"] = 2
    return d


def load_experience() -> dict:
    defaults = {"total_cycles_completed": 0, "analysis_batches_completed": 0,
                "current_batch_cycles": [], "history_summaries": []}
    raw = read_json(EXPERIENCE_PATH, {})
    defaults.update(raw)
    if not isinstance(defaults["current_batch_cycles"], list) or not isinstance(defaults["history_summaries"], list):
        raise ValueError("Invalid old experience_log structure; refusing overwrite")
    return defaults


def portfolio_equity(p: dict, prices: dict[str, float]) -> float:
    total = finite(p.get("cash")) - finite(p.get("debt"))
    for sym in PAIRS:
        px = finite(prices[sym])
        total += finite(p["inventory"].get(sym)) * px
        f = p["futures_positions"].get(sym, {})
        qty = finite(f.get("qty"))
        margin = finite(f.get("margin_usd"))
        entry = finite(f.get("entry_price"))
        sign = 1 if f.get("side") == "ЛОНГ" else -1
        total += margin + sign * (px - entry) * qty if qty > 0 else 0.0
    return total


def exposure(p: dict, prices: dict[str, float]) -> tuple[float, dict[str, float]]:
    per = {}
    for s in PAIRS:
        per[s] = finite(p["inventory"].get(s)) * finite(prices[s]) + (
            finite(p["futures_positions"].get(s, {}).get("qty")) * finite(prices[s])
        )
    return sum(per.values()), per


def risk_block(p: dict, prices: dict[str, float], day: str) -> bool:
    equity = portfolio_equity(p, prices)
    if p.get("risk_day") != day:
        p["risk_day"] = day
        p["risk_day_start_equity"] = equity
    start = max(finite(p.get("risk_day_start_equity"), equity), 1.0)
    peak = max(finite(p.get("peak_value"), equity), equity)
    p["peak_value"] = peak
    blocked = (equity <= start * (1 - DAILY_LOSS_LIMIT) or
               equity <= peak * (1 - MAX_PEAK_DRAWDOWN) or
               finite(p.get("debt")) > 0 or equity <= 0)
    p["risk_block_new_positions"] = blocked
    return blocked


class RunningNormalizer:
    """Loads old normalizer_stats.npz with the original 645-vector layout."""
    def __init__(self, dim: int = OBS_DIM, clip: float = 5.0):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4
        self.clip = clip

    def load(self, path: Path = NORM_PATH) -> bool:
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as data:
                m, v, c = data["mean"], data["var"], float(data["count"][0])
            if m.shape != (OBS_DIM,) or v.shape != (OBS_DIM,) or not np.all(np.isfinite(m)) or not np.all(np.isfinite(v)):
                raise ValueError("Normalizer shape/value mismatch")
            self.mean, self.var, self.count = m.astype(float), np.maximum(v.astype(float), 1e-6), c
            return True
        except Exception as e:
            raise RuntimeError(f"Old normalizer exists but cannot be loaded: {e}") from e

    def save(self, path: Path = NORM_PATH) -> None:
        atomic_npz(path, mean=self.mean, var=self.var, count=np.array([self.count]))

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float64).reshape(-1, OBS_DIM)
        bmean, bvar, n = x.mean(axis=0), x.var(axis=0), len(x)
        delta = bmean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.var = np.maximum((self.var * self.count + bvar * n + (delta ** 2) * self.count * n / total) / total, 1e-6)
        self.count = total

    def normalize(self, obs: np.ndarray, train: bool = False) -> np.ndarray:
        obs = np.nan_to_num(np.asarray(obs, np.float64), nan=0.0, posinf=5.0, neginf=-5.0)
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"Expected {OBS_DIM} features, got {obs.shape}")
        if train:
            self.update(obs)
        return np.clip((obs - self.mean) / (np.sqrt(self.var) + 1e-8), -self.clip, self.clip).astype(np.float32)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    from ta.trend import MACD, EMAIndicator
    from ta.momentum import RSIIndicator
    from ta.volatility import BollingerBands, AverageTrueRange
    df = df.copy()
    close, high, low, op, volume = (df[c].astype(float) for c in ("close", "high", "low", "open", "volume"))
    prev = close.shift(1)
    df["open_rel"] = op / prev - 1
    df["high_rel"] = high / close - 1
    df["low_rel"] = low / close - 1
    df["close_rel"] = close / prev - 1
    vma = volume.rolling(20).mean()
    df["vol_rel"] = volume / (vma + 1e-8) - 1
    rsi = RSIIndicator(close, window=14).rsi()
    df["rsi_norm"] = np.clip((rsi - 50) / 50, -1, 1)
    macd = MACD(close, window_slow=26, window_fast=12, window_sign=9)
    df["macd_rel"] = 100 * macd.macd() / close
    df["macd_sig_rel"] = 100 * macd.macd_signal() / close
    df["macd_hist_rel"] = 100 * macd.macd_diff() / close
    bb = BollingerBands(close, window=20, window_dev=2)
    width = bb.bollinger_hband() - bb.bollinger_lband()
    df["bb_width"] = width / (bb.bollinger_mavg() + 1e-8)
    df["bb_pctb"] = (close - bb.bollinger_lband()) / (width + 1e-8) - .5
    df["ema20_rel"] = EMAIndicator(close, window=20).ema_indicator() / close - 1
    df["ema50_rel"] = EMAIndicator(close, window=50).ema_indicator() / close - 1
    df["atr_pct"] = AverageTrueRange(high, low, close, window=14).average_true_range() / close
    df["realized_vol"] = np.log(close / prev).rolling(20).std()
    df["volume_ratio"] = np.clip(volume / (vma + 1e-8), 0, 10) / 5
    return df.dropna(subset=list(FEATURES)).reset_index(drop=True)


def get_exchange():
    import ccxt
    for exchange_id in ("binance", "bybit", "okx", "kucoin", "binanceus"):
        try:
            x = getattr(ccxt, exchange_id)({"enableRateLimit": True, "timeout": 15000})
            x.load_markets()
            if all(s in x.markets for s in PAIRS):
                print(f"[Data] Using {exchange_id} (OHLCV only, no auth/orders)")
                return x
        except Exception as e:
            print(f"[Data] {exchange_id}: {type(e).__name__}")
    raise RuntimeError("No reachable exchange with BTC/USDT and ETH/USDT OHLCV")


def fetch_candles(exchange) -> dict[str, pd.DataFrame]:
    raw = {}
    for s in PAIRS:
        candles = exchange.fetch_ohlcv(s, timeframe=TIMEFRAME, limit=CANDLE_LIMIT + 90)
        if len(candles) < MIN_TRAIN_CANDLES + MIN_VAL_CANDLES + LOOKBACK + 55:
            raise RuntimeError(f"Not enough candles for {s}: {len(candles)}")
        frame = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        frame = frame.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        current = pd.Timestamp.now(tz="UTC")
        frame = frame[frame["timestamp"] + pd.Timedelta(seconds=PERIOD_SEC) <= current]
        raw[s] = frame
    common = sorted(set(raw[PAIRS[0]]["timestamp"]).intersection(raw[PAIRS[1]]["timestamp"]))
    if len(common) < MIN_TRAIN_CANDLES + MIN_VAL_CANDLES + LOOKBACK + 55:
        raise RuntimeError("Not enough common closed candle timestamps")
    result = {}
    for s in PAIRS:
        df = compute_features(raw[s][raw[s]["timestamp"].isin(common)].reset_index(drop=True))
        result[s] = df.tail(CANDLE_LIMIT).reset_index(drop=True)
    common2 = sorted(set(result[PAIRS[0]]["timestamp"]).intersection(result[PAIRS[1]]["timestamp"]))
    result = {s: result[s][result[s]["timestamp"].isin(common2)].reset_index(drop=True) for s in PAIRS}
    if len(common2) < LOOKBACK + 3:
        raise RuntimeError("Insufficient synchronized indicator data")
    return result


def append_deduplicated_history(frames: dict[str, pd.DataFrame], path: Path = CANDLES_V2) -> None:
    """Only new timestamped candles; source legacy candles lacking timestamps are untouched."""
    arrays: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                arrays[key] = data[key].copy()
    output: dict[str, np.ndarray] = {}
    for s in PAIRS:
        tkey, fkey, pkey = f"{s}_ts", f"{s}_feat", f"{s}_price"
        new = frames[s]
        ts = (new["timestamp"].astype("int64") // 10**9).to_numpy(np.int64)
        feat = new[list(FEATURES)].to_numpy(np.float32)
        price = new[["open", "high", "low", "close"]].to_numpy(np.float64)
        if tkey in arrays:
            ts = np.concatenate([arrays[tkey], ts])
            feat = np.vstack([arrays[fkey], feat])
            price = np.vstack([arrays[pkey], price])
        # Stable unique timestamp mapping; latest downloaded sample wins.
        unique_indices = np.unique(ts[::-1], return_index=True)[1]
        chosen = np.sort(len(ts) - 1 - unique_indices)
        order = np.argsort(ts[chosen])
        chosen = chosen[order][-MAX_CANDLES_STORED:]
        output[tkey], output[fkey], output[pkey] = ts[chosen], feat[chosen], price[chosen]
    # Check strict timestamp alignment across assets to avoid mismatched observations.
    common = np.intersect1d(output[f"{PAIRS[0]}_ts"], output[f"{PAIRS[1]}_ts"])
    if len(common) <= LOOKBACK + 2:
        raise RuntimeError("Timestamped candle history contains too few aligned records")
    final = {}
    for s in PAIRS:
        pos = np.searchsorted(output[f"{s}_ts"], common)
        for col in ("ts", "feat", "price"):
            final[f"{s}_{col}"] = output[f"{s}_{col}"][pos]
    atomic_npz(path, **final)


def load_training_frames(path: Path = CANDLES_V2) -> dict[str, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as data:
        ret = {}
        for s in PAIRS:
            ts = data[f"{s}_ts"]
            f = data[f"{s}_feat"]
            p = data[f"{s}_price"]
            frame = pd.DataFrame(f, columns=list(FEATURES))
            for i, k in enumerate(("open", "high", "low", "close")):
                frame[k] = p[:, i]
            frame["timestamp"] = pd.to_datetime(ts, unit="s", utc=True)
            ret[s] = frame
        if not ret[PAIRS[0]]["timestamp"].equals(ret[PAIRS[1]]["timestamp"]):
            raise RuntimeError("Candle timestamp mismatch")
        return ret


def plan_orders(action: np.ndarray, portfolio: dict, prices: dict[str, float], blocked: bool = False) -> dict:
    """Single planner for RL simulator and running paper bot, preserving old fields."""
    action = np.asarray(action, dtype=np.float32).reshape(6)
    equity = max(portfolio_equity(portfolio, prices), 0.0)
    total_exp, per = exposure(portfolio, prices)
    orders = {}
    cash_reserved = 0.0
    virtual_total = total_exp
    virtual_asset = dict(per)
    for i, s in enumerate(sorted(PAIRS)):
        sig = float(np.clip(action[i * 3], -1, 1))
        fraction = float(np.clip(action[i * 3 + 1], 0, 1))
        spread_factor = float(np.clip(action[i * 3 + 2], 0, 1))
        # Legacy output head interpretation and ordering remain unchanged.
        spread_pct = 0.001 + 0.008 * spread_factor
        price = prices[s]
        bid = price * (1.0 - spread_pct / 2)
        ask = price * (1.0 + spread_pct / 2)
        order = {"version": 2, "action": "НАБЛЮДЕНИЕ", "bet_direction": "БЕЗ СТАВКИ",
                 "bet_usd": 0.0, "current_price": round(price, 8),
                 "bid_price": round(bid, 8), "ask_price": round(ask, 8),
                 "spread_pct": round(spread_pct * 100.0, 4),
                 "buy_usd": 0.0, "sell_qty": 0.0}
        inv = finite(portfolio["inventory"].get(s))
        if sig < -SIGNAL_THRESHOLD and inv > 0:
            order["action"] = "ПРОДАТЬ"
            order["sell_qty"] = round(inv * max(0.15, fraction), 9)
        elif sig > SIGNAL_THRESHOLD and not blocked:
            order["action"] = "КУПИТЬ"
            budget = min(max(0.0, finite(portfolio["cash"]) - cash_reserved) / (1 + MAKER_FEE),
                         max(0.0, equity * MAX_ASSET_EXPOSURE - virtual_asset[s]),
                         max(0.0, equity * MAX_TOTAL_EXPOSURE - virtual_total),
                         equity * MAX_ORDER_FRACTION)
            amount = budget * max(0.15, fraction)
            if amount >= MIN_ORDER_USD:
                order["buy_usd"] = round(amount, 8)
                virtual_total += amount
                virtual_asset[s] += amount
                cash_reserved += amount * (1 + MAKER_FEE)
        # One-candle futures: only when allocation caps allow and no legacy open future.
        if not blocked and abs(sig) >= FUTURES_TRIGGER and finite(portfolio["futures_positions"][s].get("qty")) <= 0:
            capacity = min(max(0.0, equity * MAX_ASSET_EXPOSURE - virtual_asset[s]),
                           max(0.0, equity * MAX_TOTAL_EXPOSURE - virtual_total),
                           equity * MAX_FUTURES_NOTIONAL,
                           max(0.0, finite(portfolio["cash"]) - cash_reserved) / (1 + 2 * TAKER_FEE))
            stake = capacity * max(0.25, fraction)
            if stake >= MIN_ORDER_USD:
                order["bet_direction"] = "ЛОНГ (ВВЕРХ)" if sig > 0 else "ШОРТ (ВНИЗ)"
                order["bet_usd"] = round(stake, 8)
                virtual_total += stake
                virtual_asset[s] += stake
                cash_reserved += stake * (1 + 2 * TAKER_FEE)
        orders[s] = order
    return orders


def close_futures(p: dict, sym: str, exit_price: float, fee_rate: float = MAKER_FEE) -> tuple[str, float, float] | None:
    f = p["futures_positions"][sym]
    qty, entry, margin = finite(f.get("qty")), finite(f.get("entry_price")), finite(f.get("margin_usd"))
    if qty <= 0:
        return None
    side = f.get("side")
    raw = (exit_price - entry) * qty * (1 if side == "ЛОНГ" else -1)
    fee = exit_price * qty * fee_rate
    pnl = max(-margin, raw - fee)
    p["cash"] += max(0.0, margin + pnl)
    p["total_fees"] += fee
    p["total_realized_pnl"] += pnl
    p["sell_trades"] += 1
    p["winning_sells"] += int(pnl > 0)
    p["futures_positions"][sym] = {"side": "БЕЗ СТАВКИ", "qty": 0.0, "entry_price": 0.0, "margin_usd": 0.0}
    return f"{sym}: ЗАКРЫТА СТАВКА {side} ({qty:.6f} по ${exit_price:.2f}), PnL ${pnl:+.2f}", pnl, fee


def sell_spot(p: dict, sym: str, qty: float, price: float, fee_rate: float) -> tuple[float, float]:
    qty = min(finite(p["inventory"].get(sym)), max(0.0, qty))
    if qty <= 0:
        return 0.0, 0.0
    gross = qty * price
    fee = gross * fee_rate
    pnl = gross - fee - qty * finite(p["avg_entry_price"].get(sym))
    p["cash"] += gross - fee
    p["inventory"][sym] = max(0.0, finite(p["inventory"][sym]) - qty)
    if p["inventory"][sym] < 1e-10:
        p["inventory"][sym] = 0.0
        p["avg_entry_price"][sym] = 0.0
    p["total_realized_pnl"] += pnl
    p["total_fees"] += fee
    p["sell_trades"] += 1
    p["winning_sells"] += int(pnl > 0)
    return pnl, fee


def buy_spot(p: dict, sym: str, amount: float, price: float) -> tuple[float, float]:
    qty = amount / price
    fee = amount * MAKER_FEE
    old = finite(p["inventory"].get(sym))
    old_cost = old * finite(p["avg_entry_price"].get(sym))
    p["inventory"][sym] = old + qty
    p["avg_entry_price"][sym] = (old_cost + amount + fee) / max(p["inventory"][sym], 1e-10)
    p["cash"] -= amount + fee
    p["total_fees"] += fee
    p["buy_trades"] += 1
    return qty, fee


def process_new_candle(p: dict, orders: dict, candle_dict: dict[str, dict],
                       allow_new: bool = True) -> dict:
    """One execution function for both environment and live paper simulation.

    Limit orders are approximated from high/low and filled at LIMIT (not an
    optimistic better price). Futures are 1x one-candle positions: open at the
    next candle OPEN and close at its CLOSE, with both taker fees. Old futures
    already stored in portfolio close once at candle CLOSE. No real orders.
    """
    events, realized, total_fees = [], 0.0, 0.0
    per = {s: {"bought_qty": 0.0, "bought_usd": 0.0, "sold_qty": 0.0,
               "pnl": 0.0, "bet_result": ""} for s in PAIRS}
    future_notional_used = 0.0
    # First close legacy existing futures, which were opened on an earlier close.
    for s in PAIRS:
        c = candle_dict[s]
        closed = close_futures(p, s, finite(c["close"]))
        if closed:
            message, pnl, fee = closed
            events.append(message)
            realized += pnl
            total_fees += fee
            per[s]["pnl"] += pnl
            per[s]["bet_result"] = message
    for s in PAIRS:
        c = candle_dict[s]
        op, high, low, close = (finite(c[k]) for k in ("open", "high", "low", "close"))
        if min(op, high, low, close) <= 0:
            raise ValueError(f"Invalid candle price {s}: {c}")
        o = orders.get(s, {})
        inv_before = finite(p["inventory"].get(s))
        # Protective exit uses stop price unless gap opens below it.
        stopped = False
        cost = finite(p["avg_entry_price"].get(s))
        if inv_before > 0 and cost > 0 and low <= cost * (1 - STOP_LOSS_PCT):
            stop = cost * (1 - STOP_LOSS_PCT)
            exit_px = min(stop, op)
            pnl, fee = sell_spot(p, s, inv_before, exit_px, TAKER_FEE)
            events.append(f"{s}: STOP-LOSS {inv_before:.6f} по ${exit_px:.2f}, PnL ${pnl:+.2f}")
            realized += pnl
            total_fees += fee
            per[s]["sold_qty"] += inv_before
            per[s]["pnl"] += pnl
            stopped = True
        # Legacy orders do not include v2's futures request; avoid double fill.
        bid = finite(o.get("bid_price"))
        ask = finite(o.get("ask_price"))
        buy_amount = finite(o.get("buy_usd"))
        sell_qty = finite(o.get("sell_qty"))
        if not stopped and o.get("action") in ("ПРОДАТЬ", "НАБЛЮДЕНИЕ", "МАРКЕТ-МЕЙКИНГ") \
                and sell_qty > 0 and high >= ask > 0:
            qty = min(sell_qty, finite(p["inventory"].get(s)))
            if qty * ask >= MIN_ORDER_USD:
                pnl, fee = sell_spot(p, s, qty, ask, MAKER_FEE)
                events.append(f"{s}: ПРОДАНО {qty:.6f} по ${ask:.2f}, PnL ${pnl:+.2f}")
                realized += pnl
                total_fees += fee
                per[s]["sold_qty"] += qty
                per[s]["pnl"] += pnl
        if not stopped and allow_new and o.get("action") in ("КУПИТЬ", "НАБЛЮДЕНИЕ", "МАРКЕТ-МЕЙКИНГ") \
                and buy_amount >= MIN_ORDER_USD and low <= bid and bid > 0:
            prices = {x: finite(candle_dict[x]["open"]) for x in PAIRS}
            eq = max(0.0, portfolio_equity(p, prices))
            exp_total, exp_asset = exposure(p, prices)
            budget = min(buy_amount,
                         max(0.0, finite(p["cash"])) / (1 + MAKER_FEE),
                         max(0.0, eq * MAX_ASSET_EXPOSURE - exp_asset[s]),
                         max(0.0, eq * MAX_TOTAL_EXPOSURE - exp_total))
            if budget >= MIN_ORDER_USD:
                qty, fee = buy_spot(p, s, budget, bid)
                events.append(f"{s}: КУПЛЕНО {qty:.6f} по ${bid:.2f} (${budget:.2f}, комиссия ${fee:.2f})")
                total_fees += fee
                per[s]["bought_qty"] += qty
                per[s]["bought_usd"] += budget
        if not stopped and allow_new and int(o.get("version", 1)) >= 2 and finite(o.get("bet_usd")) >= MIN_ORDER_USD:
            direction = str(o.get("bet_direction", ""))
            if "ЛОНГ" in direction or "ШОРТ" in direction:
                prices = {x: finite(candle_dict[x]["open"]) for x in PAIRS}
                eq = max(0.0, portfolio_equity(p, prices))
                total, by_sym = exposure(p, prices)
                stake = min(finite(o["bet_usd"]),
                            max(0.0, finite(p["cash"])) / (1 + 2 * TAKER_FEE),
                            max(0.0, eq * MAX_ASSET_EXPOSURE - by_sym[s]),
                            max(0.0, eq * MAX_TOTAL_EXPOSURE - total - future_notional_used),
                            eq * MAX_FUTURES_NOTIONAL)
                if stake >= MIN_ORDER_USD:
                    future_notional_used += stake
                    qty = stake / op
                    sign = 1 if "ЛОНГ" in direction else -1
                    open_fee = stake * TAKER_FEE
                    close_fee = qty * close * TAKER_FEE
                    pnl = max(-stake, (close - op) * qty * sign - close_fee)
                    p["cash"] -= stake + open_fee
                    p["cash"] += max(0.0, stake + pnl)
                    p["total_fees"] += open_fee + close_fee
                    p["total_realized_pnl"] += pnl - open_fee
                    p["buy_trades"] += 1
                    p["sell_trades"] += 1
                    p["winning_sells"] += int(pnl - open_fee > 0)
                    events.append(f"{s}: ФЬЮЧЕРС {'ЛОНГ' if sign > 0 else 'ШОРТ'} "
                                  f"{qty:.6f} с ${op:.2f} до ${close:.2f}, "
                                  f"PnL после 2 комиссий ${pnl-open_fee:+.2f}")
                    realized += pnl - open_fee
                    total_fees += open_fee + close_fee
                    per[s]["pnl"] += pnl - open_fee
                    per[s]["bet_result"] = events[-1]
    return {"events": events, "realized_pnl_cycle": realized,
            "fees_cycle": total_fees, "per_symbol": per}


def portfolio_observation(p: dict, prices: dict[str, float], normalizer: RunningNormalizer,
                          windows: dict[str, np.ndarray], train: bool) -> np.ndarray:
    market = [windows[s].astype(np.float32).ravel() for s in sorted(PAIRS)]
    eq = max(portfolio_equity(p, prices), 100.0)
    peak = max(finite(p.get("peak_value"), eq), eq)
    fields = [((finite(p["cash"]) - finite(p.get("debt"))) / INITIAL_BALANCE) - 1.0,
              (peak - eq) / max(peak, 1.0)]
    for s in sorted(PAIRS):
        fields.append(finite(p["inventory"].get(s)) * prices[s] / eq)
    unrealized = sum(finite(p["inventory"].get(s)) *
                     (prices[s] - finite(p["avg_entry_price"].get(s))) for s in PAIRS)
    for s in PAIRS:
        f = p["futures_positions"][s]
        if finite(f.get("qty")) > 0:
            direction = 1 if f.get("side") == "ЛОНГ" else -1
            unrealized += direction * (prices[s] - finite(f.get("entry_price"))) * finite(f.get("qty"))
    fields.append(unrealized / INITIAL_BALANCE)
    raw = np.concatenate(market + [np.array(fields, np.float32)])
    return normalizer.normalize(raw, train=train)


class MarketMakingEnv(gym.Env if gym is not None else object):
    """Same planner, fills, fees and risk rules as paper-trading main loop."""
    metadata = {"render_modes": []}

    def __init__(self, df_dict: dict[str, pd.DataFrame], normalizer: RunningNormalizer,
                 train_norm: bool = False):
        if gym is None:
            raise ImportError("Install gymnasium to use RL training")
        super().__init__()
        self.frames = df_dict
        self.normalizer = normalizer
        self.train_norm = train_norm
        self.length = min(len(df_dict[s]) for s in PAIRS)
        if self.length < LOOKBACK + 3:
            raise ValueError("Insufficient candles for training environment")
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-1., 0., 0., -1., 0., 0.], np.float32),
            high=np.array([1., 1., 1., 1., 1., 1.], np.float32),
        )
        self.idx = LOOKBACK - 1
        self.state = default_portfolio()

    def _prices(self, idx: int) -> dict[str, float]:
        return {s: finite(self.frames[s].iloc[idx]["close"]) for s in PAIRS}

    def _obs(self) -> np.ndarray:
        windows = {s: self.frames[s].iloc[self.idx - LOOKBACK + 1:self.idx + 1][list(FEATURES)].to_numpy()
                   for s in PAIRS}
        return portfolio_observation(self.state, self._prices(self.idx), self.normalizer, windows, self.train_norm)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = LOOKBACK - 1
        self.state = default_portfolio()
        return self._obs(), {}

    def step(self, action):
        prices = self._prices(self.idx)
        prev = portfolio_equity(self.state, prices)
        blocked = risk_block(self.state, prices, str(self.frames[PAIRS[0]].iloc[self.idx]["timestamp"])[:10])
        orders = plan_orders(action, self.state, prices, blocked)
        next_idx = self.idx + 1
        next_candles = {s: self.frames[s].iloc[next_idx][["open", "high", "low", "close"]].to_dict() for s in PAIRS}
        report = process_new_candle(self.state, orders, next_candles, allow_new=not blocked)
        self.idx = next_idx
        eq = portfolio_equity(self.state, self._prices(self.idx))
        self.state["peak_value"] = max(finite(self.state["peak_value"]), eq)
        ret = (eq - prev) / max(prev, 1.0)
        dd = max(0.0, (self.state["peak_value"] - eq) / max(self.state["peak_value"], 1.0))
        # No reward for taking a loan. Mark-to-market reward with drawdown control.
        reward = float(np.clip(ret * 100.0 - 0.30 * dd, -10, 10))
        term = eq < INITIAL_BALANCE * 0.5
        trunc = self.idx >= self.length - 1
        return self._obs(), reward, bool(term), bool(trunc), {
            "portfolio_value": eq,
            "drawdown": dd,
            "executions": len(report["events"]),
        }


def get_model(env):
    from stable_baselines3 import PPO
    existing = MODEL_PATH.with_suffix(".zip")
    if existing.exists():
        model = PPO.load(str(MODEL_PATH), env=env, device="cpu", verbose=0)
        if model.observation_space.shape != (OBS_DIM,) or model.action_space.shape != (6,):
            raise RuntimeError("Legacy PPO model input/output sizes differ. Old model left unchanged.")
        print("[Model] Loaded OLD PPO weights and counters from ppo_trading_model.zip")
        return model
    print("[Model] Creating a new PPO model (legacy architecture preserved)")
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=256, batch_size=64,
                n_epochs=6, gamma=0.99, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                max_grad_norm=0.5, verbose=0, device="cpu",
                policy_kwargs={"net_arch": dict(pi=[256, 256], vf=[256, 256])})
    model.learn(total_timesteps=1024, progress_bar=False)
    model.save(str(MODEL_PATH))
    return model


def eval_policy(model, df_dict: dict, norm: RunningNormalizer) -> dict:
    env = MarketMakingEnv(df_dict, norm, train_norm=False)
    obs, _ = env.reset()
    wealth = [INITIAL_BALANCE]
    count = 0
    while True:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        wealth.append(info["portfolio_value"])
        count += info["executions"]
        if term or trunc:
            break
    peak = np.maximum.accumulate(wealth)
    dd = float(np.max((peak - wealth) / np.maximum(peak, 1.0)))
    return {"equity": float(wealth[-1]), "return_pct": (wealth[-1] / INITIAL_BALANCE - 1) * 100,
            "drawdown_pct": dd * 100, "executions": count}


def train_and_validate(model, norm: RunningNormalizer) -> tuple[Any, bool, dict]:
    from stable_baselines3 import PPO
    frames = load_training_frames()
    length = min(len(frames[s]) for s in PAIRS)
    cut = int(length * TRAIN_SPLIT)
    if cut < MIN_TRAIN_CANDLES or length - cut < MIN_VAL_CANDLES:
        print(f"[Train] Insufficient clean history: {length} rows. Need >= {MIN_TRAIN_CANDLES}+{MIN_VAL_CANDLES}")
        return model, False, {}
    train = {s: frames[s].iloc[:cut].reset_index(drop=True) for s in PAIRS}
    # Include a lookback warm-up ending before validation actions.
    valid = {s: frames[s].iloc[cut - LOOKBACK:].reset_index(drop=True) for s in PAIRS}
    # Baseline and candidate are evaluated on the SAME fixed validation set,
    # with the same frozen post-training normalization stats.
    orig_state = (norm.mean.copy(), norm.var.copy(), norm.count)
    orig_file = MODEL_PATH.with_suffix(".zip")
    # Original model remains on disk until candidate passes tests.
    train_env = MarketMakingEnv(train, norm, train_norm=True)
    candidate = PPO.load(str(MODEL_PATH), env=train_env, device="cpu", verbose=0) if orig_file.exists() else model
    candidate.learn(total_timesteps=TRAIN_STEPS, reset_num_timesteps=False, progress_bar=False)
    try:
        baseline = eval_policy(model, valid, norm)
        trained = eval_policy(candidate, valid, norm)
    except Exception:
        norm.mean, norm.var, norm.count = orig_state
        raise
    # Reject degraded profitability/drawdown. Small differences are noise.
    accepted = (trained["equity"] > baseline["equity"] + 1.0 and
                trained["drawdown_pct"] <= baseline["drawdown_pct"] + 1.0)
    if accepted:
        candidate.save(str(MODEL_PATH))
        norm.save()
        print(f"[Train] ACCEPTED old={baseline}, new={trained}")
        return candidate, True, {"old": baseline, "new": trained}
    norm.mean, norm.var, norm.count = orig_state
    print(f"[Train] REJECTED old={baseline}, new={trained}")
    return model, False, {"old": baseline, "new": trained}


def load_news() -> dict:
    return read_json(NEWS_PATH, {"seen_headlines": [], "current_sentiment": 0.0,
                                 "last_updated": None, "analysis_history": []})


def update_news_monitor() -> dict:
    """Monitor timestamped headlines; no unsafe news leakage into PPO features.

    Old news_brain.json structure is preserved, with new optional fields.
    Sentiment here is diagnostic ONLY: no claims of predictive accuracy.
    """
    import re as _re
    news = load_news()
    seen = set(news.get("seen_headlines", []))
    received = datetime.now(timezone.utc)
    articles: list[dict[str, Any]] = []

    def add(title: str, published: datetime | None, source: str) -> None:
        title = title.strip()
        if not title or title in seen:
            return
        published = published or received
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        if published > received:
            return
        seen.add(title)
        articles.append({"title": title, "source": source,
                         "published_at": published.astimezone(timezone.utc).isoformat(),
                         "received_at": received.isoformat()})

    # HTTP error is non-fatal; trading uses price-only features regardless.
    try:
        request = urllib.request.Request(
            "https://min-api.cryptocompare.com/data/v2/news/?lang=EN&categories=BTC,ETH,Market,Regulation",
            headers={"User-Agent": "TradingAI-paper-v2"})
        with urllib.request.urlopen(request, timeout=6) as r:
            payload = json.loads(r.read().decode("utf-8"))
        for obj in payload.get("Data", [])[:25]:
            pub = obj.get("published_on")
            published = datetime.fromtimestamp(pub, timezone.utc) if pub else None
            add(str(obj.get("title", "")), published, "CryptoCompare")
    except Exception as e:
        print(f"[News] CryptoCompare unavailable: {type(e).__name__}")

    for source, url in (
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
    ):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "TradingAI-paper-v2"})
            with urllib.request.urlopen(request, timeout=6) as r:
                xml_data = r.read()
            root = ET.fromstring(xml_data)
            for node in root.findall(".//item")[:15]:
                title = node.findtext("title") or ""
                raw_time = node.findtext("pubDate")
                try:
                    published = parsedate_to_datetime(raw_time) if raw_time else None
                except (ValueError, TypeError):
                    published = None
                add(title, published, source)
        except Exception as e:
            print(f"[News] {source} unavailable: {type(e).__name__}")

    bullish = {"surge", "soar", "rally", "bullish", "breakout", "inflow", "adoption", "approval", "gain"}
    bearish = {"crash", "plunge", "bearish", "hack", "ban", "outflow", "liquidation", "lawsuit", "drop"}
    scores = []
    for a in articles:
        words = set(_re.findall(r"[a-z]+", a["title"].lower()))
        pos = len(words & bullish)
        neg = len(words & bearish)
        scores.append((pos - neg) / (pos + neg) if pos + neg else 0.0)
    val = float(np.mean(scores)) if scores else 0.0
    prior = finite(news.get("current_sentiment"))
    # Decay when nothing new arrives; historical values are NOT backfilled into old candles.
    news["current_sentiment"] = round(0.6 * val + 0.4 * prior if scores else prior * 0.8, 4)
    news["last_updated"] = now_utc()
    news["seen_headlines"] = list(news.get("seen_headlines", []))[-500:]
    news["seen_headlines"].extend(a["title"] for a in articles)
    news["seen_headlines"] = news["seen_headlines"][-500:]
    news.setdefault("timestamped_articles", [])
    news["timestamped_articles"] = (news["timestamped_articles"] + articles)[-300:]
    news.setdefault("analysis_history", [])
    news["analysis_history"].append({"timestamp": news["last_updated"],
                                     "new_articles_count": len(articles),
                                     "sentiment": news["current_sentiment"],
                                     "self_reflection": "Diagnostic news monitoring only; no causal validation or PPO update."})
    news["analysis_history"] = news["analysis_history"][-100:]
    atomic_json(NEWS_PATH, news)
    print(f"[News] New headlines {len(articles)}, diagnostic sentiment {news['current_sentiment']:+.3f}; not used as feature")
    return {"new_count": len(articles), "sentiment": news["current_sentiment"]}


def print_status(p: dict, prices: dict, report: dict, orders: dict) -> None:
    eq = portfolio_equity(p, prices)
    win_rate = 100 * int(p["winning_sells"]) / max(1, int(p["sell_trades"]))
    holdings = " | ".join(f"{s}: {p['inventory'][s]:.6f}" for s in PAIRS)
    print(f"[Portfolio] {holdings}")
    print(f"[Balance] Equity ${eq:,.2f} | PnL ${eq - INITIAL_BALANCE:+,.2f} | "
          f"Buys {p['buy_trades']} | Closes {p['sell_trades']} | Win {win_rate:.1f}% | "
          f"Debt ${finite(p['debt']):,.2f}")
    for s in PAIRS:
        o = orders[s]
        print(f"  {s}: {o['action']}, limit buy ${o['buy_usd']:.2f} / "
              f"sell {o['sell_qty']:.6f}, future {o['bet_direction']} ${o['bet_usd']:.2f}")
    for message in report["events"]:
        print("  [Fill] " + message)
    if p.get("risk_block_new_positions"):
        print("  [RISK] New buys/futures disabled: daily loss, drawdown, debt or insolvency")


def sleep_next_candle() -> None:
    now = time.time()
    wait = ((int(now) // PERIOD_SEC) + 1) * PERIOD_SEC + 3 - now
    time.sleep(max(2.0, min(wait, PERIOD_SEC + 3)))


def run(once: bool = False, fast: bool = False) -> None:
    backup_legacy_files()
    p = load_portfolio()
    exp = load_experience()
    norm = RunningNormalizer()
    norm.load()
    exchange = get_exchange()
    model = None
    print("[Safety] PAPER TRADING ONLY. No exchange credentials or real orders.")
    while True:
        try:
            frames = fetch_candles(exchange)
            latest = str(frames[PAIRS[0]]["timestamp"].iloc[-1])
            previous = p.get("last_candle_ts")
            if previous is not None and ts_utc(latest) <= ts_utc(previous):
                print(f"[Wait] Candle {latest} already processed. Never trading it twice.")
                if once:
                    return
                time.sleep(3 if fast else 10)
                continue
            append_deduplicated_history(frames)
            prices = {s: float(frames[s]["close"].iloc[-1]) for s in PAIRS}
            if model is None:
                empty_env = MarketMakingEnv(frames, norm, train_norm=True)
                model = get_model(empty_env)
                norm.save()
            if previous is not None and ts_utc(latest) - ts_utc(previous) > pd.Timedelta(seconds=PERIOD_SEC * 1.5):
                # Pending one-candle orders cannot be trusted after downtime.
                # Legacy futures are still closed at the next observed close.
                print("[Warning] Gap detected; stale pending orders cancelled")
                prev_orders = {}
            else:
                prev_orders = p.get("pending_orders", {})
            # Existing debt is kept, but new loans are never originated.
            legacy_debt = finite(p.get("debt"))
            if legacy_debt > 0:
                print(f"[Debt] Legacy outstanding loan ${legacy_debt:.2f}; new risk is blocked")
                if finite(p["cash"]) >= legacy_debt:
                    p["cash"] -= legacy_debt
                    p["debt"] = 0.0
                    p["loans_repaid"] = int(p.get("loans_repaid", 0)) + 1
                    print("[Debt] Legacy debt repaid from available cash")
            # Only prior CLOSED candle is known when pending orders were placed.
            prev_prices = {s: float(frames[s]["close"].iloc[-2]) for s in PAIRS}
            prev_day = str(frames[PAIRS[0]]["timestamp"].iloc[-2])[:10]
            blocked_before = risk_block(p, prev_prices, prev_day)
            last = {s: frames[s].iloc[-1][["open", "high", "low", "close"]].to_dict() for s in PAIRS}
            # Risk guard is used for new fills only, not protective selling.
            report = process_new_candle(p, prev_orders, last, allow_new=not blocked_before)
            blocked_after = risk_block(p, prices, str(frames[PAIRS[0]]["timestamp"].iloc[-1])[:10])
            win = {s: frames[s].iloc[-LOOKBACK:][list(FEATURES)].to_numpy() for s in PAIRS}
            obs = portfolio_observation(p, prices, norm, win, train=False)
            action, _ = model.predict(obs, deterministic=True)
            orders = plan_orders(action, p, prices, blocked=blocked_after)
            p["pending_orders"] = orders
            eq = portfolio_equity(p, prices)
            p["peak_value"] = max(finite(p.get("peak_value")), eq)
            print("\n[Cycle]", int(exp["total_cycles_completed"]) + 1, now_utc(), "candle", latest)
            print_status(p, prices, report, orders)
            rec = {
                "cycle_number": int(exp["total_cycles_completed"]) + 1,
                "batch_step": len(exp["current_batch_cycles"]) + 1,
                "timestamp": now_utc(), "candle_close_time": latest,
                "prices": prices, "portfolio_value": round(eq, 2),
                "cash": round(p["cash"], 2), "debt": round(finite(p.get("debt")), 2),
                "net_pnl": round(eq - INITIAL_BALANCE, 2),
                "realized_pnl_this_cycle": round(report["realized_pnl_cycle"], 4),
                "fees_this_cycle": round(report["fees_cycle"], 4),
                "executed_events": report["events"], "planned_orders": orders,
                "version": 2,
            }
            exp["total_cycles_completed"] = rec["cycle_number"]
            exp["current_batch_cycles"].append(rec)
            p["last_candle_ts"] = latest
            # Atomic per-file writes. Backups retained throughout.
            atomic_json(PORTFOLIO_PATH, p)
            atomic_json(EXPERIENCE_PATH, exp)
            norm.save()
            if len(exp["current_batch_cycles"]) >= CYCLES_PER_TRAIN:
                batch = exp["current_batch_cycles"]
                prior = batch[0]["portfolio_value"]
                after = batch[-1]["portfolio_value"]
                summary = {
                    "batch_number": int(exp["analysis_batches_completed"]) + 1,
                    "analyzed_at": now_utc(),
                    "start_portfolio": prior,
                    "end_portfolio": after,
                    "portfolio_change_usd": round(after - prior, 2),
                    "realized_pnl_usd": round(sum(finite(x.get("realized_pnl_this_cycle")) for x in batch), 4),
                    "fees_paid_usd": round(sum(finite(x.get("fees_this_cycle")) for x in batch), 4),
                    "trades_executed": sum(len(x.get("executed_events", [])) for x in batch),
                }
                model, accepted, val = train_and_validate(model, norm)
                summary["model_update_accepted"] = accepted
                summary["validation"] = val
                if summary["batch_number"] % NEWS_EVERY_N_BATCHES == 0:
                    try:
                        summary["news_monitor"] = update_news_monitor()
                    except Exception as exc:
                        print(f"[News] Not saved: {type(exc).__name__}: {exc}")
                exp["analysis_batches_completed"] = summary["batch_number"]
                exp["history_summaries"].append(summary)
                exp["current_batch_cycles"] = []
                atomic_json(EXPERIENCE_PATH, exp)
                print(f"[Batch] {summary['batch_number']} PnL ${summary['portfolio_change_usd']:+.2f} "
                      f"| model {'UPDATED' if accepted else 'NOT REPLACED'}")
            if once:
                return
            if not fast:
                sleep_next_candle()
        except KeyboardInterrupt:
            print("\n[Stop] State already saved after last completed candle")
            return
        except Exception as e:
            print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
            if once:
                raise
            time.sleep(20)


def import_console_log(path: Path) -> None:
    """Optional lossless-ish audit import of old human-readable console cycles.

    Does NOT modify the original experience_log.json, cycle counters, PPO weights,
    or portfolio state. This prevents double-counting trades already in old JSON.
    """
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    dest = BASE_DIR / "legacy_console_import.json"
    existing = read_json(dest, {"sources": [], "cycles": []})
    if digest in existing.get("sources", []):
        print(f"[Import] This console log was already imported: {path}")
        return
    pattern = re.compile(r"\[Круг\s+\d+/\d+\s*\|\s*Всего:\s*#(\d+)\]\s*(.+)")
    bal = re.compile(r"Баланс портфеля:\s*\$([\d,.]+)\s*\(Общая прибыль:\s*\$([+-]?[\d,.]+)")
    parsed = []
    current = None
    for line in raw.splitlines():
        found = pattern.search(line)
        if found:
            if current:
                parsed.append(current)
            current = {"cycle_number": int(found.group(1)), "timestamp": found.group(2).strip(),
                       "executed_events": [], "portfolio_value": None, "net_pnl": None}
            continue
        if current is None:
            continue
        if "-> Сделка:" in line:
            current["executed_events"].append(line.split("-> Сделка:", 1)[1].strip())
        match = bal.search(line)
        if match:
            current["portfolio_value"] = float(match.group(1).replace(",", ""))
            current["net_pnl"] = float(match.group(2).replace(",", ""))
    if current:
        parsed.append(current)
    known = {(x.get("cycle_number"), x.get("timestamp")) for x in existing.get("cycles", [])}
    additions = [x for x in parsed if (x["cycle_number"], x["timestamp"]) not in known]
    existing.setdefault("cycles", []).extend(additions)
    existing.setdefault("sources", []).append(digest)
    existing["schema_version"] = 2
    atomic_json(dest, existing)
    print(f"[Import] Archived {len(additions)} new cycles and "
          f"{sum(len(x['executed_events']) for x in additions)} fill events to {dest.name}")
    print("[Import] Audit-only: PPO cannot learn directly from unstructured console text.")


def self_test() -> None:
    """Smoke-test accounting, risk and timestamp dedup; no exchange or ML needed."""
    import tempfile as _tempfile
    p = default_portfolio()
    prices = {s: 100.0 for s in PAIRS}
    acts = np.array([0.9, 0.8, 0.0, -0.9, 0.8, 0.0], np.float32)
    orders = plan_orders(acts, p, prices)
    assert set(orders) == set(PAIRS)
    assert orders[PAIRS[0]]["buy_usd"] + orders[PAIRS[1]]["bet_usd"] <= 2000.0 + 1e-6
    candles = {s: {"open": 100.0, "high": 101.0, "low": 98.0, "close": 99.0} for s in PAIRS}
    outcome = process_new_candle(p, orders, candles)
    eq = portfolio_equity(p, {s: 99.0 for s in PAIRS})
    assert math.isfinite(eq) and math.isfinite(outcome["realized_pnl_cycle"])
    assert p["cash"] >= 0 and p["debt"] == 0
    # Compatibility with legacy JSON portfolio structure and outstanding futures.
    old_f = default_portfolio()
    old_f["cash"] -= 100
    old_f["futures_positions"][PAIRS[0]] = {"side": "ЛОНГ", "qty": 1.0, "entry_price": 100.0, "margin_usd": 100.0}
    r = process_new_candle(old_f, {}, candles)
    assert len(r["events"]) == 1 and old_f["futures_positions"][PAIRS[0]]["qty"] == 0
    assert old_f["sell_trades"] == 1
    # Historical duplicates should not multiply row count.
    with _tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "history.npz"
        dates = pd.date_range("2026-01-01", periods=35, freq="15min", tz="UTC")
        fake = {}
        for s in PAIRS:
            df = pd.DataFrame({"timestamp": dates, "open": 99.0, "high": 101.0,
                               "low": 98.0, "close": 100.0})
            for feature in FEATURES:
                df[feature] = 0.01
            fake[s] = df
        append_deduplicated_history(fake, path)
        append_deduplicated_history(fake, path)
        restored = load_training_frames(path)
        assert len(restored[PAIRS[0]]) == 35
        assert restored[PAIRS[0]]["timestamp"].is_unique
    # Legacy input/output are unchanged.
    assert 2 * LOOKBACK * len(FEATURES) + 5 == OBS_DIM
    assert len(acts) == 6
    print("[SELF-TEST] PASS: legacy fields, futures, accounting, risks, dedup, 645x6 shape")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trading AI v2, paper simulator (legacy ai_storage compatible)")
    parser.add_argument("--once", action="store_true", help="Process max one NEW candle, then stop")
    parser.add_argument("--fast", action="store_true", help="Skip scheduling sleep; NEVER reuse the same candle")
    parser.add_argument("--self-test", action="store_true", help="Run offline smoke tests, no storage access")
    parser.add_argument("--import-console-log", type=Path, metavar="PATH",
                        help="Archive old .txt runtime log WITHOUT altering old JSON trades")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.import_console_log:
        backup_legacy_files()
        import_console_log(args.import_console_log)
    else:
        run(once=args.once, fast=args.fast)
