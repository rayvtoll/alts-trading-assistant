#!/usr/bin/env python3
"""
1-Year Weekday NY Open Backtest — Top-5 Long & Top-5 Short High-Beta Altcoin Baskets.

Simulates entering BOTH the at-that-moment Best 5 (Long) and Worst 5 (Short) tokens
from the Top-20 (by 7-day median daily USD volume) every weekday at New York Open
(09:30 America/New_York, DST-aware) over the past year, with zero look-ahead bias.

Exit modes:
  --exit-mode tp          Exit at TP (default 14%) or SL (default 7%)
  --exit-mode time        Exit at SL (default 7%) or after --hold-hours N (TP disabled)
  --exit-mode tp_or_time  Exit at TP, SL, or after --hold-hours N (whichever comes first)
  --sweep                 Run a full comparison table across TP-only and multiple hold-hours

Usage examples:
  .venv/bin/python scripts/backtest_ny_open.py --exit-mode tp --sl-pct 7 --tp-pct 14
  .venv/bin/python scripts/backtest_ny_open.py --exit-mode time --sl-pct 7 --hold-hours 24
  .venv/bin/python scripts/backtest_ny_open.py --exit-mode tp_or_time --sl-pct 7 --tp-pct 14 --hold-hours 48
  .venv/bin/python scripts/backtest_ny_open.py --sweep
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

import ccxt.async_support as ccxt
import numpy as np

# Allow importing our cockpit's exact scanner scoring logic
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.exchange.base import extract_base_asset, is_btc_symbol
from app.services.scanner import (
    EXCLUDED_BASES,
    classify_ecosystem,
    compute_beta_r2,
    score_and_rank_tokens,
)

NY_TZ = ZoneInfo("America/New_York")
CACHE_DIR = PROJECT_ROOT / "data" / "backtest_cache"

# Curated major Binance USD-M perpetuals spanning 2022–2026 so 2022–2023 has a deep,
# realistic active universe (avoids only having coins that launched in 2024–2026).
HISTORICAL_CORE_BASES = [
    "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "LTC",
    "BCH", "ATOM", "NEAR", "UNI", "AAVE", "ETC", "FIL", "APT", "ARB", "OP",
    "INJ", "TRX", "XLM", "ALGO", "SAND", "MANA", "AXS", "APE", "GMT", "GALA",
    "CHZ", "CRV", "LDO", "DYDX", "SNX", "COMP", "RUNE", "ICP", "HBAR", "VET",
    "EGLD", "THETA", "XTZ", "ZEC", "XMR", "1000SHIB", "1000PEPE", "1000BONK",
    "1000FLOKI", "WLD", "FET", "SUI", "SEI", "TIA", "TAO", "TON", "WIF",
    "JUP", "ENA", "PENDLE", "ONDO", "ORDI", "STX", "POL", "S", "HYPE",
]

ExitMode = Literal["tp", "time", "tp_or_time"]


@dataclass
class TradeLegResult:
    entry_date_ny: str
    entry_ts: int
    exit_ts: int
    direction: Literal["long", "short"]
    symbol: str
    base: str
    ecosystem: str
    score: float
    entry_price: float
    exit_price: float
    sl_price: float
    tp_price: Optional[float]
    exit_reason: str  # "TP", "SL", "TIME", "EOD"
    hold_hours: float
    gross_ret_pct: float  # % return on notional
    net_ret_pct: float  # % return on notional after round-trip fee
    r_multiple_net: float  # net return expressed in units of SL risk (1R = SL%)
    pnl_pct_equity: float  # contribution to account equity (%)


@dataclass
class SideSummary:
    label: str
    baskets: int
    legs: int
    win_rate_pct: float
    tp_count: int
    sl_count: int
    time_count: int
    eod_count: int
    avg_hold_hours: float
    avg_leg_net_pct: float
    avg_r_net: float
    profit_factor: float
    total_return_compounded_pct: float
    total_return_simple_pct: float
    max_drawdown_pct: float
    sharpe_annualized: float
    max_concurrent_baskets: int


# =============================================================================
# 1. NY Open Schedule (DST-Aware: 09:30 America/New_York -> nearest 1h bar)
# =============================================================================

def generate_ny_open_timestamps(
    start_dt_utc: datetime,
    end_dt_utc: datetime,
    ny_hour: int = 9,
    ny_minute: int = 30,
) -> list[tuple[str, int]]:
    """
    Return list of (YYYY-MM-DD, entry_hour_unix_sec) for every Mon–Fri NY Open.

    On 1h candles, 09:30 NY falls inside the 09:00 NY candle (13:00 UTC in EDT,
    14:00 UTC in EST). Using the 10:00 NY candle open (14:00 UTC EDT / 15:00 UTC EST)
    guarantees 09:30 has opened without any intrabar look-ahead on the 09:00–10:00 bar;
    alternatively bar_ts = floor_to_hour(09:30 NY) enters at the open of the 09:00 NY
    candle (30m early). We default to entering at the 10:00 NY candle open (first clean
    1h candle open immediately after 09:30 NY open) so there is zero look-ahead.
    """
    cur_ny = start_dt_utc.astimezone(NY_TZ).replace(
        hour=ny_hour, minute=ny_minute, second=0, microsecond=0
    )
    end_ts = int(end_dt_utc.timestamp())
    out: list[tuple[str, int]] = []

    while True:
        # Advance to next hour open if minute > 0 (09:30 NY -> 10:00 NY candle open)
        if cur_ny.minute > 0:
            entry_ny = (cur_ny + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        else:
            entry_ny = cur_ny
        ts = int(entry_ny.astimezone(timezone.utc).timestamp())
        if ts > end_ts:
            break
        if cur_ny.weekday() < 5 and ts >= int(start_dt_utc.timestamp()):
            out.append((cur_ny.strftime("%Y-%m-%d"), ts))
        cur_ny = (cur_ny + timedelta(days=1)).replace(
            hour=ny_hour, minute=ny_minute, second=0, microsecond=0
        )

    return out


# =============================================================================
# 2. Historical 1h OHLCV Fetcher with Local Disk Cache
# =============================================================================

async def fetch_historical_dataset(
    exchange_name: str,
    days: int,
    pool_size: int,
    refresh_cache: bool = False,
    start_date_str: Optional[str] = None,
    end_date_str: Optional[str] = None,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Download (or load cached) 1h OHLCV for BTC + liquid USDT-M crypto perpetuals
    spanning either `days + 16` days or `[start_date_str - 16d, end_date_str]`.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if start_date_str:
        start_dt = datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = (
            datetime.strptime(end_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            + timedelta(days=1)
            if end_date_str
            else datetime.now(timezone.utc)
        )
        warmup_start_dt = start_dt - timedelta(days=16)
        start_ms = int(warmup_start_dt.timestamp() * 1000)
        end_ms = min(int(end_dt.timestamp() * 1000), int(time.time() * 1000))
        total_days = max(20, int((end_ms - start_ms) / 86_400_000) + 1)
        range_tag = f"{start_date_str}_to_{end_date_str or datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    else:
        total_days = days + 16
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - total_days * 86_400_000
        today_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        range_tag = f"{days}d_{today_tag}"

    cache_file = CACHE_DIR / f"{exchange_name}_1h_{range_tag}_pool{pool_size}.npz"
    meta_file = CACHE_DIR / f"{exchange_name}_1h_{range_tag}_pool{pool_size}.json"

    if not refresh_cache and cache_file.exists() and meta_file.exists():
        print(f"Loading cached 1h dataset from {cache_file.name} ...")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        npz = np.load(cache_file)
        dataset: dict[str, dict[str, np.ndarray]] = {}
        for sym in meta["symbols"]:
            key = _safe_key(sym)
            arr = npz[key]
            dataset[sym] = {
                "ts": arr[:, 0].astype(np.int64),
                "open": arr[:, 1],
                "high": arr[:, 2],
                "low": arr[:, 3],
                "close": arr[:, 4],
                "volume": arr[:, 5],
            }
        print(f"Loaded {len(dataset)} symbols from cache.")
        return dataset

    if exchange_name == "binance":
        ex = ccxt.binanceusdm({"enableRateLimit": True})
        page_limit = 999  # Binance weight=5 for <1000 bars vs weight=10 for >=1000
    elif exchange_name == "blofin":
        ex = ccxt.blofin({"enableRateLimit": True, "options": {"defaultType": "swap"}})
        page_limit = 300
    else:
        raise ValueError(f"Unsupported exchange: {exchange_name}")

    try:
        print(f"Connecting to {exchange_name} USD-M perpetuals to discover liquid crypto pool ...")
        markets = await ex.load_markets()
        tickers = await ex.fetch_tickers()

        active_by_base: dict[str, str] = {}
        candidates: list[tuple[str, float]] = []
        for sym, m in markets.items():
            if not m.get("swap") or not m.get("linear") or not m.get("active", True):
                continue
            if m.get("quote") != "USDT":
                continue
            base = str(m.get("base") or extract_base_asset(sym)).upper()
            if base in EXCLUDED_BASES or is_btc_symbol(sym):
                continue
            active_by_base[base] = sym
            t = tickers.get(sym) or {}
            last = float(t.get("last") or t.get("close") or 0.0)
            if last <= 0:
                continue
            qvol = float(t.get("quoteVolume") or 0.0)
            if qvol <= 0:
                qvol = float(t.get("baseVolume") or 0.0) * last
            candidates.append((sym, qvol))

        candidates.sort(key=lambda x: x[1], reverse=True)
        chosen: list[str] = ["BTC/USDT:USDT"]
        # When running multi-year backtests, ensure classic 2022–2025 majors are included
        if start_date_str:
            for base in HISTORICAL_CORE_BASES:
                sym = active_by_base.get(base)
                if sym and sym not in chosen:
                    chosen.append(sym)
        for sym, _ in candidates:
            if len(chosen) >= pool_size + 1:
                break
            if sym not in chosen:
                chosen.append(sym)
        symbols = chosen

        tf_ms = 3_600_000

        print(f"Fetching {total_days} days of 1h candles for {len(symbols)} symbols from {exchange_name} ...")
        sem = asyncio.Semaphore(6)
        done_count = 0

        async def fetch_symbol(sym: str) -> tuple[str, Optional[np.ndarray]]:
            nonlocal done_count
            async with sem:
                rows_map: dict[int, list[float]] = {}
                cursor = start_ms
                max_pages = math.ceil((total_days * 24) / page_limit) + 5
                for _ in range(max_pages):
                    if cursor >= end_ms:
                        break
                    batch = None
                    for attempt in range(4):
                        try:
                            batch = await ex.fetch_ohlcv(
                                sym, timeframe="1h", since=cursor, limit=page_limit
                            )
                            break
                        except Exception:
                            await asyncio.sleep(1.0 * (attempt + 1))
                    if not batch:
                        break
                    newest = cursor
                    for r in batch:
                        ts_ms = int(r[0])
                        if start_ms <= ts_ms <= end_ms:
                            rows_map[ts_ms // 1000] = [
                                float(ts_ms // 1000),
                                float(r[1]),
                                float(r[2]),
                                float(r[3]),
                                float(r[4]),
                                float(r[5]),
                            ]
                        if ts_ms > newest:
                            newest = ts_ms
                    if newest <= cursor or len(batch) < 2:
                        break
                    cursor = newest + tf_ms
                done_count += 1
                if done_count % 10 == 0 or done_count == len(symbols):
                    print(f"  downloaded {done_count}/{len(symbols)} symbols ...", flush=True)
                if len(rows_map) < 24 * 14:
                    return sym, None
                ordered = [rows_map[k] for k in sorted(rows_map.keys())]
                return sym, np.asarray(ordered, dtype=np.float64)

        results = await asyncio.gather(*(fetch_symbol(s) for s in symbols))
    finally:
        await ex.close()

    dataset = {}
    npz_payload: dict[str, np.ndarray] = {}
    saved_syms: list[str] = []
    for sym, arr in results:
        if arr is None:
            continue
        dataset[sym] = {
            "ts": arr[:, 0].astype(np.int64),
            "open": arr[:, 1],
            "high": arr[:, 2],
            "low": arr[:, 3],
            "close": arr[:, 4],
            "volume": arr[:, 5],
        }
        npz_payload[_safe_key(sym)] = arr
        saved_syms.append(sym)

    np.savez_compressed(cache_file, **npz_payload)
    meta_file.write_text(
        json.dumps({"exchange": exchange_name, "range": range_tag, "symbols": saved_syms}, indent=2),
        encoding="utf-8",
    )
    print(f"Cached {len(saved_syms)} symbols to {cache_file.name}.")
    return dataset


def _safe_key(sym: str) -> str:
    return sym.replace("/", "_").replace(":", "_")


# =============================================================================
# 3. Point-in-Time Ranking (Zero Look-Ahead) + Trade Execution Simulator
# =============================================================================

def rank_at_timestamp(
    entry_ts: int,
    dataset: dict[str, dict[str, np.ndarray]],
    top_n_universe: int = 20,
    basket_size: int = 5,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """
    Using ONLY 1h candles strictly before `entry_ts` (t < entry_ts),
    select the Top-20 coins by 7-day median daily USD volume and return:
      (best_5 [(symbol, score_long), ...], worst_5 [(symbol, score_short), ...]).
    """
    btc = dataset.get("BTC/USDT:USDT")
    if btc is None:
        return [], []

    btc_idx = int(np.searchsorted(btc["ts"], entry_ts, side="left"))
    if btc_idx < 24 * 8:
        return [], []

    btc_closes_hist = btc["close"][:btc_idx]
    btc_cur = float(btc_closes_hist[-1])
    btc_ret_3d = (btc_cur - float(btc_closes_hist[-73])) / float(btc_closes_hist[-73]) * 100.0
    btc_ret_7d = (btc_cur - float(btc_closes_hist[-169])) / float(btc_closes_hist[-169]) * 100.0
    # 4h resampled BTC closes over last 7d (42 bars)
    btc_4h = btc_closes_hist[-168::4]

    # Step 1: Compute 7-day median daily USD volume for every available alt at entry_ts
    vol_candidates: list[tuple[str, float, int]] = []
    for sym, d in dataset.items():
        if sym == "BTC/USDT:USDT":
            continue
        idx = int(np.searchsorted(d["ts"], entry_ts, side="left"))
        # Require at least 8 days of prior history and an exact entry candle at entry_ts
        if idx < 24 * 8 or idx >= len(d["ts"]) or int(d["ts"][idx]) != entry_ts:
            continue
        # Ensure data isn't stale right before entry
        if entry_ts - int(d["ts"][idx - 1]) > 7200:
            continue

        # Aggregate last 7 * 24 hourly USD volumes into 7 daily buckets
        h_usd = d["volume"][idx - 168 : idx] * d["close"][idx - 168 : idx]
        daily_vols = h_usd.reshape(7, 24).sum(axis=1)
        med_7d = float(np.median(daily_vols))
        if med_7d > 0:
            vol_candidates.append((sym, med_7d, idx))

    if len(vol_candidates) < basket_size * 2:
        return [], []

    vol_candidates.sort(key=lambda x: x[1], reverse=True)
    top_n = vol_candidates[:top_n_universe]

    # Step 2: Compute exact same features as live cockpit scanner
    raw_items: list[dict[str, Any]] = []
    for sym, med_7d, idx in top_n:
        d = dataset[sym]
        closes_hist = d["close"][:idx]
        cur_px = float(closes_hist[-1])
        px_24h = float(closes_hist[-25])
        px_3d = float(closes_hist[-73])
        px_7d = float(closes_hist[-169])
        if cur_px <= 0 or px_24h <= 0 or px_3d <= 0 or px_7d <= 0:
            continue

        ret_24h = (cur_px - px_24h) / px_24h * 100.0
        ret_3d = (cur_px - px_3d) / px_3d * 100.0
        ret_7d = (cur_px - px_7d) / px_7d * 100.0

        # 7d daily closes sampled every 24h for realized vol
        daily_c = closes_hist[-169::24]
        if len(daily_c) >= 3 and np.all(daily_c > 0):
            daily_std = float(np.std(np.diff(np.log(daily_c)))) * 100.0 * math.sqrt(7.0)
        else:
            daily_std = 10.0
        vol_adj_mom = ret_7d / max(daily_std, 2.0)

        alt_4h = closes_hist[-168::4]
        beta, r2 = compute_beta_r2(alt_4h, btc_4h)
        base = extract_base_asset(sym)

        raw_items.append(
            {
                "symbol": sym,
                "base": base,
                "ecosystem": classify_ecosystem(base),
                "price": cur_px,
                "median_7d_volume_usd": med_7d,
                "volume_24h_usd": float(np.sum(d["volume"][idx - 24 : idx] * d["close"][idx - 24 : idx])),
                "ret_24h_pct": ret_24h,
                "ret_3d_pct": ret_3d,
                "ret_7d_pct": ret_7d,
                "rs_vs_btc_3d_pct": ret_3d - btc_ret_3d,
                "rs_vs_btc_7d_pct": ret_7d - btc_ret_7d,
                "vol_adj_momentum": vol_adj_mom,
                "beta_btc": beta,
                "r2_btc": r2,
                "funding_rate_pct": None,
                "funding_interval_hours": None,
                "spread_bps": None,
                "contract_size": 1.0,
                "min_contracts": 1.0,
            }
        )

    ranked = score_and_rank_tokens(raw_items)
    by_long = sorted(ranked, key=lambda t: t.score_long, reverse=True)
    by_short = sorted(ranked, key=lambda t: t.score_short, reverse=True)

    best = [(t.symbol, t.score_long) for t in by_long[:basket_size]]
    worst = [(t.symbol, t.score_short) for t in by_short[:basket_size]]
    return best, worst


def simulate_leg(
    entry_date_ny: str,
    entry_ts: int,
    direction: Literal["long", "short"],
    symbol: str,
    score: float,
    data: dict[str, np.ndarray],
    sl_pct: float,
    tp_pct: float,
    exit_mode: ExitMode,
    hold_hours: Optional[int],
    round_trip_fee_bps: float,
    risk_per_leg_pct_equity: float,
) -> Optional[TradeLegResult]:
    """
    Simulate one perpetual leg forward from `entry_ts` bar open.

    Conservative tie-breaking: if both SL and TP occur in the same 1h candle, SL wins.
    """
    ts_arr = data["ts"]
    idx = int(np.searchsorted(ts_arr, entry_ts, side="left"))
    if idx >= len(ts_arr) or int(ts_arr[idx]) != entry_ts:
        return None

    entry_px = float(data["open"][idx])
    if entry_px <= 0:
        return None

    sl_frac = sl_pct / 100.0
    tp_frac = tp_pct / 100.0
    use_tp = exit_mode in ("tp", "tp_or_time")
    use_time = exit_mode in ("time", "tp_or_time") and hold_hours is not None and hold_hours > 0

    if direction == "long":
        sl_px = entry_px * (1.0 - sl_frac)
        tp_px = entry_px * (1.0 + tp_frac) if use_tp else None
    else:
        sl_px = entry_px * (1.0 + sl_frac)
        tp_px = entry_px * (1.0 - tp_frac) if use_tp else None

    max_end_idx = len(ts_arr) - 1
    time_exit_ts = (entry_ts + int(hold_hours) * 3600) if use_time else None

    exit_px = float(data["close"][max_end_idx])
    exit_ts = int(ts_arr[max_end_idx])
    exit_reason = "EOD"

    for j in range(idx, len(ts_arr)):
        bar_ts = int(ts_arr[j])
        hi = float(data["high"][j])
        lo = float(data["low"][j])
        cl = float(data["close"][j])

        # Check SL first (conservative if both SL and TP touch within same 1h bar)
        sl_hit = (lo <= sl_px) if direction == "long" else (hi >= sl_px)
        if sl_hit:
            exit_px = sl_px
            exit_ts = bar_ts + 3600
            exit_reason = "SL"
            break

        if tp_px is not None:
            tp_hit = (hi >= tp_px) if direction == "long" else (lo <= tp_px)
            if tp_hit:
                exit_px = tp_px
                exit_ts = bar_ts + 3600
                exit_reason = "TP"
                break

        # Time exit after hold_hours (close of the bar ending at >= entry_ts + hold_hours)
        if time_exit_ts is not None and (bar_ts + 3600) >= time_exit_ts:
            exit_px = cl
            exit_ts = bar_ts + 3600
            exit_reason = "TIME"
            break

    sign = 1.0 if direction == "long" else -1.0
    gross_ret_pct = sign * (exit_px - entry_px) / entry_px * 100.0
    fee_pct = round_trip_fee_bps / 100.0  # e.g., 8 bps = 0.08%
    net_ret_pct = gross_ret_pct - fee_pct
    r_mult = net_ret_pct / sl_pct
    pnl_eq_pct = r_mult * risk_per_leg_pct_equity
    elapsed_h = max(1.0, (exit_ts - entry_ts) / 3600.0)
    base = extract_base_asset(symbol)

    return TradeLegResult(
        entry_date_ny=entry_date_ny,
        entry_ts=entry_ts,
        exit_ts=exit_ts,
        direction=direction,
        symbol=symbol,
        base=base,
        ecosystem=classify_ecosystem(base),
        score=round(score, 1),
        entry_price=entry_px,
        exit_price=exit_px,
        sl_price=sl_px,
        tp_price=tp_px,
        exit_reason=exit_reason,
        hold_hours=round(elapsed_h, 1),
        gross_ret_pct=round(gross_ret_pct, 3),
        net_ret_pct=round(net_ret_pct, 3),
        r_multiple_net=round(r_mult, 4),
        pnl_pct_equity=round(pnl_eq_pct, 4),
    )


def run_backtest(
    dataset: dict[str, dict[str, np.ndarray]],
    days: int = 365,
    sl_pct: float = 7.0,
    tp_pct: float = 14.0,
    exit_mode: ExitMode = "tp",
    hold_hours: Optional[int] = None,
    basket_size: int = 5,
    top_n_universe: int = 20,
    risk_per_basket_pct: float = 1.0,
    round_trip_fee_bps: float = 8.0,  # 2 bps maker entry + 6 bps taker SL/exit
    ny_hour: int = 9,
    ny_minute: int = 30,
    start_dt_override: Optional[datetime] = None,
    end_dt_override: Optional[datetime] = None,
) -> tuple[list[TradeLegResult], dict[str, SideSummary]]:
    btc = dataset["BTC/USDT:USDT"]
    data_end_dt = datetime.fromtimestamp(int(btc["ts"][-1]), tz=timezone.utc)
    end_dt = min(end_dt_override, data_end_dt) if end_dt_override else data_end_dt
    start_dt = start_dt_override if start_dt_override else (end_dt - timedelta(days=days))
    schedule = generate_ny_open_timestamps(start_dt, end_dt, ny_hour=ny_hour, ny_minute=ny_minute)

    risk_per_leg = risk_per_basket_pct / basket_size
    all_legs: list[TradeLegResult] = []

    for date_str, entry_ts in schedule:
        best_5, worst_5 = rank_at_timestamp(
            entry_ts=entry_ts,
            dataset=dataset,
            top_n_universe=top_n_universe,
            basket_size=basket_size,
        )
        if not best_5 or not worst_5:
            continue

        for sym, sc in best_5:
            leg = simulate_leg(
                entry_date_ny=date_str,
                entry_ts=entry_ts,
                direction="long",
                symbol=sym,
                score=sc,
                data=dataset[sym],
                sl_pct=sl_pct,
                tp_pct=tp_pct,
                exit_mode=exit_mode,
                hold_hours=hold_hours,
                round_trip_fee_bps=round_trip_fee_bps,
                risk_per_leg_pct_equity=risk_per_leg,
            )
            if leg:
                all_legs.append(leg)

        for sym, sc in worst_5:
            leg = simulate_leg(
                entry_date_ny=date_str,
                entry_ts=entry_ts,
                direction="short",
                symbol=sym,
                score=sc,
                data=dataset[sym],
                sl_pct=sl_pct,
                tp_pct=tp_pct,
                exit_mode=exit_mode,
                hold_hours=hold_hours,
                round_trip_fee_bps=round_trip_fee_bps,
                risk_per_leg_pct_equity=risk_per_leg,
            )
            if leg:
                all_legs.append(leg)

    long_legs = [l for l in all_legs if l.direction == "long"]
    short_legs = [l for l in all_legs if l.direction == "short"]

    summaries = {
        "long": summarize_legs("LONG Best-5", long_legs),
        "short": summarize_legs("SHORT Worst-5", short_legs),
        "combined": summarize_legs("COMBINED (L+S)", all_legs),
    }
    return all_legs, summaries


def summarize_legs(label: str, legs: list[TradeLegResult]) -> SideSummary:
    if not legs:
        return SideSummary(label, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    wins = [l for l in legs if l.net_ret_pct > 0]
    gross_wins = sum(l.pnl_pct_equity for l in legs if l.pnl_pct_equity > 0)
    gross_losses = abs(sum(l.pnl_pct_equity for l in legs if l.pnl_pct_equity < 0))
    pf = (gross_wins / gross_losses) if gross_losses > 1e-9 else float("inf")

    # Group legs by entry_date_ny to compute per-weekday basket returns & equity curve
    by_day: dict[str, list[TradeLegResult]] = {}
    for l in legs:
        by_day.setdefault(l.entry_date_ny, []).append(l)

    ordered_days = sorted(by_day.keys())
    daily_eq_rets = [sum(l.pnl_pct_equity for l in by_day[d]) / 100.0 for d in ordered_days]

    # Compounded equity curve (realized per entry cohort in chronological exit order)
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in daily_eq_rets:
        eq *= 1.0 + r
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd

    simple_ret_pct = sum(daily_eq_rets) * 100.0
    comp_ret_pct = (eq - 1.0) * 100.0

    arr_r = np.asarray(daily_eq_rets, dtype=np.float64)
    std_r = float(np.std(arr_r, ddof=1)) if len(arr_r) > 1 else 0.0
    sharpe = (float(np.mean(arr_r)) / std_r * math.sqrt(252.0)) if std_r > 1e-12 else 0.0

    # Max concurrent open baskets (sweep-line over basket entry_ts -> max leg exit_ts)
    events: list[tuple[int, int]] = []
    for d in ordered_days:
        b_legs = by_day[d]
        b_start = min(l.entry_ts for l in b_legs)
        b_end = max(l.exit_ts for l in b_legs)
        events.append((b_start, +1))
        events.append((b_end, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur_open = 0
    max_open = 0
    for _, delta in events:
        cur_open += delta
        if cur_open > max_open:
            max_open = cur_open

    return SideSummary(
        label=label,
        baskets=len(ordered_days),
        legs=len(legs),
        win_rate_pct=round(len(wins) / len(legs) * 100.0, 2),
        tp_count=sum(1 for l in legs if l.exit_reason == "TP"),
        sl_count=sum(1 for l in legs if l.exit_reason == "SL"),
        time_count=sum(1 for l in legs if l.exit_reason == "TIME"),
        eod_count=sum(1 for l in legs if l.exit_reason == "EOD"),
        avg_hold_hours=round(float(np.mean([l.hold_hours for l in legs])), 1),
        avg_leg_net_pct=round(float(np.mean([l.net_ret_pct for l in legs])), 3),
        avg_r_net=round(float(np.mean([l.r_multiple_net for l in legs])), 4),
        profit_factor=round(pf, 3) if math.isfinite(pf) else 999.0,
        total_return_compounded_pct=round(comp_ret_pct, 2),
        total_return_simple_pct=round(simple_ret_pct, 2),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        sharpe_annualized=round(sharpe, 2),
        max_concurrent_baskets=max_open,
    )


def print_summary_table(title: str, summaries: dict[str, SideSummary]) -> None:
    print(f"\n{'=' * 112}")
    print(title)
    print(f"{'=' * 112}")
    header = (
        f"{'Sleeve':16s} | {'Days':>4s} | {'Legs':>4s} | {'Win%':>6s} | {'TP/SL/TM':>11s} | "
        f"{'AvgH':>5s} | {'AvgR':>7s} | {'PF':>5s} | {'Comp%':>7s} | {'MaxDD%':>6s} | {'Sharpe':>6s} | {'MaxConc':>7s}"
    )
    print(header)
    print("-" * 112)
    for key in ("long", "short", "combined"):
        s = summaries[key]
        exits = f"{s.tp_count}/{s.sl_count}/{s.time_count}"
        print(
            f"{s.label:16s} | {s.baskets:4d} | {s.legs:4d} | {s.win_rate_pct:5.1f}% | {exits:>11s} | "
            f"{s.avg_hold_hours:4.1f}h | {s.avg_r_net:+7.3f} | {s.profit_factor:5.2f} | "
            f"{s.total_return_compounded_pct:+6.1f}% | {s.max_drawdown_pct:5.1f}% | "
            f"{s.sharpe_annualized:+6.2f} | {s.max_concurrent_baskets:7d}"
        )


def export_csv(path: Path, legs: list[TradeLegResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not legs:
        return
    fieldnames = list(asdict(legs[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for leg in legs:
            writer.writerow(asdict(leg))
    print(f"Exported {len(legs)} simulated trade legs to {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="1-Year Weekday NY Open Backtest (Top-5 Long & Worst-5 Short Altcoin Baskets)"
    )
    p.add_argument("--exchange", choices=["binance", "blofin"], default="binance")
    p.add_argument("--days", type=int, default=365, help="Lookback window in calendar days (default 365)")
    p.add_argument("--pool-size", type=int, default=45, help="Candidate alt pool downloaded (default 45)")
    p.add_argument("--top-n", type=int, default=20, help="Top-N universe by 7d median USD volume (default 20)")
    p.add_argument("--basket-size", type=int, default=5, help="Coins per side (default 5)")
    p.add_argument("--sl-pct", type=float, default=7.0, help="Stop-loss distance in %% (default 7.0)")
    p.add_argument("--tp-pct", type=float, default=14.0, help="Take-profit distance in %% (default 14.0)")
    p.add_argument(
        "--exit-mode",
        choices=["tp", "time", "tp_or_time"],
        default="tp",
        help="'tp': SL/TP only; 'time': SL or N hours; 'tp_or_time': SL, TP, or N hours",
    )
    p.add_argument(
        "--hold-hours",
        type=int,
        default=None,
        help="Max hold duration in hours (used when --exit-mode is 'time' or 'tp_or_time')",
    )
    p.add_argument(
        "--risk-pct",
        type=float,
        default=1.0,
        help="Account equity risked per 5-coin basket at SL (default 1.0%% -> 0.2%% per leg)",
    )
    p.add_argument(
        "--fee-bps",
        type=float,
        default=8.0,
        help="Round-trip fee in bps (default 8 bps = 2 bps maker entry + 6 bps taker exit)",
    )
    p.add_argument("--refresh-cache", action="store_true", help="Force re-download of historical OHLCV")
    p.add_argument("--sweep", action="store_true", help="Compare TP-only vs multiple time exits (6h..168h)")
    p.add_argument("--start-date", type=str, default=None, help="Start date YYYY-MM-DD (UTC), e.g. 2022-01-01")
    p.add_argument("--end-date", type=str, default=None, help="End date YYYY-MM-DD (UTC), e.g. 2025-12-31")
    p.add_argument("--by-year", action="store_true", help="Break down results by calendar year")
    p.add_argument(
        "--export-csv",
        type=str,
        default=str(PROJECT_ROOT / "data" / "backtest_ny_open_trades.csv"),
        help="Output CSV path for trade legs",
    )
    return p.parse_args()


def compute_btc_year_return(dataset: dict[str, dict[str, np.ndarray]], year: int) -> float:
    btc = dataset["BTC/USDT:USDT"]
    y_start = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
    y_end = int(datetime(year, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp())
    mask = (btc["ts"] >= y_start) & (btc["ts"] <= y_end)
    closes = btc["close"][mask]
    if len(closes) < 2:
        return 0.0
    return round((float(closes[-1]) - float(closes[0])) / float(closes[0]) * 100.0, 1)


def print_by_year_report(
    title: str,
    legs: list[TradeLegResult],
    dataset: dict[str, dict[str, np.ndarray]],
) -> None:
    years = sorted({int(l.entry_date_ny[:4]) for l in legs})
    print(f"\n{'=' * 124}")
    print(title)
    print(f"{'=' * 124}")
    print(
        f"{'Year':6s} | {'BTC%':>7s} | {'Days':>4s} | "
        f"{'LONG Comp% / DD / Sh':>24s} | {'SHORT Comp% / DD / Sh':>24s} | {'COMBINED Comp% / DD / Sh':>26s} | {'AvgH':>5s}"
    )
    print("-" * 124)
    for yr in years:
        y_legs = [l for l in legs if l.entry_date_ny.startswith(f"{yr}-")]
        l_sum = summarize_legs("L", [l for l in y_legs if l.direction == "long"])
        s_sum = summarize_legs("S", [l for l in y_legs if l.direction == "short"])
        c_sum = summarize_legs("C", y_legs)
        btc_ret = compute_btc_year_return(dataset, yr)
        l_str = f"{l_sum.total_return_compounded_pct:+6.1f}% / {l_sum.max_drawdown_pct:4.1f}% / {l_sum.sharpe_annualized:+5.2f}"
        s_str = f"{s_sum.total_return_compounded_pct:+6.1f}% / {s_sum.max_drawdown_pct:4.1f}% / {s_sum.sharpe_annualized:+5.2f}"
        c_str = f"{c_sum.total_return_compounded_pct:+6.1f}% / {c_sum.max_drawdown_pct:4.1f}% / {c_sum.sharpe_annualized:+5.2f}"
        print(
            f"{yr:<6d} | {btc_ret:+6.1f}% | {c_sum.baskets:4d} | "
            f"{l_str:>24s} | {s_str:>24s} | {c_str:>26s} | {c_sum.avg_hold_hours:4.1f}h"
        )
    # Full-period total row
    l_all = summarize_legs("L", [l for l in legs if l.direction == "long"])
    s_all = summarize_legs("S", [l for l in legs if l.direction == "short"])
    c_all = summarize_legs("C", legs)
    print("-" * 124)
    l_str = f"{l_all.total_return_compounded_pct:+6.1f}% / {l_all.max_drawdown_pct:4.1f}% / {l_all.sharpe_annualized:+5.2f}"
    s_str = f"{s_all.total_return_compounded_pct:+6.1f}% / {s_all.max_drawdown_pct:4.1f}% / {s_all.sharpe_annualized:+5.2f}"
    c_str = f"{c_all.total_return_compounded_pct:+6.1f}% / {c_all.max_drawdown_pct:4.1f}% / {c_all.sharpe_annualized:+5.2f}"
    print(
        f"{'ALL':6s} | {'--':>7s} | {c_all.baskets:4d} | "
        f"{l_str:>24s} | {s_str:>24s} | {c_str:>26s} | {c_all.avg_hold_hours:4.1f}h"
    )


async def main() -> None:
    args = parse_args()
    if args.exit_mode in ("time", "tp_or_time") and not args.sweep and args.hold_hours is None:
        args.hold_hours = 24

    dataset = await fetch_historical_dataset(
        exchange_name=args.exchange,
        days=args.days,
        pool_size=args.pool_size,
        refresh_cache=args.refresh_cache,
        start_date_str=args.start_date,
        end_date_str=args.end_date,
    )

    start_override = (
        datetime.strptime(args.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if args.start_date
        else None
    )
    end_override = (
        datetime.strptime(args.end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
        if args.end_date
        else None
    )

    if args.sweep:
        configs: list[tuple[str, ExitMode, Optional[int]]] = [
            (f"TP-only (SL {args.sl_pct}% / TP {args.tp_pct}%)", "tp", None),
            (f"Time-only: 24h (SL {args.sl_pct}%)", "time", 24),
            (f"Time-only: 48h (SL {args.sl_pct}%)", "time", 48),
            (f"Time-only: 72h (SL {args.sl_pct}%)", "time", 72),
            (f"TP or 24h (SL {args.sl_pct}% / TP {args.tp_pct}%)", "tp_or_time", 24),
            (f"TP or 48h (SL {args.sl_pct}% / TP {args.tp_pct}%)", "tp_or_time", 48),
            (f"TP or 72h (SL {args.sl_pct}% / TP {args.tp_pct}%)", "tp_or_time", 72),
            (f"TP or 168h (SL {args.sl_pct}% / TP {args.tp_pct}%)", "tp_or_time", 168),
        ]
        for label, mode, hrs in configs:
            legs, summaries = run_backtest(
                dataset=dataset,
                days=args.days,
                sl_pct=args.sl_pct,
                tp_pct=args.tp_pct,
                exit_mode=mode,
                hold_hours=hrs,
                basket_size=args.basket_size,
                top_n_universe=args.top_n,
                risk_per_basket_pct=args.risk_pct,
                round_trip_fee_bps=args.fee_bps,
                start_dt_override=start_override,
                end_dt_override=end_override,
            )
            if args.by_year:
                print_by_year_report(
                    f"{label} | {args.exchange.upper()} | Risk={args.risk_pct}%/side | Fees={args.fee_bps}bps RT",
                    legs,
                    dataset,
                )
            else:
                print_summary_table(
                    f"{label} | {args.exchange.upper()} | Risk={args.risk_pct}%/side | Fees={args.fee_bps}bps RT",
                    summaries,
                )
        return

    legs, summaries = run_backtest(
        dataset=dataset,
        days=args.days,
        sl_pct=args.sl_pct,
        tp_pct=args.tp_pct,
        exit_mode=args.exit_mode,
        hold_hours=args.hold_hours,
        basket_size=args.basket_size,
        top_n_universe=args.top_n,
        risk_per_basket_pct=args.risk_pct,
        round_trip_fee_bps=args.fee_bps,
        start_dt_override=start_override,
        end_dt_override=end_override,
    )
    mode_desc = (
        f"exit={args.exit_mode}"
        + (f" ({args.hold_hours}h)" if args.hold_hours else "")
        + f" | SL={args.sl_pct}% | TP={args.tp_pct}%"
    )
    if args.by_year:
        print_by_year_report(
            f"NY Open Per-Year Backtest | {mode_desc} | Risk={args.risk_pct}%/side | Fees={args.fee_bps}bps RT",
            legs,
            dataset,
        )
    else:
        print_summary_table(
            f"NY Open Backtest ({args.days}d, {args.exchange.upper()}) | {mode_desc} | Risk={args.risk_pct}%/side | Fees={args.fee_bps}bps RT",
            summaries,
        )
    if args.export_csv:
        export_csv(Path(args.export_csv), legs)


if __name__ == "__main__":
    asyncio.run(main())
