#!/usr/bin/env python3
"""
5-Year (2022-2026) Directional Alt-Basket Signal & Exit Research Engine.

Uses the cached 66-coin 1h Binance USD-M perpetual dataset to test lower-timeframe
BTC directional triggers (4H 8/21 EMA, rolling FRVP 90%/70% range filters & reclaims,
Daily macro regime, ETH/BTC & SOL/BTC ecosystem gate, ADX/Donchian filters, and
exit upgrades) entering ONLY LONG Best-5 OR SHORT Worst-5 on working days (Mon-Fri),
any 4H bar close (not restricted to NY Open).

Zero look-ahead bias:
- All indicators, rolling FRVP levels, and Top-20 Best/Worst 5 rankings are computed
  strictly from candles closed BEFORE entry_ts.
- Entries execute at the open of the bar immediately following the signal close.
- Conservative intrabar ordering: if SL and TP both hit in the same 1h bar, SL wins.
- Realistic concurrency cap (default: max_open_baskets=1 or 3, 1% equity risked/basket).
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from backtest_ny_open import CACHE_DIR, _safe_key, rank_at_timestamp

Direction = Literal["long", "short"]


# =============================================================================
# 1. Load Cached 5-Year 1h Dataset
# =============================================================================

def load_5yr_cache() -> dict[str, dict[str, np.ndarray]]:
    cache_file = CACHE_DIR / "binance_1h_2022-01-01_to_2026-12-12_pool60.npz"
    meta_file = CACHE_DIR / "binance_1h_2022-01-01_to_2026-12-12_pool60.json"
    if not cache_file.exists():
        raise FileNotFoundError(
            f"Missing 5-year cache {cache_file}. Run backtest_ny_open.py --start-date 2022-01-01 first."
        )
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    npz = np.load(cache_file)
    dataset: dict[str, dict[str, np.ndarray]] = {}
    for sym in meta["symbols"]:
        arr = npz[_safe_key(sym)]
        dataset[sym] = {
            "ts": arr[:, 0].astype(np.int64),
            "open": arr[:, 1],
            "high": arr[:, 2],
            "low": arr[:, 3],
            "close": arr[:, 4],
            "volume": arr[:, 5],
        }
    return dataset


# =============================================================================
# 2. BTC 4H & Daily Indicator Precomputation (Strictly Causal)
# =============================================================================

def ema_series(values: np.ndarray, period: int) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    if len(values) == 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def adx_series(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    adx = np.zeros(n, dtype=np.float64)
    if n < period * 2:
        return adx

    tr = np.zeros(n)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        plus_dm[i] = up if (up > dn and up > 0) else 0.0
        minus_dm[i] = dn if (dn > up and dn > 0) else 0.0

    # Wilder smoothing
    atr = np.zeros(n)
    pdm = np.zeros(n)
    mdm = np.zeros(n)
    atr[period] = np.sum(tr[1 : period + 1])
    pdm[period] = np.sum(plus_dm[1 : period + 1])
    mdm[period] = np.sum(minus_dm[1 : period + 1])
    for i in range(period + 1, n):
        atr[i] = atr[i - 1] - (atr[i - 1] / period) + tr[i]
        pdm[i] = pdm[i - 1] - (pdm[i - 1] / period) + plus_dm[i]
        mdm[i] = mdm[i - 1] - (mdm[i - 1] / period) + minus_dm[i]

    dx = np.zeros(n)
    for i in range(period, n):
        if atr[i] > 1e-12:
            pdi = 100.0 * pdm[i] / atr[i]
            mdi = 100.0 * mdm[i] / atr[i]
            denom = pdi + mdi
            dx[i] = 100.0 * abs(pdi - mdi) / denom if denom > 1e-12 else 0.0

    adx[2 * period] = np.mean(dx[period : 2 * period + 1])
    for i in range(2 * period + 1, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    return adx


def fast_frvp_levels(
    highs: np.ndarray,
    lows: np.ndarray,
    vols: np.ndarray,
    va_pct: float = 0.90,
    num_bins: int = 60,
) -> tuple[float, float, float]:
    """Fast NumPy FRVP returning (VAL, POC, VAH) over trailing window."""
    r_low = float(np.min(lows))
    r_high = float(np.max(highs))
    if r_high <= r_low:
        return r_low, r_low, r_high
    bw = (r_high - r_low) / num_bins
    bins = np.zeros(num_bins, dtype=np.float64)
    for h, l, v in zip(highs, lows, vols):
        if v <= 0:
            continue
        i0 = int(max(0, min(num_bins - 1, math.floor((l - r_low) / bw))))
        i1 = int(max(0, min(num_bins - 1, math.floor((h - r_low) / bw))))
        bins[i0 : i1 + 1] += v / (i1 - i0 + 1)

    tot = float(np.sum(bins))
    if tot <= 0:
        return r_low, (r_low + r_high) * 0.5, r_high

    poc_idx = int(np.argmax(bins))
    va_lo = poc_idx
    va_hi = poc_idx
    cum = float(bins[poc_idx])
    target = tot * va_pct
    while cum < target and (va_lo > 0 or va_hi < num_bins - 1):
        up_end = min(num_bins - 1, va_hi + 2)
        dn_start = max(0, va_lo - 2)
        up_v = float(np.sum(bins[va_hi + 1 : up_end + 1])) if va_hi < num_bins - 1 else -1.0
        dn_v = float(np.sum(bins[dn_start:va_lo])) if va_lo > 0 else -1.0
        if up_v >= dn_v and va_hi < num_bins - 1:
            va_hi = up_end
            cum += up_v
        elif va_lo > 0:
            va_lo = dn_start
            cum += dn_v
        else:
            break

    val = r_low + va_lo * bw
    poc = r_low + (poc_idx + 0.5) * bw
    vah = r_low + (va_hi + 1) * bw
    return val, poc, vah


def build_4h_feature_table(dataset: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """
    Resample BTC, ETH/BTC, SOL/BTC 1h bars into aligned 4H closed bars (00, 04, 08, 12, 16, 20 UTC),
    computing strictly causal indicators at every 4H bar close -> decision timestamp `entry_ts`.
    """
    btc = dataset["BTC/USDT:USDT"]
    eth = dataset["ETH/USDT:USDT"]
    sol = dataset["SOL/USDT:USDT"]

    eth_map = {int(t): float(c) for t, c in zip(eth["ts"], eth["close"])}
    sol_map = {int(t): float(c) for t, c in zip(sol["ts"], sol["close"])}

    # Build exact 4H bars from BTC 1h candles
    ts_4h: list[int] = []  # bar CLOSE ts (= next 1h bar open = exact entry_ts!)
    o_4h: list[float] = []
    h_4h: list[float] = []
    l_4h: list[float] = []
    c_4h: list[float] = []
    v_4h: list[float] = []
    ethbtc_4h: list[float] = []
    solbtc_4h: list[float] = []
    idx_1h_end: list[int] = []  # index in btc 1h array where ts == entry_ts

    ts_arr = btc["ts"]
    n1 = len(ts_arr)
    i = 0
    while i + 4 < n1:
        t0 = int(ts_arr[i])
        if (t0 % 14400) != 0:
            i += 1
            continue
        # Verify contiguous 4 hourly bars
        if int(ts_arr[i + 3]) - t0 == 10800 and int(ts_arr[i + 4]) == t0 + 14400:
            entry_t = t0 + 14400
            c_val = float(btc["close"][i + 3])
            ts_4h.append(entry_t)
            o_4h.append(float(btc["open"][i]))
            h_4h.append(float(np.max(btc["high"][i : i + 4])))
            l_4h.append(float(np.min(btc["low"][i : i + 4])))
            c_4h.append(c_val)
            v_4h.append(float(np.sum(btc["volume"][i : i + 4])))
            e_px = eth_map.get(int(ts_arr[i + 3]), 0.0)
            s_px = sol_map.get(int(ts_arr[i + 3]), 0.0)
            ethbtc_4h.append(e_px / c_val if (e_px > 0 and c_val > 0) else (ethbtc_4h[-1] if ethbtc_4h else 0.0))
            solbtc_4h.append(s_px / c_val if (s_px > 0 and c_val > 0) else (solbtc_4h[-1] if solbtc_4h else 0.0))
            idx_1h_end.append(i + 4)
            i += 4
        else:
            i += 1

    ts_a = np.asarray(ts_4h, dtype=np.int64)
    o_a = np.asarray(o_4h, dtype=np.float64)
    h_a = np.asarray(h_4h, dtype=np.float64)
    l_a = np.asarray(l_4h, dtype=np.float64)
    c_a = np.asarray(c_4h, dtype=np.float64)
    eb_a = np.asarray(ethbtc_4h, dtype=np.float64)
    sb_a = np.asarray(solbtc_4h, dtype=np.float64)

    n4 = len(ts_a)
    ema8 = ema_series(c_a, 8)
    ema21 = ema_series(c_a, 21)
    # Daily equivalents on 4H bars: 20d = 120 4H bars, 50d = 300 4H bars
    ema_d20 = ema_series(c_a, 120)
    ema_d50 = ema_series(c_a, 300)
    # 7d EMA on ETH/BTC and SOL/BTC (= 42 4H bars)
    eb_ema7d = ema_series(eb_a, 42)
    sb_ema7d = ema_series(sb_a, 42)
    adx14 = adx_series(h_a, l_a, c_a, 14)

    # 4H Donchian 20-bar (80h) prior highs/lows (strictly shifted by 1 bar!)
    donch_hi20 = np.zeros(n4)
    donch_lo20 = np.zeros(n4)
    for k in range(20, n4):
        donch_hi20[k] = float(np.max(h_a[k - 20 : k]))
        donch_lo20[k] = float(np.min(l_a[k - 20 : k]))

    # Rolling 7-day (168 1h bars) FRVP at 90% VA AND 70% VA strictly prior to entry_ts!
    val90 = np.zeros(n4)
    poc90 = np.zeros(n4)
    vah90 = np.zeros(n4)
    val70 = np.zeros(n4)
    vah70 = np.zeros(n4)
    # Also 14-day (336 1h bars) FRVP at 70% VA for macro range escape
    val70_14d = np.zeros(n4)
    vah70_14d = np.zeros(n4)

    # Shift FRVP window back by 1 bar (i.e. trailing 7d BEFORE current 4H candle)
    # so breaking above VAH / below VAL on current 4H candle is a genuine breakout!
    for k in range(n4):
        end1 = idx_1h_end[k] - 4  # ends BEFORE the just-closed 4H candle!
        if end1 >= 168:
            val90[k], poc90[k], vah90[k] = fast_frvp_levels(
                btc["high"][end1 - 168 : end1],
                btc["low"][end1 - 168 : end1],
                btc["volume"][end1 - 168 : end1],
                va_pct=0.90,
                num_bins=50,
            )
            val70[k], _, vah70[k] = fast_frvp_levels(
                btc["high"][end1 - 168 : end1],
                btc["low"][end1 - 168 : end1],
                btc["volume"][end1 - 168 : end1],
                va_pct=0.70,
                num_bins=50,
            )
        if end1 >= 336:
            val70_14d[k], _, vah70_14d[k] = fast_frvp_levels(
                btc["high"][end1 - 336 : end1],
                btc["low"][end1 - 336 : end1],
                btc["volume"][end1 - 336 : end1],
                va_pct=0.70,
                num_bins=50,
            )

    # Working day mask (Mon=0 .. Fri=4 in UTC)
    is_workday = np.array(
        [datetime.fromtimestamp(int(t), tz=timezone.utc).weekday() < 5 for t in ts_a],
        dtype=bool,
    )
    years = np.array(
        [datetime.fromtimestamp(int(t), tz=timezone.utc).year for t in ts_a],
        dtype=np.int32,
    )

    return {
        "ts": ts_a,
        "open": o_a,
        "high": h_a,
        "low": l_a,
        "close": c_a,
        "ema8": ema8,
        "ema21": ema21,
        "ema_d20": ema_d20,
        "ema_d50": ema_d50,
        "ethbtc": eb_a,
        "solbtc": sb_a,
        "eb_ema7d": eb_ema7d,
        "sb_ema7d": sb_ema7d,
        "adx14": adx14,
        "donch_hi20": donch_hi20,
        "donch_lo20": donch_lo20,
        "val90": val90,
        "poc90": poc90,
        "vah90": vah90,
        "val70": val70,
        "vah70": vah70,
        "val70_14d": val70_14d,
        "vah70_14d": vah70_14d,
        "is_workday": is_workday,
        "years": years,
    }


# =============================================================================
# 3. Basket Trade Simulator (Supports Fixed TP, Trail/BE, and 4H EMA Flip Exit)
# =============================================================================

@dataclass
class BasketOutcome:
    entry_ts: int
    exit_ts: int
    year: int
    direction: Direction
    net_pnl_eq_pct: float  # % of account equity gained/lost by this 5-coin basket
    avg_hold_hours: float
    win_legs: int
    total_legs: int


def simulate_basket_entry(
    entry_ts: int,
    year: int,
    direction: Direction,
    symbols: list[str],
    dataset: dict[str, dict[str, np.ndarray]],
    btc_4h: dict[str, Any],
    k_4h: int,
    sl_pct: float = 7.0,
    tp_pct: Optional[float] = 14.0,
    max_hold_hours: Optional[int] = None,
    move_be_at_r: Optional[float] = None,  # e.g., 1.0 -> move SL to entry+0.1% once +7% hit
    exit_on_ema_flip: bool = False,
    risk_per_basket_pct: float = 1.0,
    round_trip_fee_bps: float = 8.0,
) -> Optional[BasketOutcome]:
    if not symbols:
        return None

    # Pre-find first opposite 4H EMA 8/21 flip timestamp if exit_on_ema_flip is enabled
    ema_flip_ts: Optional[int] = None
    if exit_on_ema_flip:
        ema8 = btc_4h["ema8"]
        ema21 = btc_4h["ema21"]
        ts4 = btc_4h["ts"]
        for m in range(k_4h + 1, len(ts4)):
            flipped = (
                (ema8[m] < ema21[m]) if direction == "long" else (ema8[m] > ema21[m])
            )
            if flipped:
                ema_flip_ts = int(ts4[m])
                break

    risk_per_leg = risk_per_basket_pct / len(symbols)
    sl_frac = sl_pct / 100.0
    tp_frac = (tp_pct / 100.0) if tp_pct is not None else None
    be_trigger_frac = (sl_frac * move_be_at_r) if move_be_at_r is not None else None
    fee_pct = round_trip_fee_bps / 100.0

    leg_pnls: list[float] = []
    leg_exit_ts: list[int] = []
    leg_wins = 0

    for sym in symbols:
        d = dataset[sym]
        ts_arr = d["ts"]
        idx = int(np.searchsorted(ts_arr, entry_ts, side="left"))
        if idx >= len(ts_arr) or int(ts_arr[idx]) != entry_ts:
            continue
        entry_px = float(d["open"][idx])
        if entry_px <= 0:
            continue

        sign = 1.0 if direction == "long" else -1.0
        cur_sl = entry_px * (1.0 - sign * sl_frac)
        tp_px = (entry_px * (1.0 + sign * tp_frac)) if tp_frac is not None else None
        be_px = entry_px * (1.0 + sign * 0.001)  # +0.10% fee buffer
        be_trig_px = (
            entry_px * (1.0 + sign * be_trigger_frac) if be_trigger_frac is not None else None
        )
        be_active = False

        time_cut_ts = (entry_ts + max_hold_hours * 3600) if max_hold_hours else None
        exit_px = float(d["close"][-1])
        ex_ts = int(ts_arr[-1]) + 3600

        for j in range(idx, len(ts_arr)):
            bt = int(ts_arr[j])
            hi = float(d["high"][j])
            lo = float(d["low"][j])
            cl = float(d["close"][j])

            # 1. Conservative SL check first
            sl_hit = (lo <= cur_sl) if direction == "long" else (hi >= cur_sl)
            if sl_hit:
                exit_px = cur_sl
                ex_ts = bt + 3600
                break

            # 2. TP check
            if tp_px is not None:
                tp_hit = (hi >= tp_px) if direction == "long" else (lo <= tp_px)
                if tp_hit:
                    exit_px = tp_px
                    ex_ts = bt + 3600
                    break

            # 3. Check Breakeven trigger (activates for NEXT bar so same-bar wick doesn't cheat)
            if not be_active and be_trig_px is not None:
                reached = (hi >= be_trig_px) if direction == "long" else (lo <= be_trig_px)
                if reached:
                    cur_sl = be_px
                    be_active = True

            # 4. Opposite 4H EMA flip exit
            if ema_flip_ts is not None and (bt + 3600) >= ema_flip_ts:
                exit_px = cl
                ex_ts = bt + 3600
                break

            # 5. Time cap exit
            if time_cut_ts is not None and (bt + 3600) >= time_cut_ts:
                exit_px = cl
                ex_ts = bt + 3600
                break

        gross_ret = sign * (exit_px - entry_px) / entry_px * 100.0
        net_ret = gross_ret - fee_pct
        if net_ret > 0:
            leg_wins += 1
        r_mult = net_ret / sl_pct
        leg_pnls.append(r_mult * risk_per_leg)
        leg_exit_ts.append(ex_ts)

    if not leg_pnls:
        return None

    return BasketOutcome(
        entry_ts=entry_ts,
        exit_ts=max(leg_exit_ts),
        year=year,
        direction=direction,
        net_pnl_eq_pct=sum(leg_pnls),
        avg_hold_hours=float(np.mean([(t - entry_ts) / 3600.0 for t in leg_exit_ts])),
        win_legs=leg_wins,
        total_legs=len(leg_pnls),
    )


# =============================================================================
# 4. Strategy Evaluation Runner (Realistic Portfolio Concurrency + Cooldown)
# =============================================================================

class RankCache:
    """Lazily caches point-in-time Top-20 Best-5 / Worst-5 rankings per entry_ts."""

    def __init__(self, dataset: dict[str, dict[str, np.ndarray]]):
        self.dataset = dataset
        self._cache: dict[int, tuple[list[str], list[str]]] = {}

    def get(self, entry_ts: int) -> tuple[list[str], list[str]]:
        if entry_ts not in self._cache:
            b5, w5 = rank_at_timestamp(entry_ts, self.dataset, top_n_universe=20, basket_size=5)
            self._cache[entry_ts] = ([s for s, _ in b5], [s for s, _ in w5])
        return self._cache[entry_ts]


def evaluate_strategy(
    name: str,
    signal_fn: Callable[[dict[str, Any], int], Optional[Direction]],
    btc_4h: dict[str, Any],
    dataset: dict[str, dict[str, np.ndarray]],
    rank_cache: RankCache,
    max_open_baskets: int = 1,
    min_cooldown_hours: int = 24,
    sl_pct: float = 7.0,
    tp_pct: Optional[float] = 14.0,
    max_hold_hours: Optional[int] = None,
    move_be_at_r: Optional[float] = None,
    exit_on_ema_flip: bool = False,
    risk_per_basket_pct: float = 1.0,
    round_trip_fee_bps: float = 8.0,
) -> dict[str, Any]:
    ts_a = btc_4h["ts"]
    years = btc_4h["years"]
    workday = btc_4h["is_workday"]

    open_exits: list[int] = []  # exit_ts of currently open baskets
    last_entry_ts = 0
    outcomes: list[BasketOutcome] = []

    for k in range(305, len(ts_a) - 2):
        yr = int(years[k])
        if yr < 2022:
            continue
        if not workday[k]:
            continue

        now_ts = int(ts_a[k])
        # Expire closed baskets
        open_exits = [et for et in open_exits if et > now_ts]
        if len(open_exits) >= max_open_baskets:
            continue
        if now_ts - last_entry_ts < min_cooldown_hours * 3600:
            continue

        sig = signal_fn(btc_4h, k)
        if sig is None:
            continue

        best5, worst5 = rank_cache.get(now_ts)
        syms = best5 if sig == "long" else worst5
        if len(syms) < 5:
            continue

        out = simulate_basket_entry(
            entry_ts=now_ts,
            year=yr,
            direction=sig,
            symbols=syms,
            dataset=dataset,
            btc_4h=btc_4h,
            k_4h=k,
            sl_pct=sl_pct,
            tp_pct=tp_pct,
            max_hold_hours=max_hold_hours,
            move_be_at_r=move_be_at_r,
            exit_on_ema_flip=exit_on_ema_flip,
            risk_per_basket_pct=risk_per_basket_pct,
            round_trip_fee_bps=round_trip_fee_bps,
        )
        if out is not None:
            outcomes.append(out)
            open_exits.append(out.exit_ts)
            last_entry_ts = now_ts

    return _summarize_outcomes(name, outcomes)


def _stats_slice(outs: list[BasketOutcome]) -> dict[str, float]:
    if not outs:
        return {
            "n": 0, "long_n": 0, "short_n": 0, "win_baskets": 0.0, "pf": 0.0,
            "comp": 0.0, "dd": 0.0, "sharpe": 0.0, "calmar": 0.0, "avg_h": 0.0,
        }
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    rets = []
    gw = 0.0
    gl = 0.0
    wins = 0
    for o in outs:
        r = o.net_pnl_eq_pct / 100.0
        rets.append(r)
        if r > 0:
            wins += 1
            gw += r
        else:
            gl += abs(r)
        eq *= 1.0 + r
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd

    comp = (eq - 1.0) * 100.0
    dd_pct = max_dd * 100.0
    arr = np.asarray(rets, dtype=np.float64)
    # Annualize Sharpe by actual trade frequency per year
    span_yrs = max(0.25, (outs[-1].entry_ts - outs[0].entry_ts) / (365.25 * 86400))
    trades_per_yr = len(outs) / span_yrs
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = (float(np.mean(arr)) / std * math.sqrt(trades_per_yr)) if std > 1e-12 else 0.0
    cagr = ((eq ** (1.0 / span_yrs)) - 1.0) * 100.0 if eq > 0 else -100.0
    calmar = (cagr / dd_pct) if dd_pct > 0.1 else 0.0
    pf = (gw / gl) if gl > 1e-12 else 99.0

    return {
        "n": len(outs),
        "long_n": sum(1 for o in outs if o.direction == "long"),
        "short_n": sum(1 for o in outs if o.direction == "short"),
        "win_baskets": round(wins / len(outs) * 100.0, 1),
        "pf": round(pf, 2),
        "comp": round(comp, 1),
        "dd": round(dd_pct, 1),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "avg_h": round(float(np.mean([o.avg_hold_hours for o in outs])), 1),
    }


def _summarize_outcomes(name: str, outcomes: list[BasketOutcome]) -> dict[str, Any]:
    by_year = {}
    for yr in (2022, 2023, 2024, 2025, 2026):
        by_year[yr] = _stats_slice([o for o in outcomes if o.year == yr])
    return {
        "name": name,
        "all": _stats_slice(outcomes),
        "is_22_24": _stats_slice([o for o in outcomes if o.year <= 2024]),
        "oos_25_26": _stats_slice([o for o in outcomes if o.year >= 2025]),
        "by_year": by_year,
    }


# =============================================================================
# 5. Signal Definitions (All Strictly Causal on Closed 4H Bar k)
# =============================================================================

def sig_ema_cross(b: dict, k: int) -> Optional[Direction]:
    """4H 8/21 EMA fresh crossover on BTC."""
    if b["ema8"][k] > b["ema21"][k] and b["ema8"][k - 1] <= b["ema21"][k - 1]:
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["ema8"][k - 1] >= b["ema21"][k - 1]:
        return "short"
    return None


def sig_ema_trend(b: dict, k: int) -> Optional[Direction]:
    """4H 8/21 EMA trend continuation (enter whenever flat & aligned)."""
    if b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["ema8"][k]:
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["ema8"][k]:
        return "short"
    return None


def sig_ema_plus_frvp70_breakout(b: dict, k: int) -> Optional[Direction]:
    """4H 8/21 EMA + BTC outside 7d 70% FRVP (filters out ranging inside Value Area!)."""
    if b["vah70"][k] <= 0:
        return None
    if b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["vah70"][k]:
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["val70"][k]:
        return "short"
    return None


def sig_ema_plus_frvp90_breakout(b: dict, k: int) -> Optional[Direction]:
    """4H 8/21 EMA + BTC outside 7d 90% FRVP (strict range-escape breakout!)."""
    if b["vah90"][k] <= 0:
        return None
    if b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["vah90"][k]:
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["val90"][k]:
        return "short"
    return None


def sig_ema_plus_frvp70_14d_breakout(b: dict, k: int) -> Optional[Direction]:
    """4H 8/21 EMA + BTC outside 14d 70% FRVP (multi-week range escape)."""
    if b["vah70_14d"][k] <= 0:
        return None
    if b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["vah70_14d"][k]:
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["val70_14d"][k]:
        return "short"
    return None


def sig_frvp90_reclaim(b: dict, k: int) -> Optional[Direction]:
    """7d 90% FRVP Deviation + Reclaim back inside Value Area on 4H bar."""
    vah, val = b["vah90"][k], b["val90"][k]
    if vah <= 0:
        return None
    c = b["close"][k]
    if not (val <= c <= vah):
        return None
    # Check if current or prior 2 4H bars deviated outside VAH/VAL
    dev_hi = np.any(b["high"][k - 2 : k + 1] > vah * 1.001)
    dev_lo = np.any(b["low"][k - 2 : k + 1] < val * 0.999)
    if dev_hi and not dev_lo and c < b["open"][k]:
        return "short"
    if dev_lo and not dev_hi and c > b["open"][k]:
        return "long"
    return None


def sig_macro_daily_plus_4h_ema(b: dict, k: int) -> Optional[Direction]:
    """Dual-Timeframe: Daily 20 EMA macro gate + 4H 8/21 EMA alignment."""
    if b["close"][k] > b["ema_d20"][k] and b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["ema8"][k]:
        return "long"
    if b["close"][k] < b["ema_d20"][k] and b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["ema8"][k]:
        return "short"
    return None


def sig_macro_d20_d50_plus_4h_ema_frvp70(b: dict, k: int) -> Optional[Direction]:
    """Triple-Filter: Daily 20/50 EMA trend + 4H 8/21 EMA + Outside 7d 70% FRVP."""
    if b["vah70"][k] <= 0:
        return None
    bull_macro = b["close"][k] > b["ema_d20"][k] and b["ema_d20"][k] > b["ema_d50"][k]
    bear_macro = b["close"][k] < b["ema_d20"][k] and b["ema_d20"][k] < b["ema_d50"][k]
    if bull_macro and b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["vah70"][k]:
        return "long"
    if bear_macro and b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["val70"][k]:
        return "short"
    return None


def sig_adx_plus_4h_ema(b: dict, k: int) -> Optional[Direction]:
    """4H ADX(14) > 22 trend-strength filter + 4H 8/21 EMA."""
    if b["adx14"][k] < 22.0:
        return None
    if b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["ema8"][k]:
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["ema8"][k]:
        return "short"
    return None


def sig_donchian_20_breakout(b: dict, k: int) -> Optional[Direction]:
    """4H 20-bar (80h) Donchian Channel Breakout + 4H 8/21 EMA confirmation."""
    if b["donch_hi20"][k] <= 0:
        return None
    if b["close"][k] > b["donch_hi20"][k] and b["ema8"][k] > b["ema21"][k]:
        return "long"
    if b["close"][k] < b["donch_lo20"][k] and b["ema8"][k] < b["ema21"][k]:
        return "short"
    return None


def sig_eco_gated_long_aggressive_short(b: dict, k: int) -> Optional[Direction]:
    """
    Asymmetric Structural Edge:
    - LONG Best-5 only when Daily BTC > D20 EMA, 4H EMA 8>21, BTC > 7d 70% VAH,
      AND altcoin risk-on confirmed (ETH/BTC > 7d EMA OR SOL/BTC > 7d EMA).
    - SHORT Worst-5 when 4H EMA 8<21 AND BTC < 7d 70% VAL (captures bear & flush legs).
    """
    if b["vah70"][k] <= 0:
        return None
    alt_risk_on = (b["ethbtc"][k] > b["eb_ema7d"][k]) or (b["solbtc"][k] > b["sb_ema7d"][k])
    if (
        b["close"][k] > b["ema_d20"][k]
        and b["ema8"][k] > b["ema21"][k]
        and b["close"][k] > b["vah70"][k]
        and alt_risk_on
    ):
        return "long"
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["val70"][k]:
        return "short"
    return None


def sig_short_only_4h_ema_frvp70(b: dict, k: int) -> Optional[Direction]:
    """Short-Only Benchmark: SHORT Worst-5 when 4H EMA 8<21 & BTC < 7d 70% VAL."""
    if b["val70"][k] <= 0:
        return None
    if b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["val70"][k]:
        return "short"
    return None


def sig_macro_d20_eco_both(b: dict, k: int) -> Optional[Direction]:
    """
    Macro + Ecosystem Both Sides:
    - LONG Best-5: BTC > D20 EMA, 4H 8>21, BTC > 7d POC, BOTH ETH/BTC & SOL/BTC > 7d EMA.
    - SHORT Worst-5: BTC < D20 EMA, 4H 8<21, BTC < 7d POC.
    """
    if b["poc90"][k] <= 0:
        return None
    both_eco_up = (b["ethbtc"][k] > b["eb_ema7d"][k]) and (b["solbtc"][k] > b["sb_ema7d"][k])
    if (
        b["close"][k] > b["ema_d20"][k]
        and b["ema8"][k] > b["ema21"][k]
        and b["close"][k] > b["poc90"][k]
        and both_eco_up
    ):
        return "long"
    if (
        b["close"][k] < b["ema_d20"][k]
        and b["ema8"][k] < b["ema21"][k]
        and b["close"][k] < b["poc90"][k]
    ):
        return "short"
    return None


def print_leaderboard(title: str, results: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 144}")
    print(title)
    print(f"{'=' * 144}")
    print(
        f"{'Strategy':40s} | {'N(L/S)':>11s} | {'Win%':>5s} | {'PF':>4s} | "
        f"{'5Yr%':>7s} | {'DD%':>5s} | {'Sh':>5s} | {'Cal':>5s} | "
        f"{'2022':>6s} {'2023':>6s} {'2024':>6s} {'2025':>6s} {'2026':>6s} | {'AvgH':>5s}"
    )
    print("-" * 144)
    for r in results:
        a = r["all"]
        y = r["by_year"]
        nls = f"{a['n']}({a['long_n']}/{a['short_n']})"
        print(
            f"{r['name']:40s} | {nls:>11s} | {a['win_baskets']:4.1f}% | {a['pf']:4.2f} | "
            f"{a['comp']:+6.1f}% | {a['dd']:4.1f}% | {a['sharpe']:+5.2f} | {a['calmar']:+5.2f} | "
            f"{y[2022]['comp']:+5.1f}% {y[2023]['comp']:+5.1f}% {y[2024]['comp']:+5.1f}% "
            f"{y[2025]['comp']:+5.1f}% {y[2026]['comp']:+5.1f}% | {a['avg_h']:4.0f}h"
        )


def main() -> None:
    t0 = time.time()
    print("Loading 5-year cached 1h dataset (66 Binance USD-M perps) ...")
    dataset = load_5yr_cache()
    print("Computing causal 4H indicators + rolling 7d/14d FRVP (90% & 70% VA) ...")
    btc_4h = build_4h_feature_table(dataset)
    rank_cache = RankCache(dataset)
    print(f"Precomputation ready in {time.time() - t0:.1f}s ({len(btc_4h['ts'])} 4H bars).")

    signals = [
        ("1A. 4H EMA 8/21 Cross", sig_ema_cross),
        ("1B. 4H EMA 8/21 Trend", sig_ema_trend),
        ("2A. 4H EMA + 7d FRVP 70% Break", sig_ema_plus_frvp70_breakout),
        ("2B. 4H EMA + 7d FRVP 90% Break", sig_ema_plus_frvp90_breakout),
        ("2C. 4H EMA + 14d FRVP 70% Break", sig_ema_plus_frvp70_14d_breakout),
        ("2D. 7d FRVP 90% Dev + Reclaim", sig_frvp90_reclaim),
        ("3A. Daily20 + 4H EMA 8/21", sig_macro_daily_plus_4h_ema),
        ("3B. D20/50 + 4H EMA + FRVP70", sig_macro_d20_d50_plus_4h_ema_frvp70),
        ("3C. 4H ADX>22 + 4H EMA 8/21", sig_adx_plus_4h_ema),
        ("3D. 4H Donchian20 + EMA 8/21", sig_donchian_20_breakout),
        ("3E. Eco-Gated Long + FRVP70 Short", sig_eco_gated_long_aggressive_short),
        ("3F. Macro D20 + EcoBoth + POC", sig_macro_d20_eco_both),
        ("3G. Short-Only (4H EMA + FRVP70)", sig_short_only_4h_ema_frvp70),
    ]

    # ROUND 1: Clean Non-Overlapping (max_open_baskets=1, SL 7% / TP 14%, 1% risk/basket)
    res_max1 = []
    for name, fn in signals:
        res_max1.append(
            evaluate_strategy(
                name, fn, btc_4h, dataset, rank_cache,
                max_open_baskets=1, min_cooldown_hours=12,
                sl_pct=7.0, tp_pct=14.0, risk_per_basket_pct=1.0,
            )
        )
    res_max1.sort(key=lambda x: x["all"]["sharpe"], reverse=True)
    print_leaderboard(
        "ROUND 1: SINGLE BASKET AT A TIME (max_open=1 | SL 7% / TP 14% | Risk 1%/basket | Mon-Fri any 4H bar | 8bps RT)",
        res_max1,
    )

    # ROUND 2: Up to 3 Concurrent Baskets (min 24h cooldown, SL 7% / TP 14%, 1% risk/basket)
    res_max3 = []
    for name, fn in signals:
        res_max3.append(
            evaluate_strategy(
                name, fn, btc_4h, dataset, rank_cache,
                max_open_baskets=3, min_cooldown_hours=24,
                sl_pct=7.0, tp_pct=14.0, risk_per_basket_pct=1.0,
            )
        )
    res_max3.sort(key=lambda x: x["all"]["sharpe"], reverse=True)
    print_leaderboard(
        "ROUND 2: UP TO 3 CONCURRENT BASKETS (max_open=3, 24h cooldown | SL 7% / TP 14% | Risk 1%/basket | 8bps RT)",
        res_max3,
    )

    # ROUND 3: Exit & Payoff Upgrades on Top Directional Signals (max_open=3, 24h cooldown)
    top_signals = [
        ("2A. 4H EMA+FRVP70", sig_ema_plus_frvp70_breakout),
        ("3A. D20+4H EMA", sig_macro_daily_plus_4h_ema),
        ("3E. EcoLong+FRVP70Sh", sig_eco_gated_long_aggressive_short),
        ("3F. D20+EcoBoth+POC", sig_macro_d20_eco_both),
        ("3G. ShortOnly FRVP70", sig_short_only_4h_ema_frvp70),
    ]
    exit_variants = [
        ("SL7 / TP14 (2R)", dict(sl_pct=7.0, tp_pct=14.0, move_be_at_r=None, exit_on_ema_flip=False)),
        ("SL7 / TP21 (3R)", dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=None, exit_on_ema_flip=False)),
        ("SL7 / TP28 (4R)", dict(sl_pct=7.0, tp_pct=28.0, move_be_at_r=None, exit_on_ema_flip=False)),
        ("SL7 + BE@1R / TP21", dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0, exit_on_ema_flip=False)),
        ("SL7 + 4H EMA Flip Exit", dict(sl_pct=7.0, tp_pct=None, move_be_at_r=None, exit_on_ema_flip=True)),
        ("SL7 / TP21 + 168h Cap", dict(sl_pct=7.0, tp_pct=21.0, max_hold_hours=168)),
    ]
    res_exits = []
    for sname, fn in top_signals:
        for ename, kwargs in exit_variants:
            res_exits.append(
                evaluate_strategy(
                    f"{sname} | {ename}", fn, btc_4h, dataset, rank_cache,
                    max_open_baskets=3, min_cooldown_hours=24,
                    risk_per_basket_pct=1.0, **kwargs,
                )
            )
    res_exits.sort(key=lambda x: x["all"]["sharpe"], reverse=True)
    print_leaderboard(
        "ROUND 3: EXIT UPGRADES ON TOP SIGNALS (max_open=3, 24h cooldown | Risk 1%/basket | 8bps RT)",
        res_exits[:20],
    )
    print(f"\nTotal research runtime: {time.time() - t0:.1f}s (cached rankings computed: {len(rank_cache._cache)})")


if __name__ == "__main__":
    main()
