#!/usr/bin/env python3
"""
5-Year Backtest (2022-2026): Multi-Session Hedged Pair (Long Top-5 + Short Flop-5 from Top 20)
with Locked Portfolio Auto Limit-Close (+0.2% of equity target).

Simulates entering 2 baskets (Long Best-5 + Short Worst-5, Top 20 / Pick 5) at market opens
(Asia 00:00 UTC, London 08:00 Europe/London, New York 09:30 America/New_York) with:
  - Per-leg SL 7% (taker 6 bps exit) & optional TP 14% (maker 2 bps exit)
  - Entry maker 2 bps (post_only limit chase)
  - Locked Portfolio Auto Limit-Close: sums ALL tracked baskets (including SL-closed legs/baskets)
    minus 2 bps maker exit fee on still-open legs; when >= target_pct of equity, closes all
    still-open legs at bar close and resets the tracked group.
  - Compares:
      1) Session schedules (Asia+London+NY vs NY only vs London only vs Asia only, weekdays vs 7d)
      2) Stacking behavior (Wait-until-closed vs Accumulate up to 2, 3, or 5 open pairs)
      3) Target % sweep (0.1%, 0.2%, 0.3%, 0.5%, 1.0%, vs No Auto-TP)
      4) Risk sizing (0.5% per basket = 1% per pair vs 1.0% per basket = 2% per pair)
      5) Maker-only (4 bps RT) vs conservative friction (+6 bps slippage)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from backtest_ny_open import rank_at_timestamp
from research_signals_5yr import load_5yr_cache

NY_TZ = ZoneInfo("America/New_York")
LDN_TZ = ZoneInfo("Europe/London")


@dataclass
class OpenLeg:
    symbol: str
    direction: str  # "long" | "short"
    entry_px: float
    sl_px: float
    tp_px: Optional[float]
    risk_eq_pct: float  # % of equity risked at 7% SL (notional_eq_pct = risk_eq_pct / 0.07)
    notional_eq_pct: float
    closed: bool = False
    realized_eq_pct: float = 0.0  # net of entry + exit fees


@dataclass
class CycleResult:
    start_ts: int
    end_ts: int
    year: int
    pairs_opened: int
    pnl_eq_pct: float
    hit_autotp: bool
    hold_hours: float


def generate_session_opens(
    start_ts: int,
    end_ts: int,
    sessions: tuple[str, ...] = ("asia", "london", "ny"),
    weekdays_only: bool = True,
) -> list[int]:
    """Generate sorted unique hourly UTC timestamps for requested market opens."""
    start_day = datetime.fromtimestamp(start_ts, tz=timezone.utc).date()
    end_day = datetime.fromtimestamp(end_ts, tz=timezone.utc).date()
    ts_set: set[int] = set()

    cur = start_day
    while cur <= end_day:
        if not weekdays_only or cur.weekday() < 5:
            if "asia" in sessions:
                # 00:00 UTC (Tokyo 09:00 JST)
                dt = datetime(cur.year, cur.month, cur.day, 0, 0, tzinfo=timezone.utc)
                ts_set.add(int(dt.timestamp()))
            if "london" in sessions:
                # 08:00 London local time (07:00 UTC in BST, 08:00 UTC in GMT)
                dt_l = datetime(cur.year, cur.month, cur.day, 8, 0, tzinfo=LDN_TZ).astimezone(timezone.utc)
                ts_set.add(int(dt_l.timestamp()) // 3600 * 3600)
            if "ny" in sessions:
                # 09:30 NY local -> 13:00 UTC (EDT) / 14:00 UTC (EST)
                dt_n = datetime(cur.year, cur.month, cur.day, 9, 30, tzinfo=NY_TZ).astimezone(timezone.utc)
                ts_set.add(int(dt_n.timestamp()) // 3600 * 3600)
        cur += timedelta(days=1)

    return sorted(t for t in ts_set if start_ts <= t <= end_ts)


class FastIndexer:
    """Maps (symbol, ts) -> bar index via O(1) dict lookup for fast 5-year simulation."""

    def __init__(self, dataset: dict[str, dict[str, np.ndarray]]) -> None:
        self.dataset = dataset
        self.ts_to_idx: dict[str, dict[int, int]] = {}
        for sym, d in dataset.items():
            ts_arr = d["ts"]
            self.ts_to_idx[sym] = {int(t): i for i, t in enumerate(ts_arr)}
        self.rank_cache: dict[int, tuple[list[str], list[str]]] = {}

    def get_rank(self, ts: int) -> tuple[list[str], list[str]]:
        if ts not in self.rank_cache:
            b5, w5 = rank_at_timestamp(ts, self.dataset, top_n_universe=20, basket_size=5)
            self.rank_cache[ts] = ([s for s, _ in b5], [s for s, _ in w5])
        return self.rank_cache[ts]


def run_autotp_sim(
    label: str,
    indexer: FastIndexer,
    btc_ts: np.ndarray,
    open_ts_set: set[int],
    target_eq_pct: Optional[float] = 0.20,
    max_stacked_pairs: int = 1,
    risk_per_basket_pct: float = 0.50,  # 0.5% per basket -> 1.0% per Long+Short pair
    sl_pct: float = 7.0,
    tp_pct: Optional[float] = 14.0,
    entry_fee_bps: float = 2.0,
    maker_exit_fee_bps: float = 2.0,
    taker_sl_fee_bps: float = 6.0,
) -> dict[str, Any]:
    """
    Hourly event-driven simulation of entering Long Best-5 + Short Worst-5 at each market open,
    tracking the locked portfolio group until combined net PnL >= target_eq_pct (auto limit-close)
    or until all legs close via SL/TP.
    """
    sl_frac = sl_pct / 100.0
    tp_frac = (tp_pct / 100.0) if tp_pct is not None else None
    entry_fee_frac = entry_fee_bps / 10_000.0
    maker_exit_frac = maker_exit_fee_bps / 10_000.0
    taker_exit_frac = taker_sl_fee_bps / 10_000.0

    active_legs: list[OpenLeg] = []
    cycle_start_ts: Optional[int] = None
    pairs_in_cycle = 0
    cycles: list[CycleResult] = []
    total_pairs_opened = 0
    max_concurrent_legs = 0
    max_notional_eq_pct = 0.0

    # Track exact hourly mark-to-market equity curve for true MaxDD (including unrealized drawdown!)
    eq = 1.0
    peak_eq = 1.0
    max_mtm_dd = 0.0
    year_eq_start: dict[int, float] = {}
    year_eq_end: dict[int, float] = {}

    ds = indexer.dataset
    tmap = indexer.ts_to_idx

    for t_raw in btc_ts:
        t = int(t_raw)
        yr = datetime.fromtimestamp(t, tz=timezone.utc).year
        if yr < 2022:
            continue

        # 1. Open new Long + Short pair at scheduled market open if under stack cap
        if t in open_ts_set and pairs_in_cycle < max_stacked_pairs:
            b5, w5 = indexer.get_rank(t)
            if len(b5) == 5 and len(w5) == 5:
                risk_per_leg = risk_per_basket_pct / 5.0
                notional_per_leg = risk_per_leg / sl_frac  # in % of equity
                new_legs: list[OpenLeg] = []
                for direction, syms in (("long", b5), ("short", w5)):
                    sign = 1.0 if direction == "long" else -1.0
                    for sym in syms:
                        idx = tmap[sym].get(t)
                        if idx is None:
                            continue
                        op = float(ds[sym]["open"][idx])
                        if op <= 0:
                            continue
                        new_legs.append(
                            OpenLeg(
                                symbol=sym,
                                direction=direction,
                                entry_px=op,
                                sl_px=op * (1.0 - sign * sl_frac),
                                tp_px=(op * (1.0 + sign * tp_frac)) if tp_frac is not None else None,
                                risk_eq_pct=risk_per_leg,
                                notional_eq_pct=notional_per_leg,
                            )
                        )
                if len(new_legs) == 10:
                    if cycle_start_ts is None:
                        cycle_start_ts = t
                    active_legs.extend(new_legs)
                    pairs_in_cycle += 1
                    total_pairs_opened += 1

        if not active_legs:
            if yr not in year_eq_start:
                year_eq_start[yr] = eq
            year_eq_end[yr] = eq
            continue

        # 2. Process intra-hour SL / TP hits and compute end-of-hour unrealized PnL
        open_count = 0
        realized_sum = 0.0
        unrealized_sum = 0.0
        est_exit_fee_sum = 0.0
        open_notional_sum = 0.0

        for leg in active_legs:
            if leg.closed:
                realized_sum += leg.realized_eq_pct
                continue

            idx = tmap[leg.symbol].get(t)
            if idx is None:
                open_count += 1
                continue

            hi = float(ds[leg.symbol]["high"][idx])
            lo = float(ds[leg.symbol]["low"][idx])
            cl = float(ds[leg.symbol]["close"][idx])
            sign = 1.0 if leg.direction == "long" else -1.0

            # Conservative SL check first
            sl_hit = (lo <= leg.sl_px) if leg.direction == "long" else (hi >= leg.sl_px)
            if sl_hit:
                gross_ret = sign * (leg.sl_px - leg.entry_px) / leg.entry_px
                net_eq = leg.notional_eq_pct * (gross_ret - entry_fee_frac - taker_exit_frac)
                leg.closed = True
                leg.realized_eq_pct = net_eq
                realized_sum += net_eq
                continue

            # TP check
            if leg.tp_px is not None:
                tp_hit = (hi >= leg.tp_px) if leg.direction == "long" else (lo <= leg.tp_px)
                if tp_hit:
                    gross_ret = sign * (leg.tp_px - leg.entry_px) / leg.entry_px
                    net_eq = leg.notional_eq_pct * (gross_ret - entry_fee_frac - maker_exit_frac)
                    leg.closed = True
                    leg.realized_eq_pct = net_eq
                    realized_sum += net_eq
                    continue

            # Still open at bar close
            open_count += 1
            gross_u = sign * (cl - leg.entry_px) / leg.entry_px
            # Subtract already-paid entry fee from unrealized so net matches actual equity delta
            unrealized_sum += leg.notional_eq_pct * (gross_u - entry_fee_frac)
            est_exit_fee_sum += leg.notional_eq_pct * maker_exit_frac
            open_notional_sum += leg.notional_eq_pct

        if open_count > max_concurrent_legs:
            max_concurrent_legs = open_count
        if open_notional_sum > max_notional_eq_pct:
            max_notional_eq_pct = open_notional_sum

        combined_net_if_closed = realized_sum + unrealized_sum - est_exit_fee_sum

        # Update MTM equity for true drawdown measurement
        mtm_eq = eq * (1.0 + (realized_sum + unrealized_sum) / 100.0)
        if mtm_eq > peak_eq:
            peak_eq = mtm_eq
        dd_now = (peak_eq - mtm_eq) / peak_eq if peak_eq > 0 else 0.0
        if dd_now > max_mtm_dd:
            max_mtm_dd = dd_now

        if yr not in year_eq_start:
            year_eq_start[yr] = mtm_eq
        year_eq_end[yr] = mtm_eq

        # 3. Check if ALL legs closed via SL/TP OR Auto Limit-Close target triggered
        triggered = (
            target_eq_pct is not None
            and open_count > 0
            and combined_net_if_closed >= target_eq_pct
        )
        all_done = open_count == 0

        if triggered or all_done:
            final_pnl = combined_net_if_closed if triggered else realized_sum
            eq *= 1.0 + final_pnl / 100.0
            if eq > peak_eq:
                peak_eq = eq
            dd_post = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0.0
            if dd_post > max_mtm_dd:
                max_mtm_dd = dd_post
            year_eq_end[yr] = eq

            cycles.append(
                CycleResult(
                    start_ts=cycle_start_ts or t,
                    end_ts=t + 3600,
                    year=yr,
                    pairs_opened=pairs_in_cycle,
                    pnl_eq_pct=final_pnl,
                    hit_autotp=triggered,
                    hold_hours=((t + 3600) - (cycle_start_ts or t)) / 3600.0,
                )
            )
            active_legs = []
            cycle_start_ts = None
            pairs_in_cycle = 0

    # Summary stats
    rets = np.array([c.pnl_eq_pct / 100.0 for c in cycles], dtype=np.float64) if cycles else np.array([])
    gw = float(np.sum(rets[rets > 0])) if len(rets) else 0.0
    gl = float(np.sum(np.abs(rets[rets <= 0]))) if len(rets) else 0.0
    pf = (gw / gl) if gl > 1e-12 else 99.0
    win_pct = (float(np.mean(rets > 0)) * 100.0) if len(rets) else 0.0
    tp_hit_pct = (float(np.mean([c.hit_autotp for c in cycles])) * 100.0) if cycles else 0.0
    avg_hold = float(np.mean([c.hold_hours for c in cycles])) if cycles else 0.0
    span_yrs = 4.95
    cpy = len(cycles) / span_yrs if cycles else 0.0
    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (float(np.mean(rets)) / std * math.sqrt(cpy)) if std > 1e-12 else 0.0
    comp_pct = (eq - 1.0) * 100.0
    cagr = ((eq ** (1.0 / span_yrs)) - 1.0) * 100.0 if eq > 0 else -100.0
    dd_pct = max_mtm_dd * 100.0
    calmar = (cagr / dd_pct) if dd_pct > 0.1 else 0.0

    yr_rets = {}
    for y in (2022, 2023, 2024, 2025, 2026):
        s_eq = year_eq_start.get(y, 1.0)
        e_eq = year_eq_end.get(y, s_eq)
        yr_rets[y] = round((e_eq / s_eq - 1.0) * 100.0, 1) if s_eq > 0 else 0.0

    return {
        "label": label,
        "cycles": len(cycles),
        "pairs": total_pairs_opened,
        "comp": round(comp_pct, 1),
        "dd": round(dd_pct, 1),
        "sh": round(sharpe, 2),
        "cal": round(calmar, 2),
        "pf": round(pf, 2),
        "win": round(win_pct, 1),
        "tp_hit": round(tp_hit_pct, 1),
        "hold_h": round(avg_hold, 1),
        "max_notional_x": round(max_notional_eq_pct / 100.0, 2),
        "yr": yr_rets,
    }


def print_results(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 134}")
    print(title)
    print(f"{'=' * 134}")
    print(
        f"{'Variant':34s} | {'Cyc':>4s} {'Pairs':>5s} | {'5yr Comp':>8s} | {'MTM DD':>6s} | "
        f"{'Sharpe':>6s} | {'PF':>5s} | {'Win%':>5s} | {'TP%':>5s} | {'Hold':>5s} | {'MaxLev':>6s} | "
        f"{'2022':>6s} {'2023':>6s} {'2024':>6s} {'2025':>6s} {'2026':>6s}"
    )
    print("-" * 134)
    for r in rows:
        y = r["yr"]
        print(
            f"{r['label']:34s} | {r['cycles']:4d} {r['pairs']:5d} | {r['comp']:+7.1f}% | {r['dd']:5.1f}% | "
            f"{r['sh']:6.2f} | {r['pf']:5.2f} | {r['win']:4.1f}% | {r['tp_hit']:4.1f}% | "
            f"{r['hold_h']:4.1f}h | {r['max_notional_x']:5.2f}x | "
            f"{y[2022]:+5.1f}% {y[2023]:+5.1f}% {y[2024]:+5.1f}% {y[2025]:+5.1f}% {y[2026]:+5.1f}%"
        )


def main() -> None:
    dataset = load_5yr_cache()
    btc_ts = dataset["BTC/USDT:USDT"]["ts"]
    start_ts = int(btc_ts[0]) + 10 * 86400
    end_ts = int(btc_ts[-1]) - 2 * 86400
    indexer = FastIndexer(dataset)

    ts_3open_wd = set(generate_session_opens(start_ts, end_ts, ("asia", "london", "ny"), weekdays_only=True))
    ts_3open_7d = set(generate_session_opens(start_ts, end_ts, ("asia", "london", "ny"), weekdays_only=False))
    ts_ny_wd = set(generate_session_opens(start_ts, end_ts, ("ny",), weekdays_only=True))
    ts_ldn_wd = set(generate_session_opens(start_ts, end_ts, ("london",), weekdays_only=True))
    ts_asia_wd = set(generate_session_opens(start_ts, end_ts, ("asia",), weekdays_only=True))

    # Pre-warm rank cache for all scheduled open timestamps once!
    all_open_ts = sorted(ts_3open_7d)
    print(f"Pre-computing Top-20 Best-5 / Worst-5 rankings for {len(all_open_ts)} session opens...")
    for t in all_open_ts:
        indexer.get_rank(t)

    # 1) Core Question: 3 Market Opens/Day (Asia + London + NY), +0.2% Auto Limit-Close
    rows_1 = [
        run_autotp_sim("3 Opens WD | Stack=1 | 0.2% TP", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("3 Opens WD | Stack=2 | 0.2% TP", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=2, risk_per_basket_pct=0.50),
        run_autotp_sim("3 Opens WD | Stack=3 | 0.2% TP", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=3, risk_per_basket_pct=0.50),
        run_autotp_sim("3 Opens WD | Stack=5 | 0.2% TP", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=5, risk_per_basket_pct=0.50),
        run_autotp_sim("3 Opens 7d | Stack=1 | 0.2% TP", indexer, btc_ts, ts_3open_7d, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("3 Opens 7d | Stack=3 | 0.2% TP", indexer, btc_ts, ts_3open_7d, target_eq_pct=0.20, max_stacked_pairs=3, risk_per_basket_pct=0.50),
        run_autotp_sim("3 Opens WD | Stack=1 | 1%/bskt", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=1.00),
        run_autotp_sim("3 Opens WD | Stack=3 | 1%/bskt", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=3, risk_per_basket_pct=1.00),
    ]
    print_results("1) MULTI-SESSION (Asia + London + NY) — Locked +0.2% Auto Limit-Close (Top 20 / Pick 5, SL 7% / TP 14%)", rows_1)

    # 2) Which Session(s) Work Best? (Stack=1, 0.5% per basket = 1% per pair, +0.2% TP)
    rows_2 = [
        run_autotp_sim("Asia Only (00 UTC) | 0.2% TP", indexer, btc_ts, ts_asia_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("London Only (08 LDN) | 0.2% TP", indexer, btc_ts, ts_ldn_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("NY Only (09:30 NY) | 0.2% TP", indexer, btc_ts, ts_ny_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("All 3 Opens WD | 0.2% TP", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
    ]
    print_results("2) SINGLE SESSION vs ALL 3 OPENS (Stack=1, 0.5% risk/basket = 1%/pair, +0.2% Auto Limit-Close)", rows_2)

    # 3) Target % Sweep & Fee Stress Test (3 Opens WD, Stack=1, 0.5% per basket = 1%/pair)
    rows_3 = [
        run_autotp_sim("Target +0.10% eq (4bp maker)", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.10, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("Target +0.20% eq (4bp maker)", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("Target +0.30% eq (4bp maker)", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.30, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("Target +0.50% eq (4bp maker)", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.50, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("Target +1.00% eq (4bp maker)", indexer, btc_ts, ts_3open_wd, target_eq_pct=1.00, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("NO Auto-TP (SL 7% / TP 14%)", indexer, btc_ts, ts_3open_wd, target_eq_pct=None, max_stacked_pairs=1, risk_per_basket_pct=0.50),
        run_autotp_sim("Target +0.20% | NO leg TP", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50, tp_pct=None),
        run_autotp_sim("Target +0.20% | +6bp slip", indexer, btc_ts, ts_3open_wd, target_eq_pct=0.20, max_stacked_pairs=1, risk_per_basket_pct=0.50, entry_fee_bps=5.0, maker_exit_fee_bps=5.0, taker_sl_fee_bps=9.0),
    ]
    print_results("3) TARGET % SWEEP & REALISTIC FRICTION CHECK (3 Opens WD, Stack=1, 0.5%/basket = 1%/pair)", rows_3)


if __name__ == "__main__":
    main()
