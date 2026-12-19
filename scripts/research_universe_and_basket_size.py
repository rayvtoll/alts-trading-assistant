#!/usr/bin/env python3
"""
Head-to-Head 5-Year Research (2022-2026):
Compares Top-20 / Pick-5 (current cockpit) vs Top-20 / Pick-10 vs Top-35 / Pick-5
vs Top-50 / Pick-5 vs Top-50 / Pick-10 across:
  A) 3F Directional + SL 7% / TP 21% + Trail 7% @ +1R (winning 5-yr strategy)
  B) 3F Directional + SL 7% / TP 14% (fixed 2R, current live cockpit settings)
  C) Weekday NY Open Both-Sides Hedged (Long Top-K + Short Flop-K, SL 7% / TP 14%)
Also stress-tests Top-50 with realistic extra slippage (+10 bps RT on lower-tier coins).
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from backtest_ny_open import generate_ny_open_timestamps, rank_at_timestamp
from research_deep_dive_5yr import (
    DetailedBasket,
    sig_3F_poc_eco_both,
    simulate_advanced_basket,
    stats,
)
from research_signals_5yr import build_4h_feature_table, load_5yr_cache


class ParamRankCache:
    """Caches point-in-time (best_k, worst_k) rankings for arbitrary (top_n, basket_size)."""

    def __init__(
        self,
        dataset: dict[str, dict[str, np.ndarray]],
        top_n: int,
        basket_size: int,
    ) -> None:
        self.dataset = dataset
        self.top_n = top_n
        self.basket_size = basket_size
        self._cache: dict[int, tuple[list[str], list[str]]] = {}

    def get(self, entry_ts: int) -> tuple[list[str], list[str]]:
        if entry_ts not in self._cache:
            bk, wk = rank_at_timestamp(
                entry_ts,
                self.dataset,
                top_n_universe=self.top_n,
                basket_size=self.basket_size,
            )
            self._cache[entry_ts] = ([s for s, _ in bk], [s for s, _ in wk])
        return self._cache[entry_ts]


def eval_3f_config(
    label: str,
    btc_4h: dict[str, Any],
    dataset: dict[str, dict[str, np.ndarray]],
    top_n: int,
    basket_size: int,
    max_open: int = 3,
    cooldown_h: int = 24,
    **exit_kwargs: Any,
) -> dict[str, Any]:
    rc = ParamRankCache(dataset, top_n=top_n, basket_size=basket_size)
    ts_a, years, wd = btc_4h["ts"], btc_4h["years"], btc_4h["is_workday"]
    open_exits: list[int] = []
    last_ts = 0
    outs: list[DetailedBasket] = []
    avg_legs_list: list[int] = []

    for k in range(305, len(ts_a) - 2):
        yr = int(years[k])
        if yr < 2022 or not wd[k]:
            continue
        now_ts = int(ts_a[k])
        open_exits = [e for e in open_exits if e > now_ts]
        if len(open_exits) >= max_open or (now_ts - last_ts) < cooldown_h * 3600:
            continue
        sig = sig_3F_poc_eco_both(btc_4h, k)
        if sig is None:
            continue
        bk, wk = rc.get(now_ts)
        syms = bk if sig == "long" else wk
        if len(syms) < min(basket_size, 5):
            continue
        out = simulate_advanced_basket(
            now_ts, yr, sig, syms, dataset, btc_4h, k, **exit_kwargs
        )
        if out:
            outs.append(out)
            avg_legs_list.append(len(syms))
            open_exits.append(out.exit_ts)
            last_ts = now_ts

    return {
        "label": label,
        "avg_legs": round(float(np.mean(avg_legs_list)), 1) if avg_legs_list else 0.0,
        "avg_tr": round(float(np.mean([o.net_pnl_eq_pct for o in outs])), 4) if outs else 0.0,
        "all": stats(outs),
        "is": stats([o for o in outs if o.year <= 2024]),
        "oos": stats([o for o in outs if o.year >= 2025]),
        "yr": {y: stats([o for o in outs if o.year == y]) for y in (2022, 2023, 2024, 2025, 2026)},
    }


def eval_hedged_ny_open(
    label: str,
    btc_4h: dict[str, Any],
    dataset: dict[str, dict[str, np.ndarray]],
    top_n: int,
    basket_size: int,
    sl_pct: float = 7.0,
    tp_pct: float = 14.0,
    round_trip_fee_bps: float = 8.0,
) -> dict[str, Any]:
    """Weekday NY open entering BOTH Long Top-K (0.5% risk) + Short Flop-K (0.5% risk) = 1.0% combined."""
    rc = ParamRankCache(dataset, top_n=top_n, basket_size=basket_size)
    btc_ts = dataset["BTC/USDT:USDT"]["ts"]
    from datetime import datetime, timezone
    start_dt = datetime.fromtimestamp(int(btc_ts[0]) + 10 * 86400, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(int(btc_ts[-1]) - 3 * 86400, tz=timezone.utc)
    ny_entries = generate_ny_open_timestamps(start_dt, end_dt)

    combined_outs: list[DetailedBasket] = []
    long_outs: list[DetailedBasket] = []
    short_outs: list[DetailedBasket] = []

    for item in ny_entries:
        entry_ts = int(item[1]) if isinstance(item, tuple) else int(item)
        yr = datetime.fromtimestamp(entry_ts, tz=timezone.utc).year
        if yr < 2022:
            continue
        bk, wk = rc.get(entry_ts)
        if len(bk) < min(basket_size, 5) or len(wk) < min(basket_size, 5):
            continue
        o_l = simulate_advanced_basket(
            entry_ts, yr, "long", bk, dataset, btc_4h, 0,
            sl_pct=sl_pct, tp_pct=tp_pct, risk_per_basket_pct=0.5,
            round_trip_fee_bps=round_trip_fee_bps,
        )
        o_s = simulate_advanced_basket(
            entry_ts, yr, "short", wk, dataset, btc_4h, 0,
            sl_pct=sl_pct, tp_pct=tp_pct, risk_per_basket_pct=0.5,
            round_trip_fee_bps=round_trip_fee_bps,
        )
        if o_l and o_s:
            long_outs.append(o_l)
            short_outs.append(o_s)
            combined_outs.append(
                DetailedBasket(
                    entry_ts=entry_ts,
                    exit_ts=max(o_l.exit_ts, o_s.exit_ts),
                    year=yr,
                    direction="long",
                    net_pnl_eq_pct=o_l.net_pnl_eq_pct + o_s.net_pnl_eq_pct,
                    avg_hold_hours=0.5 * (o_l.avg_hold_hours + o_s.avg_hold_hours),
                )
            )
    return {
        "label": label,
        "all": stats(combined_outs),
        "long": stats(long_outs),
        "short": stats(short_outs),
        "yr": {y: stats([o for o in combined_outs if o.year == y]) for y in (2022, 2023, 2024, 2025, 2026)},
    }


def print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 116}")
    print(title)
    print(f"{'=' * 116}")
    print(
        f"{'Config':28s} | {'N':>4s} | {'5yr Comp':>8s} | {'Avg/Tr':>7s} | {'MaxDD':>6s} | {'Sharpe':>6s} | "
        f"{'Calmar':>6s} | {'PF':>5s} | {'Win%':>5s} | {'22-24 IS':>8s} | {'25-26 OOS':>9s} | "
        f"{'Long':>7s} {'Short':>7s}"
    )
    print("-" * 126)
    for r in rows:
        a, is_s, oos_s = r["all"], r["is"], r["oos"]
        avg_tr = r.get("avg_tr", 0.0)
        print(
            f"{r['label']:28s} | {a['n']:4d} | {a['comp']:+7.1f}% | {avg_tr:+6.3f}% | {a['dd']:5.1f}% | "
            f"{a['sh']:6.2f} | {a['cal']:6.2f} | {a['pf']:5.2f} | {a['win']:4.1f}% | "
            f"{is_s['comp']:+7.1f}% | {oos_s['comp']:+8.1f}% | {a['l_comp']:+6.1f}% {a['s_comp']:+6.1f}%"
        )
    print("\nYear-by-Year Compounded Return:")
    print(f"{'Config':28s} | {'2022':>8s} | {'2023':>8s} | {'2024':>8s} | {'2025':>8s} | {'2026':>8s}")
    print("-" * 86)
    for r in rows:
        y = r["yr"]
        print(
            f"{r['label']:28s} | {y[2022]['comp']:+7.1f}% | {y[2023]['comp']:+7.1f}% | "
            f"{y[2024]['comp']:+7.1f}% | {y[2025]['comp']:+7.1f}% | {y[2026]['comp']:+7.1f}%"
        )


def main() -> None:
    dataset = load_5yr_cache()
    btc_4h = build_4h_feature_table(dataset)

    # Check how many non-BTC alts are active at mid-year in each year
    from datetime import datetime, timezone
    print("Active non-BTC altcoins in 5-year cache per year:")
    for yr in (2022, 2023, 2024, 2025, 2026):
        mid_ts = int(datetime(yr, 7, 1, tzinfo=timezone.utc).timestamp())
        cnt = sum(
            1 for s, d in dataset.items()
            if s != "BTC/USDT:USDT" and int(d["ts"][0]) <= mid_ts <= int(d["ts"][-1])
        )
        print(f"  {yr}: {cnt} active altcoins")

    configs = [
        ("Top 20 / Pick 5 (Current)", 20, 5, 8.0),
        ("Top 20 / Pick 10", 20, 10, 8.0),
        ("Top 35 / Pick 5", 35, 5, 8.0),
        ("Top 50 / Pick 5", 50, 5, 8.0),
        ("Top 50 / Pick 10 (Ideal 8bp)", 50, 10, 8.0),
        ("Top 50 / Pick 10 (+10bp slip)", 50, 10, 18.0),
    ]

    # A) Winning 3F + SL 7% / TP 21% + Trail 7% @ +1R
    rows_a = [
        eval_3f_config(
            lbl, btc_4h, dataset, top_n, k,
            sl_pct=7.0, tp_pct=21.0, trail_pct_after_1r=7.0, round_trip_fee_bps=fee,
        )
        for lbl, top_n, k, fee in configs
    ]
    print_table("A) 3F Directional — SL 7% / TP 21% + Trail 7% @ +1R (1% risk/basket)", rows_a)

    # B) Current Cockpit Fixed SL 7% / TP 14% on 3F
    rows_b = [
        eval_3f_config(
            lbl, btc_4h, dataset, top_n, k,
            sl_pct=7.0, tp_pct=14.0, round_trip_fee_bps=fee,
        )
        for lbl, top_n, k, fee in configs
    ]
    print_table("B) 3F Directional — Fixed SL 7% / TP 14% (1% risk/basket)", rows_b)

    # C) Weekday NY Open Hedged Both-Sides (Long Top-K + Short Flop-K, SL 7% / TP 14%)
    rows_c = [
        eval_hedged_ny_open(
            lbl, btc_4h, dataset, top_n, k,
            sl_pct=7.0, tp_pct=14.0, round_trip_fee_bps=fee,
        )
        for lbl, top_n, k, fee in configs
    ]
    print(f"\n{'=' * 108}")
    print("C) Weekday NY Open Hedged Pair (Long Top-K + Short Flop-K, 0.5% risk each = 1% total, SL 7% / TP 14%)")
    print(f"{'=' * 108}")
    print(
        f"{'Config':28s} | {'N':>4s} | {'5yr Comp':>8s} | {'MaxDD':>6s} | {'Sharpe':>6s} | "
        f"{'PF':>5s} | {'Win%':>5s} | {'2022':>7s} {'2023':>7s} {'2024':>7s} {'2025':>7s} {'2026':>7s}"
    )
    print("-" * 108)
    for r in rows_c:
        a, y = r["all"], r["yr"]
        print(
            f"{r['label']:28s} | {a['n']:4d} | {a['comp']:+7.1f}% | {a['dd']:5.1f}% | "
            f"{a['sh']:6.2f} | {a['pf']:5.2f} | {a['win']:4.1f}% | "
            f"{y[2022]['comp']:+6.1f}% {y[2023]['comp']:+6.1f}% {y[2024]['comp']:+6.1f}% "
            f"{y[2025]['comp']:+6.1f}% {y[2026]['comp']:+6.1f}%"
        )


if __name__ == "__main__":
    main()
