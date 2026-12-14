#!/usr/bin/env python3
"""
5-Year (2022-2026) Day-of-Week Analysis (Mon through Fri) on 3F and 4E Strategies.

Computes BOTH:
  1. Attribution by entry weekday inside the full Mon-Fri strategy (max_open=3, 24h cooldown)
  2. Unconstrained per-weekday test (only entering on that single weekday, max_open=3,
     zero cross-day slot blocking) + IS (2022-2024) vs OOS (2025-2026) stability check.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from research_deep_dive_5yr import (
    DetailedBasket,
    sig_3F_poc_eco_both,
    sig_short_only_d20_4h_poc,
    simulate_advanced_basket,
    stats,
)
from research_signals_5yr import Direction, RankCache, build_4h_feature_table, load_5yr_cache

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def run_and_collect(
    sig_fn: Callable[[dict[str, Any], int], Optional[Direction]],
    btc_4h: dict[str, Any],
    dataset: dict[str, dict[str, Any]],
    rank_cache: RankCache,
    allowed_weekdays: set[int],
    max_open: int = 3,
    cooldown_h: int = 24,
    **exit_kwargs,
) -> list[DetailedBasket]:
    ts_a, years = btc_4h["ts"], btc_4h["years"]
    open_exits: list[int] = []
    last_ts = 0
    outs: list[DetailedBasket] = []

    for k in range(305, len(ts_a) - 2):
        yr = int(years[k])
        if yr < 2022:
            continue
        now_ts = int(ts_a[k])
        dow = datetime.fromtimestamp(now_ts, tz=timezone.utc).weekday()
        if dow not in allowed_weekdays:
            continue

        open_exits = [e for e in open_exits if e > now_ts]
        if len(open_exits) >= max_open or (now_ts - last_ts) < cooldown_h * 3600:
            continue

        sig = sig_fn(btc_4h, k)
        if sig is None:
            continue
        b5, w5 = rank_cache.get(now_ts)
        syms = b5 if sig == "long" else w5
        if len(syms) < 5:
            continue

        out = simulate_advanced_basket(
            now_ts, yr, sig, syms, dataset, btc_4h, k, **exit_kwargs
        )
        if out:
            outs.append(out)
            open_exits.append(out.exit_ts)
            last_ts = now_ts

    return outs


def summarize_dow_bucket(outs: list[DetailedBasket]) -> dict[str, Any]:
    s = stats(outs)
    is_s = stats([o for o in outs if o.year <= 2024])
    oos_s = stats([o for o in outs if o.year >= 2025])
    avg_pnl = float(np.mean([o.net_pnl_eq_pct for o in outs])) if outs else 0.0
    green_yrs = sum(
        1 for yr in (2022, 2023, 2024, 2025, 2026)
        if stats([o for o in outs if o.year == yr])["comp"] > 0
    )
    return {
        **s,
        "avg_pnl": round(avg_pnl, 3),
        "is_comp": is_s["comp"],
        "is_sh": is_s["sh"],
        "oos_comp": oos_s["comp"],
        "oos_sh": oos_s["sh"],
        "green": green_yrs,
    }


def print_dow_table(title: str, rows: list[tuple[str, dict[str, Any]]]) -> None:
    print(f"\n{'=' * 136}")
    print(title)
    print(f"{'=' * 136}")
    print(
        f"{'Day (UTC)':11s} | {'N(L/S)':>10s} | {'Win%':>5s} | {'AvgPnL':>7s} | {'PF':>4s} | "
        f"{'5Yr%':>7s} | {'DD%':>5s} | {'Sh':>5s} | {'Grn':>3s} | {'IS 22-24':>13s} | {'OOS 25-26':>13s}"
    )
    print("-" * 136)
    for label, d in rows:
        nls = f"{d['n']}({d['ln']}/{d['sn']})"
        is_txt = f"{d['is_comp']:+5.1f}%(S{d['is_sh']:+.1f})"
        oos_txt = f"{d['oos_comp']:+5.1f}%(S{d['oos_sh']:+.1f})"
        print(
            f"{label:11s} | {nls:>10s} | {d['win']:4.1f}% | {d['avg_pnl']:+6.3f}% | {d['pf']:4.2f} | "
            f"{d['comp']:+6.1f}% | {d['dd']:4.1f}% | {d['sh']:+5.2f} | {d['green']}/5 | {is_txt:>13s} | {oos_txt:>13s}"
        )


def main() -> None:
    t0 = time.time()
    dataset = load_5yr_cache()
    btc_4h = build_4h_feature_table(dataset)
    rank_cache = RankCache(dataset)

    strategies = [
        ("3F | SL 7% + Trail 7% @ +1R", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=7.0)),
        ("3F | SL 7% + BE@1R / TP 14%", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=14.0, move_be_at_r=1.0)),
        ("4E ShortOnly | SL 7% + Trail 5% @ +1R", sig_short_only_d20_4h_poc, dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=5.0)),
    ]

    for sname, fn, kw in strategies:
        # 1) Attribution inside actual Mon-Fri run
        full_outs = run_and_collect(fn, btc_4h, dataset, rank_cache, {0, 1, 2, 3, 4}, **kw)
        attr_rows = []
        for dow, dname in enumerate(DAY_NAMES):
            sub = [o for o in full_outs if datetime.fromtimestamp(o.entry_ts, tz=timezone.utc).weekday() == dow]
            attr_rows.append((dname, summarize_dow_bucket(sub)))
        attr_rows.append(("ALL Mon-Fri", summarize_dow_bucket(full_outs)))
        print_dow_table(f"A. ACTUAL STRATEGY ATTRIBUTION BY ENTRY DAY — {sname}", attr_rows)

        # 2) Isolated Single-Day Test (zero cross-day slot blocking!)
        iso_rows = []
        for dow, dname in enumerate(DAY_NAMES):
            sub = run_and_collect(fn, btc_4h, dataset, rank_cache, {dow}, max_open=3, cooldown_h=24, **kw)
            iso_rows.append((dname, summarize_dow_bucket(sub)))
        print_dow_table(f"B. ISOLATED SINGLE-DAY TEST (No Cross-Day Slot Blocking) — {sname}", iso_rows)

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
