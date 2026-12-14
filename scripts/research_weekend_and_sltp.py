#!/usr/bin/env python3
"""
5-Year (2022-2026) Research Follow-up:
1. Weekdays Only (Mon-Fri) vs. All 7 Days (Including Weekends) — plus Weekend-Only check!
2. SL / TP / Trail / Trigger Robustness Matrix on 3F (D20+4H+POC+EcoBoth) and 4E (ShortOnly).

Checks In-Sample (2022-2024) vs. Out-of-Sample (2025-2026) stability and 5-year green count
to distinguish genuine structural improvements from curve-fitting.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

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


def run_eval_days(
    name: str,
    sig_fn: Callable[[dict[str, Any], int], Optional[Direction]],
    btc_4h: dict[str, Any],
    dataset: dict[str, dict[str, Any]],
    rank_cache: RankCache,
    day_mode: str = "weekdays",  # "weekdays" | "all_days" | "weekends_only"
    max_open: int = 3,
    cooldown_h: int = 24,
    **exit_kwargs,
) -> dict[str, Any]:
    ts_a, years, wd = btc_4h["ts"], btc_4h["years"], btc_4h["is_workday"]
    open_exits: list[int] = []
    last_ts = 0
    outs: list[DetailedBasket] = []

    for k in range(305, len(ts_a) - 2):
        yr = int(years[k])
        if yr < 2022:
            continue
        if day_mode == "weekdays" and not wd[k]:
            continue
        if day_mode == "weekends_only" and wd[k]:
            continue

        now_ts = int(ts_a[k])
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

    yr_stats = {y: stats([o for o in outs if o.year == y]) for y in (2022, 2023, 2024, 2025, 2026)}
    green_yrs = sum(1 for y in (2022, 2023, 2024, 2025, 2026) if yr_stats[y]["comp"] > 0)
    return {
        "name": name,
        "all": stats(outs),
        "is": stats([o for o in outs if o.year <= 2024]),
        "oos": stats([o for o in outs if o.year >= 2025]),
        "yr": yr_stats,
        "green": green_yrs,
    }


def print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 166}")
    print(title)
    print(f"{'=' * 166}")
    print(
        f"{'Variant':50s} | {'N':>4s} | {'PF':>4s} | {'5Yr%':>7s} | {'DD%':>5s} | {'Sh':>5s} | {'Cal':>5s} | "
        f"{'Grn':>3s} | {'IS(22-24)':>12s} | {'OOS(25-26)':>12s} | {'2022':>6s} {'2023':>6s} {'2024':>6s} {'2025':>6s} {'2026':>6s}"
    )
    print("-" * 166)
    for r in rows:
        a, is_s, oos_s, y = r["all"], r["is"], r["oos"], r["yr"]
        is_txt = f"{is_s['comp']:+5.1f}%(S{is_s['sh']:+.1f})"
        oos_txt = f"{oos_s['comp']:+5.1f}%(S{oos_s['sh']:+.1f})"
        print(
            f"{r['name']:50s} | {a['n']:4d} | {a['pf']:4.2f} | {a['comp']:+6.1f}% | {a['dd']:4.1f}% | "
            f"{a['sh']:+5.2f} | {a['cal']:+5.2f} | {r['green']}/5 | {is_txt:>12s} | {oos_txt:>12s} | "
            f"{y[2022]['comp']:+5.1f}% {y[2023]['comp']:+5.1f}% {y[2024]['comp']:+5.1f}% {y[2025]['comp']:+5.1f}% {y[2026]['comp']:+5.1f}%"
        )


def main() -> None:
    t0 = time.time()
    dataset = load_5yr_cache()
    btc_4h = build_4h_feature_table(dataset)
    rank_cache = RankCache(dataset)

    # =========================================================================
    # PART 1: Weekdays (Mon-Fri) vs. All 7 Days (Incl. Weekends) vs. Weekends-Only
    # =========================================================================
    wk_configs = [
        ("3F | Trail 7% after +1R", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=7.0)),
        ("3F | Trail 5% after +1R", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=5.0)),
        ("3F | Scale50@1R+BE / TP28", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=28.0, scale50_at_r=1.0)),
        ("3F | BE@1R / TP21 + 168h", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0, max_hold_hours=168)),
        ("4E ShortOnly | Trail 5% after +1R", sig_short_only_d20_4h_poc, dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=5.0)),
        ("4E ShortOnly | Scale50@1R+BE / TP28", sig_short_only_d20_4h_poc, dict(sl_pct=7.0, tp_pct=28.0, scale50_at_r=1.0)),
    ]
    part1_rows = []
    for base_name, fn, kw in wk_configs:
        for dmode, dlabel in (("weekdays", "Mon-Fri"), ("all_days", "All 7d "), ("weekends_only", "WkndOnly")):
            part1_rows.append(
                run_eval_days(f"{base_name} [{dlabel}]", fn, btc_4h, dataset, rank_cache, day_mode=dmode, **kw)
            )
    print_table("PART 1: WEEKDAYS (Mon-Fri) vs. ALL 7 DAYS (incl. Weekends) vs. WEEKENDS-ONLY (max_open=3, 24h CD, 1% risk)", part1_rows)

    # =========================================================================
    # PART 2: SL & Trail% Robustness Grid on 3F (Mon-Fri)
    # =========================================================================
    p2_rows = []
    # 2A: Trailing Stop Grid (varying SL% and Trail%)
    for sl in (4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0):
        for tr_ratio_lbl, tr_pct in (("Trail=SL", sl), ("Trail=0.7xSL", round(sl * 0.7, 1)), ("Trail=5%", 5.0)):
            if tr_ratio_lbl == "Trail=5%" and sl in (5.0, 7.0):
                continue  # avoid duplicate with 0.7xSL / SL
            p2_rows.append(
                run_eval_days(
                    f"3F | SL {sl:4.1f}% + {tr_ratio_lbl} ({tr_pct:.1f}%) @1R",
                    sig_3F_poc_eco_both,
                    btc_4h,
                    dataset,
                    rank_cache,
                    day_mode="weekdays",
                    sl_pct=sl,
                    tp_pct=None,
                    trail_pct_after_1r=tr_pct,
                )
            )
    p2_rows.sort(key=lambda r: (r["all"]["sh"], r["all"]["cal"]), reverse=True)
    print_table("PART 2A: SL% x TRAIL% ROBUSTNESS ON 3F (Mon-Fri, max_open=3, 1% risk/basket, sorted by Sharpe)", p2_rows)

    # 2B: Fixed SL x Fixed TP (and BE@1R / Scale50@1R) Grid on 3F (Mon-Fri)
    p2b_rows = []
    for sl in (4.0, 5.0, 7.0, 10.0, 12.0):
        for rr in (2.0, 3.0, 4.0):
            tp = sl * rr
            # Plain SL/TP
            p2b_rows.append(
                run_eval_days(
                    f"3F | Plain SL {sl:.0f}% / TP {tp:.0f}% ({rr:.0f}R)",
                    sig_3F_poc_eco_both, btc_4h, dataset, rank_cache,
                    day_mode="weekdays", sl_pct=sl, tp_pct=tp,
                )
            )
            # With BE@1R
            p2b_rows.append(
                run_eval_days(
                    f"3F | SL {sl:.0f}% + BE@1R / TP {tp:.0f}% ({rr:.0f}R)",
                    sig_3F_poc_eco_both, btc_4h, dataset, rank_cache,
                    day_mode="weekdays", sl_pct=sl, tp_pct=tp, move_be_at_r=1.0,
                )
            )
            # With Scale50@1R + BE
            p2b_rows.append(
                run_eval_days(
                    f"3F | SL {sl:.0f}% + Sc50@1R+BE / TP {tp:.0f}% ({rr:.0f}R)",
                    sig_3F_poc_eco_both, btc_4h, dataset, rank_cache,
                    day_mode="weekdays", sl_pct=sl, tp_pct=tp, scale50_at_r=1.0,
                )
            )
    p2b_rows.sort(key=lambda r: (r["all"]["sh"], r["all"]["cal"]), reverse=True)
    print_table("PART 2B: SL% x TP(R) x BE/SCALE50 TOP 18 ON 3F (Mon-Fri, max_open=3, 1% risk/basket)", p2b_rows[:18])

    # 2C: Different Trigger Thresholds for Trail / Scale (0.5R, 0.75R, 1.0R, 1.5R) on SL 7% & SL 10%
    # (Also test SL% x Trail% on 4E ShortOnly!)
    p2c_rows = []
    for sl in (5.0, 7.0, 8.0, 10.0, 12.0):
        for tr in (4.0, 5.0, 7.0, 10.0):
            if tr > sl * 1.1:
                continue
            p2c_rows.append(
                run_eval_days(
                    f"4E ShortOnly | SL {sl:4.1f}% + Trail {tr:4.1f}% @1R",
                    sig_short_only_d20_4h_poc, btc_4h, dataset, rank_cache,
                    day_mode="weekdays", sl_pct=sl, tp_pct=None, trail_pct_after_1r=tr,
                )
            )
    p2c_rows.sort(key=lambda r: (r["all"]["sh"], r["all"]["cal"]), reverse=True)
    print_table("PART 2C: SL% x TRAIL% ROBUSTNESS ON 4E SHORT-ONLY (Mon-Fri, max_open=3, 1% risk/basket)", p2c_rows[:12])

    print(f"\nCompleted research in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
