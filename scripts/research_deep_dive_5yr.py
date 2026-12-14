#!/usr/bin/env python3
"""
Round 4 Deep-Dive Research (2022-2026):
Tests why POC + Eco-Gated Macro crushed breakout-chasing, tests anti-chasing FRVP filters,
4H EMA21 pullback entries, cockpit-native Scale-50%+BE exits, trailing stops, and
checks In-Sample (2022-2024) vs Out-of-Sample (2025-2026) consistency + Long/Short attribution.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from research_signals_5yr import (
    Direction,
    RankCache,
    build_4h_feature_table,
    load_5yr_cache,
)


@dataclass
class DetailedBasket:
    entry_ts: int
    exit_ts: int
    year: int
    direction: Direction
    net_pnl_eq_pct: float
    avg_hold_hours: float


def simulate_advanced_basket(
    entry_ts: int,
    year: int,
    direction: Direction,
    symbols: list[str],
    dataset: dict[str, dict[str, np.ndarray]],
    btc_4h: dict[str, Any],
    k_4h: int,
    sl_pct: float = 7.0,
    tp_pct: Optional[float] = 21.0,
    max_hold_hours: Optional[int] = None,
    move_be_at_r: Optional[float] = None,
    scale50_at_r: Optional[float] = None,  # Scale out 50% at +1R & move SL to BE!
    trail_pct_after_1r: Optional[float] = None,  # e.g. 7.0% trailing stop once +1R hit
    exit_on_ema_flip: bool = False,
    risk_per_basket_pct: float = 1.0,
    round_trip_fee_bps: float = 8.0,
) -> Optional[DetailedBasket]:
    if not symbols:
        return None

    ema_flip_ts: Optional[int] = None
    if exit_on_ema_flip:
        ema8, ema21, ts4 = btc_4h["ema8"], btc_4h["ema21"], btc_4h["ts"]
        for m in range(k_4h + 1, len(ts4)):
            if (ema8[m] < ema21[m]) if direction == "long" else (ema8[m] > ema21[m]):
                ema_flip_ts = int(ts4[m])
                break

    risk_per_leg = risk_per_basket_pct / len(symbols)
    sl_frac = sl_pct / 100.0
    tp_frac = (tp_pct / 100.0) if tp_pct is not None else None
    fee_pct = round_trip_fee_bps / 100.0
    sign = 1.0 if direction == "long" else -1.0

    leg_pnls: list[float] = []
    leg_exits: list[int] = []

    for sym in symbols:
        d = dataset[sym]
        ts_arr = d["ts"]
        idx = int(np.searchsorted(ts_arr, entry_ts, side="left"))
        if idx >= len(ts_arr) or int(ts_arr[idx]) != entry_ts:
            continue
        entry_px = float(d["open"][idx])
        if entry_px <= 0:
            continue

        cur_sl = entry_px * (1.0 - sign * sl_frac)
        tp_px = (entry_px * (1.0 + sign * tp_frac)) if tp_frac is not None else None
        be_px = entry_px * (1.0 + sign * 0.001)  # +0.10% fee buffer

        be_trig = entry_px * (1.0 + sign * sl_frac * move_be_at_r) if move_be_at_r else None
        sc_trig = entry_px * (1.0 + sign * sl_frac * scale50_at_r) if scale50_at_r else None
        tr_trig = entry_px * (1.0 + sign * sl_frac) if trail_pct_after_1r else None

        be_done = False
        scaled = False
        trail_active = False
        best_px = entry_px
        rem_weight = 1.0
        realized_ret_weighted = 0.0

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

            # 2. Scale 50% at +scale50_at_r & move SL to BE
            if not scaled and sc_trig is not None:
                sc_hit = (hi >= sc_trig) if direction == "long" else (lo <= sc_trig)
                if sc_hit:
                    g_part = sign * (sc_trig - entry_px) / entry_px * 100.0 - fee_pct
                    realized_ret_weighted += 0.5 * g_part
                    rem_weight = 0.5
                    scaled = True
                    cur_sl = max(cur_sl, be_px) if direction == "long" else min(cur_sl, be_px)
                    be_done = True

            # 3. TP check for remaining position
            if tp_px is not None:
                tp_hit = (hi >= tp_px) if direction == "long" else (lo <= tp_px)
                if tp_hit:
                    exit_px = tp_px
                    ex_ts = bt + 3600
                    break

            # 4. Update Breakeven / Trailing Stop for NEXT bar
            if not be_done and be_trig is not None:
                if (hi >= be_trig) if direction == "long" else (lo <= be_trig):
                    cur_sl = max(cur_sl, be_px) if direction == "long" else min(cur_sl, be_px)
                    be_done = True

            if trail_pct_after_1r is not None:
                if direction == "long":
                    if hi > best_px:
                        best_px = hi
                    if not trail_active and hi >= tr_trig:
                        trail_active = True
                    if trail_active:
                        tr_sl = best_px * (1.0 - trail_pct_after_1r / 100.0)
                        cur_sl = max(cur_sl, be_px, tr_sl)
                else:
                    if lo < best_px:
                        best_px = lo
                    if not trail_active and lo <= tr_trig:
                        trail_active = True
                    if trail_active:
                        tr_sl = best_px * (1.0 + trail_pct_after_1r / 100.0)
                        cur_sl = min(cur_sl, be_px, tr_sl)

            # 5. Opposite 4H EMA flip exit
            if ema_flip_ts is not None and (bt + 3600) >= ema_flip_ts:
                exit_px = cl
                ex_ts = bt + 3600
                break

            # 6. Time cap exit
            if time_cut_ts is not None and (bt + 3600) >= time_cut_ts:
                exit_px = cl
                ex_ts = bt + 3600
                break

        rem_net = sign * (exit_px - entry_px) / entry_px * 100.0 - fee_pct
        total_net_ret = realized_ret_weighted + rem_weight * rem_net
        leg_pnls.append((total_net_ret / sl_pct) * risk_per_leg)
        leg_exits.append(ex_ts)

    if not leg_pnls:
        return None
    return DetailedBasket(
        entry_ts=entry_ts,
        exit_ts=max(leg_exits),
        year=year,
        direction=direction,
        net_pnl_eq_pct=sum(leg_pnls),
        avg_hold_hours=float(np.mean([(t - entry_ts) / 3600.0 for t in leg_exits])),
    )


def stats(outs: list[DetailedBasket]) -> dict[str, float]:
    if not outs:
        return {"n": 0, "ln": 0, "sn": 0, "comp": 0.0, "dd": 0.0, "sh": 0.0, "cal": 0.0, "pf": 0.0, "win": 0.0, "l_comp": 0.0, "s_comp": 0.0}
    eq = 1.0
    pk = 1.0
    mdd = 0.0
    rets = []
    gw = 0.0
    gl = 0.0
    w = 0
    l_eq = 1.0
    s_eq = 1.0
    for o in outs:
        r = o.net_pnl_eq_pct / 100.0
        rets.append(r)
        if o.direction == "long":
            l_eq *= 1.0 + r
        else:
            s_eq *= 1.0 + r
        if r > 0:
            w += 1
            gw += r
        else:
            gl += abs(r)
        eq *= 1.0 + r
        pk = max(pk, eq)
        mdd = max(mdd, (pk - eq) / pk)
    arr = np.asarray(rets)
    span_yrs = max(0.25, (outs[-1].entry_ts - outs[0].entry_ts) / (365.25 * 86400))
    tpy = len(outs) / span_yrs
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = (float(np.mean(arr)) / std * math.sqrt(tpy)) if std > 1e-12 else 0.0
    cagr = ((eq ** (1.0 / span_yrs)) - 1.0) * 100.0 if eq > 0 else -100.0
    dd_pct = mdd * 100.0
    cal = (cagr / dd_pct) if dd_pct > 0.1 else 0.0
    return {
        "n": len(outs),
        "ln": sum(1 for o in outs if o.direction == "long"),
        "sn": sum(1 for o in outs if o.direction == "short"),
        "comp": round((eq - 1.0) * 100.0, 1),
        "l_comp": round((l_eq - 1.0) * 100.0, 1),
        "s_comp": round((s_eq - 1.0) * 100.0, 1),
        "dd": round(dd_pct, 1),
        "sh": round(sh, 2),
        "cal": round(cal, 2),
        "pf": round(gw / gl, 2) if gl > 1e-12 else 99.0,
        "win": round(w / len(outs) * 100.0, 1),
    }


def run_eval(
    name: str,
    sig_fn: Callable[[dict[str, Any], int], Optional[Direction]],
    btc_4h: dict[str, Any],
    dataset: dict[str, dict[str, np.ndarray]],
    rank_cache: RankCache,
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
        if yr < 2022 or not wd[k]:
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

    return {
        "name": name,
        "all": stats(outs),
        "is": stats([o for o in outs if o.year <= 2024]),
        "oos": stats([o for o in outs if o.year >= 2025]),
        "yr": {y: stats([o for o in outs if o.year == y]) for y in (2022, 2023, 2024, 2025, 2026)},
    }


# =============================================================================
# Refined Candidate Signals (Anti-Chasing, Pullbacks, Macro + Eco + FRVP)
# =============================================================================

def sig_3F_poc_eco_both(b: dict, k: int) -> Optional[Direction]:
    """Winner from Round 3: D20 + 4H EMA8/21 + 7d POC + Both ETH/BTC & SOL/BTC > 7d EMA for longs."""
    if b["poc90"][k] <= 0:
        return None
    both_eco = (b["ethbtc"][k] > b["eb_ema7d"][k]) and (b["solbtc"][k] > b["sb_ema7d"][k])
    if b["close"][k] > b["ema_d20"][k] and b["ema8"][k] > b["ema21"][k] and b["close"][k] > b["poc90"][k] and both_eco:
        return "long"
    if b["close"][k] < b["ema_d20"][k] and b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["poc90"][k]:
        return "short"
    return None


def sig_3F_antichase(b: dict, k: int) -> Optional[Direction]:
    """3F + Anti-Chasing 90% FRVP Filter: don't chase longs already >90% VAH or shorts already <90% VAL!"""
    if b["poc90"][k] <= 0:
        return None
    c = b["close"][k]
    both_eco = (b["ethbtc"][k] > b["eb_ema7d"][k]) and (b["solbtc"][k] > b["sb_ema7d"][k])
    if (
        c > b["ema_d20"][k]
        and b["ema8"][k] > b["ema21"][k]
        and b["poc90"][k] < c <= b["vah90"][k]
        and both_eco
    ):
        return "long"
    if (
        c < b["ema_d20"][k]
        and b["ema8"][k] < b["ema21"][k]
        and b["val90"][k] <= c < b["poc90"][k]
    ):
        return "short"
    return None


def sig_3F_eco_short_filter(b: dict, k: int) -> Optional[Direction]:
    """3F + Eco Filter on BOTH sides: longs need Both Eco UP; shorts skip if Both Eco UP (altseason)."""
    if b["poc90"][k] <= 0:
        return None
    c = b["close"][k]
    eb_up = b["ethbtc"][k] > b["eb_ema7d"][k]
    sb_up = b["solbtc"][k] > b["sb_ema7d"][k]
    if c > b["ema_d20"][k] and b["ema8"][k] > b["ema21"][k] and c > b["poc90"][k] and (eb_up and sb_up):
        return "long"
    if c < b["ema_d20"][k] and b["ema8"][k] < b["ema21"][k] and c < b["poc90"][k] and not (eb_up and sb_up):
        return "short"
    return None


def sig_pullback_ema21_poc(b: dict, k: int) -> Optional[Direction]:
    """4H EMA21 Pullback + Bounce/Reject inside Macro Trend (never chases stretched candles)."""
    if b["poc90"][k] <= 0:
        return None
    c, o, hi, lo = b["close"][k], b["open"][k], b["high"][k], b["low"][k]
    e8, e21 = b["ema8"][k], b["ema21"][k]
    both_eco = (b["ethbtc"][k] > b["eb_ema7d"][k]) and (b["solbtc"][k] > b["sb_ema7d"][k])
    # Bull pullback: touched within 0.5% of 4H EMA21 over last 2 bars and closed bullish above EMA8
    if c > b["ema_d20"][k] and e8 > e21 and c > e8 and c > o and both_eco:
        touched_pb = min(b["low"][k - 1], lo) <= e21 * 1.006
        if touched_pb:
            return "long"
    # Bear rally rejection: touched within 0.5% of 4H EMA21 over last 2 bars and closed bearish below EMA8
    if c < b["ema_d20"][k] and e8 < e21 and c < e8 and c < o:
        touched_pb = max(b["high"][k - 1], hi) >= e21 * 0.994
        if touched_pb:
            return "short"
    return None


def sig_d20_d50_eco_poc(b: dict, k: int) -> Optional[Direction]:
    """Strict Macro D20/D50 + 4H EMA 8/21 + 7d POC + EcoBoth for Longs."""
    if b["poc90"][k] <= 0:
        return None
    c = b["close"][k]
    both_eco = (b["ethbtc"][k] > b["eb_ema7d"][k]) and (b["solbtc"][k] > b["sb_ema7d"][k])
    bull = c > b["ema_d20"][k] and b["ema_d20"][k] > b["ema_d50"][k]
    bear = c < b["ema_d20"][k] and b["ema_d20"][k] < b["ema_d50"][k]
    if bull and b["ema8"][k] > b["ema21"][k] and c > b["poc90"][k] and both_eco:
        return "long"
    if bear and b["ema8"][k] < b["ema21"][k] and c < b["poc90"][k]:
        return "short"
    return None


def sig_short_only_d20_4h_poc(b: dict, k: int) -> Optional[Direction]:
    """Short-Only: BTC < D20 EMA + 4H EMA 8<21 + BTC < 7d POC."""
    if b["poc90"][k] <= 0:
        return None
    if b["close"][k] < b["ema_d20"][k] and b["ema8"][k] < b["ema21"][k] and b["close"][k] < b["poc90"][k]:
        return "short"
    return None


def main() -> None:
    t0 = time.time()
    dataset = load_5yr_cache()
    btc_4h = build_4h_feature_table(dataset)
    rank_cache = RankCache(dataset)

    sigs = [
        ("3F. D20+4H+POC+EcoBoth", sig_3F_poc_eco_both),
        ("4A. 3F AntiChase (in 90%VA)", sig_3F_antichase),
        ("4B. 3F EcoBothSides", sig_3F_eco_short_filter),
        ("4C. 4H EMA21 Pullback+Eco", sig_pullback_ema21_poc),
        ("4D. D20/50+4H+POC+Eco", sig_d20_d50_eco_poc),
        ("4E. ShortOnly D20+4H+POC", sig_short_only_d20_4h_poc),
    ]

    exits = [
        ("SL7 + BE@1R / TP21", dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0)),
        ("SL7 + BE@1R / TP21 + 168h", dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0, max_hold_hours=168)),
        ("SL7 / TP21 + 168h Cap", dict(sl_pct=7.0, tp_pct=21.0, max_hold_hours=168)),
        ("SL7 + Scale50@1R+BE / TP28", dict(sl_pct=7.0, tp_pct=28.0, scale50_at_r=1.0)),
        ("SL7 + Trail7% after 1R", dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=7.0)),
        ("SL7 + Trail5% after 1R", dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=5.0)),
        ("SL7 + Scale50+BE+4HEMAFlip", dict(sl_pct=7.0, tp_pct=None, scale50_at_r=1.0, exit_on_ema_flip=True)),
        ("SL8 + BE@1R / TP24 + 168h", dict(sl_pct=8.0, tp_pct=24.0, move_be_at_r=1.0, max_hold_hours=168)),
    ]

    results = []
    for sname, sfn in sigs:
        for ename, ekw in exits:
            results.append(
                run_eval(f"{sname} | {ename}", sfn, btc_4h, dataset, rank_cache, max_open=3, cooldown_h=24, **ekw)
            )

    results.sort(key=lambda x: (x["all"]["sh"], x["all"]["cal"]), reverse=True)

    print(f"\n{'=' * 168}")
    print("ROUND 4 DEEP DIVE (max_open=3, 24h cooldown | Risk 1%/basket | Mon-Fri any 4H bar | 8bps RT | Sorted by 5-Yr Sharpe)")
    print(f"{'=' * 168}")
    print(
        f"{'Strategy':54s} | {'N(L/S)':>10s} | {'PF':>4s} | {'5Yr%':>7s} | {'DD%':>5s} | {'Sh':>5s} | {'Cal':>5s} | "
        f"{'IS(22-24)':>9s} {'OOS(25-26)':>10s} | {'2022':>6s} {'2023':>6s} {'2024':>6s} {'2025':>6s} {'2026':>6s} | {'L% / S%':>13s}"
    )
    print("-" * 168)
    for r in results[:24]:
        a, is_s, oos_s, y = r["all"], r["is"], r["oos"], r["yr"]
        nls = f"{a['n']}({a['ln']}/{a['sn']})"
        ls_str = f"{a['l_comp']:+5.0f}%/{a['s_comp']:+5.0f}%"
        print(
            f"{r['name']:54s} | {nls:>10s} | {a['pf']:4.2f} | {a['comp']:+6.1f}% | {a['dd']:4.1f}% | "
            f"{a['sh']:+5.2f} | {a['cal']:+5.2f} | {is_s['comp']:+5.1f}%(S{is_s['sh']:+.1f}) {oos_s['comp']:+5.1f}%(S{oos_s['sh']:+.1f}) | "
            f"{y[2022]['comp']:+5.1f}% {y[2023]['comp']:+5.1f}% {y[2024]['comp']:+5.1f}% {y[2025]['comp']:+5.1f}% {y[2026]['comp']:+5.1f}% | {ls_str:>13s}"
        )

    # Also check clean max_open=1 on the top 6 strategies!
    print(f"\n{'=' * 168}")
    print("SINGLE-BASKET CHECK (max_open=1 | ZERO OVERLAP | Risk 1%/basket | Mon-Fri any 4H bar | 8bps RT)")
    print(f"{'=' * 168}")
    top_combos = [
        ("3F. D20+4H+POC+EcoBoth", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0)),
        ("3F. D20+4H+POC+EcoBoth", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0, max_hold_hours=168)),
        ("3F. D20+4H+POC+EcoBoth", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=None, trail_pct_after_1r=7.0)),
        ("3F. D20+4H+POC+EcoBoth", sig_3F_poc_eco_both, dict(sl_pct=7.0, tp_pct=28.0, scale50_at_r=1.0)),
        ("4A. 3F AntiChase", sig_3F_antichase, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0)),
        ("4B. 3F EcoBothSides", sig_3F_eco_short_filter, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0)),
        ("4C. 4H EMA21 Pullback", sig_pullback_ema21_poc, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0)),
        ("4E. ShortOnly D20+4H+POC", sig_short_only_d20_4h_poc, dict(sl_pct=7.0, tp_pct=21.0, move_be_at_r=1.0)),
    ]
    for sname, sfn, ekw in top_combos:
        ename = f"SL{ekw['sl_pct']:.0f}/TP{ekw.get('tp_pct') or 'Trail'}" + ("+168h" if ekw.get("max_hold_hours") else "") + ("+Sc50" if ekw.get("scale50_at_r") else "")
        r = run_eval(f"{sname} | {ename}", sfn, btc_4h, dataset, rank_cache, max_open=1, cooldown_h=12, **ekw)
        a, is_s, oos_s, y = r["all"], r["is"], r["oos"], r["yr"]
        nls = f"{a['n']}({a['ln']}/{a['sn']})"
        ls_str = f"{a['l_comp']:+5.0f}%/{a['s_comp']:+5.0f}%"
        print(
            f"{r['name']:54s} | {nls:>10s} | {a['pf']:4.2f} | {a['comp']:+6.1f}% | {a['dd']:4.1f}% | "
            f"{a['sh']:+5.2f} | {a['cal']:+5.2f} | {is_s['comp']:+5.1f}%(S{is_s['sh']:+.1f}) {oos_s['comp']:+5.1f}%(S{oos_s['sh']:+.1f}) | "
            f"{y[2022]['comp']:+5.1f}% {y[2023]['comp']:+5.1f}% {y[2024]['comp']:+5.1f}% {y[2025]['comp']:+5.1f}% {y[2026]['comp']:+5.1f}% | {ls_str:>13s}"
        )

    print(f"\nDeep-dive runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
