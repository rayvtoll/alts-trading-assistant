"""Unit tests for the 1-year NY Open Top-5 Long & Short backtest engine."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from backtest_ny_open import generate_ny_open_timestamps, simulate_leg  # noqa: E402


def test_ny_open_schedule_skips_weekends_and_handles_dst():
    # March 2026 DST switch in US is Sunday, March 8, 2026:
    # Friday March 6 (EST = UTC-5): 09:30 NY -> 10:00 NY = 15:00 UTC
    # Monday March 9 (EDT = UTC-4): 09:30 NY -> 10:00 NY = 14:00 UTC
    start = datetime(2026, 3, 6, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 3, 10, 0, 0, tzinfo=timezone.utc)
    sched = generate_ny_open_timestamps(start, end)

    dates = [d for d, _ in sched]
    assert dates == ["2026-03-06", "2026-03-09"]  # Sat/Sun skipped

    fri_utc = datetime.fromtimestamp(sched[0][1], tz=timezone.utc)
    mon_utc = datetime.fromtimestamp(sched[1][1], tz=timezone.utc)
    assert fri_utc.hour == 15  # EST
    assert mon_utc.hour == 14  # EDT


def _make_bars(opens, highs, lows, closes, start_ts=1_700_000_000):
    n = len(opens)
    return {
        "ts": np.array([start_ts + i * 3600 for i in range(n)], dtype=np.int64),
        "open": np.array(opens, dtype=np.float64),
        "high": np.array(highs, dtype=np.float64),
        "low": np.array(lows, dtype=np.float64),
        "close": np.array(closes, dtype=np.float64),
        "volume": np.ones(n, dtype=np.float64) * 1000.0,
    }


def test_simulate_leg_tp_and_conservative_sl_tie_break():
    start_ts = 1_700_000_000
    # Bar 0 opens at 100, bar 1 hits +14% TP cleanly
    data_tp = _make_bars(
        opens=[100.0, 105.0, 112.0],
        highs=[106.0, 115.0, 118.0],
        lows=[98.0, 104.0, 110.0],
        closes=[105.0, 113.0, 116.0],
        start_ts=start_ts,
    )
    leg = simulate_leg(
        "2026-01-01", start_ts, "long", "SOL/USDT:USDT", 75.0,
        data_tp, sl_pct=7.0, tp_pct=14.0, exit_mode="tp", hold_hours=None,
        round_trip_fee_bps=0.0, risk_per_leg_pct_equity=0.2,
    )
    assert leg is not None
    assert leg.exit_reason == "TP"
    assert abs(leg.gross_ret_pct - 14.0) < 1e-6
    assert abs(leg.r_multiple_net - 2.0) < 1e-6

    # Same-bar both SL and TP hit -> SL must win conservatively
    data_both = _make_bars(
        opens=[100.0], highs=[120.0], lows=[90.0], closes=[110.0], start_ts=start_ts
    )
    leg_both = simulate_leg(
        "2026-01-01", start_ts, "long", "SOL/USDT:USDT", 75.0,
        data_both, sl_pct=7.0, tp_pct=14.0, exit_mode="tp", hold_hours=None,
        round_trip_fee_bps=0.0, risk_per_leg_pct_equity=0.2,
    )
    assert leg_both is not None
    assert leg_both.exit_reason == "SL"
    assert abs(leg_both.gross_ret_pct + 7.0) < 1e-6


def test_simulate_leg_time_exit_mode_ignores_tp():
    start_ts = 1_700_000_000
    # Price spikes +20% on bar 1 (would hit 14% TP), then finishes +10% at hour 3
    data = _make_bars(
        opens=[100.0, 110.0, 112.0, 108.0],
        highs=[112.0, 122.0, 115.0, 111.0],
        lows=[98.0, 108.0, 107.0, 106.0],
        closes=[110.0, 112.0, 110.0, 109.0],
        start_ts=start_ts,
    )
    leg_time = simulate_leg(
        "2026-01-01", start_ts, "long", "SOL/USDT:USDT", 75.0,
        data, sl_pct=7.0, tp_pct=14.0, exit_mode="time", hold_hours=3,
        round_trip_fee_bps=0.0, risk_per_leg_pct_equity=0.2,
    )
    assert leg_time is not None
    assert leg_time.exit_reason == "TIME"
    assert leg_time.hold_hours == 3.0
    assert abs(leg_time.gross_ret_pct - 10.0) < 1e-6

    # Same data with tp_or_time -> exits at 14% TP on bar 1 before hour 3
    leg_both = simulate_leg(
        "2026-01-01", start_ts, "long", "SOL/USDT:USDT", 75.0,
        data, sl_pct=7.0, tp_pct=14.0, exit_mode="tp_or_time", hold_hours=3,
        round_trip_fee_bps=0.0, risk_per_leg_pct_equity=0.2,
    )
    assert leg_both is not None
    assert leg_both.exit_reason == "TP"
    assert leg_both.hold_hours == 2.0
