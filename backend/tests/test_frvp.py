"""Unit tests for 90% Fixed Range Volume Profile (FRVP) and deviation/reclaim detection."""

from __future__ import annotations

from app.services.frvp import compute_frvp, detect_deviation_reclaim, select_frvp_timeframe


def _make_range_candles() -> list[list[float]]:
    """Build synthetic candles with heavy volume concentrated around 90,000–92,000."""
    candles = []
    base_ts = 1_700_000_000_000
    # Dense center around 91,000 (high volume)
    for i in range(40):
        px = 90_000 + (i % 10) * 200
        candles.append([base_ts + i * 900_000, px, px + 300, px - 200, px + 100, 1000.0])
    # Thin upper tail up to 96,000 (low volume)
    for i in range(40, 44):
        px = 93_500 + (i - 40) * 600
        candles.append([base_ts + i * 900_000, px, px + 400, px - 100, px + 50, 50.0])
    # Thin lower tail down to 86,000 (low volume)
    for i in range(44, 48):
        px = 88_500 - (i - 44) * 600
        candles.append([base_ts + i * 900_000, px, px + 100, px - 400, px - 50, 50.0])
    return candles


def test_frvp_90_percent_value_area_captures_at_least_90_pct():
    candles = _make_range_candles()
    res = compute_frvp(
        ohlcv=candles,
        feed="binance",
        start_ts=1_700_000_000,
        end_ts=1_700_043_200,
        current_price=91_000.0,
        recent_candles=candles[-8:],
        value_area_pct=0.90,
        num_bins=80,
    )
    assert res.val < res.poc < res.vah
    assert res.range_low <= res.val
    assert res.vah <= res.range_high
    va_vol = sum(b.volume for b in res.bins if b.in_value_area)
    assert va_vol / res.total_volume >= 0.90 - 1e-6
    assert sum(1 for b in res.bins if b.is_poc) == 1
    assert 89_500 <= res.poc <= 92_500


def test_detect_deviation_and_reclaim_states():
    vah, val, poc = 95_000.0, 88_000.0, 91_500.0

    # Deviation above VAH
    st, _ = detect_deviation_reclaim(96_000.0, vah, val, poc, [])
    assert st == "DEVIATION_ABOVE_VAH"

    # Deviation below VAL
    st, _ = detect_deviation_reclaim(87_000.0, vah, val, poc, [])
    assert st == "DEVIATION_BELOW_VAL"

    # Reclaim short: recent bar wicked above VAH, now back inside
    recent_short = [
        [1, 94_000, 95_800, 93_900, 94_500, 500],
        [2, 94_500, 94_700, 93_800, 94_100, 400],
    ]
    st, _ = detect_deviation_reclaim(94_100.0, vah, val, poc, recent_short)
    assert st == "RECLAIM_SHORT"

    # Reclaim long: recent bar wicked below VAL, now back inside
    recent_long = [
        [1, 88_500, 88_900, 87_200, 88_300, 500],
        [2, 88_300, 89_000, 88_200, 88_800, 400],
    ]
    st, _ = detect_deviation_reclaim(88_800.0, vah, val, poc, recent_long)
    assert st == "RECLAIM_LONG"

    # Plain inside range
    recent_inside = [[1, 91_000, 92_000, 90_500, 91_500, 300]]
    st, _ = detect_deviation_reclaim(91_500.0, vah, val, poc, recent_inside)
    assert st == "INSIDE_RANGE"


def test_select_frvp_timeframe_granularity():
    assert select_frvp_timeframe(0, 2 * 86400) == "5m"
    assert select_frvp_timeframe(0, 7 * 86400) == "15m"
    assert select_frvp_timeframe(0, 30 * 86400) == "1h"
    assert select_frvp_timeframe(0, 90 * 86400) == "4h"


import pytest
from pathlib import Path
from app.db import Database


@pytest.mark.asyncio
async def test_saved_frvp_ranges_persist_extend_right(tmp_path: Path):
    db = Database(tmp_path / "frvp_test.db")
    await db.connect()

    r1 = await db.create_frvp_range(
        name="Range Start -> Now",
        feed="binance",
        start_ts=1_700_000_000,
        end_ts=1_700_500_000,
        extend_right=True,
    )
    r2 = await db.create_frvp_range(
        name="Past Fixed Range",
        feed="blofin",
        start_ts=1_699_000_000,
        end_ts=1_699_500_000,
        extend_right=False,
    )
    assert r1["extend_right"] is True
    assert r2["extend_right"] is False

    listed = await db.list_frvp_ranges()
    by_name = {r["name"]: r for r in listed}
    assert by_name["Range Start -> Now"]["extend_right"] is True
    assert by_name["Past Fixed Range"]["extend_right"] is False
    await db.close()
