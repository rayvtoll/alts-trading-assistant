"""90% Fixed Range Volume Profile (FRVP) calculator + deviation/reclaim detector."""

from __future__ import annotations

import numpy as np

from app.models import BtcFeed, FrvpBin, FrvpResult


def select_frvp_timeframe(start_ts: int, end_ts: int) -> str:
    """Choose granular candle timeframe based on range span for high FRVP accuracy."""
    span_hours = max(1.0, (end_ts - start_ts) / 3600.0)
    if span_hours <= 72:  # <= 3 days
        return "5m"
    if span_hours <= 24 * 14:  # <= 14 days
        return "15m"
    if span_hours <= 24 * 45:  # <= 45 days
        return "1h"
    return "4h"


def compute_frvp(
    ohlcv: list[list[float]],
    feed: BtcFeed,
    start_ts: int,
    end_ts: int,
    current_price: float,
    recent_candles: list[list[float]],
    value_area_pct: float = 0.90,
    num_bins: int = 100,
    timeframe_used: str = "15m",
) -> FrvpResult:
    """
    Compute Fixed Range Volume Profile (default 90% Value Area) from OHLCV candles.

    Each candle's volume is distributed uniformly across bins overlapping [low, high],
    split into estimated buy/sell volume using close position within the candle range.
    """
    if not ohlcv:
        raise ValueError("Cannot compute FRVP on empty candle dataset.")

    arr = np.asarray(ohlcv, dtype=np.float64)
    opens = arr[:, 1]
    highs = arr[:, 2]
    lows = arr[:, 3]
    closes = arr[:, 4]
    vols = np.maximum(arr[:, 5], 0.0)

    range_low = float(np.min(lows))
    range_high = float(np.max(highs))
    if range_high <= range_low:
        range_high = range_low * 1.001 + 1e-6

    edges = np.linspace(range_low, range_high, num_bins + 1)
    bin_lows = edges[:-1]
    bin_highs = edges[1:]
    bin_mids = (bin_lows + bin_highs) * 0.5
    bin_width = (range_high - range_low) / num_bins

    total_bins = np.zeros(num_bins, dtype=np.float64)
    buy_bins = np.zeros(num_bins, dtype=np.float64)
    sell_bins = np.zeros(num_bins, dtype=np.float64)

    for o, h, l, c, v in zip(opens, highs, lows, closes, vols):
        if v <= 0:
            continue
        i_low = int(np.clip(np.floor((l - range_low) / bin_width), 0, num_bins - 1))
        i_high = int(np.clip(np.floor((h - range_low) / bin_width), 0, num_bins - 1))

        # Estimate buy/sell split from candle close location
        span = h - l
        if span > 1e-12:
            buy_ratio = float(np.clip((c - l) / span, 0.1, 0.9))
        else:
            buy_ratio = 0.6 if c >= o else 0.4

        count = i_high - i_low + 1
        vol_per_bin = v / count
        total_bins[i_low : i_high + 1] += vol_per_bin
        buy_bins[i_low : i_high + 1] += vol_per_bin * buy_ratio
        sell_bins[i_low : i_high + 1] += vol_per_bin * (1.0 - buy_ratio)

    total_volume = float(np.sum(total_bins))
    if total_volume <= 0:
        raise ValueError("Total volume in selected FRVP range is zero.")

    poc_idx = int(np.argmax(total_bins))
    poc_price = float(bin_mids[poc_idx])

    # Expand Value Area outward from POC until >= value_area_pct * total_volume
    target_vol = total_volume * value_area_pct
    va_low_idx = poc_idx
    va_high_idx = poc_idx
    cum_vol = float(total_bins[poc_idx])

    while cum_vol < target_vol and (va_low_idx > 0 or va_high_idx < num_bins - 1):
        # Standard TradingView/Market Profile 2-row comparison expansion
        up_end = min(num_bins - 1, va_high_idx + 2)
        dn_start = max(0, va_low_idx - 2)

        up_vol = float(np.sum(total_bins[va_high_idx + 1 : up_end + 1])) if va_high_idx < num_bins - 1 else -1.0
        dn_vol = float(np.sum(total_bins[dn_start:va_low_idx])) if va_low_idx > 0 else -1.0

        if up_vol >= dn_vol and va_high_idx < num_bins - 1:
            va_high_idx = up_end
            cum_vol += up_vol
        elif va_low_idx > 0:
            va_low_idx = dn_start
            cum_vol += dn_vol
        else:
            break

    vah = float(bin_highs[va_high_idx])
    val = float(bin_lows[va_low_idx])

    # Detect deviation or reclaim status
    status, status_detail = detect_deviation_reclaim(
        current_price=current_price,
        vah=vah,
        val=val,
        poc=poc_price,
        recent_candles=recent_candles,
    )

    bins = [
        FrvpBin(
            price_low=round(float(bin_lows[i]), 2),
            price_high=round(float(bin_highs[i]), 2),
            price_mid=round(float(bin_mids[i]), 2),
            volume=round(float(total_bins[i]), 4),
            buy_volume=round(float(buy_bins[i]), 4),
            sell_volume=round(float(sell_bins[i]), 4),
            in_value_area=(va_low_idx <= i <= va_high_idx),
            is_poc=(i == poc_idx),
        )
        for i in range(num_bins)
    ]

    return FrvpResult(
        feed=feed,
        start_ts=start_ts,
        end_ts=end_ts,
        value_area_pct=value_area_pct,
        total_volume=round(total_volume, 4),
        poc=round(poc_price, 2),
        vah=round(vah, 2),
        val=round(val, 2),
        range_high=round(range_high, 2),
        range_low=round(range_low, 2),
        current_price=round(current_price, 2),
        status=status,
        status_detail=status_detail,
        candle_timeframe_used=timeframe_used,
        candle_count=len(ohlcv),
        bins=bins,
    )


def detect_deviation_reclaim(
    current_price: float,
    vah: float,
    val: float,
    poc: float,
    recent_candles: list[list[float]],
    lookback_bars: int = 8,
) -> tuple[str, str]:
    """Classify BTC position relative to 90% FRVP VAH/VAL, spotting recent deviations & reclaims."""
    if current_price > vah:
        pct = (current_price - vah) / vah * 100.0
        return (
            "DEVIATION_ABOVE_VAH",
            f"BTC trading +{pct:.2f}% above VAH (${vah:,.1f}) — watch for reclaim back below VAH to short.",
        )

    if current_price < val:
        pct = (val - current_price) / val * 100.0
        return (
            "DEVIATION_BELOW_VAL",
            f"BTC trading -{pct:.2f}% below VAL (${val:,.1f}) — watch for reclaim back above VAL to long.",
        )

    # Price is currently inside [VAL, VAH]. Check recent candles for a deviation + reclaim!
    window = recent_candles[-lookback_bars:] if recent_candles else []
    deviated_above = any(float(c[2]) > vah * 1.0005 for c in window)
    deviated_below = any(float(c[3]) < val * 0.9995 for c in window)

    # If both happened (whipsaw), prioritize whichever extreme occurred more recently
    if deviated_above and deviated_below:
        last_above = max(i for i, c in enumerate(window) if float(c[2]) > vah * 1.0005)
        last_below = max(i for i, c in enumerate(window) if float(c[3]) < val * 0.9995)
        if last_above > last_below:
            deviated_below = False
        else:
            deviated_above = False

    if deviated_above:
        return (
            "RECLAIM_SHORT",
            f"BTC deviated above VAH (${vah:,.1f}) and reclaimed back inside range — short trigger zone (POC ${poc:,.1f}).",
        )

    if deviated_below:
        return (
            "RECLAIM_LONG",
            f"BTC deviated below VAL (${val:,.1f}) and reclaimed back inside range — long trigger zone (POC ${poc:,.1f}).",
        )

    dist_poc = (current_price - poc) / poc * 100.0
    side_str = "above" if dist_poc >= 0 else "below"
    return (
        "INSIDE_RANGE",
        f"BTC inside 90% VA (${val:,.1f} – ${vah:,.1f}), {abs(dist_poc):.2f}% {side_str} POC (${poc:,.1f}).",
    )
