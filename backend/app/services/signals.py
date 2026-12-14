"""Live 3F Signal Service (Daily 20 EMA + 4H 8/21 EMA + 7d FRVP POC + ETH/SOL Ecosystem Gate)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.exchange.blofin import BloFinAdapter
from app.models import BtcFeed, Signal3FStatus, SignalGateItem
from app.services.frvp import compute_frvp
from app.services.scanner import MarketScanner

logger = logging.getLogger(__name__)


def compute_ema(values: np.ndarray, period: int) -> float:
    if len(values) == 0:
        return 0.0
    alpha = 2.0 / (period + 1.0)
    ema = float(values[0])
    for v in values[1:]:
        ema = alpha * float(v) + (1.0 - alpha) * ema
    return ema


def evaluate_3f_signal(
    feed: BtcFeed,
    btc_4h_closes: np.ndarray,
    btc_7d_poc: float,
    eth_btc_above_7d: bool,
    sol_btc_above_7d: bool,
    now_utc: Optional[datetime] = None,
) -> Signal3FStatus:
    """
    Pure, deterministic evaluator for the 5-year validated 3F directional strategy:
      - LONG Best-5: BTC > Daily 20 EMA (120x4H), 4H EMA 8 > 21, BTC > 7d POC,
                     AND BOTH ETH/BTC and SOL/BTC > 7d EMA.
      - SHORT Worst-5: BTC < Daily 20 EMA, 4H EMA 8 < 21, BTC < 7d POC.
      - Mon-Fri working days only for actionable status.
    """
    if len(btc_4h_closes) < 30:
        raise ValueError("Need at least 30 closed 4H BTC candles to compute 3F signal.")

    dt = now_utc or datetime.now(timezone.utc)
    is_workday = dt.weekday() < 5

    btc_px = float(btc_4h_closes[-1])
    ema8 = compute_ema(btc_4h_closes, 8)
    ema21 = compute_ema(btc_4h_closes, 21)
    ema_d20 = compute_ema(btc_4h_closes, 120)  # 20 daily bars = 120 4H bars

    d20_bull = btc_px > ema_d20
    ema4h_bull = ema8 > ema21
    poc_bull = btc_px > btc_7d_poc
    both_eco_bull = eth_btc_above_7d and sol_btc_above_7d

    long_ready = d20_bull and ema4h_bull and poc_bull and both_eco_bull
    short_ready = (not d20_bull) and (not ema4h_bull) and (not poc_bull)

    if long_ready:
        signal = "LONG"
    elif short_ready:
        signal = "SHORT"
    else:
        signal = "FLAT"

    actionable = (signal != "FLAT") and is_workday

    d20_diff = ((btc_px - ema_d20) / ema_d20 * 100.0) if ema_d20 > 0 else 0.0
    ema_diff = ((ema8 - ema21) / ema21 * 100.0) if ema21 > 0 else 0.0
    poc_diff = ((btc_px - btc_7d_poc) / btc_7d_poc * 100.0) if btc_7d_poc > 0 else 0.0

    eco_val = (
        "BOTH > 7d EMA"
        if both_eco_bull
        else ("ETH only" if eth_btc_above_7d else ("SOL only" if sol_btc_above_7d else "BOTH < 7d EMA"))
    )

    gates = [
        SignalGateItem(
            label="Daily 20 EMA",
            passed=d20_bull if signal != "SHORT" else (not d20_bull),
            value=f"${ema_d20:,.0f} ({d20_diff:+.1f}%)",
            detail="BTC above D20 (Bull Macro)" if d20_bull else "BTC below D20 (Bear Macro)",
        ),
        SignalGateItem(
            label="4H 8/21 EMA",
            passed=ema4h_bull if signal != "SHORT" else (not ema4h_bull),
            value=f"{'8 > 21' if ema4h_bull else '8 < 21'} ({ema_diff:+.2f}%)",
            detail=f"EMA8 ${ema8:,.0f} vs EMA21 ${ema21:,.0f}",
        ),
        SignalGateItem(
            label="7d FRVP POC",
            passed=poc_bull if signal != "SHORT" else (not poc_bull),
            value=f"${btc_7d_poc:,.0f} ({poc_diff:+.1f}%)",
            detail="BTC above 7d POC" if poc_bull else "BTC below 7d POC",
        ),
        SignalGateItem(
            label="Eco Gate (Longs)",
            passed=both_eco_bull,
            value=eco_val,
            detail="Requires BOTH ETH/BTC & SOL/BTC > 7d EMA for Longs (not required for Shorts)",
        ),
        SignalGateItem(
            label="Working Day",
            passed=is_workday,
            value=dt.strftime("%a UTC"),
            detail="Mon–Fri active trading window" if is_workday else "Weekend — hold off new entries",
        ),
    ]

    if signal == "LONG":
        summary = (
            "All 4 bullish gates aligned (BTC > D20, 4H 8>21, BTC > 7d POC, ETH/BTC & SOL/BTC > 7d EMA) — Long Best-5."
            if is_workday
            else "Bullish 3F alignment detected, but weekend filter is active (wait for Monday)."
        )
    elif signal == "SHORT":
        summary = (
            "All 3 bearish gates aligned (BTC < D20, 4H 8<21, BTC < 7d POC) — Short Worst-5."
            if is_workday
            else "Bearish 3F alignment detected, but weekend filter is active (wait for Monday)."
        )
    else:
        if d20_bull and ema4h_bull and poc_bull and not both_eco_bull:
            summary = f"BTC bullish, but Eco Gate blocked Longs ({eco_val}) — avoiding BTC-dominance squeeze."
        else:
            summary = "Mixed / ranging regime across Daily 20 EMA, 4H 8/21 EMA, and 7d POC — stay flat."

    return Signal3FStatus(
        feed=feed,
        signal=signal,  # type: ignore[arg-type]
        is_workday=is_workday,
        actionable=actionable,
        btc_price=round(btc_px, 2),
        ema_d20=round(ema_d20, 2),
        ema4h_8=round(ema8, 2),
        ema4h_21=round(ema21, 2),
        poc_7d=round(btc_7d_poc, 2),
        eth_btc_above_7d=eth_btc_above_7d,
        sol_btc_above_7d=sol_btc_above_7d,
        gates=gates,
        summary=summary,
        updated_at=time.time(),
    )


class SignalEngine:
    """Fetches & caches live 3F signal state (60s TTL per feed)."""

    def __init__(self, adapter: BloFinAdapter, scanner: MarketScanner) -> None:
        self.adapter = adapter
        self.scanner = scanner
        self._cache: dict[str, tuple[float, Signal3FStatus]] = {}

    async def get_3f_status(self, feed: BtcFeed = "binance", force: bool = False) -> Signal3FStatus:
        now = time.time()
        if not force and feed in self._cache:
            ts, cached = self._cache[feed]
            if now - ts < 60.0:
                return cached

        # Fetch 250 4H candles (~41 days) for accurate 120-bar Daily-20 EMA warmup
        rows_4h = await self.adapter.fetch_btc_ohlcv(feed=feed, timeframe="4h", limit=250)
        if len(rows_4h) < 30:
            raise RuntimeError("Insufficient 4H BTC candles to evaluate 3F signal.")

        # Use closed candles (exclude currently forming bar if > 30 bars)
        closed_4h = rows_4h[:-1] if len(rows_4h) > 35 else rows_4h
        closes_4h = np.array([float(r[4]) for r in closed_4h], dtype=np.float64)

        # Compute trailing 7-day FRVP POC on 1h candles
        rows_1h = await self.adapter.fetch_btc_ohlcv(feed=feed, timeframe="1h", limit=170)
        end_ts = int(rows_1h[-1][0] // 1000)
        start_ts = end_ts - 7 * 86400
        frvp = compute_frvp(
            ohlcv=rows_1h,
            feed=feed,
            start_ts=start_ts,
            end_ts=end_ts,
            current_price=float(rows_1h[-1][4]),
            recent_candles=rows_1h[-8:],
            value_area_pct=0.90,
            num_bins=80,
            timeframe_used="1h",
        )

        # Pull ETH/BTC & SOL/BTC 7d EMA status from scanner regime (fallback to direct compute if scanner warming up)
        snap = self.scanner.get_snapshot()
        if snap.regime is not None:
            eth_above = snap.regime.eth_btc.above_7d_ema
            sol_above = snap.regime.sol_btc.above_7d_ema
        else:
            eth_above, sol_above = await self._fallback_eco_check()

        status = evaluate_3f_signal(
            feed=feed,
            btc_4h_closes=closes_4h,
            btc_7d_poc=frvp.poc,
            eth_btc_above_7d=eth_above,
            sol_btc_above_7d=sol_above,
        )
        self._cache[feed] = (now, status)
        return status

    async def _fallback_eco_check(self) -> tuple[bool, bool]:
        """Compute ETH/BTC and SOL/BTC vs 7d EMA directly if scanner hasn't finished initial warm-up."""
        try:
            btc_d = await self.adapter.fetch_ohlcv("BTC/USDT:USDT", "1d", limit=12)
            eth_d = await self.adapter.fetch_ohlcv("ETH/USDT:USDT", "1d", limit=12)
            sol_d = await self.adapter.fetch_ohlcv("SOL/USDT:USDT", "1d", limit=12)
            btc_map = {int(r[0]): float(r[4]) for r in btc_d if float(r[4]) > 0}

            def above_ema(alt_rows: list[list[float]]) -> bool:
                ratios = [float(r[4]) / btc_map[int(r[0])] for r in alt_rows if int(r[0]) in btc_map and float(r[4]) > 0]
                if len(ratios) < 2:
                    return False
                arr = np.asarray(ratios, dtype=np.float64)
                return float(arr[-1]) >= compute_ema(arr[-10:], 7)

            return above_ema(eth_d), above_ema(sol_d)
        except Exception as exc:
            logger.debug("Fallback eco check failed: %s", exc)
            return False, False
