"""Market data, BTC chart candles, 90% FRVP computation, and saved FRVP ranges routes."""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from app.models import (
    BtcFeed,
    CandleItem,
    CreateFrvpRangeRequest,
    FrvpResult,
    SavedFrvpRange,
    Signal3FStatus,
)
from app.services.frvp import compute_frvp, select_frvp_timeframe

router = APIRouter(prefix="/api/market", tags=["market"])

ALLOWED_TIMEFRAMES = {"5m", "15m", "30m", "1h", "4h", "1d"}


@router.get("/btc/candles", response_model=list[CandleItem])
async def get_btc_candles(
    request: Request,
    timeframe: str = Query(default="15m"),
    feed: Optional[BtcFeed] = Query(default=None),
    limit: int = Query(default=300, ge=50, le=1000),
) -> list[CandleItem]:
    if timeframe not in ALLOWED_TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Unsupported timeframe: {timeframe}")
    adapter = request.app.state.adapter
    settings = request.app.state.settings
    chosen_feed = feed or settings.default_btc_feed

    try:
        rows = await adapter.fetch_btc_ohlcv(feed=chosen_feed, timeframe=timeframe, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed fetching BTC candles: {exc}") from exc

    return [
        CandleItem(
            time=int(r[0] // 1000),
            open=float(r[1]),
            high=float(r[2]),
            low=float(r[3]),
            close=float(r[4]),
            volume=float(r[5]),
        )
        for r in rows
    ]


@router.get("/btc/frvp", response_model=FrvpResult)
async def get_btc_frvp(
    request: Request,
    start_ts: int = Query(..., description="Range start in Unix seconds"),
    end_ts: int = Query(..., description="Range end in Unix seconds"),
    feed: Optional[BtcFeed] = Query(default=None),
    value_area_pct: float = Query(default=0.90, ge=0.50, le=0.99),
    bins: int = Query(default=96, ge=24, le=200),
    chart_timeframe: str = Query(default="15m"),
) -> FrvpResult:
    if end_ts <= start_ts:
        raise HTTPException(status_code=400, detail="end_ts must be greater than start_ts")

    adapter = request.app.state.adapter
    settings = request.app.state.settings
    chosen_feed = feed or settings.default_btc_feed
    frvp_tf = select_frvp_timeframe(start_ts, end_ts)

    try:
        range_rows = await adapter.fetch_btc_ohlcv_range(
            feed=chosen_feed,
            timeframe=frvp_tf,
            start_ms=start_ts * 1000,
            end_ms=end_ts * 1000,
        )
        if not range_rows:
            raise HTTPException(status_code=404, detail="No BTC candles returned for the selected range.")

        recent_tf = chart_timeframe if chart_timeframe in ALLOWED_TIMEFRAMES else "15m"
        recent_rows = await adapter.fetch_btc_ohlcv(feed=chosen_feed, timeframe=recent_tf, limit=20)
        current_price = float(recent_rows[-1][4]) if recent_rows else float(range_rows[-1][4])

        return compute_frvp(
            ohlcv=range_rows,
            feed=chosen_feed,
            start_ts=start_ts,
            end_ts=end_ts,
            current_price=current_price,
            recent_candles=recent_rows,
            value_area_pct=value_area_pct,
            num_bins=bins,
            timeframe_used=frvp_tf,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"FRVP computation failed: {exc}") from exc


@router.get("/frvp-ranges", response_model=list[SavedFrvpRange])
async def list_saved_frvp_ranges(request: Request) -> list[SavedFrvpRange]:
    db = request.app.state.db
    rows = await db.list_frvp_ranges()
    return [SavedFrvpRange(**r) for r in rows]


@router.post("/frvp-ranges", response_model=SavedFrvpRange)
async def save_frvp_range(
    request: Request, body: CreateFrvpRangeRequest
) -> SavedFrvpRange:
    if body.end_ts <= body.start_ts:
        raise HTTPException(status_code=400, detail="end_ts must be greater than start_ts")
    db = request.app.state.db
    row = await db.create_frvp_range(
        name=body.name.strip(),
        feed=body.feed,
        start_ts=body.start_ts,
        end_ts=body.end_ts,
        extend_right=body.extend_right,
        value_area_pct=body.value_area_pct,
    )
    return SavedFrvpRange(**row)


@router.delete("/frvp-ranges/{range_id}")
async def delete_saved_frvp_range(request: Request, range_id: int) -> dict[str, bool]:
    db = request.app.state.db
    deleted = await db.delete_frvp_range(range_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Saved range not found")
    return {"deleted": True}


@router.get("/signals/3f", response_model=Signal3FStatus)
async def get_3f_signal(
    request: Request,
    feed: Optional[BtcFeed] = Query(default=None),
    force: bool = Query(default=False),
) -> Signal3FStatus:
    signal_engine = request.app.state.signal_engine
    settings = request.app.state.settings
    chosen_feed = feed or settings.default_btc_feed
    try:
        return await signal_engine.get_3f_status(feed=chosen_feed, force=force)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"3F signal computation failed: {exc}") from exc


@router.get("/status")
async def get_system_status(request: Request) -> dict:
    adapter = request.app.state.adapter
    settings = request.app.state.settings
    db = request.app.state.db

    equity, eq_source = await adapter.fetch_account_equity_usdt()
    alerts = await db.list_alerts(only_unacknowledged=True)

    return {
        "exchange": settings.exchange_name,
        "dry_run": settings.dry_run,
        "has_credentials": settings.has_credentials,
        "hedge_mode": adapter.hedge_mode_status,
        "equity_usdt": round(equity, 2),
        "equity_source": eq_source,
        "defaults": {
            "total_risk_pct": settings.default_total_risk_pct,
            "sl_pct": settings.default_sl_pct,
            "leverage": settings.default_leverage,
            "basket_size": settings.default_basket_size,
            "auto_tp_enabled": settings.default_auto_tp_enabled,
            "tp_sl_multiplier": settings.default_tp_sl_multiplier,
            "entry_mode": settings.default_entry_mode,
            "chase_timeout_sec": settings.chase_timeout_sec,
            "chase_max_drift_pct": settings.chase_max_drift_pct,
            "chase_fallback_market": settings.chase_fallback_market,
            "btc_feed": settings.default_btc_feed,
            "max_total_risk_pct": settings.max_total_risk_pct,
            "max_basket_margin_usdt": settings.max_basket_margin_usdt,
            "auto_flatten_on_sl_fail": settings.auto_flatten_on_sl_fail,
        },
        "unacknowledged_alerts": len(alerts),
        "server_time": time.time(),
    }
