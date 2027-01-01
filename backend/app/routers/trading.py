"""Basket preview, execution, active basket controls, alerts, and audit log endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from app.exchange.base import ForbiddenSymbolError
from app.models import (
    AlertRecord,
    AuditLogRecord,
    BasketLegRecord,
    BasketRecord,
    DualPreviewRequest,
    DualPreviewResponse,
    ExecuteBasketRequest,
    ExecuteDualBasketRequest,
    PortfolioTPStatus,
    SizingPreviewRequest,
    SizingPreviewResponse,
    UpdateAutoManageRequest,
    UpdatePortfolioTPRequest,
)

router = APIRouter(prefix="/api/trading", tags=["trading"])


@router.post("/preview", response_model=SizingPreviewResponse)
async def preview_basket(
    request: Request, body: SizingPreviewRequest
) -> SizingPreviewResponse:
    executor = request.app.state.executor
    try:
        return await executor.preview_basket(body)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/execute", response_model=BasketRecord)
async def execute_basket(
    request: Request,
    body: ExecuteBasketRequest,
    background: bool = Query(default=False),
) -> BasketRecord:
    executor = request.app.state.executor
    try:
        return await executor.execute_basket(body, background=background)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Basket execution error: {exc}") from exc


@router.post("/preview-dual", response_model=DualPreviewResponse)
async def preview_dual_baskets(
    request: Request, body: DualPreviewRequest
) -> DualPreviewResponse:
    executor = request.app.state.executor
    try:
        return await executor.preview_dual_baskets(body)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/execute-dual", response_model=list[BasketRecord])
async def execute_dual_baskets(
    request: Request,
    body: ExecuteDualBasketRequest,
    background: bool = Query(default=True),
) -> list[BasketRecord]:
    executor = request.app.state.executor
    try:
        return await executor.execute_dual_baskets(body, background=background)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dual basket execution error: {exc}") from exc


@router.get("/baskets", response_model=list[BasketRecord])
async def list_baskets(
    request: Request, include_closed: bool = Query(default=True)
) -> list[BasketRecord]:
    executor = request.app.state.executor
    return await executor.list_enriched_baskets(include_closed=include_closed)


@router.post("/baskets/sync-pnl")
async def sync_baskets_pnl(request: Request) -> dict[str, int]:
    executor = request.app.state.executor
    return await executor.sync_live_baskets_with_exchange()


@router.get("/portfolio-tp", response_model=PortfolioTPStatus)
async def get_portfolio_tp(request: Request) -> PortfolioTPStatus:
    executor = request.app.state.executor
    return await executor.get_portfolio_tp_status()


@router.post("/portfolio-tp", response_model=PortfolioTPStatus)
async def update_portfolio_tp(
    request: Request, body: UpdatePortfolioTPRequest
) -> PortfolioTPStatus:
    executor = request.app.state.executor
    return await executor.update_portfolio_tp_config(body)


@router.post("/baskets/{basket_id}/breakeven", response_model=BasketRecord)
async def move_basket_breakeven(request: Request, basket_id: int) -> BasketRecord:
    executor = request.app.state.executor
    try:
        return await executor.move_basket_to_breakeven(basket_id)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/baskets/{basket_id}/scale-out", response_model=BasketRecord)
async def scale_out_basket(
    request: Request,
    basket_id: int,
    fraction: float = Query(default=0.5, gt=0.1, lt=1.0),
) -> BasketRecord:
    executor = request.app.state.executor
    try:
        return await executor.scale_out_basket(basket_id, fraction=fraction)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/baskets/{basket_id}/auto-manage", response_model=BasketRecord)
async def update_basket_auto_manage(
    request: Request, basket_id: int, body: UpdateAutoManageRequest
) -> BasketRecord:
    executor = request.app.state.executor
    try:
        return await executor.set_basket_auto_manage(basket_id, body.auto_manage_mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/baskets/{basket_id}/close", response_model=BasketRecord)
async def close_basket(
    request: Request,
    basket_id: int,
    mode: Literal["market", "limit_chase"] = Query(default="market"),
    background: bool = Query(default=False),
) -> BasketRecord:
    executor = request.app.state.executor
    try:
        return await executor.close_basket(basket_id, close_mode=mode, background=background)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/legs/{leg_id}/retry-sl", response_model=BasketLegRecord)
async def retry_leg_sl(request: Request, leg_id: int) -> BasketLegRecord:
    executor = request.app.state.executor
    try:
        return await executor.retry_leg_sl(leg_id)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/legs/{leg_id}/close", response_model=BasketRecord)
async def close_single_leg(
    request: Request,
    leg_id: int,
    mode: Literal["market", "limit_chase"] = Query(default="market"),
    background: bool = Query(default=False),
) -> BasketRecord:
    executor = request.app.state.executor
    try:
        return await executor.close_single_leg(leg_id, close_mode=mode, background=background)
    except ForbiddenSymbolError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/alerts", response_model=list[AlertRecord])
async def list_alerts(
    request: Request, only_unacknowledged: bool = Query(default=True)
) -> list[AlertRecord]:
    db = request.app.state.db
    rows = await db.list_alerts(only_unacknowledged=only_unacknowledged)
    return [AlertRecord(**r) for r in rows]


@router.post("/alerts/{alert_id}/ack")
async def acknowledge_alert(request: Request, alert_id: int) -> dict[str, bool]:
    db = request.app.state.db
    ok = await db.acknowledge_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"acknowledged": True}


@router.get("/audit", response_model=list[AuditLogRecord])
async def list_audit(
    request: Request, limit: int = Query(default=40, ge=1, le=200)
) -> list[AuditLogRecord]:
    db = request.app.state.db
    rows = await db.list_audit_logs(limit=limit)
    return [AuditLogRecord(**r) for r in rows]
