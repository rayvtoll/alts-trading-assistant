"""Top-20 7d-median volume scanner and Best/Worst 5 ranking endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.models import ScannerSnapshot

router = APIRouter(prefix="/api/scanner", tags=["scanner"])


@router.get("", response_model=ScannerSnapshot)
async def get_scanner_snapshot(request: Request) -> ScannerSnapshot:
    scanner = request.app.state.scanner
    return scanner.get_snapshot()


@router.post("/refresh", response_model=ScannerSnapshot)
async def refresh_scanner(request: Request) -> ScannerSnapshot:
    scanner = request.app.state.scanner
    return await scanner.refresh()
