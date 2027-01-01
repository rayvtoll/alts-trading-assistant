"""FastAPI application entrypoint for Alts Trading Assistant."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.db import Database
from app.exchange.base import ForbiddenSymbolError
from app.exchange.blofin import BloFinAdapter
from app.routers import market, scanner, trading
from app.services.executor import BasketExecutor
from app.services.scanner import MarketScanner
from app.services.signals import SignalEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("alts-assistant")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    db = Database(settings.db_path)
    await db.connect()

    adapter = BloFinAdapter(settings)
    try:
        await adapter.initialize()
    except Exception as exc:
        logger.warning("Exchange initial market load deferred/failed: %s", exc)

    market_scanner = MarketScanner(adapter=adapter, settings=settings)
    signal_engine = SignalEngine(adapter=adapter, scanner=market_scanner)
    basket_executor = BasketExecutor(
        adapter=adapter, db=db, scanner=market_scanner, settings=settings
    )
    await basket_executor.recover_interrupted_transitions()

    app.state.settings = settings
    app.state.db = db
    app.state.adapter = adapter
    app.state.scanner = market_scanner
    app.state.signal_engine = signal_engine
    app.state.executor = basket_executor

    # Start periodic Top-20 7d-median volume scan + 10s Auto-BE/Trail/Scale watcher
    market_scanner.start_background_loop()

    async def _watcher_loop() -> None:
        tick = 0
        while True:
            await asyncio.sleep(10.0)
            tick += 1
            try:
                await basket_executor.check_auto_manage_tick()
                await basket_executor.check_portfolio_tp_tick()
                # Reconcile externally closed live legs (SL/TP hits on BloFin) every ~30s
                # (starts at tick 3 = 30s after boot, never on tick 0 at startup!)
                if tick % 3 == 0:
                    closed_n = await basket_executor.reconcile_open_live_legs()
                    if closed_n:
                        logger.info("Auto-reconciled %d leg(s) closed on BloFin (SL/TP hit).", closed_n)
            except Exception as exc:
                logger.warning("Basket auto-manage watcher error: %s", exc)

    watcher_task = asyncio.create_task(_watcher_loop())

    logger.info(
        "Alts Trading Assistant ready (exchange=%s, dry_run=%s, btc_feed=%s)",
        settings.exchange_name,
        settings.dry_run,
        settings.default_btc_feed,
    )
    yield

    watcher_task.cancel()
    try:
        await watcher_task
    except asyncio.CancelledError:
        pass
    await basket_executor.shutdown_background_tasks()
    await market_scanner.stop_background_loop()
    await adapter.close()
    await db.close()


app = FastAPI(
    title="Alts Trading Assistant",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(ForbiddenSymbolError)
async def forbidden_symbol_handler(_request, exc: ForbiddenSymbolError):
    return JSONResponse(status_code=403, content={"detail": str(exc)})


app.include_router(market.router)
app.include_router(scanner.router)
app.include_router(trading.router)

_settings = get_settings()
if _settings.frontend_dir.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(_settings.frontend_dir)),
        name="static",
    )


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = _settings.frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"status": "running", "message": "Frontend not built yet."})
