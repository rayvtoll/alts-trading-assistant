"""Tests for BTC safety blacklist, Limit Chase fallback, SL failure red alert banner, and basket lifecycle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest

from app.config import Settings
from app.db import Database
from app.exchange.base import ForbiddenSymbolError, MarketSpec, TopOfBook, assert_not_btc
from app.models import ExecuteBasketRequest
from app.services.executor import BasketExecutor
from app.services.scanner import MarketScanner


class MockAdapter:
    """Deterministic mock exchange adapter for testing live & dry-run executor flows."""

    def __init__(self, fail_sl_symbol: Optional[str] = None, fill_limit_immediately: bool = False):
        self.fail_sl_symbol = fail_sl_symbol
        self.fill_limit_immediately = fill_limit_immediately
        self.hedge_mode_status = {"checked": True, "mode": "long_short_mode", "is_hedge": True}
        self.calls: list[str] = []
        self._specs = {
            "SOL/USDT:USDT": MarketSpec("SOL/USDT:USDT", "SOL", 0.1, 0.1, 0.1, 0.01),
            "SUI/USDT:USDT": MarketSpec("SUI/USDT:USDT", "SUI", 1.0, 1.0, 1.0, 0.001),
        }
        self._prices = {"SOL/USDT:USDT": 150.0, "SUI/USDT:USDT": 3.0}

    async def initialize(self) -> None:
        return None

    def get_market_spec(self, symbol: str) -> Optional[MarketSpec]:
        return self._specs.get(symbol)

    def format_price(self, _symbol: str, price: float) -> float:
        return round(price, 4)

    async def fetch_account_equity_usdt(self) -> tuple[float, str]:
        return 10_000.0, "live_blofin"

    async def fetch_top_of_book(self, symbol: str) -> TopOfBook:
        px = self._prices[symbol]
        return TopOfBook(symbol=symbol, bid=px * 0.9998, ask=px * 1.0002, last=px, spread_bps=4.0)

    async def fetch_tickers(self) -> dict[str, dict[str, Any]]:
        return {sym: {"last": px} for sym, px in self._prices.items()}

    async def set_isolated_leverage(self, symbol: str, direction: str, leverage: int) -> None:
        assert_not_btc(symbol, "set_isolated_leverage")
        self.calls.append(f"lev:{symbol}:{direction}:{leverage}")

    async def place_post_only_limit(self, symbol: str, direction: str, contracts: float, price: float):
        assert_not_btc(symbol, "place_post_only_limit")
        self.calls.append(f"limit:{symbol}:{direction}:{contracts}@{price}")
        return {"id": f"LIM-{symbol}"}

    async def fetch_order_status(self, order_id: str, symbol: str):
        if self.fill_limit_immediately:
            return {"id": order_id, "status": "closed", "filled": 1000.0, "average": self._prices[symbol]}
        return {"id": order_id, "status": "open", "filled": 0.0}

    async def cancel_order_safe(self, order_id: str, symbol: str, tpsl: bool = False):
        self.calls.append(f"cancel:{order_id}")

    async def place_market_order(self, symbol: str, direction: str, contracts: float, reduce_only: bool = False):
        assert_not_btc(symbol, "place_market_order")
        self.calls.append(f"mkt:{symbol}:{direction}:{contracts}:ro={reduce_only}")
        return {"id": f"MKT-{symbol}", "filled": contracts, "average": self._prices[symbol]}

    async def place_stop_loss(self, symbol: str, direction: str, contracts: float, sl_price: float):
        assert_not_btc(symbol, "place_stop_loss")
        if self.fail_sl_symbol == symbol:
            raise RuntimeError("Simulated BloFin TPSL error")
        self.calls.append(f"sl:{symbol}:{direction}:{contracts}@{sl_price}")
        return {"id": f"SL-{symbol}"}

    async def place_take_profit(self, symbol: str, direction: str, contracts: float, tp_price: float):
        assert_not_btc(symbol, "place_take_profit")
        self.calls.append(f"tp:{symbol}:{direction}:{contracts}@{tp_price}")
        return {"id": f"TP-{symbol}"}

    async def cancel_symbol_tpsl(self, symbol: str, direction: str) -> int:
        assert_not_btc(symbol, "cancel_symbol_tpsl")
        self.calls.append(f"cancel_tpsl:{symbol}:{direction}")
        return 1


@pytest.mark.asyncio
async def test_dry_run_basket_full_lifecycle(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    await db.connect()
    settings = Settings(dry_run=True, default_auto_tp_enabled=False)
    adapter = MockAdapter()
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    req = ExecuteBasketRequest(
        symbols=["SOL/USDT:USDT", "SUI/USDT:USDT"],
        direction="long",
        total_risk_pct=1.0,
        sl_pct=7.0,
        leverage=7,
        auto_tp_enabled=False,
        entry_mode="limit_chase",
    )
    basket = await executor.execute_basket(req)
    assert basket.status == "OPEN"
    assert len(basket.legs) == 2
    assert all(l.sl_protected and l.tp_price is None for l in basket.legs)

    # Move all SLs to breakeven
    basket = await executor.move_basket_to_breakeven(basket.id)
    assert all(l.be_moved and l.sl_price > l.entry_price for l in basket.legs)

    # Scale out 50%
    before_rem = {l.symbol: l.remaining_contracts for l in basket.legs}
    basket = await executor.scale_out_basket(basket.id, fraction=0.5)
    for l in basket.legs:
        assert l.scaled_out
        assert l.remaining_contracts < before_rem[l.symbol]

    # Close entire basket
    basket = await executor.close_basket(basket.id)
    assert basket.status == "CLOSED"
    assert all(l.status == "CLOSED" and l.remaining_contracts == 0.0 for l in basket.legs)
    await db.close()


@pytest.mark.asyncio
async def test_live_limit_chase_market_fallback_and_sl_fail_leaves_open_with_critical_alert(tmp_path: Path):
    db = Database(tmp_path / "test_live.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=3.0,
        chase_fallback_market=True,
        auto_flatten_on_sl_fail=False,
    )
    # SUI SL fails all 3 retries -> must stay OPEN (UNPROTECTED) with CRITICAL alert, NOT auto-closed!
    adapter = MockAdapter(fail_sl_symbol="SUI/USDT:USDT", fill_limit_immediately=False)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    req = ExecuteBasketRequest(
        symbols=["SOL/USDT:USDT", "SUI/USDT:USDT"],
        direction="short",
        total_risk_pct=1.0,
        sl_pct=7.0,
        leverage=7,
        auto_tp_enabled=False,
        entry_mode="limit_chase",
        chase_timeout_sec=3.0,
    )
    basket = await executor.execute_basket(req)
    assert basket.unprotected_count == 1
    sol_leg = next(l for l in basket.legs if l.base == "SOL")
    sui_leg = next(l for l in basket.legs if l.base == "SUI")

    assert sol_leg.status == "OPEN"
    assert sol_leg.sl_protected is True
    assert sol_leg.entry_mode_used == "limit_chase_market_fallback"

    # SUI left open with UNPROTECTED status and CRITICAL alert for red banner!
    assert sui_leg.status == "UNPROTECTED"
    assert sui_leg.sl_protected is False
    alerts = await db.list_alerts(only_unacknowledged=True)
    assert len(alerts) == 1
    assert alerts[0]["severity"] == "CRITICAL"
    assert alerts[0]["leg_id"] == sui_leg.id

    # Now fix SL on adapter and click Retry SL -> leg becomes protected and alert auto-acknowledged!
    adapter.fail_sl_symbol = None
    fixed = await executor.retry_leg_sl(sui_leg.id)
    assert fixed.status == "OPEN"
    assert fixed.sl_protected is True
    assert len(await db.list_alerts(only_unacknowledged=True)) == 0
    await db.close()


@pytest.mark.asyncio
async def test_btc_blocked_in_executor(tmp_path: Path):
    db = Database(tmp_path / "test_btc.db")
    await db.connect()
    settings = Settings(dry_run=True)
    adapter = MockAdapter()
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    with pytest.raises(ForbiddenSymbolError):
        await executor.execute_basket(
            ExecuteBasketRequest(symbols=["BTC/USDT:USDT"], direction="long")
        )
    await db.close()
