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

    async def place_post_only_limit(
        self, symbol: str, direction: str, contracts: float, price: float, reduce_only: bool = False
    ):
        assert_not_btc(symbol, "place_post_only_limit")
        self.calls.append(f"limit:{symbol}:{direction}:{contracts}@{price}:ro={reduce_only}")
        return {"id": f"LIM-{symbol}-ro{int(reduce_only)}"}

    async def fetch_order_status(self, order_id: str, symbol: str):
        if self.fill_limit_immediately:
            return {"id": order_id, "status": "closed", "filled": 1000.0, "average": self._prices[symbol]}
        return {"id": order_id, "status": "open", "filled": 0.0}

    async def cancel_order_safe(
        self, order_id: str, symbol: str, tpsl: bool = False, trigger: bool = False
    ) -> bool:
        self.calls.append(f"cancel:{order_id}:trig={trigger}:tpsl={tpsl}")
        return True

    async def place_market_order(self, symbol: str, direction: str, contracts: float, reduce_only: bool = False):
        assert_not_btc(symbol, "place_market_order")
        self.calls.append(f"mkt:{symbol}:{direction}:{contracts}:ro={reduce_only}")
        return {"id": f"MKT-{symbol}", "filled": contracts, "average": self._prices[symbol]}

    async def place_stop_loss(self, symbol: str, direction: str, contracts: float, sl_price: float):
        assert_not_btc(symbol, "place_stop_loss")
        if self.fail_sl_symbol == symbol:
            raise RuntimeError("Simulated BloFin TPSL error")
        self._sl_seq = getattr(self, "_sl_seq", 0) + 1
        oid = f"SL-{symbol}-{self._sl_seq}"
        self.calls.append(f"sl:{symbol}:{direction}:{contracts}@{sl_price}:{oid}")
        return {"id": oid}

    async def place_take_profit(self, symbol: str, direction: str, contracts: float, tp_price: float):
        assert_not_btc(symbol, "place_take_profit")
        self._tp_seq = getattr(self, "_tp_seq", 0) + 1
        oid = f"TP-{symbol}-{self._tp_seq}"
        self.calls.append(f"tp:{symbol}:{direction}:{contracts}@{tp_price}:{oid}")
        return {"id": oid}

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


@pytest.mark.asyncio
async def test_live_limit_chase_close_basket(tmp_path: Path):
    db = Database(tmp_path / "test_limit_close.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=3.0,
        chase_fallback_market=True,
    )
    adapter = MockAdapter(fill_limit_immediately=True)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    b = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT", "SUI/USDT:USDT"],
            direction="long",
            sl_pct=7.0,
            leverage=7,
            entry_mode="market",
        )
    )
    assert b.status == "OPEN"

    closed = await executor.close_basket(b.id, close_mode="limit_chase")
    assert closed.status == "CLOSED"
    assert all(l.status == "CLOSED" and l.remaining_contracts == 0.0 for l in closed.legs)
    # Verify reduce_only=True postOnly limit orders were placed for both legs
    ro_limits = [c for c in adapter.calls if c.startswith("limit:") and c.endswith(":ro=True")]
    assert len(ro_limits) == 2
    await db.close()


@pytest.mark.asyncio
async def test_blofin_private_pacer_retries_on_429():
    from app.exchange.blofin import BloFinAdapter

    adapter = BloFinAdapter(Settings(dry_run=True))
    adapter._min_private_gap_sec = 0.01
    attempts = {"n": 0}

    async def flaky_set_leverage():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError('blofin {"code":"429","msg":"Too Many Requests"}')
        return {"ok": True}

    res = await adapter._paced_private(flaky_set_leverage, retries=4)
    assert res == {"ok": True}
    assert attempts["n"] == 3
    await adapter.close()


@pytest.mark.asyncio
async def test_cancel_symbol_tpsl_cancels_both_trigger_and_tpsl_orders():
    from app.exchange.blofin import BloFinAdapter

    adapter = BloFinAdapter(Settings(dry_run=True))
    adapter._min_private_gap_sec = 0.0
    cancelled_calls: list[tuple[str, dict]] = []

    async def fake_fetch_open_orders(symbol=None, params=None):
        if (params or {}).get("trigger"):
            return [
                {"id": "ALGO-1", "info": {"positionSide": "long", "algoId": "ALGO-1"}},
                {"id": "ALGO-SHORT", "info": {"positionSide": "short", "algoId": "ALGO-SHORT"}},
            ]
        if (params or {}).get("tpsl"):
            return [{"id": "TPSL-1", "info": {"positionSide": "long", "tpslId": "TPSL-1"}}]
        return []

    async def fake_cancel_order(order_id, symbol=None, params=None):
        cancelled_calls.append((order_id, dict(params or {})))
        return {"id": order_id}

    adapter.blofin.fetch_open_orders = fake_fetch_open_orders  # type: ignore[method-assign]
    adapter.blofin.cancel_order = fake_cancel_order  # type: ignore[method-assign]

    count = await adapter.cancel_symbol_tpsl("SOL/USDT:USDT", "long")
    assert count == 2
    assert ("ALGO-1", {"trigger": True}) in cancelled_calls
    assert ("TPSL-1", {"tpsl": True}) in cancelled_calls
    # Must NOT cancel the opposite hedge-mode short SL!
    assert all(cid != "ALGO-SHORT" for cid, _ in cancelled_calls)
    await adapter.close()


@pytest.mark.asyncio
async def test_overlapping_same_side_baskets_only_cancel_own_sl_and_tp(tmp_path: Path):
    db = Database(tmp_path / "test_overlap.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
    )
    adapter = MockAdapter()
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    # Open TWO overlapping SHORT baskets both containing SOL/USDT:USDT with auto TP enabled
    b1 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=True,
            tp_sl_multiplier=2.0,
            entry_mode="market",
        )
    )
    b2 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=True,
            tp_sl_multiplier=2.0,
            entry_mode="market",
        )
    )
    b1_sl = b1.legs[0].sl_order_id
    b1_tp = b1.legs[0].tp_order_id
    b2_sl = b2.legs[0].sl_order_id
    b2_tp = b2.legs[0].tp_order_id
    assert b1_sl != b2_sl and b1_tp != b2_tp

    adapter.calls.clear()
    # Close Basket #1 -> must ONLY cancel b1's SL and TP, NEVER b2's SL/TP and NEVER symbol-wide sweep!
    await executor.close_basket(b1.id, close_mode="market")
    assert f"cancel:{b1_sl}:trig=True:tpsl=False" in adapter.calls
    assert f"cancel:{b1_tp}:trig=False:tpsl=False" in adapter.calls
    assert not any(b2_sl in c or b2_tp in c or c.startswith("cancel_tpsl:") for c in adapter.calls)
    await db.close()


@pytest.mark.asyncio
async def test_reconcile_open_live_legs_detects_exchange_sl_hit_and_cleans_tp(tmp_path: Path):
    import time as _t

    db = Database(tmp_path / "test_reconcile.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
    )
    adapter = MockAdapter()
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    b = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT", "SUI/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=True,
            tp_sl_multiplier=2.0,
            entry_mode="market",
        )
    )
    # Age opened_at past the 15s grace window
    for leg in b.legs:
        await db.update_leg(leg.id, {"opened_at": _t.time() - 120.0})

    # Simulate SOL still open on BloFin, while SUI hit SL and disappeared from open positions!
    async def fake_open_positions(symbols=None):
        return [{"symbol": "SOL/USDT:USDT", "contracts": 1.0, "info": {"positionSide": "short"}}]

    async def fake_closed_pnl(symbol, direction, opened_at_ts, closed_at_ts=None):
        if symbol == "SUI/USDT:USDT":
            return {
                "realized_pnl_usd": -22.50,
                "open_avg_price": 3.0,
                "close_avg_price": 3.21,
                "fee_usd": -0.20,
                "closed_at_ts": _t.time(),
            }
        return None

    adapter.fetch_open_positions = fake_open_positions  # type: ignore[attr-defined]
    adapter.fetch_closed_position_pnl = fake_closed_pnl  # type: ignore[attr-defined]
    adapter.calls.clear()

    closed_n = await executor.reconcile_open_live_legs()
    assert closed_n == 1

    updated = await executor.get_enriched_basket(b.id)
    assert updated.status == "PARTIAL"
    sol_leg = next(l for l in updated.legs if l.base == "SOL")
    sui_leg = next(l for l in updated.legs if l.base == "SUI")
    assert sol_leg.status == "OPEN"
    assert sui_leg.status == "CLOSED"
    assert sui_leg.remaining_contracts == 0.0
    assert sui_leg.realized_pnl_usd == -22.50
    # Verify SUI's leftover TP order was cancelled cleanly
    assert any(sui_leg.tp_order_id in c for c in adapter.calls)
    await db.close()


@pytest.mark.asyncio
async def test_reconcile_never_closes_or_cancels_sl_on_api_error_or_missing_history(tmp_path: Path):
    import time as _t

    db = Database(tmp_path / "test_reconcile_safe.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
    )
    adapter = MockAdapter()
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    b = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT", "SUI/USDT:USDT"],
            direction="long",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=True,
            tp_sl_multiplier=2.0,
            entry_mode="market",
        )
    )
    for leg in b.legs:
        await db.update_leg(leg.id, {"opened_at": _t.time() - 120.0})

    # Case 1: fetch_open_positions raises network error -> MUST NOT close or cancel anything!
    async def err_positions(symbols=None, raise_on_error=False):
        raise RuntimeError("Transient network outage on startup")

    adapter.fetch_open_positions = err_positions  # type: ignore[attr-defined]
    adapter.calls.clear()
    assert await executor.reconcile_open_live_legs() == 0
    assert adapter.calls == []
    assert (await executor.get_enriched_basket(b.id)).status == "OPEN"

    # Case 2: fetch_open_positions returns [] BUT positions-history has NO matching closed record ->
    # MUST NOT close legs or cancel SL/TP!
    async def empty_positions(symbols=None, raise_on_error=False):
        return []

    async def no_history(symbol, direction, opened_at_ts, closed_at_ts=None):
        return None

    adapter.fetch_open_positions = empty_positions  # type: ignore[attr-defined]
    adapter.fetch_closed_position_pnl = no_history  # type: ignore[attr-defined]
    adapter.calls.clear()
    assert await executor.reconcile_open_live_legs() == 0
    assert adapter.calls == []
    updated = await executor.get_enriched_basket(b.id)
    assert updated.status == "OPEN"
    assert all(l.status == "OPEN" and l.remaining_contracts > 0 for l in updated.legs)
    await db.close()
