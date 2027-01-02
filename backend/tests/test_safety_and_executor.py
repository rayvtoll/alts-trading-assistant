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


@pytest.mark.asyncio
async def test_blofin_post_only_uses_order_type_and_pacer_allows_parallel_io():
    import asyncio as _asyncio
    import time as _time
    from app.exchange.blofin import BloFinAdapter

    adapter = BloFinAdapter(Settings(dry_run=True))
    adapter._min_private_gap_sec = 0.02

    captured: list[dict] = []

    async def fake_create_order(**kwargs):
        captured.append(kwargs)
        return {"id": "PO-1"}

    adapter.blofin.create_order = fake_create_order  # type: ignore[method-assign]
    adapter._specs["SOL/USDT:USDT"] = MarketSpec("SOL/USDT:USDT", "SOL", 1.0, 1.0, 1.0, 0.01, True)

    await adapter.place_post_only_limit("SOL/USDT:USDT", "long", 2.0, 100.0, reduce_only=False)
    assert len(captured) == 1
    params = captured[0]["params"]
    assert params.get("orderType") == "post_only"
    assert "postOnly" not in params

    # Verify 4 concurrent 100ms I/O calls overlap rather than serializing to >=400ms
    async def slow_call(i: int):
        await _asyncio.sleep(0.10)
        return i

    t0 = _time.monotonic()
    res = await _asyncio.gather(*(adapter._paced_private(slow_call, i) for i in range(4)))
    elapsed = _time.monotonic() - t0
    assert res == [0, 1, 2, 3]
    assert elapsed < 0.30, f"Expected overlapped I/O (<0.30s), took {elapsed:.3f}s"
    await adapter.close()


@pytest.mark.asyncio
async def test_limit_chase_hysteresis_holds_queue_on_small_tick_and_requotes_on_large_move(tmp_path):
    db = Database(tmp_path / "test_hyst.db")
    await db.connect()

    adapter = MockAdapter()
    # 1st tob (anchor=100.0), 2nd tob (+0.01% = 100.01, below 0.03% thresh -> HOLD),
    # 3rd tob (+0.05% = 100.05, above 0.03% thresh -> REQUOTE), 4th -> fill!
    bids = [100.0, 100.01, 100.05, 100.05]
    idx = {"i": 0}

    async def scripted_tob(sym: str) -> TopOfBook:
        b = bids[min(idx["i"], len(bids) - 1)]
        idx["i"] += 1
        return TopOfBook(symbol=sym, bid=b, ask=b + 0.01, last=b, spread_bps=1.0)

    polls = {"n": 0}

    async def scripted_status(oid: str, sym: str):
        polls["n"] += 1
        # Fill on the 2nd order placed (after requote)
        if oid.endswith("-2"):
            return {"id": oid, "status": "closed", "filled": 10.0, "average": 100.05}
        return {"id": oid, "status": "open", "filled": 0.0, "average": 0.0}

    placed_prices: list[float] = []

    async def scripted_place(sym: str, direction: str, contracts: float, price: float, reduce_only: bool = False):
        placed_prices.append(price)
        return {"id": f"PO-{len(placed_prices)}", "status": "open", "filled": 0.0}

    adapter.fetch_top_of_book = scripted_tob  # type: ignore[method-assign]
    adapter.fetch_order_status = scripted_status  # type: ignore[method-assign]
    adapter.place_post_only_limit = scripted_place  # type: ignore[method-assign]

    settings = Settings(
        dry_run=False,
        chase_poll_sec=0.3,
        chase_timeout_sec=5.0,
        chase_max_drift_pct=0.60,
        chase_requote_threshold_pct=0.03,
        chase_stale_requote_sec=4.5,
        chase_fallback_market=True,
    )
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]
    filled, avg_px, mode = await executor._run_limit_chase(
        symbol="SOL/USDT:USDT",
        direction="long",
        target_contracts=10.0,
        timeout_sec=5.0,
        max_drift_pct=0.60,
        fallback_market=True,
    )
    assert mode == "limit_chase_maker"
    assert filled == 10.0
    assert avg_px == pytest.approx(100.05)
    # Only 2 orders placed: initial @ 100.0 (held through 100.01), then requoted @ 100.05!
    assert placed_prices == [100.0, 100.05]
    await db.close()


@pytest.mark.asyncio
async def test_portfolio_auto_tp_triggers_limit_close_across_open_baskets_and_auto_disarms(tmp_path):
    from app.models import UpdatePortfolioTPRequest

    db = Database(tmp_path / "test_ptp.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=3.0,
    )
    adapter = MockAdapter(fill_limit_immediately=True)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    # Default config check
    st0 = await executor.get_portfolio_tp_status()
    assert st0.enabled is False
    assert st0.target_pct == pytest.approx(0.2)
    assert st0.auto_disarm is True
    assert st0.target_usd == pytest.approx(20.0)  # 0.2% of 10,000 live equity

    # Open 2 baskets (1 long SOL, 1 short SUI)
    b1 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="long",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )
    b2 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SUI/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )

    # Arm at default 0.2% ($20 on $10,000 equity) with auto_disarm=True
    armed = await executor.update_portfolio_tp_config(
        UpdatePortfolioTPRequest(enabled=True, target_pct=0.2, auto_disarm=True)
    )
    assert armed.enabled is True
    assert armed.open_baskets_count == 2

    # At entry price (PnL ~ $0 < $20): must NOT trigger
    assert await executor.check_portfolio_tp_tick() == 0
    assert (await executor.get_portfolio_tp_status()).enabled is True

    # Push SOL long up +5% (~+$71 unrealized) while SUI short is flat -> net PnL well above $20!
    adapter._prices["SOL/USDT:USDT"] = 157.5
    adapter.calls.clear()
    closed_n = await executor.check_portfolio_tp_tick()
    assert closed_n == 2

    # Verify auto-disarm persisted in SQLite & both baskets closed via post_only limit chase
    after = await executor.get_portfolio_tp_status()
    assert after.enabled is False
    assert after.last_triggered_at is not None
    assert after.last_trigger_pnl_usd is not None and after.last_trigger_pnl_usd >= 20.0
    assert after.open_baskets_count == 0
    assert (await executor.get_enriched_basket(b1.id)).status == "CLOSED"
    assert (await executor.get_enriched_basket(b2.id)).status == "CLOSED"
    assert any(c.startswith("limit:SOL/USDT:USDT:long:") and ":ro=True" in c for c in adapter.calls)
    assert any(c.startswith("limit:SUI/USDT:USDT:short:") and ":ro=True" in c for c in adapter.calls)

    # Audit log & INFO alert recorded
    audits = await db.list_audit_logs(limit=20)
    assert any(a["event_type"] == "PORTFOLIO_AUTO_TP_TRIGGERED" for a in audits)
    alerts = await db.list_alerts(only_unacknowledged=True)
    assert any("Auto Limit-Close triggered" in a["message"] for a in alerts)
    await db.close()


@pytest.mark.asyncio
async def test_portfolio_auto_tp_keeps_sl_closed_basket_in_sum_and_includes_newly_opened_basket(tmp_path):
    from app.models import UpdatePortfolioTPRequest

    db = Database(tmp_path / "test_ptp_locked.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=3.0,
    )
    adapter = MockAdapter(fill_limit_immediately=True)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    # Open Basket #1 (SHORT SUI) and Basket #2 (LONG SOL)
    b1 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SUI/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )
    b2 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="long",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )

    # Arm at 0.2% ($20 of $10,000 equity) -> locks tracked_basket_ids = [b1.id, b2.id]
    armed = await executor.update_portfolio_tp_config(
        UpdatePortfolioTPRequest(enabled=True, target_pct=0.2, auto_disarm=True)
    )
    assert armed.tracked_basket_ids == [b1.id, b2.id]

    # Simulate Basket #1 fully closing on SL at -$60 realized loss!
    await db.update_leg(
        b1.legs[0].id,
        {"status": "CLOSED", "remaining_contracts": 0.0, "realized_pnl_usd": -60.0, "closed_at": 1_700_000_000.0},
    )
    await db.refresh_basket_status(b1.id)
    assert (await executor.get_enriched_basket(b1.id)).status == "CLOSED"

    # Push Basket #2 (SOL long) up +3% (~+$42 unrealized > $20 on its own!),
    # BUT combined with Basket #1's -$60 SL loss it is still ~-$18 net (< $20).
    # MUST NOT prematurely close Basket #2!
    adapter._prices["SOL/USDT:USDT"] = 154.5
    assert await executor.check_portfolio_tp_tick() == 0
    st_mid = await executor.get_portfolio_tp_status()
    assert st_mid.enabled is True
    assert st_mid.tracked_basket_ids == [b1.id, b2.id]
    assert st_mid.combined_net_pnl_usd < 0.0
    assert (await executor.get_enriched_basket(b2.id)).status == "OPEN"

    # Now open a brand-new Basket #3 while already armed -> MUST auto-join tracked_basket_ids!
    b3 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="long",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )
    st_added = await executor.get_portfolio_tp_status()
    assert st_added.tracked_basket_ids == [b1.id, b2.id, b3.id]

    # Push SOL further up so B2 + B3 together recover B1's -$60 loss + > $20 net
    adapter._prices["SOL/USDT:USDT"] = 162.0
    closed_n = await executor.check_portfolio_tp_tick()
    assert closed_n == 2  # Closes B2 and B3 (B1 was already closed)
    assert (await executor.get_enriched_basket(b2.id)).status == "CLOSED"
    assert (await executor.get_enriched_basket(b3.id)).status == "CLOSED"
    after = await executor.get_portfolio_tp_status()
    assert after.enabled is False
    assert after.tracked_basket_ids == []
    await db.close()


@pytest.mark.asyncio
async def test_close_basket_handles_blofin_102022_already_closed_cleanly(tmp_path):
    db = Database(tmp_path / "test_102022.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=3.0,
    )
    adapter = MockAdapter(fill_limit_immediately=False)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    b = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )

    # Simulate BloFin returning 102022 (SL already closed position right before limit_chase close)
    async def no_pos_limit(*args, **kwargs):
        raise RuntimeError(
            'blofin {"code":"1","msg":"All operations failed","data":[{"code":"102022","msg":"No positions on this contract. Turn off Reduce-only to continue."}]}'
        )

    async def settled_hist(**kwargs):
        return {
            "realized_pnl_usd": -11.74,
            "open_avg_price": 150.0,
            "close_avg_price": 160.5,
            "fee_usd": -0.20,
            "closed_at_ts": 1_700_000_050.0,
        }

    adapter.place_post_only_limit = no_pos_limit  # type: ignore[method-assign]
    adapter.fetch_closed_position_pnl = settled_hist  # type: ignore[attr-defined]

    closed = await executor.close_basket(b.id, close_mode="limit_chase")
    assert closed.status == "CLOSED"
    assert closed.legs[0].status == "CLOSED"
    assert closed.legs[0].realized_pnl_usd == pytest.approx(-11.74)
    # Must NOT have raised any CRITICAL alert!
    alerts = await db.list_alerts(only_unacknowledged=True)
    assert not any(a["severity"] == "CRITICAL" for a in alerts)
    await db.close()


@pytest.mark.asyncio
async def test_dual_baskets_and_background_limit_chase_open_and_close(tmp_path):
    import asyncio as _asyncio
    from app.models import ExecuteDualBasketRequest

    db = Database(tmp_path / "test_dual_bg.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=120.0,
    )
    adapter = MockAdapter(fill_limit_immediately=True)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    # 1) Open BOTH Long + Short baskets in background -> returns immediately with status OPENING
    baskets = await executor.execute_dual_baskets(
        ExecuteDualBasketRequest(
            long_symbols=["SOL/USDT:USDT"],
            short_symbols=["SUI/USDT:USDT"],
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="limit_chase",
        ),
        background=True,
    )
    assert len(baskets) == 2
    assert baskets[0].direction == "long" and baskets[0].status == "OPENING"
    assert baskets[1].direction == "short" and baskets[1].status == "OPENING"
    assert len(executor._bg_tasks) == 1

    # While OPENING, reconciler must not touch them
    assert await executor.reconcile_open_live_legs() == 0

    # Wait for background open task to complete
    await _asyncio.gather(*list(executor._bg_tasks))

    long_b = await executor.get_enriched_basket(baskets[0].id)
    short_b = await executor.get_enriched_basket(baskets[1].id)
    assert long_b.status == "OPEN" and long_b.legs[0].sl_protected is True
    assert short_b.status == "OPEN" and short_b.legs[0].sl_protected is True

    # 2) Close Long basket via background limit_chase -> returns immediately with status CLOSING
    closing = await executor.close_basket(long_b.id, close_mode="limit_chase", background=True)
    assert closing.status == "CLOSING"

    # Wait for background close task to finish
    await _asyncio.gather(*list(executor._bg_tasks))
    closed_b = await executor.get_enriched_basket(long_b.id)
    assert closed_b.status == "CLOSED"
    assert closed_b.legs[0].status == "CLOSED"
    await db.close()


@pytest.mark.asyncio
async def test_reconcile_detects_overlapping_basket_sl_hit_while_sibling_remains_open(tmp_path):
    import time as _t

    db = Database(tmp_path / "test_overlap_reconcile.db")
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

    # Basket 1 & Basket 2 BOTH hold SOL/USDT:USDT LONG (overlapping same-side positions)
    b1 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="long",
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
            direction="long",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=True,
            tp_sl_multiplier=2.0,
            entry_mode="market",
        )
    )

    leg1 = b1.legs[0]
    leg2 = b2.legs[0]
    for leg in (leg1, leg2):
        await db.update_leg(leg.id, {"opened_at": _t.time() - 120.0})

    # Simulate Basket 1's SL firing on BloFin while Basket 2's contracts remain open!
    async def open_pos_only_b2(symbols=None, raise_on_error=False):
        return [{"symbol": "SOL/USDT:USDT", "side": "long", "contracts": leg2.contracts}]

    async def filled_order_for_b1(symbol: str, sl_order_id=None, tp_order_id=None):
        if sl_order_id == leg1.sl_order_id:
            return {
                "reason": "SL",
                "order_id": "ORD-SL-1",
                "algo_id": leg1.sl_order_id,
                "avg_price": 139.5,
                "filled_size": leg1.contracts,
                "fee_usd": 0.50,
                "closed_at_ts": _t.time() - 10.0,
            }
        return None

    adapter.fetch_open_positions = open_pos_only_b2  # type: ignore[attr-defined]
    adapter.fetch_filled_close_order = filled_order_for_b1  # type: ignore[attr-defined]
    adapter.calls.clear()

    closed_n = await executor.reconcile_open_live_legs()
    assert closed_n == 1

    b1_after = await executor.get_enriched_basket(b1.id)
    b2_after = await executor.get_enriched_basket(b2.id)
    assert b1_after.status == "CLOSED"
    assert b1_after.legs[0].status == "CLOSED"
    assert b1_after.legs[0].realized_pnl_usd < 0.0
    # Sibling Basket 2 must remain completely OPEN and its SL must NOT be cancelled!
    assert b2_after.status == "OPEN"
    assert b2_after.legs[0].status == "OPEN"
    assert b2_after.legs[0].remaining_contracts == pytest.approx(leg2.contracts)
    assert not any(leg2.sl_order_id in c for c in adapter.calls)
    # Basket 1's leftover TP order WAS cleaned up
    assert any(leg1.tp_order_id in c for c in adapter.calls)
    await db.close()


@pytest.mark.asyncio
async def test_overlapping_baskets_preserve_individual_entry_and_pnl_instead_of_merged_history(tmp_path):
    db = Database(tmp_path / "test_overlap_pnl.db")
    await db.connect()
    settings = Settings(
        dry_run=False,
        blofin_api_key="k",
        blofin_secret="s",
        blofin_password="p",
        chase_poll_sec=0.3,
        chase_timeout_sec=3.0,
    )
    adapter = MockAdapter(fill_limit_immediately=True)
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    # Basket 1 shorts SUI @ 3.00, then price drops and Basket 2 shorts SUI @ 2.80
    adapter._prices["SUI/USDT:USDT"] = 3.00
    b1 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SUI/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )
    adapter._prices["SUI/USDT:USDT"] = 2.80
    b2 = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SUI/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_tp_enabled=False,
            entry_mode="market",
        )
    )

    # BloFin's positions-history returns a MERGED entry (2.90) and partial PnL (+$3.00)
    async def fake_merged_hist(**kwargs):
        return {
            "realized_pnl_usd": 3.00,
            "open_avg_price": 2.90,
            "close_avg_price": 2.80,
            "fee_usd": -0.20,
            "closed_at_ts": 1_700_000_100.0,
        }

    adapter.fetch_closed_position_pnl = fake_merged_hist  # type: ignore[attr-defined]

    # Close Basket 1 @ 2.80 (true profit ~$94 on ~476 contracts @ 3.00->2.80, NOT merged $3.00!)
    c1 = await executor.close_basket(b1.id, close_mode="limit_chase")
    c2 = await executor.close_basket(b2.id, close_mode="limit_chase")
    assert c1.legs[0].entry_price == pytest.approx(3.00)
    assert c2.legs[0].entry_price == pytest.approx(2.80)
    assert c1.legs[0].realized_pnl_usd > 80.0
    assert abs(c2.legs[0].realized_pnl_usd) < 2.0

    # Running Sync BloFin PnL must NOT overwrite overlapping legs with merged 2.90 / $3.00!
    res = await executor.sync_live_baskets_with_exchange()
    assert res["updated_legs"] == 0
    b1_after = await executor.get_enriched_basket(b1.id)
    assert b1_after.legs[0].entry_price == pytest.approx(3.00)
    assert b1_after.legs[0].realized_pnl_usd > 80.0
    await db.close()
