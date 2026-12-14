"""Unit tests for the live 3F signal evaluator and Auto-BE / Trail / Scale-50% watcher."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.db import Database
from app.models import ExecuteBasketRequest
from app.services.executor import BasketExecutor
from app.services.scanner import MarketScanner
from app.services.signals import evaluate_3f_signal
from tests.test_safety_and_executor import MockAdapter


def test_3f_signal_long_short_flat_and_weekend():
    monday = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)  # Monday
    saturday = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)  # Saturday

    # Strong uptrend -> EMA8 > EMA21 > D20, price > POC
    up_closes = np.linspace(40_000.0, 52_000.0, 180)
    # 1) All 4 bullish gates + Monday -> LONG actionable
    s_long = evaluate_3f_signal("binance", up_closes, 48_000.0, True, True, now_utc=monday)
    assert s_long.signal == "LONG"
    assert s_long.actionable is True

    # 2) Same uptrend on Saturday -> LONG but actionable=False
    s_wknd = evaluate_3f_signal("binance", up_closes, 48_000.0, True, True, now_utc=saturday)
    assert s_wknd.signal == "LONG"
    assert s_wknd.actionable is False

    # 3) Same uptrend but Eco Gate missing SOL/BTC -> FLAT (avoids BTC dominance squeeze)
    s_blocked = evaluate_3f_signal("binance", up_closes, 48_000.0, True, False, now_utc=monday)
    assert s_blocked.signal == "FLAT"
    assert s_blocked.actionable is False

    # 4) Strong downtrend -> BTC < D20, 4H 8 < 21, BTC < POC -> SHORT actionable (even without eco gate)
    dn_closes = np.linspace(55_000.0, 42_000.0, 180)
    s_short = evaluate_3f_signal("binance", dn_closes, 47_000.0, False, False, now_utc=monday)
    assert s_short.signal == "SHORT"
    assert s_short.actionable is True


@pytest.mark.asyncio
async def test_auto_trail_7pct_and_scale50_be_watcher(tmp_path: Path):
    db = Database(tmp_path / "watcher.db")
    await db.connect()
    settings = Settings(dry_run=True)
    adapter = MockAdapter()
    scanner = MarketScanner(adapter=adapter, settings=settings)  # type: ignore[arg-type]
    executor = BasketExecutor(adapter=adapter, db=db, scanner=scanner, settings=settings)  # type: ignore[arg-type]

    # 1) Open LONG basket with auto_manage_mode='trail_7' (SOL=150, SUI=3.0)
    b_trail = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT", "SUI/USDT:USDT"],
            direction="long",
            sl_pct=7.0,
            leverage=7,
            auto_manage_mode="trail_7",
        )
    )
    assert b_trail.auto_manage_mode == "trail_7"

    # Price only +3% -> below +1R (+7%), watcher should NOT move SL yet
    adapter._prices["SOL/USDT:USDT"] = 154.5
    adapter._prices["SUI/USDT:USDT"] = 3.09
    actions = await executor.check_auto_manage_tick()
    assert actions == 0

    # SOL jumps +8% (162.0 -> hits +1R), SUI stays +3% -> SOL activates trail & moves SL to BE+0.1%
    adapter._prices["SOL/USDT:USDT"] = 162.0
    actions = await executor.check_auto_manage_tick()
    assert actions == 1
    b_after = await executor.get_enriched_basket(b_trail.id)
    sol_leg = next(l for l in b_after.legs if l.base == "SOL")
    sui_leg = next(l for l in b_after.legs if l.base == "SUI")
    assert sol_leg.trail_active is True
    assert sol_leg.be_moved is True
    assert sol_leg.sl_price >= sol_leg.entry_price
    assert sui_leg.trail_active is False

    # SOL surges to +20% (180.0) -> trailing SL must ratchet up to 180 * 0.93 = 167.4!
    adapter._prices["SOL/USDT:USDT"] = 180.0
    actions = await executor.check_auto_manage_tick()
    assert actions == 1
    b_after2 = await executor.get_enriched_basket(b_trail.id)
    sol_leg2 = next(l for l in b_after2.legs if l.base == "SOL")
    assert abs(sol_leg2.sl_price - 167.4) < 0.05

    # Close trail basket cleanly
    await executor.close_basket(b_trail.id)

    # 2) Open SHORT basket with auto_manage_mode='scale50_be'
    adapter._prices["SOL/USDT:USDT"] = 150.0
    adapter._prices["SUI/USDT:USDT"] = 3.0
    b_sc = await executor.execute_basket(
        ExecuteBasketRequest(
            symbols=["SOL/USDT:USDT"],
            direction="short",
            sl_pct=7.0,
            leverage=7,
            auto_manage_mode="scale50_be",
        )
    )
    init_qty = b_sc.legs[0].remaining_contracts

    # SOL drops -8% (138.0 -> +8% gain on short >= +1R) -> scales out 50% & moves SL to BE!
    adapter._prices["SOL/USDT:USDT"] = 138.0
    actions = await executor.check_auto_manage_tick()
    assert actions == 1
    b_sc_after = await executor.get_enriched_basket(b_sc.id)
    leg = b_sc_after.legs[0]
    assert leg.scaled_out is True
    assert leg.be_moved is True
    assert leg.remaining_contracts < init_qty
    assert leg.sl_price <= leg.entry_price
    assert leg.realized_pnl_usd > 0
    await db.close()
