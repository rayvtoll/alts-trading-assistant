"""Unit tests for equal-margin 1% total risk sizing, 7x leverage, and BTC hard-blacklist."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.exchange.base import ForbiddenSymbolError, MarketSpec
from app.models import SizingPreviewRequest
from app.services.sizing import build_basket_preview


def _specs_and_prices():
    syms = [
        ("SOL/USDT:USDT", "SOL", 150.0, 0.1, 0.1, 0.1),
        ("ETH/USDT:USDT", "ETH", 3000.0, 0.01, 0.1, 0.1),
        ("SUI/USDT:USDT", "SUI", 3.0, 1.0, 1.0, 1.0),
        ("AVAX/USDT:USDT", "AVAX", 30.0, 0.1, 1.0, 1.0),
        ("DOGE/USDT:USDT", "DOGE", 0.25, 10.0, 1.0, 1.0),
    ]
    prices = {}
    specs = {}
    for sym, base, px, cs, minc, step in syms:
        prices[sym] = px
        specs[sym] = MarketSpec(
            symbol=sym,
            base=base,
            contract_size=cs,
            min_contracts=minc,
            amount_step=step,
            price_precision=0.01,
        )
    return [s[0] for s in syms], prices, specs


def test_equal_margin_1pct_risk_7pct_sl_7x_leverage():
    settings = Settings(dry_run=True, max_total_risk_pct=2.5)
    symbols, prices, specs = _specs_and_prices()

    req = SizingPreviewRequest(
        symbols=symbols,
        direction="long",
        total_risk_pct=1.0,
        sl_pct=7.0,
        leverage=7,
        auto_tp_enabled=False,  # User default OFF
        tp_sl_multiplier=2.0,
    )
    prev = build_basket_preview(
        req=req,
        settings=settings,
        equity_usdt=10_000.0,
        equity_source="dry_run_default",
        prices=prices,
        specs=specs,
    )

    assert not prev.blocking_errors
    assert len(prev.legs) == 5
    # 1% of $10,000 = $100 total risk -> $20 risk per coin -> $285.71 notional -> ~$40.82 margin per coin
    assert 90.0 <= prev.total_risk_usd <= 101.0
    assert 1300.0 <= prev.total_notional_usd <= 1450.0
    assert 185.0 <= prev.total_margin_usd <= 210.0
    assert prev.margin_pct_of_equity < 2.2  # Leaves ~98% margin free for BTC bot
    for leg in prev.legs:
        assert leg.tp_price is None  # auto_tp_enabled=False
        assert abs(leg.sl_price - leg.price * 0.93) < 1e-6
        assert leg.est_liq_distance_pct > 12.0  # Safe buffer beyond 7% SL


def test_auto_tp_enabled_at_2x_sl_short():
    settings = Settings(dry_run=True)
    symbols, prices, specs = _specs_and_prices()
    req = SizingPreviewRequest(
        symbols=symbols[:2],
        direction="short",
        total_risk_pct=1.0,
        sl_pct=7.0,
        leverage=7,
        auto_tp_enabled=True,
        tp_sl_multiplier=2.0,
    )
    prev = build_basket_preview(
        req=req,
        settings=settings,
        equity_usdt=10_000.0,
        equity_source="dry_run_default",
        prices=prices,
        specs=specs,
    )
    assert not prev.blocking_errors
    for leg in prev.legs:
        assert abs(leg.sl_price - leg.price * 1.07) < 1e-6
        assert leg.tp_price is not None
        assert abs(leg.tp_price - leg.price * 0.86) < 1e-6


def test_btc_hard_blacklist_raises_forbidden():
    settings = Settings(dry_run=True)
    _, prices, specs = _specs_and_prices()
    req = SizingPreviewRequest(
        symbols=["BTC/USDT:USDT", "SOL/USDT:USDT"],
        direction="long",
    )
    with pytest.raises(ForbiddenSymbolError):
        build_basket_preview(
            req=req,
            settings=settings,
            equity_usdt=10_000.0,
            equity_source="dry_run_default",
            prices=prices,
            specs=specs,
        )


def test_excessive_risk_or_sl_near_liquidation_blocked():
    settings = Settings(dry_run=True, max_total_risk_pct=2.0)
    symbols, prices, specs = _specs_and_prices()
    req = SizingPreviewRequest(
        symbols=symbols,
        direction="long",
        total_risk_pct=4.0,  # exceeds 2.0% cap
        sl_pct=9.5,  # too close to 10x isolated liq
        leverage=10,
    )
    prev = build_basket_preview(
        req=req,
        settings=settings,
        equity_usdt=10_000.0,
        equity_source="dry_run_default",
        prices=prices,
        specs=specs,
    )
    assert len(prev.blocking_errors) >= 2
