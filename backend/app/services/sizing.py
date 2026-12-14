"""Equal-margin fixed-risk basket sizing, SL/TP calculation, and safety checks."""

from __future__ import annotations

import math
from typing import Optional

from app.config import Settings
from app.exchange.base import MarketSpec, assert_not_btc, extract_base_asset, is_btc_symbol
from app.models import PreviewLeg, SizingPreviewRequest, SizingPreviewResponse

# BloFin regular-tier fees (round-trip = 2x)
MAKER_FEE_RATE = 0.0002
TAKER_FEE_RATE = 0.0006
CONSERVATIVE_ALT_MMR = 0.01  # 1.0% conservative maintenance margin estimate for alt perps


def round_contracts_down(raw_contracts: float, step: float) -> float:
    if step <= 0:
        return round(raw_contracts, 4)
    floored = math.floor(raw_contracts / step + 1e-9) * step
    return round(floored, 6)


def compute_sl_tp_prices(
    entry_price: float,
    direction: str,
    sl_pct: float,
    auto_tp_enabled: bool,
    tp_sl_multiplier: float,
) -> tuple[float, Optional[float]]:
    sl_frac = sl_pct / 100.0
    tp_frac = (sl_pct * tp_sl_multiplier) / 100.0
    if direction == "long":
        sl_price = entry_price * (1.0 - sl_frac)
        tp_price = entry_price * (1.0 + tp_frac) if auto_tp_enabled else None
    else:
        sl_price = entry_price * (1.0 + sl_frac)
        tp_price = entry_price * (1.0 - tp_frac) if auto_tp_enabled else None
    return sl_price, tp_price


def build_basket_preview(
    req: SizingPreviewRequest,
    settings: Settings,
    equity_usdt: float,
    equity_source: str,
    prices: dict[str, float],
    specs: dict[str, MarketSpec],
    token_warnings: Optional[dict[str, list[str]]] = None,
) -> SizingPreviewResponse:
    """Compute exact equal-margin per-coin sizing and enforce safety guardrails."""
    blocking_errors: list[str] = []
    token_warnings = token_warnings or {}

    # 1. Hard BTC blacklist check
    for sym in req.symbols:
        if is_btc_symbol(sym):
            assert_not_btc(sym, action="preview_basket")

    # Deduplicate preserving order
    symbols = list(dict.fromkeys(req.symbols))
    n = len(symbols)
    if n == 0:
        blocking_errors.append("Select at least 1 altcoin.")

    # 2. Hard total risk guardrail
    if req.total_risk_pct > settings.max_total_risk_pct:
        blocking_errors.append(
            f"Requested total risk ({req.total_risk_pct:.2f}%) exceeds server cap "
            f"MAX_TOTAL_RISK_PCT ({settings.max_total_risk_pct:.2f}%)."
        )

    # 3. Liquidation safety check (isolated margin = 100 / leverage)
    est_liq_dist_pct = max(0.0, (1.0 / req.leverage - CONSERVATIVE_ALT_MMR) * 100.0)
    if req.sl_pct >= est_liq_dist_pct - 0.5:
        blocking_errors.append(
            f"Stop-loss ({req.sl_pct:.1f}%) is too close to estimated {req.leverage}x isolated "
            f"liquidation (~{est_liq_dist_pct:.1f}%). Lower leverage or tighten SL."
        )

    target_total_risk_usd = equity_usdt * (req.total_risk_pct / 100.0)
    per_coin_risk_usd = target_total_risk_usd / max(1, n)
    sl_frac = req.sl_pct / 100.0
    target_notional_per_coin = per_coin_risk_usd / sl_frac

    legs: list[PreviewLeg] = []
    actual_total_notional = 0.0
    actual_total_margin = 0.0
    actual_total_risk = 0.0

    for sym in symbols:
        price = float(prices.get(sym) or 0.0)
        spec = specs.get(sym)
        base = spec.base if spec else extract_base_asset(sym)
        contract_size = spec.contract_size if spec else 1.0
        min_contracts = spec.min_contracts if spec else 1.0
        step = spec.amount_step if spec else min_contracts

        leg_warnings = list(token_warnings.get(sym, []))
        valid = True

        if price <= 0:
            valid = False
            leg_warnings.append("Missing live price.")
            blocking_errors.append(f"{base}: missing live price.")
            contracts = 0.0
            notional = 0.0
        else:
            raw_contracts = target_notional_per_coin / (price * contract_size)
            contracts = round_contracts_down(raw_contracts, step)
            if contracts < min_contracts:
                # Check if min_contracts is reasonably close (<= 1.5x target), otherwise block
                min_notional = min_contracts * contract_size * price
                if min_notional <= target_notional_per_coin * 1.5:
                    contracts = min_contracts
                    leg_warnings.append(
                        f"Rounded up to BloFin min size ({min_contracts} contracts = ${min_notional:.2f})."
                    )
                else:
                    valid = False
                    leg_warnings.append(
                        f"Target notional (${target_notional_per_coin:.2f}) is below BloFin min (${min_notional:.2f})."
                    )
                    blocking_errors.append(
                        f"{base}: target notional ${target_notional_per_coin:.2f} < min ${min_notional:.2f}."
                    )
            notional = contracts * contract_size * price

        margin = notional / req.leverage if req.leverage > 0 else 0.0
        risk_usd = notional * sl_frac
        sl_price, tp_price = (
            compute_sl_tp_prices(
                price,
                req.direction,
                req.sl_pct,
                req.auto_tp_enabled,
                req.tp_sl_multiplier,
            )
            if price > 0
            else (0.0, None)
        )

        # Round-trip fee estimates
        est_maker_fee = notional * MAKER_FEE_RATE * 2.0
        est_taker_fee = notional * TAKER_FEE_RATE * 2.0

        actual_total_notional += notional
        actual_total_margin += margin
        actual_total_risk += risk_usd

        legs.append(
            PreviewLeg(
                symbol=sym,
                base=base,
                direction=req.direction,
                price=price,
                contracts=contracts,
                contract_size=contract_size,
                notional_usd=round(notional, 2),
                isolated_margin_usd=round(margin, 2),
                risk_usd=round(risk_usd, 2),
                sl_price=sl_price,
                tp_price=tp_price,
                est_maker_fee_usd=round(est_maker_fee, 4),
                est_taker_fee_usd=round(est_taker_fee, 4),
                est_liq_distance_pct=round(est_liq_dist_pct, 2),
                warnings=leg_warnings,
                valid=valid,
            )
        )

    # 4. Hard margin cap check (if configured > 0)
    if (
        settings.max_basket_margin_usdt > 0
        and actual_total_margin > settings.max_basket_margin_usdt
    ):
        blocking_errors.append(
            f"Total isolated margin (${actual_total_margin:.2f}) exceeds MAX_BASKET_MARGIN_USDT "
            f"(${settings.max_basket_margin_usdt:.2f})."
        )

    margin_pct_eq = (actual_total_margin / equity_usdt * 100.0) if equity_usdt > 0 else 0.0

    return SizingPreviewResponse(
        direction=req.direction,
        equity_usdt=round(equity_usdt, 2),
        equity_source=equity_source,  # type: ignore[arg-type]
        total_risk_pct=round((actual_total_risk / equity_usdt * 100.0) if equity_usdt > 0 else 0.0, 3),
        total_risk_usd=round(actual_total_risk, 2),
        total_notional_usd=round(actual_total_notional, 2),
        total_margin_usd=round(actual_total_margin, 2),
        margin_pct_of_equity=round(margin_pct_eq, 2),
        sl_pct=req.sl_pct,
        leverage=req.leverage,
        auto_tp_enabled=req.auto_tp_enabled,
        tp_sl_multiplier=req.tp_sl_multiplier,
        entry_mode=req.entry_mode,
        dry_run=settings.dry_run,
        legs=legs,
        blocking_errors=blocking_errors,
    )
