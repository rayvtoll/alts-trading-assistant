"""Concurrent multi-leg basket executor (Limit Chase + Market fallback), mandatory SL, optional n×SL TP, and active basket manager."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

from app.config import Settings
from app.db import Database
from app.exchange.base import assert_not_btc
from app.exchange.blofin import BloFinAdapter
from app.models import (
    BasketLegRecord,
    BasketRecord,
    ExecuteBasketRequest,
    PreviewLeg,
    SizingPreviewResponse,
)
from app.services.scanner import MarketScanner
from app.services.sizing import build_basket_preview, compute_sl_tp_prices, round_contracts_down

logger = logging.getLogger(__name__)

BE_FEE_BUFFER_PCT = 0.0010  # 0.10% buffer beyond entry so BE covers round-trip fees


class BasketExecutor:
    def __init__(
        self,
        adapter: BloFinAdapter,
        db: Database,
        scanner: MarketScanner,
        settings: Settings,
    ) -> None:
        self.adapter = adapter
        self.db = db
        self.scanner = scanner
        self.settings = settings

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------

    async def preview_basket(self, req: Any) -> SizingPreviewResponse:
        await self.adapter.initialize()

        if req.equity_override_usdt is not None:
            equity = float(req.equity_override_usdt)
            equity_source = "manual_override"
        else:
            equity, equity_source = await self.adapter.fetch_account_equity_usdt()

        token_map = self.scanner.get_token_map()
        prices: dict[str, float] = {}
        specs = {}
        warnings_map: dict[str, list[str]] = {}

        # Fetch fresh live prices for the selected symbols
        async def fetch_px(sym: str) -> tuple[str, float]:
            try:
                tob = await self.adapter.fetch_top_of_book(sym)
                return sym, tob.last
            except Exception:
                tm = token_map.get(sym)
                return sym, (tm.price if tm else 0.0)

        px_results = await asyncio.gather(*(fetch_px(s) for s in req.symbols))
        for sym, px in px_results:
            prices[sym] = px
            spec = self.adapter.get_market_spec(sym)
            if spec:
                specs[sym] = spec
            if sym in token_map:
                warnings_map[sym] = list(token_map[sym].warnings)

        return build_basket_preview(
            req=req,
            settings=self.settings,
            equity_usdt=equity,
            equity_source=equity_source,
            prices=prices,
            specs=specs,
            token_warnings=warnings_map,
        )

    # ------------------------------------------------------------------
    # Execute Basket (Concurrent Multi-Leg)
    # ------------------------------------------------------------------

    async def execute_basket(self, req: ExecuteBasketRequest) -> BasketRecord:
        preview = await self.preview_basket(req)
        if preview.blocking_errors:
            raise ValueError("; ".join(preview.blocking_errors))

        # Safety check: verify BTC is never in the list
        for leg in preview.legs:
            assert_not_btc(leg.symbol, action="execute_basket")

        # In live mode, require credentials and warn if Hedge Mode was confirmed false
        if not self.settings.dry_run:
            if not self.settings.has_credentials:
                raise RuntimeError("DRY_RUN=false but BloFin API credentials are missing in .env.")
            hm = self.adapter.hedge_mode_status
            if hm.get("checked") and hm.get("is_hedge") is False:
                raise RuntimeError(
                    f"Blocked live execution: BloFin account is in '{hm.get('mode')}', expected Hedge Mode ('long_short_mode')."
                )

        basket_id = await self.db.create_basket(
            direction=req.direction,
            dry_run=self.settings.dry_run,
            leverage=req.leverage,
            sl_pct=req.sl_pct,
            tp_sl_multiplier=req.tp_sl_multiplier if req.auto_tp_enabled else None,
            auto_manage_mode=req.auto_manage_mode,
            note=req.note,
        )

        chase_timeout = req.chase_timeout_sec or self.settings.chase_timeout_sec
        chase_drift = req.chase_max_drift_pct or self.settings.chase_max_drift_pct
        chase_fallback = (
            req.chase_fallback_market
            if req.chase_fallback_market is not None
            else self.settings.chase_fallback_market
        )

        await self.db.log_audit(
            "BASKET_EXECUTE_START",
            {
                "dry_run": self.settings.dry_run,
                "direction": req.direction,
                "symbols": [l.symbol for l in preview.legs],
                "leverage": req.leverage,
                "sl_pct": req.sl_pct,
                "auto_tp_enabled": req.auto_tp_enabled,
                "tp_sl_multiplier": req.tp_sl_multiplier,
                "auto_manage_mode": req.auto_manage_mode,
                "entry_mode": req.entry_mode,
            },
            basket_id=basket_id,
        )

        # Execute all selected legs concurrently
        await asyncio.gather(
            *(
                self._execute_single_leg(
                    basket_id=basket_id,
                    leg=leg,
                    leverage=req.leverage,
                    sl_pct=req.sl_pct,
                    auto_tp_enabled=req.auto_tp_enabled,
                    tp_sl_multiplier=req.tp_sl_multiplier,
                    entry_mode=req.entry_mode,
                    chase_timeout=chase_timeout,
                    chase_drift=chase_drift,
                    chase_fallback=chase_fallback,
                )
                for leg in preview.legs
            )
        )

        # Recompute actual basket totals from filled legs
        b_raw = await self.db.get_basket(basket_id)
        if b_raw:
            tot_margin = sum(
                l["isolated_margin_usd"] for l in b_raw["legs"] if l["status"] in ("OPEN", "UNPROTECTED")
            )
            tot_notional = sum(
                l["notional_usd"] for l in b_raw["legs"] if l["status"] in ("OPEN", "UNPROTECTED")
            )
            await self.db.update_basket_totals(basket_id, round(tot_margin, 2), round(tot_notional, 2))
            await self.db.refresh_basket_status(basket_id)

        return await self.get_enriched_basket(basket_id)

    async def _execute_single_leg(
        self,
        basket_id: int,
        leg: PreviewLeg,
        leverage: int,
        sl_pct: float,
        auto_tp_enabled: bool,
        tp_sl_multiplier: float,
        entry_mode: str,
        chase_timeout: float,
        chase_drift: float,
        chase_fallback: bool,
    ) -> None:
        sym = leg.symbol
        direction = leg.direction
        assert_not_btc(sym, action="execute_single_leg")
        now = time.time()

        # ---------------- DRY RUN SIMULATION ----------------
        if self.settings.dry_run:
            try:
                tob = await self.adapter.fetch_top_of_book(sym)
                if entry_mode == "limit_chase":
                    fill_price = tob.bid if direction == "long" else tob.ask
                    mode_used = "dry_run_limit_chase"
                else:
                    fill_price = tob.ask if direction == "long" else tob.bid
                    mode_used = "dry_run_market"
                if fill_price <= 0:
                    fill_price = leg.price
            except Exception:
                fill_price = leg.price
                mode_used = f"dry_run_{entry_mode}"

            sl_px, tp_px = compute_sl_tp_prices(
                fill_price, direction, sl_pct, auto_tp_enabled, tp_sl_multiplier
            )
            sl_px = self.adapter.format_price(sym, sl_px)
            tp_px = self.adapter.format_price(sym, tp_px) if tp_px else None
            notional = round(leg.contracts * leg.contract_size * fill_price, 2)
            margin = round(notional / leverage, 2)

            await self.db.create_leg(
                {
                    "basket_id": basket_id,
                    "symbol": sym,
                    "base": leg.base,
                    "direction": direction,
                    "status": "OPEN",
                    "entry_mode_used": mode_used,
                    "contracts": leg.contracts,
                    "remaining_contracts": leg.contracts,
                    "contract_size": leg.contract_size,
                    "entry_price": fill_price,
                    "notional_usd": notional,
                    "isolated_margin_usd": margin,
                    "leverage": leverage,
                    "sl_price": sl_px,
                    "sl_order_id": f"DRY-SL-{int(now * 1000)}",
                    "sl_protected": 1,
                    "sl_error": None,
                    "tp_price": tp_px,
                    "tp_order_id": f"DRY-TP-{int(now * 1000)}" if tp_px else None,
                    "be_moved": 0,
                    "scaled_out": 0,
                    "realized_pnl_usd": 0.0,
                    "opened_at": now,
                }
            )
            await self.db.log_audit(
                "LEG_OPENED_DRY_RUN",
                {
                    "contracts": leg.contracts,
                    "entry_price": fill_price,
                    "sl_price": sl_px,
                    "tp_price": tp_px,
                    "mode": mode_used,
                },
                symbol=sym,
                basket_id=basket_id,
            )
            return

        # ---------------- LIVE BLOFIN EXECUTION ----------------
        try:
            await self.adapter.set_isolated_leverage(sym, direction, leverage)

            if entry_mode == "limit_chase":
                filled_contracts, avg_price, mode_used = await self._run_limit_chase(
                    symbol=sym,
                    direction=direction,
                    target_contracts=leg.contracts,
                    timeout_sec=chase_timeout,
                    max_drift_pct=chase_drift,
                    fallback_market=chase_fallback,
                )
            else:
                order = await self.adapter.place_market_order(
                    sym, direction, leg.contracts, reduce_only=False
                )
                filled_contracts = float(order.get("filled") or order.get("amount") or leg.contracts)
                avg_price = float(order.get("average") or order.get("price") or leg.price)
                mode_used = "market"

            if filled_contracts <= 0:
                await self.db.create_leg(
                    {
                        "basket_id": basket_id,
                        "symbol": sym,
                        "base": leg.base,
                        "direction": direction,
                        "status": "FAILED",
                        "entry_mode_used": mode_used,
                        "contracts": 0.0,
                        "remaining_contracts": 0.0,
                        "contract_size": leg.contract_size,
                        "entry_price": leg.price,
                        "notional_usd": 0.0,
                        "isolated_margin_usd": 0.0,
                        "leverage": leverage,
                        "sl_price": None,
                        "sl_order_id": None,
                        "sl_protected": 0,
                        "sl_error": "Unfilled (0 contracts filled).",
                        "tp_price": None,
                        "tp_order_id": None,
                        "be_moved": 0,
                        "scaled_out": 0,
                        "realized_pnl_usd": 0.0,
                        "opened_at": now,
                    }
                )
                return

            # Compute exact SL & optional TP from ACTUAL fill price
            sl_px, tp_px = compute_sl_tp_prices(
                avg_price, direction, sl_pct, auto_tp_enabled, tp_sl_multiplier
            )
            sl_px = self.adapter.format_price(sym, sl_px)
            tp_px = self.adapter.format_price(sym, tp_px) if tp_px else None

            # Mandatory Auto-SL with 3 rapid retries
            sl_order_id, sl_err = await self._attach_sl_with_retries(
                sym, direction, filled_contracts, sl_px, retries=3
            )
            sl_protected = sl_order_id is not None

            # Optional Auto-TP (only when user toggled ON)
            tp_order_id: Optional[str] = None
            if tp_px is not None:
                try:
                    tp_ord = await self.adapter.place_take_profit(
                        sym, direction, filled_contracts, tp_px
                    )
                    tp_order_id = str(tp_ord.get("id") or "")
                except Exception as tp_exc:
                    logger.warning("Optional TP placement failed for %s: %s", sym, tp_exc)

            notional = round(filled_contracts * leg.contract_size * avg_price, 2)
            margin = round(notional / leverage, 2)
            status = "OPEN" if sl_protected else "UNPROTECTED"

            leg_id = await self.db.create_leg(
                {
                    "basket_id": basket_id,
                    "symbol": sym,
                    "base": leg.base,
                    "direction": direction,
                    "status": status,
                    "entry_mode_used": mode_used,
                    "contracts": filled_contracts,
                    "remaining_contracts": filled_contracts,
                    "contract_size": leg.contract_size,
                    "entry_price": avg_price,
                    "notional_usd": notional,
                    "isolated_margin_usd": margin,
                    "leverage": leverage,
                    "sl_price": sl_px,
                    "sl_order_id": sl_order_id,
                    "sl_protected": 1 if sl_protected else 0,
                    "sl_error": sl_err,
                    "tp_price": tp_px,
                    "tp_order_id": tp_order_id,
                    "be_moved": 0,
                    "scaled_out": 0,
                    "realized_pnl_usd": 0.0,
                    "opened_at": now,
                }
            )

            # User preference: leave open + raise prominent red alert banner if SL fails!
            if not sl_protected:
                msg = (
                    f"CRITICAL: {leg.base} {direction.upper()} filled ({filled_contracts}c @ ${avg_price}) "
                    f"but 7% SL (${sl_px}) FAILED after 3 retries: {sl_err}. "
                    f"Position left OPEN — click Retry SL or Emergency Close!"
                )
                await self.db.create_alert(
                    severity="CRITICAL",
                    message=msg,
                    symbol=sym,
                    basket_id=basket_id,
                    leg_id=leg_id,
                )
                await self.db.log_audit("SL_ATTACH_FAILED", {"error": sl_err, "sl_price": sl_px}, symbol=sym, basket_id=basket_id)
            else:
                await self.db.log_audit(
                    "LEG_OPENED_LIVE",
                    {
                        "contracts": filled_contracts,
                        "entry_price": avg_price,
                        "sl_price": sl_px,
                        "sl_order_id": sl_order_id,
                        "tp_price": tp_px,
                        "mode": mode_used,
                    },
                    symbol=sym,
                    basket_id=basket_id,
                )

        except Exception as exc:
            logger.exception("Leg execution failed for %s: %s", sym, exc)
            await self.db.create_leg(
                {
                    "basket_id": basket_id,
                    "symbol": sym,
                    "base": leg.base,
                    "direction": direction,
                    "status": "FAILED",
                    "entry_mode_used": entry_mode,
                    "contracts": 0.0,
                    "remaining_contracts": 0.0,
                    "contract_size": leg.contract_size,
                    "entry_price": leg.price,
                    "notional_usd": 0.0,
                    "isolated_margin_usd": 0.0,
                    "leverage": leverage,
                    "sl_price": None,
                    "sl_order_id": None,
                    "sl_protected": 0,
                    "sl_error": str(exc),
                    "tp_price": None,
                    "tp_order_id": None,
                    "be_moved": 0,
                    "scaled_out": 0,
                    "realized_pnl_usd": 0.0,
                    "opened_at": now,
                }
            )
            await self.db.create_alert(
                severity="WARNING",
                message=f"Execution failed for {leg.base}: {exc}",
                symbol=sym,
                basket_id=basket_id,
            )

    async def _run_limit_chase(
        self,
        symbol: str,
        direction: str,
        target_contracts: float,
        timeout_sec: float,
        max_drift_pct: float,
        fallback_market: bool,
    ) -> tuple[float, float, str]:
        """Chase best bid/ask with postOnly limit orders, falling back to market on timeout/drift."""
        assert_not_btc(symbol, action="limit_chase")
        start_ts = time.time()
        tob = await self.adapter.fetch_top_of_book(symbol)
        anchor_price = tob.bid if direction == "long" else tob.ask

        total_filled = 0.0
        weighted_px_sum = 0.0
        active_order_id: Optional[str] = None
        active_price: Optional[float] = None
        spec = self.adapter.get_market_spec(symbol)
        min_c = spec.min_contracts if spec else 1.0
        step = spec.amount_step if spec else min_c

        while time.time() - start_ts < timeout_sec:
            remaining = round_contracts_down(target_contracts - total_filled, step)
            if remaining < min_c:
                break

            tob = await self.adapter.fetch_top_of_book(symbol)
            desired_px = self.adapter.format_price(
                symbol, tob.bid if direction == "long" else tob.ask
            )

            # Check drift away from initial anchor price
            drift_pct = (
                ((desired_px - anchor_price) / anchor_price * 100.0)
                if direction == "long"
                else ((anchor_price - desired_px) / anchor_price * 100.0)
            )
            if drift_pct > max_drift_pct:
                if active_order_id:
                    await self.adapter.cancel_order_safe(active_order_id, symbol)
                    try:
                        st = await self.adapter.fetch_order_status(active_order_id, symbol)
                        f_qty = float(st.get("filled") or 0.0)
                        f_px = float(st.get("average") or active_price or desired_px)
                        if f_qty > 0:
                            total_filled += f_qty
                            weighted_px_sum += f_qty * f_px
                    except Exception:
                        pass
                    active_order_id = None
                break

            # Place or re-quote if top-of-book moved
            if active_order_id is None:
                try:
                    ord_res = await self.adapter.place_post_only_limit(
                        symbol, direction, remaining, desired_px
                    )
                    active_order_id = str(ord_res.get("id") or "")
                    active_price = desired_px
                except Exception as exc:
                    logger.debug("postOnly limit rejected on %s (%s), retrying...", symbol, exc)
                    await asyncio.sleep(self.settings.chase_poll_sec)
                    continue

            await asyncio.sleep(self.settings.chase_poll_sec)

            # Inspect current order status
            try:
                st = await self.adapter.fetch_order_status(active_order_id, symbol)
                status_str = str(st.get("status") or "").lower()
                f_qty = float(st.get("filled") or 0.0)
                f_px = float(st.get("average") or active_price or desired_px)

                if status_str in ("closed", "filled"):
                    total_filled += f_qty
                    weighted_px_sum += f_qty * f_px
                    active_order_id = None
                    active_price = None
                    break
                if status_str in ("canceled", "cancelled", "rejected", "expired"):
                    if f_qty > 0:
                        total_filled += f_qty
                        weighted_px_sum += f_qty * f_px
                    active_order_id = None
                    active_price = None
                    continue

                # Still open: check if top-of-book moved away from our resting price
                tob_now = await self.adapter.fetch_top_of_book(symbol)
                new_px = self.adapter.format_price(
                    symbol, tob_now.bid if direction == "long" else tob_now.ask
                )
                moved_away = (
                    (direction == "long" and new_px > (active_price or 0.0))
                    or (direction == "short" and new_px < (active_price or float("inf")))
                )
                if moved_away:
                    await self.adapter.cancel_order_safe(active_order_id, symbol)
                    try:
                        st2 = await self.adapter.fetch_order_status(active_order_id, symbol)
                        f_qty2 = float(st2.get("filled") or 0.0)
                        f_px2 = float(st2.get("average") or active_price or new_px)
                        if f_qty2 > 0:
                            total_filled += f_qty2
                            weighted_px_sum += f_qty2 * f_px2
                    except Exception:
                        pass
                    active_order_id = None
                    active_price = None
            except Exception as exc:
                logger.warning("Order poll error on %s: %s", symbol, exc)

        # Clean up any still-open resting limit order after timeout
        if active_order_id is not None:
            await self.adapter.cancel_order_safe(active_order_id, symbol)
            try:
                st = await self.adapter.fetch_order_status(active_order_id, symbol)
                f_qty = float(st.get("filled") or 0.0)
                f_px = float(st.get("average") or active_price or anchor_price)
                if f_qty > 0:
                    total_filled += f_qty
                    weighted_px_sum += f_qty * f_px
            except Exception:
                pass

        # Market fallback for remaining unfilled contracts (default ON per user preference)
        rem_after = round_contracts_down(target_contracts - total_filled, step)
        used_fallback = False
        if rem_after >= min_c and fallback_market:
            mkt = await self.adapter.place_market_order(
                symbol, direction, rem_after, reduce_only=False
            )
            m_qty = float(mkt.get("filled") or mkt.get("amount") or rem_after)
            m_px = float(mkt.get("average") or mkt.get("price") or anchor_price)
            total_filled += m_qty
            weighted_px_sum += m_qty * m_px
            used_fallback = True

        avg_px = (weighted_px_sum / total_filled) if total_filled > 0 else anchor_price
        mode = "limit_chase_market_fallback" if used_fallback else "limit_chase_maker"
        return round(total_filled, 6), avg_px, mode

    async def _attach_sl_with_retries(
        self,
        symbol: str,
        direction: str,
        contracts: float,
        sl_price: float,
        retries: int = 3,
    ) -> tuple[Optional[str], Optional[str]]:
        last_err: Optional[str] = None
        for attempt in range(1, retries + 1):
            try:
                res = await self.adapter.place_stop_loss(symbol, direction, contracts, sl_price)
                return str(res.get("id") or f"SL-{int(time.time())}"), None
            except Exception as exc:
                last_err = str(exc)
                logger.warning(
                    "SL attach attempt %d/%d failed on %s: %s", attempt, retries, symbol, exc
                )
                if attempt < retries:
                    await asyncio.sleep(0.6 * attempt)
        return None, last_err

    # ------------------------------------------------------------------
    # Active Basket Management (Strictly Tracked Non-BTC Positions)
    # ------------------------------------------------------------------

    async def retry_leg_sl(self, leg_id: int) -> BasketLegRecord:
        leg = await self.db.get_leg(leg_id)
        if not leg:
            raise ValueError(f"Leg {leg_id} not found.")
        assert_not_btc(leg["symbol"], action="retry_leg_sl")
        if leg["status"] not in ("OPEN", "UNPROTECTED"):
            raise ValueError(f"Leg {leg_id} is not open (status={leg['status']}).")

        sl_px = leg["sl_price"]
        if not sl_px:
            sl_px, _ = compute_sl_tp_prices(
                leg["entry_price"], leg["direction"], self.settings.default_sl_pct, False, 2.0
            )
            sl_px = self.adapter.format_price(leg["symbol"], sl_px)

        if self.settings.dry_run:
            sl_id, err = f"DRY-SL-{int(time.time() * 1000)}", None
        else:
            sl_id, err = await self._attach_sl_with_retries(
                leg["symbol"], leg["direction"], leg["remaining_contracts"], sl_px, retries=3
            )

        if sl_id:
            await self.db.update_leg(
                leg_id,
                {
                    "status": "OPEN",
                    "sl_price": sl_px,
                    "sl_order_id": sl_id,
                    "sl_protected": 1,
                    "sl_error": None,
                },
            )
            await self.db.acknowledge_leg_alerts(leg_id)
            await self.db.log_audit(
                "SL_RETRY_SUCCESS",
                {"sl_price": sl_px, "sl_order_id": sl_id},
                symbol=leg["symbol"],
                basket_id=leg["basket_id"],
            )
        else:
            await self.db.update_leg(leg_id, {"sl_error": err})
            raise RuntimeError(f"SL retry failed for {leg['base']}: {err}")

        updated = await self.get_enriched_basket(leg["basket_id"])
        return next(l for l in updated.legs if l.id == leg_id)

    async def move_basket_to_breakeven(self, basket_id: int) -> BasketRecord:
        b = await self.db.get_basket(basket_id)
        if not b:
            raise ValueError(f"Basket {basket_id} not found.")

        for leg in b["legs"]:
            if leg["status"] not in ("OPEN", "UNPROTECTED") or leg["remaining_contracts"] <= 0:
                continue
            sym = leg["symbol"]
            assert_not_btc(sym, action="move_to_breakeven")
            sign = 1.0 if leg["direction"] == "long" else -1.0
            be_px = self.adapter.format_price(sym, leg["entry_price"] * (1.0 + sign * BE_FEE_BUFFER_PCT))

            if b["dry_run"] or self.settings.dry_run:
                await self.db.update_leg(
                    leg["id"],
                    {
                        "status": "OPEN",
                        "sl_price": be_px,
                        "sl_protected": 1,
                        "sl_error": None,
                        "be_moved": 1,
                    },
                )
            else:
                await self.adapter.cancel_symbol_tpsl(sym, leg["direction"])
                sl_id, err = await self._attach_sl_with_retries(
                    sym, leg["direction"], leg["remaining_contracts"], be_px, retries=3
                )
                if sl_id:
                    await self.db.update_leg(
                        leg["id"],
                        {
                            "status": "OPEN",
                            "sl_price": be_px,
                            "sl_order_id": sl_id,
                            "sl_protected": 1,
                            "sl_error": None,
                            "be_moved": 1,
                        },
                    )
                    await self.db.acknowledge_leg_alerts(leg["id"])
                else:
                    await self.db.update_leg(
                        leg["id"], {"status": "UNPROTECTED", "sl_protected": 0, "sl_error": err}
                    )
                    await self.db.create_alert(
                        severity="CRITICAL",
                        message=f"CRITICAL: Move-to-BE failed on {leg['base']}: {err}. Position UNPROTECTED!",
                        symbol=sym,
                        basket_id=basket_id,
                        leg_id=leg["id"],
                    )

        await self.db.log_audit("BASKET_MOVE_BE", {"basket_id": basket_id}, basket_id=basket_id)
        return await self.get_enriched_basket(basket_id)

    async def scale_out_basket(self, basket_id: int, fraction: float = 0.5) -> BasketRecord:
        b = await self.db.get_basket(basket_id)
        if not b:
            raise ValueError(f"Basket {basket_id} not found.")

        for leg in b["legs"]:
            if leg["status"] not in ("OPEN", "UNPROTECTED") or leg["remaining_contracts"] <= 0:
                continue
            sym = leg["symbol"]
            assert_not_btc(sym, action="scale_out_basket")
            spec = self.adapter.get_market_spec(sym)
            step = spec.amount_step if spec else 1.0
            min_c = spec.min_contracts if spec else 1.0

            close_qty = round_contracts_down(leg["remaining_contracts"] * fraction, step)
            rem_qty = round(leg["remaining_contracts"] - close_qty, 6)
            if close_qty < min_c or rem_qty < min_c:
                continue  # Cannot split cleanly below exchange min contract size

            tob = await self.adapter.fetch_top_of_book(sym)
            exit_px = tob.bid if leg["direction"] == "long" else tob.ask

            if not (b["dry_run"] or self.settings.dry_run):
                ord_res = await self.adapter.place_market_order(
                    sym, leg["direction"], close_qty, reduce_only=True
                )
                exit_px = float(ord_res.get("average") or ord_res.get("price") or exit_px)
                # Re-anchor SL (and TP if present) to the new remaining quantity
                await self.adapter.cancel_symbol_tpsl(sym, leg["direction"])
                if leg.get("tp_order_id"):
                    await self.adapter.cancel_order_safe(leg["tp_order_id"], sym)
                if leg.get("sl_price"):
                    sl_id, err = await self._attach_sl_with_retries(
                        sym, leg["direction"], rem_qty, leg["sl_price"], retries=3
                    )
                    if not sl_id:
                        await self.db.create_alert(
                            severity="CRITICAL",
                            message=f"CRITICAL: Re-attaching SL after 50% scale-out failed on {leg['base']}: {err}",
                            symbol=sym,
                            basket_id=basket_id,
                            leg_id=leg["id"],
                        )
                    else:
                        await self.db.update_leg(leg["id"], {"sl_order_id": sl_id, "sl_protected": 1})
                if leg.get("tp_price"):
                    try:
                        tp_ord = await self.adapter.place_take_profit(
                            sym, leg["direction"], rem_qty, leg["tp_price"]
                        )
                        await self.db.update_leg(leg["id"], {"tp_order_id": str(tp_ord.get("id") or "")})
                    except Exception:
                        pass

            sign = 1.0 if leg["direction"] == "long" else -1.0
            realized = sign * (exit_px - leg["entry_price"]) * close_qty * leg["contract_size"]
            await self.db.update_leg(
                leg["id"],
                {
                    "remaining_contracts": rem_qty,
                    "scaled_out": 1,
                    "realized_pnl_usd": round(leg["realized_pnl_usd"] + realized, 2),
                },
            )

        await self.db.log_audit(
            "BASKET_SCALE_OUT", {"fraction": fraction}, basket_id=basket_id
        )
        return await self.get_enriched_basket(basket_id)

    async def close_single_leg(self, leg_id: int) -> BasketRecord:
        leg = await self.db.get_leg(leg_id)
        if not leg:
            raise ValueError(f"Leg {leg_id} not found.")
        b = await self.db.get_basket(leg["basket_id"])
        is_dry = bool(b["dry_run"]) if b else self.settings.dry_run
        await self._close_leg_internal(leg, is_dry=is_dry)
        await self.db.refresh_basket_status(leg["basket_id"])
        return await self.get_enriched_basket(leg["basket_id"])

    async def close_basket(self, basket_id: int) -> BasketRecord:
        b = await self.db.get_basket(basket_id)
        if not b:
            raise ValueError(f"Basket {basket_id} not found.")

        is_dry = bool(b["dry_run"]) or self.settings.dry_run
        await asyncio.gather(
            *(
                self._close_leg_internal(leg, is_dry=is_dry)
                for leg in b["legs"]
                if leg["status"] in ("OPEN", "UNPROTECTED") and leg["remaining_contracts"] > 0
            )
        )
        await self.db.refresh_basket_status(basket_id)
        await self.db.log_audit("BASKET_CLOSED", {"basket_id": basket_id}, basket_id=basket_id)
        return await self.get_enriched_basket(basket_id)

    async def _close_leg_internal(self, leg: dict[str, Any], is_dry: bool) -> None:
        sym = leg["symbol"]
        assert_not_btc(sym, action="close_leg")
        rem = float(leg["remaining_contracts"])
        if rem <= 0:
            return

        try:
            tob = await self.adapter.fetch_top_of_book(sym)
            exit_px = tob.bid if leg["direction"] == "long" else tob.ask
        except Exception:
            exit_px = leg["entry_price"]

        if not is_dry:
            await self.adapter.cancel_symbol_tpsl(sym, leg["direction"])
            if leg.get("tp_order_id"):
                await self.adapter.cancel_order_safe(leg["tp_order_id"], sym)
            ord_res = await self.adapter.place_market_order(
                sym, leg["direction"], rem, reduce_only=True
            )
            exit_px = float(ord_res.get("average") or ord_res.get("price") or exit_px)

        sign = 1.0 if leg["direction"] == "long" else -1.0
        realized = sign * (exit_px - leg["entry_price"]) * rem * leg["contract_size"]
        await self.db.update_leg(
            leg["id"],
            {
                "status": "CLOSED",
                "remaining_contracts": 0.0,
                "realized_pnl_usd": round(leg["realized_pnl_usd"] + realized, 2),
                "closed_at": time.time(),
            },
        )
        await self.db.acknowledge_leg_alerts(leg["id"])

    # ------------------------------------------------------------------
    # Auto-BE / Trailing Stop / Auto Scale-50% Watcher
    # ------------------------------------------------------------------

    async def set_basket_auto_manage(self, basket_id: int, mode: str) -> BasketRecord:
        b = await self.db.get_basket(basket_id)
        if not b:
            raise ValueError(f"Basket {basket_id} not found.")
        await self.db.update_basket_auto_manage(basket_id, mode)
        await self.db.log_audit(
            "BASKET_AUTO_MANAGE_UPDATED",
            {"basket_id": basket_id, "auto_manage_mode": mode},
            basket_id=basket_id,
        )
        return await self.get_enriched_basket(basket_id)

    async def check_auto_manage_tick(self) -> int:
        """
        Inspect all open baskets with auto_manage_mode != 'none' and execute:
          - be_1r:      move server-side SL to BE (+0.10% fee buffer) once leg hits +1R (+sl_pct)
          - scale50_be: scale out 50% of leg + move remaining SL to BE once leg hits +1R
          - trail_7 / trail_5: activate trailing SL at BE once +1R hit, then ratchet behind peak/trough
                        by 7% or 5% whenever new SL improves by >= 0.5%.
        Returns count of actions taken.
        """
        open_baskets = await self.db.list_baskets(include_closed=False)
        managed = [b for b in open_baskets if (b.get("auto_manage_mode") or "none") != "none"]
        if not managed:
            return 0

        syms = {
            leg["symbol"]
            for b in managed
            for leg in b["legs"]
            if leg["status"] == "OPEN" and float(leg["remaining_contracts"]) > 0
        }
        if not syms:
            return 0

        price_map = await self._fetch_prices_bulk(syms)
        actions = 0

        for b in managed:
            mode = str(b.get("auto_manage_mode") or "none")
            sl_pct = float(b["sl_pct"])
            is_dry = bool(b["dry_run"]) or self.settings.dry_run

            for leg in b["legs"]:
                if leg["status"] != "OPEN" or float(leg["remaining_contracts"]) <= 0:
                    continue
                cur_px = price_map.get(leg["symbol"])
                if not cur_px or cur_px <= 0:
                    continue
                try:
                    did = await self._evaluate_leg_auto_manage(
                        basket_id=b["id"],
                        leg=leg,
                        cur_px=cur_px,
                        mode=mode,
                        sl_pct=sl_pct,
                        is_dry=is_dry,
                    )
                    if did:
                        actions += 1
                except Exception as exc:
                    logger.warning(
                        "Auto-manage tick error on %s (leg #%d): %s",
                        leg["symbol"],
                        leg["id"],
                        exc,
                    )
        return actions

    async def _evaluate_leg_auto_manage(
        self,
        basket_id: int,
        leg: dict[str, Any],
        cur_px: float,
        mode: str,
        sl_pct: float,
        is_dry: bool,
    ) -> bool:
        sym = leg["symbol"]
        assert_not_btc(sym, action="auto_manage_leg")

        direction = leg["direction"]
        entry_px = float(leg["entry_price"])
        if entry_px <= 0:
            return False

        sign = 1.0 if direction == "long" else -1.0
        gain_pct = sign * (cur_px - entry_px) / entry_px * 100.0
        prev_best = float(leg.get("best_price") or entry_px)
        best_px = max(prev_best, cur_px) if direction == "long" else min(prev_best, cur_px)
        if best_px != prev_best:
            await self.db.update_leg(leg["id"], {"best_price": best_px})

        be_px = self.adapter.format_price(sym, entry_px * (1.0 + sign * BE_FEE_BUFFER_PCT))

        # 1) Auto-BE at +1R
        if mode == "be_1r":
            if not bool(leg["be_moved"]) and gain_pct >= sl_pct:
                await self._replace_leg_sl(basket_id, leg, be_px, is_dry, mark_be=True, mark_trail=False, reason="AUTO_BE_1R")
                return True
            return False

        # 2) Auto Scale 50% at +1R + Move Remaining SL to BE
        if mode == "scale50_be":
            if not bool(leg["scaled_out"]) and gain_pct >= sl_pct:
                await self._auto_scale_leg_50_and_be(basket_id, leg, cur_px, be_px, is_dry)
                return True
            return False

        # 3) Auto Trailing Stop (5% or 7%) after +1R
        if mode in ("trail_5", "trail_7"):
            trail_pct = 5.0 if mode == "trail_5" else 7.0
            trail_active = bool(leg.get("trail_active", 0))
            just_activated = False
            if not trail_active and gain_pct >= sl_pct:
                trail_active = True
                just_activated = True

            if not trail_active:
                return False

            raw_trail = best_px * (1.0 - sign * (trail_pct / 100.0))
            target_sl = max(be_px, raw_trail) if direction == "long" else min(be_px, raw_trail)
            target_sl = self.adapter.format_price(sym, target_sl)

            # Never place SL on the wrong side of current market price
            if direction == "long" and target_sl >= cur_px * 0.999:
                return False
            if direction == "short" and target_sl <= cur_px * 1.001:
                return False

            cur_sl = float(leg.get("sl_price") or 0.0)
            if cur_sl > 0:
                improvement_pct = sign * (target_sl - cur_sl) / cur_sl * 100.0
            else:
                improvement_pct = 999.0

            # Update immediately upon activation, or once improved by >= 0.5% to avoid order churn
            if just_activated or improvement_pct >= 0.50:
                await self._replace_leg_sl(
                    basket_id,
                    leg,
                    target_sl,
                    is_dry,
                    mark_be=True,
                    mark_trail=True,
                    reason=f"AUTO_TRAIL_{int(trail_pct)}PCT",
                )
                return True
        return False

    async def _replace_leg_sl(
        self,
        basket_id: int,
        leg: dict[str, Any],
        new_sl_px: float,
        is_dry: bool,
        mark_be: bool,
        mark_trail: bool,
        reason: str,
    ) -> None:
        sym = leg["symbol"]
        assert_not_btc(sym, action="replace_leg_sl")
        rem = float(leg["remaining_contracts"])

        if is_dry:
            await self.db.update_leg(
                leg["id"],
                {
                    "sl_price": new_sl_px,
                    "sl_protected": 1,
                    "sl_error": None,
                    "be_moved": 1 if mark_be else leg["be_moved"],
                    "trail_active": 1 if mark_trail else leg.get("trail_active", 0),
                },
            )
            await self.db.log_audit(
                reason,
                {"dry_run": True, "new_sl_price": new_sl_px, "contracts": rem},
                symbol=sym,
                basket_id=basket_id,
            )
            return

        await self.adapter.cancel_symbol_tpsl(sym, leg["direction"])
        sl_id, err = await self._attach_sl_with_retries(sym, leg["direction"], rem, new_sl_px, retries=3)
        if sl_id:
            await self.db.update_leg(
                leg["id"],
                {
                    "sl_price": new_sl_px,
                    "sl_order_id": sl_id,
                    "sl_protected": 1,
                    "sl_error": None,
                    "be_moved": 1 if mark_be else leg["be_moved"],
                    "trail_active": 1 if mark_trail else leg.get("trail_active", 0),
                },
            )
            await self.db.acknowledge_leg_alerts(leg["id"])
            await self.db.log_audit(
                reason,
                {"new_sl_price": new_sl_px, "sl_order_id": sl_id, "contracts": rem},
                symbol=sym,
                basket_id=basket_id,
            )
        else:
            await self.db.update_leg(
                leg["id"], {"status": "UNPROTECTED", "sl_protected": 0, "sl_error": err}
            )
            await self.db.create_alert(
                severity="CRITICAL",
                message=f"CRITICAL ({reason}): Failed attaching updated SL (${new_sl_px}) on {leg['base']}: {err}. Position left OPEN!",
                symbol=sym,
                basket_id=basket_id,
                leg_id=leg["id"],
            )

    async def _auto_scale_leg_50_and_be(
        self,
        basket_id: int,
        leg: dict[str, Any],
        cur_px: float,
        be_px: float,
        is_dry: bool,
    ) -> None:
        sym = leg["symbol"]
        assert_not_btc(sym, action="auto_scale_leg_50_and_be")
        spec = self.adapter.get_market_spec(sym)
        step = spec.amount_step if spec else 1.0
        min_c = spec.min_contracts if spec else 1.0

        rem_before = float(leg["remaining_contracts"])
        close_qty = round_contracts_down(rem_before * 0.5, step)
        rem_after = round(rem_before - close_qty, 6)
        can_split = close_qty >= min_c and rem_after >= min_c

        exit_px = cur_px
        if can_split:
            if not is_dry:
                ord_res = await self.adapter.place_market_order(
                    sym, leg["direction"], close_qty, reduce_only=True
                )
                exit_px = float(ord_res.get("average") or ord_res.get("price") or cur_px)
                if leg.get("tp_order_id"):
                    await self.adapter.cancel_order_safe(leg["tp_order_id"], sym)
                if leg.get("tp_price"):
                    try:
                        tp_ord = await self.adapter.place_take_profit(
                            sym, leg["direction"], rem_after, leg["tp_price"]
                        )
                        await self.db.update_leg(leg["id"], {"tp_order_id": str(tp_ord.get("id") or "")})
                    except Exception:
                        pass

            sign = 1.0 if leg["direction"] == "long" else -1.0
            realized = sign * (exit_px - float(leg["entry_price"])) * close_qty * float(leg["contract_size"])
            await self.db.update_leg(
                leg["id"],
                {
                    "remaining_contracts": rem_after,
                    "scaled_out": 1,
                    "realized_pnl_usd": round(float(leg.get("realized_pnl_usd") or 0.0) + realized, 2),
                },
            )
            leg = dict(leg)
            leg["remaining_contracts"] = rem_after
            leg["scaled_out"] = 1
        else:
            await self.db.update_leg(leg["id"], {"scaled_out": 1})

        await self._replace_leg_sl(
            basket_id,
            leg,
            be_px,
            is_dry,
            mark_be=True,
            mark_trail=False,
            reason="AUTO_SCALE50_BE_1R",
        )

    # ------------------------------------------------------------------
    # Live PnL Enrichment
    # ------------------------------------------------------------------

    async def list_enriched_baskets(self, include_closed: bool = True) -> list[BasketRecord]:
        baskets = await self.db.list_baskets(include_closed=include_closed)
        if not baskets:
            return []

        open_syms = {
            leg["symbol"]
            for b in baskets
            for leg in b["legs"]
            if leg["status"] in ("OPEN", "UNPROTECTED")
        }
        price_map = await self._fetch_prices_bulk(open_syms)
        return [self._hydrate_basket(b, price_map) for b in baskets]

    async def get_enriched_basket(self, basket_id: int) -> BasketRecord:
        b = await self.db.get_basket(basket_id)
        if not b:
            raise ValueError(f"Basket {basket_id} not found.")
        open_syms = {
            leg["symbol"]
            for leg in b["legs"]
            if leg["status"] in ("OPEN", "UNPROTECTED")
        }
        price_map = await self._fetch_prices_bulk(open_syms)
        return self._hydrate_basket(b, price_map)

    async def _fetch_prices_bulk(self, symbols: set[str]) -> dict[str, float]:
        if not symbols:
            return {}
        out: dict[str, float] = {}
        try:
            tickers = await self.adapter.fetch_tickers()
            for sym in symbols:
                t = tickers.get(sym)
                if t and t.get("last"):
                    out[sym] = float(t["last"])
        except Exception:
            pass
        # Fill any missing from scanner snapshot
        tmap = self.scanner.get_token_map()
        for sym in symbols:
            if sym not in out and sym in tmap:
                out[sym] = tmap[sym].price
        return out

    def _hydrate_basket(
        self, b: dict[str, Any], price_map: dict[str, float]
    ) -> BasketRecord:
        hydrated_legs: list[BasketLegRecord] = []
        tot_upnl = 0.0
        tot_rpnl = 0.0
        unprotected = 0

        for l in b["legs"]:
            cur_px = price_map.get(l["symbol"])
            upnl_usd: Optional[float] = None
            upnl_pct: Optional[float] = None
            dist_sl: Optional[float] = None

            if l["status"] in ("OPEN", "UNPROTECTED") and cur_px and l["entry_price"] > 0:
                sign = 1.0 if l["direction"] == "long" else -1.0
                upnl_usd = round(
                    sign * (cur_px - l["entry_price"]) * l["remaining_contracts"] * l["contract_size"],
                    2,
                )
                upnl_pct = round(sign * (cur_px - l["entry_price"]) / l["entry_price"] * 100.0, 2)
                tot_upnl += upnl_usd
                if l["sl_price"]:
                    dist_sl = round(sign * (cur_px - l["sl_price"]) / cur_px * 100.0, 2)

            if l["status"] == "UNPROTECTED":
                unprotected += 1
            tot_rpnl += float(l.get("realized_pnl_usd") or 0.0)

            hydrated_legs.append(
                BasketLegRecord(
                    id=l["id"],
                    basket_id=l["basket_id"],
                    symbol=l["symbol"],
                    base=l["base"],
                    direction=l["direction"],
                    status=l["status"],
                    entry_mode_used=l["entry_mode_used"],
                    contracts=l["contracts"],
                    remaining_contracts=l["remaining_contracts"],
                    contract_size=l["contract_size"],
                    entry_price=l["entry_price"],
                    current_price=cur_px,
                    notional_usd=l["notional_usd"],
                    isolated_margin_usd=l["isolated_margin_usd"],
                    leverage=l["leverage"],
                    sl_price=l["sl_price"],
                    sl_order_id=l["sl_order_id"],
                    sl_protected=bool(l["sl_protected"]),
                    sl_error=l["sl_error"],
                    tp_price=l["tp_price"],
                    tp_order_id=l["tp_order_id"],
                    be_moved=bool(l["be_moved"]),
                    scaled_out=bool(l["scaled_out"]),
                    trail_active=bool(l.get("trail_active", 0)),
                    best_price=l.get("best_price"),
                    unrealized_pnl_usd=upnl_usd,
                    unrealized_pnl_pct=upnl_pct,
                    distance_to_sl_pct=dist_sl,
                    opened_at=l["opened_at"],
                    closed_at=l["closed_at"],
                    realized_pnl_usd=float(l.get("realized_pnl_usd") or 0.0),
                )
            )

        return BasketRecord(
            id=b["id"],
            direction=b["direction"],
            status=b["status"],
            dry_run=bool(b["dry_run"]),
            leverage=b["leverage"],
            sl_pct=b["sl_pct"],
            tp_sl_multiplier=b["tp_sl_multiplier"],
            auto_manage_mode=b.get("auto_manage_mode") or "none",
            total_margin_usd=b["total_margin_usd"],
            total_notional_usd=b["total_notional_usd"],
            total_unrealized_pnl_usd=round(tot_upnl, 2),
            total_realized_pnl_usd=round(tot_rpnl, 2),
            unprotected_count=unprotected,
            note=b["note"],
            created_at=b["created_at"],
            closed_at=b["closed_at"],
            legs=hydrated_legs,
        )
