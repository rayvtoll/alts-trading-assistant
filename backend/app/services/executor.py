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
    DualPreviewRequest,
    DualPreviewResponse,
    ExecuteBasketRequest,
    ExecuteDualBasketRequest,
    PortfolioTPStatus,
    PreviewLeg,
    SizingPreviewRequest,
    SizingPreviewResponse,
    UpdatePortfolioTPRequest,
)
from app.services.scanner import MarketScanner
from app.services.sizing import build_basket_preview, compute_sl_tp_prices, round_contracts_down

logger = logging.getLogger(__name__)

BE_FEE_BUFFER_PCT = 0.0010  # 0.10% buffer beyond entry so BE covers round-trip fees
MAKER_EXIT_FEE_RATE = 0.0002  # 0.02% BloFin maker fee estimate for net portfolio TP check


def _is_no_position_error(exc: Exception) -> bool:
    """Return True if BloFin rejected a reduceOnly close because the position is already 0 (e.g. SL/TP just filled)."""
    msg = str(exc).lower()
    return (
        "102022" in msg
        or "no positions on this contract" in msg
        or "position does not exist" in msg
    )
PORTFOLIO_TP_SETTING_KEY = "portfolio_tp"
DEFAULT_PORTFOLIO_TP: dict[str, Any] = {
    "enabled": False,
    "target_pct": 0.2,
    "auto_disarm": True,
    "tracked_basket_ids": [],
    "last_triggered_at": None,
    "last_trigger_pnl_usd": None,
}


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
        self._portfolio_tp_lock = asyncio.Lock()
        self._portfolio_tp_in_progress = False
        self._cached_equity: tuple[float, str, float] = (0.0, "dry_run_default", 0.0)
        self._busy_basket_ids: set[int] = set()
        self._busy_leg_ids: set[int] = set()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _spawn_bg(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def shutdown_background_tasks(self) -> None:
        if not self._bg_tasks:
            return
        tasks = list(self._bg_tasks)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def recover_interrupted_transitions(self) -> None:
        """On startup, reset any legs left stuck in CLOSING/OPENING from an unclean prior shutdown."""
        open_baskets = await self.db.list_baskets(include_closed=False)
        for b in open_baskets:
            touched = False
            for leg in b["legs"]:
                if leg["status"] == "CLOSING":
                    await self.db.update_leg(leg["id"], {"status": "OPEN"})
                    touched = True
                elif leg["status"] == "OPENING":
                    await self.db.update_leg(
                        leg["id"],
                        {
                            "status": "FAILED",
                            "contracts": 0.0,
                            "remaining_contracts": 0.0,
                            "sl_error": "Interrupted by server restart during background opening.",
                        },
                    )
                    touched = True
            if touched:
                await self.db.refresh_basket_status(b["id"])

    async def _save_leg_result(
        self, placeholder_leg_id: Optional[int], payload: dict[str, Any]
    ) -> int:
        if placeholder_leg_id is not None:
            upd = {k: v for k, v in payload.items() if k not in ("basket_id", "symbol", "base", "direction")}
            await self.db.update_leg(placeholder_leg_id, upd)
            return placeholder_leg_id
        return await self.db.create_leg(payload)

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

    async def preview_dual_baskets(self, req: DualPreviewRequest) -> DualPreviewResponse:
        long_req = SizingPreviewRequest(
            symbols=req.long_symbols,
            direction="long",
            total_risk_pct=req.total_risk_pct,
            sl_pct=req.sl_pct,
            leverage=req.leverage,
            auto_tp_enabled=req.auto_tp_enabled,
            tp_sl_multiplier=req.tp_sl_multiplier,
            entry_mode=req.entry_mode,
            equity_override_usdt=req.equity_override_usdt,
        )
        short_req = SizingPreviewRequest(
            symbols=req.short_symbols,
            direction="short",
            total_risk_pct=req.total_risk_pct,
            sl_pct=req.sl_pct,
            leverage=req.leverage,
            auto_tp_enabled=req.auto_tp_enabled,
            tp_sl_multiplier=req.tp_sl_multiplier,
            entry_mode=req.entry_mode,
            equity_override_usdt=req.equity_override_usdt,
        )
        long_prev, short_prev = await asyncio.gather(
            self.preview_basket(long_req),
            self.preview_basket(short_req),
        )
        combined_errors = [f"[LONG] {e}" for e in long_prev.blocking_errors] + [
            f"[SHORT] {e}" for e in short_prev.blocking_errors
        ]
        combined_margin = round(long_prev.total_margin_usd + short_prev.total_margin_usd, 2)
        eq = long_prev.equity_usdt
        return DualPreviewResponse(
            long_preview=long_prev,
            short_preview=short_prev,
            equity_usdt=eq,
            equity_source=long_prev.equity_source,
            per_basket_risk_pct=req.total_risk_pct,
            combined_risk_usd=round(long_prev.total_risk_usd + short_prev.total_risk_usd, 2),
            combined_notional_usd=round(long_prev.total_notional_usd + short_prev.total_notional_usd, 2),
            combined_margin_usd=combined_margin,
            combined_margin_pct_of_equity=round((combined_margin / eq) * 100.0, 2) if eq > 0 else 0.0,
            dry_run=long_prev.dry_run,
            blocking_errors=combined_errors,
        )

    def _validate_live_execution_preconditions(self, legs: list[PreviewLeg], action: str) -> None:
        for leg in legs:
            assert_not_btc(leg.symbol, action=action)
        if not self.settings.dry_run:
            if not self.settings.has_credentials:
                raise RuntimeError("DRY_RUN=false but BloFin API credentials are missing in .env.")
            hm = self.adapter.hedge_mode_status
            if hm.get("checked") and hm.get("is_hedge") is False:
                raise RuntimeError(
                    f"Blocked live execution: BloFin account is in '{hm.get('mode')}', expected Hedge Mode ('long_short_mode')."
                )

    async def _create_opening_basket_with_placeholders(
        self,
        direction: str,
        leverage: int,
        sl_pct: float,
        auto_tp_enabled: bool,
        tp_sl_multiplier: float,
        auto_manage_mode: str,
        entry_mode: str,
        note: str,
        preview: SizingPreviewResponse,
        with_placeholders: bool,
    ) -> tuple[int, list[Optional[int]]]:
        basket_id = await self.db.create_basket(
            direction=direction,
            dry_run=self.settings.dry_run,
            leverage=leverage,
            sl_pct=sl_pct,
            tp_sl_multiplier=tp_sl_multiplier if auto_tp_enabled else None,
            auto_manage_mode=auto_manage_mode,
            note=note,
            status="OPENING" if with_placeholders else "OPEN",
        )
        await self.db.log_audit(
            "BASKET_EXECUTE_START",
            {
                "dry_run": self.settings.dry_run,
                "direction": direction,
                "symbols": [l.symbol for l in preview.legs],
                "leverage": leverage,
                "sl_pct": sl_pct,
                "auto_tp_enabled": auto_tp_enabled,
                "tp_sl_multiplier": tp_sl_multiplier,
                "auto_manage_mode": auto_manage_mode,
                "entry_mode": entry_mode,
                "background": with_placeholders,
            },
            basket_id=basket_id,
        )
        placeholder_ids: list[Optional[int]] = []
        if with_placeholders:
            now = time.time()
            for leg in preview.legs:
                pid = await self.db.create_leg(
                    {
                        "basket_id": basket_id,
                        "symbol": leg.symbol,
                        "base": leg.base,
                        "direction": leg.direction,
                        "status": "OPENING",
                        "entry_mode_used": f"{entry_mode}_chasing",
                        "contracts": leg.contracts,
                        "remaining_contracts": leg.contracts,
                        "contract_size": leg.contract_size,
                        "entry_price": leg.price,
                        "notional_usd": leg.notional_usd,
                        "isolated_margin_usd": leg.isolated_margin_usd,
                        "leverage": leverage,
                        "sl_price": leg.sl_price,
                        "sl_order_id": None,
                        "sl_protected": 0,
                        "sl_error": None,
                        "tp_price": leg.tp_price,
                        "tp_order_id": None,
                        "be_moved": 0,
                        "scaled_out": 0,
                        "realized_pnl_usd": 0.0,
                        "opened_at": now,
                    }
                )
                placeholder_ids.append(pid)
            await self.db.update_basket_totals(
                basket_id,
                round(preview.total_margin_usd, 2),
                round(preview.total_notional_usd, 2),
            )
        else:
            placeholder_ids = [None] * len(preview.legs)
        return basket_id, placeholder_ids

    async def _finalize_basket_after_open(self, basket_id: int) -> None:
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

    # ------------------------------------------------------------------
    # Execute Basket (Single or Dual Long+Short, Sync or Background)
    # ------------------------------------------------------------------

    async def execute_basket(
        self, req: ExecuteBasketRequest, background: bool = False
    ) -> BasketRecord:
        preview = await self.preview_basket(req)
        if preview.blocking_errors:
            raise ValueError("; ".join(preview.blocking_errors))

        self._validate_live_execution_preconditions(preview.legs, action="execute_basket")

        chase_timeout = req.chase_timeout_sec or self.settings.chase_timeout_sec
        chase_drift = req.chase_max_drift_pct or self.settings.chase_max_drift_pct
        chase_fallback = (
            req.chase_fallback_market
            if req.chase_fallback_market is not None
            else self.settings.chase_fallback_market
        )

        basket_id, placeholder_ids = await self._create_opening_basket_with_placeholders(
            direction=req.direction,
            leverage=req.leverage,
            sl_pct=req.sl_pct,
            auto_tp_enabled=req.auto_tp_enabled,
            tp_sl_multiplier=req.tp_sl_multiplier,
            auto_manage_mode=req.auto_manage_mode,
            entry_mode=req.entry_mode,
            note=req.note,
            preview=preview,
            with_placeholders=background,
        )

        async def _run_all() -> None:
            self._busy_basket_ids.add(basket_id)
            for pid in placeholder_ids:
                if pid is not None:
                    self._busy_leg_ids.add(pid)
            try:
                async def _staggered_exec(idx: int, leg: PreviewLeg, pid: Optional[int]) -> None:
                    if not self.settings.dry_run and idx > 0:
                        await asyncio.sleep(0.25 * idx)
                    await self._execute_single_leg(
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
                        placeholder_leg_id=pid,
                    )

                await asyncio.gather(
                    *(_staggered_exec(i, leg, pid) for i, (leg, pid) in enumerate(zip(preview.legs, placeholder_ids)))
                )
                await self._finalize_basket_after_open(basket_id)
            except Exception as exc:
                logger.exception("Background open failed on basket #%d: %s", basket_id, exc)
                await self._finalize_basket_after_open(basket_id)
            finally:
                self._busy_basket_ids.discard(basket_id)
                for pid in placeholder_ids:
                    if pid is not None:
                        self._busy_leg_ids.discard(pid)

        if background:
            self._spawn_bg(_run_all())
            return await self.get_enriched_basket(basket_id)

        await _run_all()
        return await self.get_enriched_basket(basket_id)

    async def execute_dual_baskets(
        self, req: ExecuteDualBasketRequest, background: bool = True
    ) -> list[BasketRecord]:
        """Open BOTH a LONG basket and a SHORT basket concurrently (staggered safely across all 10 legs)."""
        dual_preview = await self.preview_dual_baskets(req)
        if dual_preview.blocking_errors:
            raise ValueError("; ".join(dual_preview.blocking_errors))

        all_legs = list(dual_preview.long_preview.legs) + list(dual_preview.short_preview.legs)
        self._validate_live_execution_preconditions(all_legs, action="execute_dual_baskets")

        chase_timeout = req.chase_timeout_sec or self.settings.chase_timeout_sec
        chase_drift = req.chase_max_drift_pct or self.settings.chase_max_drift_pct
        chase_fallback = (
            req.chase_fallback_market
            if req.chase_fallback_market is not None
            else self.settings.chase_fallback_market
        )

        long_id, long_pids = await self._create_opening_basket_with_placeholders(
            direction="long",
            leverage=req.leverage,
            sl_pct=req.sl_pct,
            auto_tp_enabled=req.auto_tp_enabled,
            tp_sl_multiplier=req.tp_sl_multiplier,
            auto_manage_mode=req.auto_manage_mode,
            entry_mode=req.entry_mode,
            note=req.note,
            preview=dual_preview.long_preview,
            with_placeholders=background,
        )
        short_id, short_pids = await self._create_opening_basket_with_placeholders(
            direction="short",
            leverage=req.leverage,
            sl_pct=req.sl_pct,
            auto_tp_enabled=req.auto_tp_enabled,
            tp_sl_multiplier=req.tp_sl_multiplier,
            auto_manage_mode=req.auto_manage_mode,
            entry_mode=req.entry_mode,
            note=req.note,
            preview=dual_preview.short_preview,
            with_placeholders=background,
        )

        combined_jobs: list[tuple[int, PreviewLeg, Optional[int]]] = [
            (long_id, leg, pid) for leg, pid in zip(dual_preview.long_preview.legs, long_pids)
        ] + [
            (short_id, leg, pid) for leg, pid in zip(dual_preview.short_preview.legs, short_pids)
        ]

        async def _run_dual() -> None:
            self._busy_basket_ids.update((long_id, short_id))
            for _, _, pid in combined_jobs:
                if pid is not None:
                    self._busy_leg_ids.add(pid)
            try:
                async def _staggered(idx: int, bid: int, leg: PreviewLeg, pid: Optional[int]) -> None:
                    if not self.settings.dry_run and idx > 0:
                        await asyncio.sleep(0.25 * idx)
                    await self._execute_single_leg(
                        basket_id=bid,
                        leg=leg,
                        leverage=req.leverage,
                        sl_pct=req.sl_pct,
                        auto_tp_enabled=req.auto_tp_enabled,
                        tp_sl_multiplier=req.tp_sl_multiplier,
                        entry_mode=req.entry_mode,
                        chase_timeout=chase_timeout,
                        chase_drift=chase_drift,
                        chase_fallback=chase_fallback,
                        placeholder_leg_id=pid,
                    )

                await asyncio.gather(
                    *(_staggered(i, bid, leg, pid) for i, (bid, leg, pid) in enumerate(combined_jobs))
                )
                await self._finalize_basket_after_open(long_id)
                await self._finalize_basket_after_open(short_id)
            except Exception as exc:
                logger.exception("Background dual open failed on baskets #%d/#%d: %s", long_id, short_id, exc)
                await self._finalize_basket_after_open(long_id)
                await self._finalize_basket_after_open(short_id)
            finally:
                self._busy_basket_ids.discard(long_id)
                self._busy_basket_ids.discard(short_id)
                for _, _, pid in combined_jobs:
                    if pid is not None:
                        self._busy_leg_ids.discard(pid)

        if background:
            self._spawn_bg(_run_dual())
            return [
                await self.get_enriched_basket(long_id),
                await self.get_enriched_basket(short_id),
            ]

        await _run_dual()
        return [
            await self.get_enriched_basket(long_id),
            await self.get_enriched_basket(short_id),
        ]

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
        placeholder_leg_id: Optional[int] = None,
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

            await self._save_leg_result(
                placeholder_leg_id,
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
                },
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
                oid = str(order.get("id") or "")
                if oid and not order.get("average") and hasattr(self.adapter, "fetch_order_fill"):
                    fill_info = await self.adapter.fetch_order_fill(oid, sym)
                    if fill_info:
                        order = fill_info
                filled_contracts = float(order.get("filled") or order.get("amount") or leg.contracts)
                avg_price = float(order.get("average") or order.get("price") or leg.price)
                mode_used = "market"

            if filled_contracts <= 0:
                await self._save_leg_result(
                    placeholder_leg_id,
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
                    },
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

            leg_id = await self._save_leg_result(
                placeholder_leg_id,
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
                },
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
            await self._save_leg_result(
                placeholder_leg_id,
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
                },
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
        first_iter = True

        total_filled = 0.0
        weighted_px_sum = 0.0
        active_order_id: Optional[str] = None
        active_price: Optional[float] = None
        behind_since: Optional[float] = None
        requote_thresh_pct = getattr(self.settings, "chase_requote_threshold_pct", 0.03)
        stale_requote_sec = getattr(self.settings, "chase_stale_requote_sec", 4.5)
        spec = self.adapter.get_market_spec(symbol)
        min_c = spec.min_contracts if spec else 1.0
        step = spec.amount_step if spec else min_c

        while time.time() - start_ts < timeout_sec:
            remaining = round_contracts_down(target_contracts - total_filled, step)
            if remaining < min_c:
                break

            if first_iter:
                first_iter = False
            elif active_order_id is None:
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
                    active_price = None
                    behind_since = None
                break

            # Place or re-quote if no active resting order
            if active_order_id is None:
                try:
                    ord_res = await self.adapter.place_post_only_limit(
                        symbol, direction, remaining, desired_px
                    )
                    active_order_id = str(ord_res.get("id") or "")
                    active_price = desired_px
                    behind_since = None
                except Exception as exc:
                    logger.debug("postOnly limit rejected on %s (%s), retrying...", symbol, exc)
                    await asyncio.sleep(min(0.4, self.settings.chase_poll_sec))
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
                    behind_since = None
                    break
                if status_str in ("canceled", "cancelled", "rejected", "expired"):
                    if f_qty > 0:
                        total_filled += f_qty
                        weighted_px_sum += f_qty * f_px
                    active_order_id = None
                    active_price = None
                    behind_since = None
                    continue

                # Still open: check if top-of-book moved away from our resting price
                tob = await self.adapter.fetch_top_of_book(symbol)
                new_px = self.adapter.format_price(
                    symbol, tob.bid if direction == "long" else tob.ask
                )
                away_pct = (
                    ((new_px - active_price) / active_price * 100.0)
                    if (direction == "long" and active_price)
                    else (((active_price - new_px) / active_price * 100.0) if active_price else 0.0)
                )
                if away_pct > 0:
                    now_t = time.time()
                    if behind_since is None:
                        behind_since = now_t
                    should_requote = (
                        away_pct >= requote_thresh_pct
                        or (now_t - behind_since) >= stale_requote_sec
                    )
                    if should_requote:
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
                        behind_since = None
                else:
                    behind_since = None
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
            mkt_oid = str(mkt.get("id") or "")
            if mkt_oid and not mkt.get("average") and hasattr(self.adapter, "fetch_order_fill"):
                fill_info = await self.adapter.fetch_order_fill(mkt_oid, symbol)
                if fill_info:
                    mkt = fill_info
            # Fallback to current top-of-book (not stale pre-chase anchor) if exchange omits avg price
            fallback_px = anchor_price
            if not mkt.get("average") and not mkt.get("price"):
                try:
                    tob_f = await self.adapter.fetch_top_of_book(symbol)
                    fallback_px = tob_f.ask if direction == "long" else tob_f.bid
                except Exception:
                    pass
            m_qty = float(mkt.get("filled") or mkt.get("amount") or rem_after)
            m_px = float(mkt.get("average") or mkt.get("price") or fallback_px)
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

    async def _cancel_leg_sl(self, leg: dict[str, Any]) -> None:
        """
        Cancel ONLY this specific leg's stop-loss order so overlapping same-side baskets
        sharing (symbol, direction) never cancel each other's SLs.
        - If leg['sl_order_id'] is present: cancel that exact ID (Algo/Trigger book first,
          then TPSL book fallback if not found on Trigger book).
        - Only fall back to symbol-wide cancel_symbol_tpsl if sl_order_id is missing AND
          no other open tracked leg shares (symbol, direction).
        """
        sym = leg["symbol"]
        assert_not_btc(sym, action="cancel_leg_sl")
        sl_oid = str(leg.get("sl_order_id") or "").strip()

        if sl_oid and not sl_oid.startswith("DRY-"):
            try:
                ok = await self.adapter.cancel_order_safe(sl_oid, sym, trigger=True)
            except TypeError:
                # Compatibility with simple test mocks lacking `trigger` kwarg
                ok = await self.adapter.cancel_order_safe(sl_oid, sym, tpsl=True)
            if ok is False:
                await self.adapter.cancel_order_safe(sl_oid, sym, tpsl=True)
            return

        has_sibling = await self.db.has_other_open_leg(sym, leg["direction"], int(leg["id"]))
        if not has_sibling:
            await self.adapter.cancel_symbol_tpsl(sym, leg["direction"])
        else:
            logger.warning(
                "Skipped symbol-wide SL sweep on %s (%s) for leg #%s because another open basket shares this symbol+side.",
                sym,
                leg["direction"],
                leg["id"],
            )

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
                await self._cancel_leg_sl(leg)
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
                ord_oid = str(ord_res.get("id") or "")
                if ord_oid and not ord_res.get("average") and hasattr(self.adapter, "fetch_order_fill"):
                    fill_info = await self.adapter.fetch_order_fill(ord_oid, sym)
                    if fill_info:
                        ord_res = fill_info
                exit_px = float(ord_res.get("average") or ord_res.get("price") or exit_px)
                # Re-anchor SL (and TP if present) to the new remaining quantity
                await self._cancel_leg_sl(leg)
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

    async def close_single_leg(
        self, leg_id: int, close_mode: str = "market", background: bool = False
    ) -> BasketRecord:
        leg = await self.db.get_leg(leg_id)
        if not leg:
            raise ValueError(f"Leg {leg_id} not found.")
        basket_id = int(leg["basket_id"])
        if leg_id in self._busy_leg_ids or basket_id in self._busy_basket_ids:
            raise RuntimeError(f"Leg #{leg_id} (Basket #{basket_id}) is already opening or closing in the background.")
        b = await self.db.get_basket(basket_id)
        is_dry = bool(b["dry_run"]) if b else self.settings.dry_run
        prev_status = str(leg["status"])

        async def _run_close_leg() -> None:
            self._busy_leg_ids.add(leg_id)
            try:
                await self._close_leg_internal(leg, is_dry=is_dry, close_mode=close_mode)
            except Exception as exc:
                logger.exception("Background close failed for leg #%d: %s", leg_id, exc)
                await self.db.update_leg(leg_id, {"status": prev_status})
                await self.db.create_alert(
                    severity="WARNING",
                    message=f"Close ({close_mode}) failed for {leg['base']} (leg #{leg_id}): {exc}",
                    symbol=leg["symbol"],
                    basket_id=basket_id,
                )
            finally:
                await self.db.refresh_basket_status(basket_id)
                self._busy_leg_ids.discard(leg_id)

        if background:
            await self.db.update_leg(leg_id, {"status": "CLOSING"})
            await self.db.refresh_basket_status(basket_id)
            self._spawn_bg(_run_close_leg())
            return await self.get_enriched_basket(basket_id)

        await _run_close_leg()
        return await self.get_enriched_basket(basket_id)

    async def close_basket(
        self, basket_id: int, close_mode: str = "market", background: bool = False
    ) -> BasketRecord:
        b = await self.db.get_basket(basket_id)
        if not b:
            raise ValueError(f"Basket {basket_id} not found.")
        if basket_id in self._busy_basket_ids:
            raise RuntimeError(f"Basket #{basket_id} is already opening or closing in the background.")

        is_dry = bool(b["dry_run"]) or self.settings.dry_run
        open_legs = [
            leg
            for leg in b["legs"]
            if leg["status"] in ("OPEN", "UNPROTECTED") and leg["remaining_contracts"] > 0
        ]
        if not open_legs:
            await self.db.refresh_basket_status(basket_id)
            return await self.get_enriched_basket(basket_id)

        prev_statuses = {int(l["id"]): str(l["status"]) for l in open_legs}
        leg_ids = list(prev_statuses.keys())

        async def _run_close_basket() -> None:
            self._busy_basket_ids.add(basket_id)
            self._busy_leg_ids.update(leg_ids)
            try:
                async def _staggered_close(idx: int, leg: dict[str, Any]) -> None:
                    if not is_dry and idx > 0:
                        await asyncio.sleep(0.25 * idx)
                    try:
                        await self._close_leg_internal(leg, is_dry=is_dry, close_mode=close_mode)
                    except Exception as exc:
                        logger.exception("Close (%s) failed on leg #%d: %s", close_mode, leg["id"], exc)
                        await self.db.update_leg(leg["id"], {"status": prev_statuses[int(leg["id"])]})
                        await self.db.create_alert(
                            severity="WARNING",
                            message=f"Close ({close_mode}) failed on {leg['base']} (Basket #{basket_id}): {exc}",
                            symbol=leg["symbol"],
                            basket_id=basket_id,
                        )

                await asyncio.gather(*(_staggered_close(i, leg) for i, leg in enumerate(open_legs)))
                await self.db.refresh_basket_status(basket_id)
                await self.db.log_audit(
                    "BASKET_CLOSED",
                    {"basket_id": basket_id, "close_mode": close_mode, "background": background},
                    basket_id=basket_id,
                )
            finally:
                self._busy_basket_ids.discard(basket_id)
                for lid in leg_ids:
                    self._busy_leg_ids.discard(lid)

        if background:
            for lid in leg_ids:
                await self.db.update_leg(lid, {"status": "CLOSING"})
            await self.db.refresh_basket_status(basket_id)
            self._spawn_bg(_run_close_basket())
            return await self.get_enriched_basket(basket_id)

        await _run_close_basket()
        return await self.get_enriched_basket(basket_id)

    async def _run_limit_chase_close(
        self,
        symbol: str,
        direction: str,
        target_contracts: float,
        timeout_sec: float,
        max_drift_pct: float,
        fallback_market: bool,
    ) -> tuple[float, float, float, str]:
        """
        Close an open position via postOnly maker limit chase:
          - Closing LONG (reduceOnly sell): rests at best ask, chases lower if ask drops.
          - Closing SHORT (reduceOnly buy): rests at best bid, chases higher if bid rises.
        Falls back to reduceOnly market for any remaining qty on timeout/drift.
        Returns (filled_contracts, avg_exit_px, total_fee_usd, mode_used).
        """
        assert_not_btc(symbol, action="limit_chase_close")
        start_ts = time.time()
        tob = await self.adapter.fetch_top_of_book(symbol)
        anchor_price = tob.ask if direction == "long" else tob.bid
        first_iter = True

        total_filled = 0.0
        weighted_px_sum = 0.0
        total_fee = 0.0
        already_closed_on_exchange = False
        active_order_id: Optional[str] = None
        active_price: Optional[float] = None
        behind_since: Optional[float] = None
        requote_thresh_pct = getattr(self.settings, "chase_requote_threshold_pct", 0.03)
        stale_requote_sec = getattr(self.settings, "chase_stale_requote_sec", 4.5)
        spec = self.adapter.get_market_spec(symbol)
        min_c = spec.min_contracts if spec else 1.0
        step = spec.amount_step if spec else min_c

        while time.time() - start_ts < timeout_sec:
            remaining = round_contracts_down(target_contracts - total_filled, step)
            if remaining < min_c:
                break

            if first_iter:
                first_iter = False
            elif active_order_id is None:
                tob = await self.adapter.fetch_top_of_book(symbol)
            desired_px = self.adapter.format_price(
                symbol, tob.ask if direction == "long" else tob.bid
            )

            # Adverse drift check (price moving against our exit)
            drift_pct = (
                ((anchor_price - desired_px) / anchor_price * 100.0)
                if direction == "long"
                else ((desired_px - anchor_price) / anchor_price * 100.0)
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
                            total_fee += abs(float((st.get("fee") or {}).get("cost") or 0.0))
                    except Exception:
                        pass
                    active_order_id = None
                    active_price = None
                    behind_since = None
                break

            if active_order_id is None:
                try:
                    ord_res = await self.adapter.place_post_only_limit(
                        symbol, direction, remaining, desired_px, reduce_only=True
                    )
                    active_order_id = str(ord_res.get("id") or "")
                    active_price = desired_px
                    behind_since = None
                except Exception as exc:
                    if _is_no_position_error(exc):
                        logger.info(
                            "Limit-chase close on %s (%s): position already 0 on exchange (102022 — likely SL/TP just filled).",
                            symbol,
                            direction,
                        )
                        already_closed_on_exchange = True
                        break
                    logger.debug("postOnly close limit rejected on %s (%s), retrying...", symbol, exc)
                    await asyncio.sleep(min(0.4, self.settings.chase_poll_sec))
                    continue

            await asyncio.sleep(self.settings.chase_poll_sec)

            try:
                st = await self.adapter.fetch_order_status(active_order_id, symbol)
                status_str = str(st.get("status") or "").lower()
                f_qty = float(st.get("filled") or 0.0)
                f_px = float(st.get("average") or active_price or desired_px)

                if status_str in ("closed", "filled"):
                    total_filled += f_qty
                    weighted_px_sum += f_qty * f_px
                    total_fee += abs(float((st.get("fee") or {}).get("cost") or 0.0))
                    active_order_id = None
                    active_price = None
                    behind_since = None
                    break
                if status_str in ("canceled", "cancelled", "rejected", "expired"):
                    if f_qty > 0:
                        total_filled += f_qty
                        weighted_px_sum += f_qty * f_px
                        total_fee += abs(float((st.get("fee") or {}).get("cost") or 0.0))
                    active_order_id = None
                    active_price = None
                    behind_since = None
                    continue

                tob = await self.adapter.fetch_top_of_book(symbol)
                new_px = self.adapter.format_price(
                    symbol, tob.ask if direction == "long" else tob.bid
                )
                away_pct = (
                    ((active_price - new_px) / active_price * 100.0)
                    if (direction == "long" and active_price)
                    else (((new_px - active_price) / active_price * 100.0) if active_price else 0.0)
                )
                if away_pct > 0:
                    now_t = time.time()
                    if behind_since is None:
                        behind_since = now_t
                    should_requote = (
                        away_pct >= requote_thresh_pct
                        or (now_t - behind_since) >= stale_requote_sec
                    )
                    if should_requote:
                        await self.adapter.cancel_order_safe(active_order_id, symbol)
                        try:
                            st2 = await self.adapter.fetch_order_status(active_order_id, symbol)
                            f_qty2 = float(st2.get("filled") or 0.0)
                            f_px2 = float(st2.get("average") or active_price or new_px)
                            if f_qty2 > 0:
                                total_filled += f_qty2
                                weighted_px_sum += f_qty2 * f_px2
                                total_fee += abs(float((st2.get("fee") or {}).get("cost") or 0.0))
                        except Exception:
                            pass
                        active_order_id = None
                        active_price = None
                        behind_since = None
                else:
                    behind_since = None
            except Exception as exc:
                logger.warning("Close order poll error on %s: %s", symbol, exc)

        if active_order_id is not None:
            await self.adapter.cancel_order_safe(active_order_id, symbol)
            try:
                st = await self.adapter.fetch_order_status(active_order_id, symbol)
                f_qty = float(st.get("filled") or 0.0)
                f_px = float(st.get("average") or active_price or anchor_price)
                if f_qty > 0:
                    total_filled += f_qty
                    weighted_px_sum += f_qty * f_px
                    total_fee += abs(float((st.get("fee") or {}).get("cost") or 0.0))
            except Exception:
                pass

        rem_after = round_contracts_down(target_contracts - total_filled, step)
        used_fallback = False
        if rem_after >= min_c and fallback_market and not already_closed_on_exchange:
            try:
                mkt = await self.adapter.place_market_order(
                    symbol, direction, rem_after, reduce_only=True
                )
            except Exception as exc:
                if _is_no_position_error(exc):
                    logger.info(
                        "Market fallback close on %s (%s): position already 0 on exchange (102022).",
                        symbol,
                        direction,
                    )
                    already_closed_on_exchange = True
                    mkt = None
                else:
                    raise
            if mkt is not None:
                mkt_oid = str(mkt.get("id") or "")
                if mkt_oid and not mkt.get("average") and hasattr(self.adapter, "fetch_order_fill"):
                    fill_info = await self.adapter.fetch_order_fill(mkt_oid, symbol)
                    if fill_info:
                        mkt = fill_info
                m_qty = float(mkt.get("filled") or mkt.get("amount") or rem_after)
                m_px = float(mkt.get("average") or mkt.get("price") or anchor_price)
                total_filled += m_qty
                weighted_px_sum += m_qty * m_px
                total_fee += abs(float((mkt.get("fee") or {}).get("cost") or 0.0))
                used_fallback = True

        avg_px = (weighted_px_sum / total_filled) if total_filled > 0 else anchor_price
        if already_closed_on_exchange and total_filled <= 0:
            mode = "already_closed_on_exchange"
        else:
            mode = "limit_chase_close_market_fallback" if used_fallback else "limit_chase_close_maker"
        return round(total_filled, 6), avg_px, total_fee, mode

    async def _close_leg_internal(
        self, leg: dict[str, Any], is_dry: bool, close_mode: str = "market"
    ) -> None:
        sym = leg["symbol"]
        assert_not_btc(sym, action="close_leg")
        rem = float(leg["remaining_contracts"])
        if rem <= 0:
            return

        try:
            tob = await self.adapter.fetch_top_of_book(sym)
            if close_mode == "limit_chase":
                # Maker exit rests on passive side (ask for long sell, bid for short buy)
                exit_px = tob.ask if leg["direction"] == "long" else tob.bid
            else:
                exit_px = tob.bid if leg["direction"] == "long" else tob.ask
        except Exception:
            exit_px = leg["entry_price"]

        close_fee_usd = 0.0
        settled_pnl_usd: Optional[float] = None
        settled_entry_px: Optional[float] = None

        if not is_dry:
            # Cancel resting TP first so it doesn't compete for reduce-only contracts
            if leg.get("tp_order_id"):
                await self.adapter.cancel_order_safe(leg["tp_order_id"], sym)

            if close_mode == "limit_chase":
                # Keep server-side SL active during the short maker chase, then cancel once closed
                _, exit_px, close_fee_usd, _ = await self._run_limit_chase_close(
                    symbol=sym,
                    direction=leg["direction"],
                    target_contracts=rem,
                    timeout_sec=self.settings.chase_timeout_sec,
                    max_drift_pct=self.settings.chase_max_drift_pct,
                    fallback_market=self.settings.chase_fallback_market,
                )
                await self._cancel_leg_sl(leg)
            else:
                await self._cancel_leg_sl(leg)
                try:
                    ord_res = await self.adapter.place_market_order(
                        sym, leg["direction"], rem, reduce_only=True
                    )
                except Exception as exc:
                    if _is_no_position_error(exc):
                        logger.info(
                            "Market close on %s (%s): position already 0 on exchange (102022).",
                            sym,
                            leg["direction"],
                        )
                        ord_res = None
                    else:
                        raise
                if ord_res is not None:
                    ord_oid = str(ord_res.get("id") or "")
                    if ord_oid and not ord_res.get("average") and hasattr(self.adapter, "fetch_order_fill"):
                        fill_info = await self.adapter.fetch_order_fill(ord_oid, sym)
                        if fill_info:
                            ord_res = fill_info
                    exit_px = float(ord_res.get("average") or ord_res.get("price") or exit_px)
                    fee_obj = ord_res.get("fee") or {}
                    if fee_obj.get("cost"):
                        close_fee_usd = abs(float(fee_obj["cost"]))

            # Fetch BloFin's exact settled net realizedPnl ONLY for non-overlapping legs!
            # When 2+ baskets share (symbol, direction), BloFin merges them into one position
            # whose positions-history openAveragePrice / realizedPnl is the MERGED value across
            # all overlapping baskets — using it would corrupt the earlier basket's entry & PnL.
            is_overlapping = await self.db.has_overlapping_leg(
                symbol=sym,
                direction=leg["direction"],
                exclude_leg_id=int(leg["id"]),
                opened_at=float(leg["opened_at"]),
                closed_at=time.time(),
            )
            if not is_overlapping and hasattr(self.adapter, "fetch_closed_position_pnl"):
                await asyncio.sleep(0.5)
                pos_hist = await self.adapter.fetch_closed_position_pnl(
                    symbol=sym,
                    direction=leg["direction"],
                    opened_at_ts=float(leg["opened_at"]),
                    closed_at_ts=time.time(),
                )
                if pos_hist is not None:
                    settled_pnl_usd = pos_hist["realized_pnl_usd"]
                    if pos_hist["open_avg_price"] > 0:
                        settled_entry_px = pos_hist["open_avg_price"]

        sign = 1.0 if leg["direction"] == "long" else -1.0
        if settled_pnl_usd is not None:
            new_realized = round(settled_pnl_usd, 2)
        else:
            gross = sign * (exit_px - leg["entry_price"]) * rem * leg["contract_size"]
            # Subtract exit fee + estimated entry fee if positions-history unavailable
            est_open_fee = (
                (0.0002 if "maker" in str(leg.get("entry_mode_used") or "") else 0.0006)
                * float(leg["notional_usd"])
                if not is_dry
                else 0.0
            )
            new_realized = round(leg["realized_pnl_usd"] + gross - close_fee_usd - est_open_fee, 2)

        update_fields: dict[str, Any] = {
            "status": "CLOSED",
            "remaining_contracts": 0.0,
            "realized_pnl_usd": new_realized,
            "closed_at": time.time(),
        }
        if settled_entry_px is not None:
            update_fields["entry_price"] = settled_entry_px

        await self.db.update_leg(leg["id"], update_fields)
        await self.db.acknowledge_leg_alerts(leg["id"])

    async def reconcile_open_live_legs(self) -> int:
        """
        Fail-safe background check: detects any OPEN/UNPROTECTED live leg that is no
        longer open on BloFin (e.g., SL or TP triggered on the exchange), marks it CLOSED
        with exact BloFin settled realizedPnl, and cancels any leftover TP/SL order.

        SAFETY INVARIANTS (fail-closed):
          1. Never runs unless exchange adapter is initialized and `fetch_open_positions(raise_on_error=True)`
             succeeds cleanly — any network/auth/429 error aborts immediately without touching DB or orders.
          2. NEVER marks a leg CLOSED or cancels its SL/TP unless BloFin's `positions-history` returns
             a confirmed matching closed position (`hist is not None`). An open position can NEVER be
             falsely closed or stripped of its SL/TP.
          3. Double-checks live positions for that exact symbol before cancelling any resting order.
        """
        if not self.settings.has_credentials or self.settings.dry_run:
            return 0
        if hasattr(self.adapter, "_initialized") and not getattr(self.adapter, "_initialized"):
            return 0

        open_baskets = await self.db.list_baskets(include_closed=False)
        live_open_baskets = [b for b in open_baskets if not bool(b["dry_run"])]
        if not live_open_baskets:
            return 0

        now = time.time()
        candidates = [
            (b["id"], leg)
            for b in live_open_baskets
            if b["id"] not in self._busy_basket_ids
            and b["status"] not in ("OPENING", "CLOSING")
            for leg in b["legs"]
            if leg["status"] in ("OPEN", "UNPROTECTED")
            and leg["id"] not in self._busy_leg_ids
            and float(leg["remaining_contracts"]) > 0
            and (now - float(leg["opened_at"])) > 15.0  # avoid racing mid-execution entries
        ]
        if not candidates:
            return 0

        # Fail-closed: if fetch_open_positions raises ANY error, abort reconciliation completely!
        try:
            try:
                open_pos = await self.adapter.fetch_open_positions(raise_on_error=True)
            except TypeError:
                open_pos = await self.adapter.fetch_open_positions()
        except Exception as exc:
            logger.warning("Reconciliation aborted (fetch_open_positions error): %s", exc)
            return 0

        live_open_qty: dict[tuple[str, str], float] = {}
        for p in open_pos:
            qty = abs(float(p.get("contracts") or 0.0))
            if qty <= 0:
                continue
            key = (
                str(p.get("symbol") or ""),
                str((p.get("info") or {}).get("positionSide") or p.get("side") or "").lower(),
            )
            live_open_qty[key] = live_open_qty.get(key, 0.0) + qty

        # Sum total tracked contracts per (symbol, direction) across ALL live open/unprotected legs
        tracked_total_qty: dict[tuple[str, str], float] = {}
        for b in live_open_baskets:
            for leg in b["legs"]:
                if leg["status"] in ("OPEN", "UNPROTECTED") and float(leg["remaining_contracts"]) > 0:
                    k = (leg["symbol"], leg["direction"].lower())
                    tracked_total_qty[k] = tracked_total_qty.get(k, 0.0) + float(leg["remaining_contracts"])

        auto_closed = 0
        touched_baskets: set[int] = set()

        for basket_id, leg in candidates:
            sym = leg["symbol"]
            direction = leg["direction"].lower()
            key = (sym, direction)
            live_qty = live_open_qty.get(key, 0.0)

            # Case 1: Position still open on BloFin (e.g. overlapping same-side baskets).
            # Only inspect individual leg SL/TP fill history when total tracked contracts
            # EXCEED live BloFin contracts (meaning at least one overlapping leg closed!).
            if live_qty > 0:
                if tracked_total_qty.get(key, 0.0) <= live_qty + 1e-6:
                    continue
                if not hasattr(self.adapter, "fetch_filled_close_order"):
                    continue
                fill_match = await self.adapter.fetch_filled_close_order(
                    symbol=sym,
                    sl_order_id=leg.get("sl_order_id"),
                    tp_order_id=leg.get("tp_order_id"),
                )
                if fill_match is None:
                    continue

                # Confirmed: THIS exact leg's SL or TP filled on BloFin while sibling basket remains open!
                # Cancel only this leg's opposite resting order (never touch sibling baskets' orders!).
                if fill_match["reason"] == "SL":
                    if leg.get("tp_order_id"):
                        await self.adapter.cancel_order_safe(leg["tp_order_id"], sym)
                else:
                    await self._cancel_leg_sl(leg)

                entry_px = float(leg["entry_price"])
                exit_px = float(fill_match.get("avg_price") or entry_px)
                rem = float(leg["remaining_contracts"])
                cs = float(leg["contract_size"])
                sign = 1.0 if direction == "long" else -1.0
                gross = sign * (exit_px - entry_px) * rem * cs
                exit_fee = abs(float(fill_match.get("fee_usd") or 0.0))
                est_open_fee = (
                    0.0002 if "maker" in str(leg.get("entry_mode_used") or "") else 0.0006
                ) * float(leg["notional_usd"])
                settled_pnl = round(float(leg.get("realized_pnl_usd") or 0.0) + gross - exit_fee - est_open_fee, 2)
                closed_ts = (
                    float(fill_match["closed_at_ts"])
                    if float(fill_match.get("closed_at_ts") or 0.0) > 0
                    else time.time()
                )

                await self.db.update_leg(
                    leg["id"],
                    {
                        "status": "CLOSED",
                        "remaining_contracts": 0.0,
                        "realized_pnl_usd": settled_pnl,
                        "closed_at": closed_ts,
                    },
                )
                await self.db.acknowledge_leg_alerts(leg["id"])
                await self.db.log_audit(
                    "LEG_AUTO_CLOSED_EXCHANGE",
                    {
                        "reason": fill_match["reason"],
                        "order_id": fill_match.get("order_id"),
                        "algo_id": fill_match.get("algo_id"),
                        "settled_pnl_usd": settled_pnl,
                        "close_avg_price": exit_px,
                        "fee_usd": -round(exit_fee + est_open_fee, 4),
                        "overlapping_sibling_still_open": True,
                    },
                    symbol=sym,
                    basket_id=basket_id,
                )
                tracked_total_qty[key] = max(0.0, tracked_total_qty.get(key, 0.0) - rem)
                auto_closed += 1
                touched_baskets.add(basket_id)
                continue

            # Case 2: Position completely gone on BloFin (live_qty == 0).
            # Require positive proof of closure from BloFin's positions-history before touching DB or orders!
            if not hasattr(self.adapter, "fetch_closed_position_pnl"):
                continue
            hist = await self.adapter.fetch_closed_position_pnl(
                symbol=sym,
                direction=direction,
                opened_at_ts=float(leg["opened_at"]),
                closed_at_ts=None,
            )
            if hist is None:
                logger.warning(
                    "Reconciliation skipped %s (%s, leg #%d): absent from open positions list, "
                    "but NO confirmed closed record in BloFin positions-history — refusing to close or cancel SL/TP.",
                    sym,
                    direction,
                    leg["id"],
                )
                continue

            # Final per-symbol verification that contracts really are 0 before cancelling any order
            try:
                try:
                    sym_pos = await self.adapter.fetch_open_positions(symbols=[sym], raise_on_error=True)
                except TypeError:
                    sym_pos = await self.adapter.fetch_open_positions(symbols=[sym])
                still_open = any(
                    str(p.get("symbol") or "") == sym
                    and str((p.get("info") or {}).get("positionSide") or p.get("side") or "").lower() == direction
                    and abs(float(p.get("contracts") or 0.0)) > 0
                    for p in sym_pos
                )
                if still_open:
                    logger.warning(
                        "Reconciliation aborted for %s (%s, leg #%d): per-symbol re-check showed position STILL OPEN!",
                        sym,
                        direction,
                        leg["id"],
                    )
                    continue
            except Exception as exc:
                logger.warning("Per-symbol re-check failed for %s: %s — skipping.", sym, exc)
                continue

            # Confirmed closed on BloFin: cancel any leftover resting TP or SL order for this leg
            if leg.get("tp_order_id"):
                await self.adapter.cancel_order_safe(leg["tp_order_id"], sym)
            await self._cancel_leg_sl(leg)

            closed_ts = (
                hist["closed_at_ts"]
                if hist.get("closed_at_ts", 0) > 0
                else time.time()
            )
            is_overlapping = await self.db.has_overlapping_leg(
                symbol=sym,
                direction=direction,
                exclude_leg_id=int(leg["id"]),
                opened_at=float(leg["opened_at"]),
                closed_at=closed_ts,
            )
            if is_overlapping:
                # Use leg's own entry_price & actual close fill price (never merged openAveragePrice)
                entry_px = float(leg["entry_price"])
                exit_px = float(hist.get("close_avg_price") or entry_px)
                exit_fee = 0.0
                if hasattr(self.adapter, "fetch_filled_close_order"):
                    fm = await self.adapter.fetch_filled_close_order(
                        symbol=sym,
                        sl_order_id=leg.get("sl_order_id"),
                        tp_order_id=leg.get("tp_order_id"),
                    )
                    if fm and float(fm.get("avg_price") or 0) > 0:
                        exit_px = float(fm["avg_price"])
                        exit_fee = abs(float(fm.get("fee_usd") or 0.0))
                rem = float(leg["remaining_contracts"])
                cs = float(leg["contract_size"])
                sign = 1.0 if direction == "long" else -1.0
                gross = sign * (exit_px - entry_px) * rem * cs
                est_open_fee = (
                    0.0002 if "maker" in str(leg.get("entry_mode_used") or "") else 0.0006
                ) * float(leg["notional_usd"])
                if exit_fee <= 0:
                    exit_fee = 0.0006 * (rem * cs * exit_px)
                settled_pnl = round(float(leg.get("realized_pnl_usd") or 0.0) + gross - exit_fee - est_open_fee, 2)
            else:
                settled_pnl = round(hist["realized_pnl_usd"], 2)
                entry_px = (
                    hist["open_avg_price"]
                    if hist.get("open_avg_price", 0) > 0
                    else float(leg["entry_price"])
                )

            await self.db.update_leg(
                leg["id"],
                {
                    "status": "CLOSED",
                    "remaining_contracts": 0.0,
                    "realized_pnl_usd": settled_pnl,
                    "entry_price": entry_px,
                    "closed_at": closed_ts,
                },
            )
            await self.db.acknowledge_leg_alerts(leg["id"])
            await self.db.log_audit(
                "LEG_AUTO_CLOSED_EXCHANGE",
                {
                    "settled_pnl_usd": settled_pnl,
                    "close_avg_price": hist.get("close_avg_price"),
                    "fee_usd": hist.get("fee_usd"),
                },
                symbol=sym,
                basket_id=basket_id,
            )
            auto_closed += 1
            touched_baskets.add(basket_id)

        for bid in touched_baskets:
            await self.db.refresh_basket_status(bid)

        return auto_closed

    async def sync_live_baskets_with_exchange(self) -> dict[str, int]:
        """
        Reconcile live BloFin baskets against /api/v1/account/positions-history:
        - Detects OPEN live legs that were already closed on BloFin (e.g. SL/TP hit) and marks them CLOSED
          with exact exchange-settled realizedPnl (and cancels any leftover TP/SL).
        - Updates historical CLOSED live legs to exact BloFin settled net realizedPnl & openAveragePrice.
        """
        if not self.settings.has_credentials or not hasattr(self.adapter, "fetch_closed_position_pnl"):
            return {"updated_legs": 0, "auto_closed_legs": 0}

        auto_closed_legs = await self.reconcile_open_live_legs()

        baskets = await self.db.list_baskets(include_closed=True)
        live_baskets = [b for b in baskets if not bool(b["dry_run"])]
        updated_legs = 0

        for b in live_baskets:
            basket_changed = False
            for leg in b["legs"]:
                if leg["status"] != "CLOSED":
                    continue
                # Never overwrite overlapping legs with BloFin's merged positions-history record!
                if await self.db.has_overlapping_leg(
                    symbol=leg["symbol"],
                    direction=leg["direction"],
                    exclude_leg_id=int(leg["id"]),
                    opened_at=float(leg["opened_at"]),
                    closed_at=float(leg["closed_at"]) if leg.get("closed_at") else None,
                ):
                    continue
                hist = await self.adapter.fetch_closed_position_pnl(
                    symbol=leg["symbol"],
                    direction=leg["direction"],
                    opened_at_ts=float(leg["opened_at"]),
                    closed_at_ts=float(leg["closed_at"]) if leg.get("closed_at") else None,
                )
                if hist is not None:
                    settled_pnl = round(hist["realized_pnl_usd"], 2)
                    fields: dict[str, Any] = {}
                    if abs(settled_pnl - float(leg.get("realized_pnl_usd") or 0.0)) >= 0.01:
                        fields["realized_pnl_usd"] = settled_pnl
                    if hist["open_avg_price"] > 0 and abs(hist["open_avg_price"] - float(leg["entry_price"])) > 1e-8:
                        fields["entry_price"] = hist["open_avg_price"]
                    if fields:
                        await self.db.update_leg(leg["id"], fields)
                        updated_legs += 1
                        basket_changed = True
            if basket_changed:
                await self.db.refresh_basket_status(b["id"])

        return {"updated_legs": updated_legs, "auto_closed_legs": auto_closed_legs}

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
        managed = [
            b
            for b in open_baskets
            if (b.get("auto_manage_mode") or "none") != "none"
            and b["id"] not in self._busy_basket_ids
            and b["status"] not in ("OPENING", "CLOSING")
        ]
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

        await self._cancel_leg_sl(leg)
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
                ord_oid = str(ord_res.get("id") or "")
                if ord_oid and not ord_res.get("average") and hasattr(self.adapter, "fetch_order_fill"):
                    fill_info = await self.adapter.fetch_order_fill(ord_oid, sym)
                    if fill_info:
                        ord_res = fill_info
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
            if leg["status"] in ("OPEN", "UNPROTECTED", "CLOSING")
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
            if leg["status"] in ("OPEN", "UNPROTECTED", "CLOSING")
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

            if l["status"] in ("OPEN", "UNPROTECTED", "CLOSING") and cur_px and l["entry_price"] > 0:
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

    # ------------------------------------------------------------------
    # Portfolio-Wide Auto Limit-Close TP (Combined Open Baskets vs Live Equity)
    # ------------------------------------------------------------------

    async def _get_equity_cached(self, max_age_sec: float = 20.0) -> tuple[float, str]:
        eq, src, ts = self._cached_equity
        if eq > 0 and (time.monotonic() - ts) < max_age_sec:
            return eq, src
        eq, src = await self.adapter.fetch_account_equity_usdt()
        self._cached_equity = (eq, src, time.monotonic())
        return eq, src

    async def get_portfolio_tp_config(self) -> dict[str, Any]:
        cfg = await self.db.get_app_setting(PORTFOLIO_TP_SETTING_KEY, DEFAULT_PORTFOLIO_TP)
        raw_ids = cfg.get("tracked_basket_ids") or []
        cfg["tracked_basket_ids"] = sorted({int(x) for x in raw_ids})
        return cfg

    async def update_portfolio_tp_config(
        self, req: UpdatePortfolioTPRequest
    ) -> PortfolioTPStatus:
        cfg = await self.get_portfolio_tp_config()
        was_enabled = bool(cfg.get("enabled", False))
        if req.enabled is not None:
            cfg["enabled"] = bool(req.enabled)
        if req.target_pct is not None:
            cfg["target_pct"] = round(float(req.target_pct), 4)
        if req.auto_disarm is not None:
            cfg["auto_disarm"] = bool(req.auto_disarm)

        now_enabled = bool(cfg.get("enabled", False))
        if not was_enabled and now_enabled:
            # Snapshot all currently open/partial baskets at arm time
            open_raw = await self.db.list_baskets(include_closed=False)
            cfg["tracked_basket_ids"] = sorted({int(b["id"]) for b in open_raw})
        elif was_enabled and not now_enabled:
            # Disarmed: reset tracked set so next arm starts fresh
            cfg["tracked_basket_ids"] = []

        await self.db.set_app_setting(PORTFOLIO_TP_SETTING_KEY, cfg)
        await self.db.log_audit("PORTFOLIO_TP_UPDATED", cfg)
        return await self.get_portfolio_tp_status()

    async def _resolve_tracked_baskets(
        self, cfg: dict[str, Any]
    ) -> tuple[list[BasketRecord], list[BasketRecord], list[int]]:
        """
        Return (scoped_baskets, open_baskets_in_scope, tracked_ids).
        - When armed: includes ALL tracked_basket_ids (even if one later closed via SL/TP)
          PLUS any newly opened basket (automatically appended & persisted to tracked_basket_ids).
        - When disarmed: returns currently open/partial baskets for live preview.
        """
        enabled = bool(cfg.get("enabled", False))
        tracked_ids: list[int] = list(cfg.get("tracked_basket_ids") or [])

        if not enabled:
            open_baskets = await self.list_enriched_baskets(include_closed=False)
            return open_baskets, open_baskets, []

        all_baskets = await self.list_enriched_baskets(include_closed=True)
        by_id = {b.id: b for b in all_baskets}
        open_now_ids = {b.id for b in all_baskets if b.status != "CLOSED"}

        # Keep existing tracked baskets (including any that already closed via SL/TP)
        # AND auto-include any newly opened baskets while armed.
        merged_ids = sorted((set(tracked_ids) & set(by_id.keys())) | open_now_ids)
        if merged_ids != tracked_ids:
            cfg["tracked_basket_ids"] = merged_ids
            await self.db.set_app_setting(PORTFOLIO_TP_SETTING_KEY, cfg)
            tracked_ids = merged_ids

        scoped = [by_id[bid] for bid in tracked_ids if bid in by_id]
        open_in_scope = [b for b in scoped if b.status != "CLOSED"]
        return scoped, open_in_scope, tracked_ids

    async def get_portfolio_tp_status(
        self,
        scoped_baskets: Optional[list[BasketRecord]] = None,
        open_in_scope: Optional[list[BasketRecord]] = None,
        tracked_ids: Optional[list[int]] = None,
        fresh_equity: bool = False,
    ) -> PortfolioTPStatus:
        cfg = await self.get_portfolio_tp_config()
        if scoped_baskets is None or open_in_scope is None or tracked_ids is None:
            scoped_baskets, open_in_scope, tracked_ids = await self._resolve_tracked_baskets(cfg)

        eq, eq_src = await self._get_equity_cached(max_age_sec=0.0 if fresh_equity else 20.0)
        target_pct = float(cfg.get("target_pct", 0.2))
        target_usd = round(eq * (target_pct / 100.0), 2) if eq > 0 else 0.0

        gross_pnl = 0.0
        est_exit_fee = 0.0
        for b in scoped_baskets:
            gross_pnl += float(b.total_unrealized_pnl_usd or 0.0) + float(b.total_realized_pnl_usd or 0.0)
            if b.status != "CLOSED":
                for l in b.legs:
                    if l.status in ("OPEN", "UNPROTECTED") and l.remaining_contracts > 0:
                        px = float(l.current_price or l.entry_price or 0.0)
                        rem_notional = l.remaining_contracts * l.contract_size * px
                        est_exit_fee += rem_notional * MAKER_EXIT_FEE_RATE

        net_pnl = round(gross_pnl - est_exit_fee, 2)
        net_pnl_pct = round((net_pnl / eq) * 100.0, 4) if eq > 0 else 0.0

        return PortfolioTPStatus(
            enabled=bool(cfg.get("enabled", False)),
            target_pct=target_pct,
            auto_disarm=bool(cfg.get("auto_disarm", True)),
            tracked_basket_ids=tracked_ids,
            last_triggered_at=cfg.get("last_triggered_at"),
            last_trigger_pnl_usd=cfg.get("last_trigger_pnl_usd"),
            equity_usdt=round(eq, 2),
            equity_source=eq_src,
            target_usd=target_usd,
            open_baskets_count=len(open_in_scope),
            combined_gross_pnl_usd=round(gross_pnl, 2),
            est_exit_fee_usd=round(est_exit_fee, 2),
            combined_net_pnl_usd=net_pnl,
            combined_net_pnl_pct=net_pnl_pct,
            in_progress=self._portfolio_tp_in_progress,
        )

    async def check_portfolio_tp_tick(self) -> int:
        """
        Check if combined Total PnL across the tracked basket group (locked when armed +
        any newly opened baskets, keeping already-closed tracked baskets in the PnL sum
        so an SL'd basket can never falsely trigger a close of remaining open baskets)
        net of est. 0.02% maker exit fee >= target_pct of live account equity.
        If so, close all still-open tracked alt baskets via 40s post_only limit_chase.
        """
        if self._portfolio_tp_in_progress:
            return 0
        cfg = await self.get_portfolio_tp_config()
        if not cfg.get("enabled", False):
            return 0

        async with self._portfolio_tp_lock:
            if self._portfolio_tp_in_progress:
                return 0
            cfg = await self.get_portfolio_tp_config()
            if not cfg.get("enabled", False):
                return 0

            scoped_baskets, open_baskets, tracked_ids = await self._resolve_tracked_baskets(cfg)
            if not open_baskets:
                # If tracked baskets existed and all of them have now closed on their own,
                # disarm cleanly so stale closed losses don't linger into a future session.
                if tracked_ids and cfg.get("auto_disarm", True):
                    cfg["enabled"] = False
                    cfg["tracked_basket_ids"] = []
                    await self.db.set_app_setting(PORTFOLIO_TP_SETTING_KEY, cfg)
                    await self.db.log_audit(
                        "PORTFOLIO_AUTO_TP_ALL_CLOSED",
                        {"closed_tracked_ids": tracked_ids},
                    )
                return 0

            # Safety: skip if any tracked basket is currently OPENING or CLOSING in background
            if any(
                b.id in self._busy_basket_ids or b.status in ("OPENING", "CLOSING")
                for b in open_baskets
            ):
                return 0

            # Safety: require live current_price on every active leg so a missing price
            # on a losing leg can never falsely trigger a portfolio close.
            for b in open_baskets:
                for l in b.legs:
                    if l.status in ("OPEN", "UNPROTECTED") and l.remaining_contracts > 0:
                        if not l.current_price or l.current_price <= 0:
                            logger.debug(
                                "Portfolio TP skipped tick: missing live price on %s (leg #%d)",
                                l.symbol,
                                l.id,
                            )
                            return 0

            status = await self.get_portfolio_tp_status(
                scoped_baskets=scoped_baskets,
                open_in_scope=open_baskets,
                tracked_ids=tracked_ids,
                fresh_equity=False,
            )
            if status.equity_usdt <= 0 or status.target_usd <= 0:
                return 0
            if status.combined_net_pnl_usd < status.target_usd:
                return 0

            # Triggered! Persist disarm state BEFORE closing so restarts can't re-fire.
            self._portfolio_tp_in_progress = True
            now = time.time()
            close_ids = [b.id for b in open_baskets]
            cfg["last_triggered_at"] = now
            cfg["last_trigger_pnl_usd"] = status.combined_net_pnl_usd
            cfg["tracked_basket_ids"] = []
            if cfg.get("auto_disarm", True):
                cfg["enabled"] = False
            await self.db.set_app_setting(PORTFOLIO_TP_SETTING_KEY, cfg)

            await self.db.log_audit(
                "PORTFOLIO_AUTO_TP_TRIGGERED",
                {
                    "tracked_basket_ids": tracked_ids,
                    "closed_basket_ids": close_ids,
                    "equity_usdt": status.equity_usdt,
                    "target_pct": status.target_pct,
                    "target_usd": status.target_usd,
                    "combined_gross_pnl_usd": status.combined_gross_pnl_usd,
                    "est_exit_fee_usd": status.est_exit_fee_usd,
                    "combined_net_pnl_usd": status.combined_net_pnl_usd,
                    "auto_disarmed": bool(cfg.get("auto_disarm", True)),
                },
            )
            await self.db.create_alert(
                severity="INFO",
                message=(
                    f"Auto Limit-Close triggered on {len(close_ids)} open basket(s) "
                    f"({', '.join('#' + str(i) for i in close_ids)}; tracked {', '.join('#' + str(i) for i in tracked_ids)}): "
                    f"net PnL +${status.combined_net_pnl_usd:.2f} (+{status.combined_net_pnl_pct:.2f}% eq) "
                    f">= target +${status.target_usd:.2f} (+{status.target_pct:.2f}%)."
                    + (" Auto-disarmed." if cfg.get("auto_disarm", True) else "")
                ),
            )
            logger.info(
                "Portfolio Auto Limit-Close triggered on baskets %s (tracked=%s, net=$%.2f >= target=$%.2f)",
                close_ids,
                tracked_ids,
                status.combined_net_pnl_usd,
                status.target_usd,
            )

        # Execute limit_chase closes concurrently across all still-open tracked baskets
        closed_count = 0
        try:
            results = await asyncio.gather(
                *(self.close_basket(bid, close_mode="limit_chase") for bid in close_ids),
                return_exceptions=True,
            )
            for bid, res in zip(close_ids, results):
                if isinstance(res, Exception):
                    logger.error("Portfolio Auto Limit-Close error on basket #%d: %s", bid, res)
                    await self.db.create_alert(
                        severity="CRITICAL",
                        message=f"Portfolio Auto Limit-Close failed on Basket #{bid}: {res}",
                        basket_id=bid,
                    )
                else:
                    closed_count += 1
        finally:
            self._portfolio_tp_in_progress = False
        return closed_count
