"""BloFin USDT-M Perpetual CCXT async adapter (Hedge Mode) + Binance BTC feed."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any, Awaitable, Callable, Optional, TypeVar

import ccxt.async_support as ccxt

from app.config import Settings
from app.exchange.base import MarketSpec, TopOfBook, assert_not_btc, extract_base_asset

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, ccxt.RateLimitExceeded):
        return True
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg or "rate limit" in msg


class BloFinAdapter:
    """Async BloFin futures adapter with hard BTC mutation blacklist and Binance BTC OHLCV feed."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        blofin_conf: dict[str, Any] = {
            "enableRateLimit": True,
            "rateLimit": 150,  # Polite 150ms spacing to share BloFin UID quota safely with BTC bot
            "options": {"defaultType": "swap"},
        }
        if settings.has_credentials:
            blofin_conf.update(
                {
                    "apiKey": settings.blofin_api_key,
                    "secret": settings.blofin_secret,
                    "password": settings.blofin_password,
                }
            )
        self.blofin = ccxt.blofin(blofin_conf)
        # Public read-only Binance USD-M Futures client for deep BTC volume profile feed
        self.binance = ccxt.binanceusdm({"enableRateLimit": True})

        self._markets: dict[str, dict[str, Any]] = {}
        self._specs: dict[str, MarketSpec] = {}
        self._initialized: bool = False
        self._hedge_mode_status: dict[str, Any] = {
            "checked": False,
            "mode": "unknown",
            "is_hedge": None,
            "note": "Not verified yet",
        }
        # Centralized pacing & caching to prevent BloFin HTTP 429 bursts
        self._private_lock = asyncio.Lock()
        self._last_private_call_ts: float = 0.0
        self._min_private_gap_sec: float = 0.22  # <= ~4.5 private req/s
        self._public_sem = asyncio.Semaphore(3)
        self._leverage_cache: dict[tuple[str, str], int] = {}

    async def _paced_private(
        self,
        fn: Callable[..., Awaitable[T]],
        *args: Any,
        retries: int = 4,
        **kwargs: Any,
    ) -> T:
        """Pace private BloFin request starts with minimum spacing (without holding the lock across HTTP I/O) and automatic 429 backoff."""
        for attempt in range(retries):
            async with self._private_lock:
                now = time.monotonic()
                wait = self._min_private_gap_sec - (now - self._last_private_call_ts)
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last_private_call_ts = time.monotonic()
            try:
                return await fn(*args, **kwargs)
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < retries - 1:
                    backoff = 0.6 * (2 ** attempt)
                    logger.warning(
                        "BloFin 429 rate-limit on %s (attempt %d/%d) — retrying in %.1fs",
                        getattr(fn, "__name__", str(fn)),
                        attempt + 1,
                        retries,
                        backoff,
                    )
                    async with self._private_lock:
                        self._last_private_call_ts = max(
                            self._last_private_call_ts, time.monotonic() + backoff
                        )
                    await asyncio.sleep(backoff)
                else:
                    raise
        raise RuntimeError("Exhausted retries on BloFin private request")

    async def _paced_public(
        self,
        fn: Callable[..., Awaitable[T]],
        *args: Any,
        retries: int = 3,
        **kwargs: Any,
    ) -> T:
        """Bound concurrent public BloFin requests and retry gracefully on HTTP 429."""
        for attempt in range(retries):
            async with self._public_sem:
                try:
                    return await fn(*args, **kwargs)
                except Exception as exc:
                    if _is_rate_limit_error(exc) and attempt < retries - 1:
                        backoff = 0.5 * (2 ** attempt)
                        logger.warning(
                            "BloFin 429 on public %s (attempt %d/%d) — retrying in %.1fs",
                            getattr(fn, "__name__", str(fn)),
                            attempt + 1,
                            retries,
                            backoff,
                        )
                    else:
                        raise
            await asyncio.sleep(0.5 * (2 ** attempt))
        raise RuntimeError("Exhausted retries on BloFin public request")

    async def initialize(self) -> None:
        if self._initialized:
            return
        try:
            self._markets = await self.blofin.load_markets()
            for sym, m in self._markets.items():
                if not m.get("swap") or not m.get("linear"):
                    continue
                if m.get("quote") != "USDT":
                    continue
                contract_size = float(m.get("contractSize") or 1.0)
                limits_amt = (m.get("limits") or {}).get("amount") or {}
                min_contracts = float(limits_amt.get("min") or 1.0)
                prec_amt = (m.get("precision") or {}).get("amount")
                if prec_amt is not None:
                    amount_step = (
                        float(prec_amt)
                        if float(prec_amt) < 1
                        else (10.0 ** (-int(prec_amt)) if int(prec_amt) > 0 else 1.0)
                    )
                else:
                    amount_step = min_contracts
                prec_price = (m.get("precision") or {}).get("price")
                price_precision = float(prec_price) if prec_price is not None else 0.0001
                self._specs[sym] = MarketSpec(
                    symbol=sym,
                    base=str(m.get("base") or extract_base_asset(sym)).upper(),
                    contract_size=contract_size,
                    min_contracts=min_contracts,
                    amount_step=amount_step,
                    price_precision=price_precision,
                    active=bool(m.get("active", True)),
                )
            self._initialized = True
            logger.info("Loaded %d BloFin USDT-M perpetual markets.", len(self._specs))
        except Exception as exc:
            logger.error("Failed loading BloFin markets: %s", exc)
            raise

        if self.settings.has_credentials:
            await self.verify_hedge_mode()

    async def close(self) -> None:
        for client in (self.blofin, self.binance):
            try:
                await client.close()
            except Exception:
                pass

    def get_market_spec(self, symbol: str) -> Optional[MarketSpec]:
        return self._specs.get(symbol)

    def list_usdt_perp_symbols(self) -> list[str]:
        return [s for s, spec in self._specs.items() if spec.active]

    def format_price(self, symbol: str, price: float) -> float:
        try:
            return float(self.blofin.price_to_precision(symbol, price))
        except Exception:
            if price >= 1000:
                return round(price, 1)
            if price >= 10:
                return round(price, 3)
            if price >= 0.1:
                return round(price, 5)
            return round(price, 7)

    def format_amount(self, symbol: str, contracts: float) -> float:
        spec = self._specs.get(symbol)
        try:
            return float(self.blofin.amount_to_precision(symbol, contracts))
        except Exception:
            step = spec.amount_step if spec and spec.amount_step > 0 else 1.0
            return round(math.floor(contracts / step) * step, 6)

    # ------------------------------------------------------------------
    # Read-Only Market Data (BTC Allowed Here for Charting & Beta)
    # ------------------------------------------------------------------

    async def fetch_btc_ohlcv(
        self,
        feed: str,
        timeframe: str,
        since_ms: Optional[int] = None,
        limit: int = 300,
    ) -> list[list[float]]:
        """Fetch BTC/USDT perpetual candles from Binance (default) or BloFin."""
        symbol = "BTC/USDT:USDT"
        if feed == "binance":
            try:
                return await self.binance.fetch_ohlcv(
                    symbol, timeframe=timeframe, since=since_ms, limit=limit
                )
            except Exception as exc:
                logger.warning("Binance BTC OHLCV failed (%s), falling back to BloFin.", exc)
        return await self.blofin.fetch_ohlcv(
            symbol, timeframe=timeframe, since=since_ms, limit=limit
        )

    async def fetch_btc_ohlcv_range(
        self,
        feed: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
        max_batches: int = 12,
    ) -> list[list[float]]:
        """Paginate BTC OHLCV over [start_ms, end_ms] for accurate FRVP profiles."""
        tf_ms = self._timeframe_to_ms(timeframe)
        all_rows: dict[int, list[float]] = {}
        cursor = start_ms
        limit = 1000 if feed == "binance" else 300

        for _ in range(max_batches):
            if cursor >= end_ms:
                break
            batch = await self.fetch_btc_ohlcv(
                feed=feed, timeframe=timeframe, since_ms=cursor, limit=limit
            )
            if not batch:
                break
            newest = cursor
            for row in batch:
                ts = int(row[0])
                if start_ms <= ts <= end_ms:
                    all_rows[ts] = row
                if ts > newest:
                    newest = ts
            if newest <= cursor or len(batch) < 2:
                break
            cursor = newest + tf_ms

        return [all_rows[k] for k in sorted(all_rows.keys())]

    @staticmethod
    def _timeframe_to_ms(tf: str) -> int:
        mapping = {
            "1m": 60_000,
            "5m": 5 * 60_000,
            "15m": 15 * 60_000,
            "30m": 30 * 60_000,
            "1h": 3_600_000,
            "4h": 4 * 3_600_000,
            "1d": 86_400_000,
        }
        return mapping.get(tf, 900_000)

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since_ms: Optional[int] = None,
        limit: int = 200,
    ) -> list[list[float]]:
        return await self._paced_public(
            self.blofin.fetch_ohlcv,
            symbol,
            timeframe=timeframe,
            since=since_ms,
            limit=limit,
        )

    async def fetch_tickers(self) -> dict[str, dict[str, Any]]:
        return await self.blofin.fetch_tickers()

    async def fetch_top_of_book(self, symbol: str) -> TopOfBook:
        ob = await self._paced_public(self.blofin.fetch_order_book, symbol, limit=5)
        bids = ob.get("bids") or []
        asks = ob.get("asks") or []
        if bids and asks:
            bid = float(bids[0][0])
            ask = float(asks[0][0])
            mid = (bid + ask) / 2.0
            spread_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 0.0
            return TopOfBook(symbol=symbol, bid=bid, ask=ask, last=mid, spread_bps=spread_bps)
        t = await self._paced_public(self.blofin.fetch_ticker, symbol)
        last = float(t.get("last") or t.get("close") or 0.0)
        bid = float(t.get("bid") or last)
        ask = float(t.get("ask") or last)
        mid = (bid + ask) / 2.0 if (bid and ask) else last
        spread_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 0.0
        return TopOfBook(symbol=symbol, bid=bid, ask=ask, last=last, spread_bps=spread_bps)

    async def fetch_funding_info(
        self, symbol: str
    ) -> tuple[Optional[float], Optional[float]]:
        """Return (funding_rate_pct, funding_interval_hours) for a BloFin perp."""
        try:
            fr = await self._paced_public(self.blofin.fetch_funding_rate, symbol)
            rate_raw = fr.get("fundingRate")
            rate_pct = float(rate_raw) * 100.0 if rate_raw is not None else None
            interval_h: Optional[float] = None
            info = fr.get("info") or {}
            # BloFin returns fundingTime and nextFundingTime in ms
            ft = info.get("fundingTime") or fr.get("fundingTimestamp")
            nft = info.get("nextFundingTime") or fr.get("nextFundingTimestamp")
            if ft and nft:
                diff_h = abs(float(nft) - float(ft)) / 3_600_000.0
                if 0.5 <= diff_h <= 24.0:
                    interval_h = round(diff_h, 1)
            if interval_h is None:
                interval_str = str(fr.get("interval") or "")
                if interval_str.endswith("h"):
                    try:
                        interval_h = float(interval_str[:-1])
                    except ValueError:
                        pass
            return rate_pct, interval_h
        except Exception as exc:
            logger.debug("Funding fetch failed for %s: %s", symbol, exc)
            return None, None

    # ------------------------------------------------------------------
    # Account Info & Hedge Mode Verification (Read-Only)
    # ------------------------------------------------------------------

    async def verify_hedge_mode(self) -> dict[str, Any]:
        """Read BloFin position mode without ever mutating it."""
        if not self.settings.has_credentials:
            self._hedge_mode_status = {
                "checked": False,
                "mode": "no_credentials",
                "is_hedge": None,
                "note": "No BloFin API credentials in .env (public / DRY_RUN mode).",
            }
            return self._hedge_mode_status
        try:
            # BloFin private endpoint: GET /api/v1/account/position-mode
            method = getattr(self.blofin, "privateGetAccountPositionMode", None)
            if method is not None:
                resp = await method()
                data = resp.get("data") or {}
                if isinstance(data, list) and data:
                    data = data[0]
                mode = str(data.get("positionMode") or "unknown")
                is_hedge = mode == "long_short_mode"
                self._hedge_mode_status = {
                    "checked": True,
                    "mode": mode,
                    "is_hedge": is_hedge,
                    "note": (
                        "Verified Hedge Mode (long_short_mode)."
                        if is_hedge
                        else f"WARNING: Account is in '{mode}', expected 'long_short_mode'!"
                    ),
                }
                return self._hedge_mode_status
        except Exception as exc:
            logger.warning("Could not query BloFin position mode: %s", exc)
            self._hedge_mode_status = {
                "checked": False,
                "mode": "error",
                "is_hedge": None,
                "note": f"Position mode check failed: {exc}",
            }
        return self._hedge_mode_status

    @property
    def hedge_mode_status(self) -> dict[str, Any]:
        return self._hedge_mode_status

    async def fetch_account_equity_usdt(self) -> tuple[float, str]:
        """Return (equity_usdt, source). Uses live BloFin balance if keys exist & not dry_run."""
        if self.settings.has_credentials:
            try:
                bal = await self._paced_private(self.blofin.fetch_balance, {"type": "swap"})
                usdt = bal.get("USDT") or {}
                total = float(usdt.get("total") or 0.0)
                if total <= 0:
                    info_data = (bal.get("info") or {}).get("data") or {}
                    total = float(info_data.get("totalEquity") or 0.0)
                if total > 0:
                    return total, "live_blofin"
            except Exception as exc:
                logger.warning("Failed fetching BloFin live equity: %s", exc)
        return self.settings.dry_run_equity_usdt, "dry_run_default"

    # ------------------------------------------------------------------
    # Trading Mutations (ALL HARD-BLACKLIST BTC)
    # ------------------------------------------------------------------

    async def set_isolated_leverage(
        self, symbol: str, direction: str, leverage: int
    ) -> None:
        assert_not_btc(symbol, action="set_isolated_leverage")
        cache_key = (symbol, direction.lower())
        if self._leverage_cache.get(cache_key) == leverage:
            return
        try:
            await self._paced_private(
                self.blofin.set_leverage,
                symbol=symbol,
                leverage=leverage,
                params={"marginMode": "isolated", "positionSide": direction},
            )
            self._leverage_cache[cache_key] = leverage
        except Exception as exc:
            logger.warning(
                "set_leverage(%s, %s, %dx) returned notice: %s",
                symbol,
                direction,
                leverage,
                exc,
            )

    async def place_post_only_limit(
        self,
        symbol: str,
        direction: str,
        contracts: float,
        price: float,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        assert_not_btc(symbol, action="place_post_only_limit")
        if reduce_only:
            side = "sell" if direction == "long" else "buy"
        else:
            side = "buy" if direction == "long" else "sell"
        amt = self.format_amount(symbol, contracts)
        px = self.format_price(symbol, price)
        # Pass orderType='post_only' explicitly: CCXT's BloFin create_order_request has a bug
        # where postOnly=True sets request['type']='post_only' while leaving orderType='limit',
        # allowing orders to cross the book and incur 0.06% taker fees instead of 0.02% maker.
        params: dict[str, Any] = {
            "marginMode": "isolated",
            "positionSide": direction,
            "orderType": "post_only",
        }
        if reduce_only:
            params["reduceOnly"] = True
        return await self._paced_private(
            self.blofin.create_order,
            symbol=symbol,
            type="limit",
            side=side,
            amount=amt,
            price=px,
            params=params,
        )

    async def fetch_order_status(self, order_id: str, symbol: str) -> dict[str, Any]:
        assert_not_btc(symbol, action="fetch_order_status")
        return await self._paced_private(self.blofin.fetch_order, order_id, symbol)

    async def fetch_order_fill(
        self, order_id: str, symbol: str, retries: int = 3
    ) -> dict[str, Any]:
        """Fetch actual executed average fill price, filled qty, and fee after a market order."""
        assert_not_btc(symbol, action="fetch_order_fill")

        last: dict[str, Any] = {}
        for attempt in range(retries):
            try:
                st = await self._paced_private(self.blofin.fetch_order, order_id, symbol)
                last = st
                avg = float(st.get("average") or 0.0)
                filled = float(st.get("filled") or 0.0)
                if avg > 0 and filled > 0:
                    return st
            except Exception as exc:
                logger.debug("fetch_order_fill(%s, %s) attempt %d: %s", order_id, symbol, attempt + 1, exc)
            if attempt < retries - 1:
                await asyncio.sleep(0.35 * (attempt + 1))
        return last

    async def fetch_closed_position_pnl(
        self,
        symbol: str,
        direction: str,
        opened_at_ts: float,
        closed_at_ts: Optional[float] = None,
    ) -> Optional[dict[str, float]]:
        """
        Query BloFin's native /api/v1/account/positions-history to retrieve exact
        exchange-settled net realizedPnl (including trading fees & funding),
        openAveragePrice, and closeAveragePrice for a closed isolated Hedge-Mode leg.
        """
        if not self.settings.has_credentials:
            return None
        method = getattr(self.blofin, "privateGetAccountPositionsHistory", None)
        if method is None:
            return None

        market = self._markets.get(symbol) or {}
        inst_id = str(market.get("id") or symbol.split(":")[0].replace("/", "-"))
        try:
            resp = await self._paced_private(method, {"instId": inst_id, "limit": "20"})
            rows = resp.get("data") or []
        except Exception as exc:
            logger.debug("positions-history fetch failed for %s: %s", symbol, exc)
            return None

        best_row: Optional[dict[str, Any]] = None
        best_score = float("inf")
        for row in rows:
            if str(row.get("marginMode") or "").lower() != "isolated":
                continue
            if str(row.get("positionSide") or "").lower() != direction.lower():
                continue
            c_ms = float(row.get("createTime") or 0.0)
            u_ms = float(row.get("updateTime") or 0.0)
            if c_ms <= 0 or u_ms <= 0:
                continue
            c_sec = c_ms / 1000.0
            u_sec = u_ms / 1000.0
            # Open time should be within 120s of our recorded opened_at_ts
            open_diff = abs(c_sec - opened_at_ts)
            if open_diff > 180.0:
                continue
            close_diff = abs(u_sec - closed_at_ts) if closed_at_ts else 0.0
            if closed_at_ts and close_diff > 300.0:
                continue
            score = open_diff + close_diff
            if score < best_score:
                best_score = score
                best_row = row

        if best_row is None:
            return None

        return {
            "realized_pnl_usd": float(best_row.get("realizedPnl") or 0.0),
            "open_avg_price": float(best_row.get("openAveragePrice") or 0.0),
            "close_avg_price": float(best_row.get("closeAveragePrice") or 0.0),
            "fee_usd": float(best_row.get("fee") or 0.0),
            "closed_at_ts": float(best_row.get("updateTime") or 0.0) / 1000.0,
        }

    async def fetch_filled_close_order(
        self,
        symbol: str,
        sl_order_id: Optional[str] = None,
        tp_order_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Query BloFin /api/v1/trade/orders-history for a strictly matching FILLED close order
        whose algoId == sl_order_id (SL trigger fired) or orderId == tp_order_id (TP limit filled).
        Used to reconcile individual legs cleanly when multiple baskets share the same (symbol, side).
        """
        if not self.settings.has_credentials:
            return None
        sl_id = str(sl_order_id or "").strip()
        tp_id = str(tp_order_id or "").strip()
        if not sl_id and not tp_id:
            return None

        method = getattr(self.blofin, "privateGetTradeOrdersHistory", None)
        if method is None:
            return None

        market = self._markets.get(symbol) or {}
        inst_id = str(market.get("id") or symbol.split(":")[0].replace("/", "-"))
        try:
            resp = await self._paced_private(method, {"instId": inst_id, "limit": "50"})
            rows = resp.get("data") or []
        except Exception as exc:
            logger.debug("orders-history fetch failed for %s: %s", symbol, exc)
            return None

        for row in rows:
            state = str(row.get("state") or "").lower()
            filled_sz = float(row.get("filledSize") or 0.0)
            if state != "filled" or filled_sz <= 0:
                continue
            row_algo = str(row.get("algoId") or "").strip()
            row_oid = str(row.get("orderId") or "").strip()

            reason: Optional[str] = None
            if sl_id and row_algo and row_algo == sl_id:
                reason = "SL"
            elif tp_id and row_oid and row_oid == tp_id:
                reason = "TP"
            if reason is None:
                continue

            return {
                "reason": reason,
                "order_id": row_oid,
                "algo_id": row_algo,
                "avg_price": float(row.get("averagePrice") or 0.0),
                "filled_size": filled_sz,
                "fee_usd": abs(float(row.get("fee") or 0.0)),
                "closed_at_ts": float(row.get("updateTime") or 0.0) / 1000.0,
            }

        return None

    async def cancel_order_safe(
        self,
        order_id: str,
        symbol: str,
        tpsl: bool = False,
        trigger: bool = False,
    ) -> bool:
        assert_not_btc(symbol, action="cancel_order")
        params: dict[str, Any] = {}
        if trigger:
            params["trigger"] = True
        elif tpsl:
            params["tpsl"] = True
        try:
            await self._paced_private(self.blofin.cancel_order, order_id, symbol, params=params)
            return True
        except Exception as exc:
            logger.debug(
                "cancel_order(%s, %s, params=%s) notice: %s", order_id, symbol, params, exc
            )
            return False

    async def place_market_order(
        self,
        symbol: str,
        direction: str,
        contracts: float,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        assert_not_btc(symbol, action="place_market_order")
        if reduce_only:
            side = "sell" if direction == "long" else "buy"
        else:
            side = "buy" if direction == "long" else "sell"
        amt = self.format_amount(symbol, contracts)
        params: dict[str, Any] = {
            "marginMode": "isolated",
            "positionSide": direction,
        }
        if reduce_only:
            params["reduceOnly"] = True
        return await self._paced_private(
            self.blofin.create_order,
            symbol=symbol,
            type="market",
            side=side,
            amount=amt,
            params=params,
        )

    async def place_stop_loss(
        self, symbol: str, direction: str, contracts: float, sl_price: float
    ) -> dict[str, Any]:
        assert_not_btc(symbol, action="place_stop_loss")
        close_side = "sell" if direction == "long" else "buy"
        amt = self.format_amount(symbol, contracts)
        px = self.format_price(symbol, sl_price)
        return await self._paced_private(
            self.blofin.create_order,
            symbol=symbol,
            type="market",
            side=close_side,
            amount=amt,
            params={
                "marginMode": "isolated",
                "positionSide": direction,
                "reduceOnly": True,
                "stopLossPrice": px,
            },
        )

    async def place_take_profit(
        self, symbol: str, direction: str, contracts: float, tp_price: float
    ) -> dict[str, Any]:
        assert_not_btc(symbol, action="place_take_profit")
        close_side = "sell" if direction == "long" else "buy"
        amt = self.format_amount(symbol, contracts)
        px = self.format_price(symbol, tp_price)
        return await self._paced_private(
            self.blofin.create_order,
            symbol=symbol,
            type="limit",
            side=close_side,
            amount=amt,
            price=px,
            params={
                "marginMode": "isolated",
                "positionSide": direction,
                "reduceOnly": True,
            },
        )

    async def cancel_symbol_tpsl(self, symbol: str, direction: str) -> int:
        """
        Cancel ALL open conditional SL/TP orders on BloFin matching (symbol, direction):
          1. Algo / Trigger orders (params={'trigger': True}) — where CCXT routes standalone stopLossPrice SLs
          2. Native TPSL orders    (params={'tpsl': True})    — combined/position TPSL orders
        """
        assert_not_btc(symbol, action="cancel_symbol_tpsl")
        cancelled = 0
        target_dir = direction.lower()

        for kind, flag_params, is_trigger, is_tpsl in (
            ("trigger", {"trigger": True}, True, False),
            ("tpsl", {"tpsl": True}, False, True),
        ):
            try:
                orders = await self._paced_private(
                    self.blofin.fetch_open_orders,
                    symbol=symbol,
                    params=flag_params,
                )
                for o in orders:
                    info = o.get("info") or {}
                    pos_side = str(info.get("positionSide") or "").lower()
                    if pos_side and pos_side != target_dir:
                        continue
                    oid = str(o.get("id") or info.get("algoId") or info.get("tpslId") or "")
                    if oid:
                        await self.cancel_order_safe(
                            oid, symbol, tpsl=is_tpsl, trigger=is_trigger
                        )
                        cancelled += 1
            except Exception as exc:
                logger.warning("cancel_symbol_tpsl(%s, kind=%s) failed: %s", symbol, kind, exc)

        return cancelled

    async def fetch_open_positions(
        self,
        symbols: Optional[list[str]] = None,
        raise_on_error: bool = False,
    ) -> list[dict[str, Any]]:
        if not self.settings.has_credentials:
            return []
        try:
            positions = await self._paced_private(self.blofin.fetch_positions, symbols=symbols)
            return [
                p
                for p in positions
                if abs(float(p.get("contracts") or 0.0)) > 0
            ]
        except Exception as exc:
            logger.warning("fetch_open_positions failed: %s", exc)
            if raise_on_error:
                raise
            return []
