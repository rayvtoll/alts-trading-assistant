"""Exchange adapter protocol and hard BTC safety guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Protocol


class ForbiddenSymbolError(PermissionError):
    """Raised when any trading mutation targets a hard-blacklisted symbol (BTC)."""


_BTC_BASE_PATTERN = re.compile(r"^(BTC|XBT|1000BTC)$", re.IGNORECASE)


def extract_base_asset(symbol: str) -> str:
    """Extract normalized base asset from CCXT or exchange symbol formats."""
    cleaned = symbol.strip().upper()
    if "/" in cleaned:
        return cleaned.split("/", 1)[0]
    if "-" in cleaned:
        return cleaned.split("-", 1)[0]
    if cleaned.endswith("USDT"):
        return cleaned[:-4]
    return cleaned


def is_btc_symbol(symbol: str) -> bool:
    base = extract_base_asset(symbol)
    return bool(_BTC_BASE_PATTERN.match(base))


def assert_not_btc(symbol: str, action: str = "trade") -> None:
    """Hard guardrail preventing this tool from ever touching BTC orders/positions."""
    if is_btc_symbol(symbol):
        raise ForbiddenSymbolError(
            f"BLOCKED: Cannot '{action}' on '{symbol}'. BTC is hard-blacklisted to protect your BTC algorithm."
        )


@dataclass
class MarketSpec:
    symbol: str
    base: str
    contract_size: float
    min_contracts: float
    amount_step: float
    price_precision: float  # tick size or decimal places
    active: bool = True


@dataclass
class TopOfBook:
    symbol: str
    bid: float
    ask: float
    last: float
    spread_bps: float


@dataclass
class OrderFillResult:
    order_id: str
    symbol: str
    direction: str
    filled_contracts: float
    avg_price: float
    mode_used: str  # "limit_chase_maker", "limit_chase_market_fallback", "market", "dry_run_*"
    status: str


class ExchangeAdapter(Protocol):
    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    def get_market_spec(self, symbol: str) -> Optional[MarketSpec]: ...
    def list_usdt_perp_symbols(self) -> list[str]: ...
    async def fetch_btc_ohlcv(
        self, feed: str, timeframe: str, since_ms: Optional[int] = None, limit: int = 300
    ) -> list[list[float]]: ...
    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, since_ms: Optional[int] = None, limit: int = 200
    ) -> list[list[float]]: ...
    async def fetch_tickers(self) -> dict[str, dict[str, Any]]: ...
    async def fetch_top_of_book(self, symbol: str) -> TopOfBook: ...
    async def fetch_funding_info(self, symbol: str) -> tuple[Optional[float], Optional[float]]: ...
    async def fetch_account_equity_usdt(self) -> tuple[float, str]: ...
    async def verify_hedge_mode(self) -> dict[str, Any]: ...
    async def set_isolated_leverage(self, symbol: str, direction: str, leverage: int) -> None: ...
    async def place_post_only_limit(
        self, symbol: str, direction: str, contracts: float, price: float
    ) -> dict[str, Any]: ...
    async def fetch_order_status(self, order_id: str, symbol: str) -> dict[str, Any]: ...
    async def cancel_order_safe(self, order_id: str, symbol: str, tpsl: bool = False) -> None: ...
    async def place_market_order(
        self, symbol: str, direction: str, contracts: float, reduce_only: bool = False
    ) -> dict[str, Any]: ...
    async def place_stop_loss(
        self, symbol: str, direction: str, contracts: float, sl_price: float
    ) -> dict[str, Any]: ...
    async def place_take_profit(
        self, symbol: str, direction: str, contracts: float, tp_price: float
    ) -> dict[str, Any]: ...
    async def cancel_symbol_tpsl(self, symbol: str, direction: str) -> int: ...
    async def fetch_open_positions(self, symbols: Optional[list[str]] = None) -> list[dict[str, Any]]: ...
