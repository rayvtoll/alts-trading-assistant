"""Pydantic schemas shared across services and FastAPI endpoints."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


Direction = Literal["long", "short"]
EntryMode = Literal["limit_chase", "market"]
BtcFeed = Literal["binance", "blofin"]
AutoManageMode = Literal["none", "be_1r", "trail_7", "trail_5", "scale50_be"]


class SignalGateItem(BaseModel):
    label: str
    passed: bool
    value: str
    detail: str


class Signal3FStatus(BaseModel):
    feed: BtcFeed
    signal: Literal["LONG", "SHORT", "FLAT"]
    is_workday: bool
    actionable: bool  # True only if signal != FLAT and is_workday
    btc_price: float
    ema_d20: float
    ema4h_8: float
    ema4h_21: float
    poc_7d: float
    eth_btc_above_7d: bool
    sol_btc_above_7d: bool
    gates: list[SignalGateItem]
    summary: str
    updated_at: float


class CandleItem(BaseModel):
    time: int  # Unix seconds (Lightweight Charts native format)
    open: float
    high: float
    low: float
    close: float
    volume: float


class FrvpBin(BaseModel):
    price_low: float
    price_high: float
    price_mid: float
    volume: float
    buy_volume: float
    sell_volume: float
    in_value_area: bool
    is_poc: bool


class FrvpResult(BaseModel):
    feed: BtcFeed
    start_ts: int  # Unix seconds
    end_ts: int
    value_area_pct: float = 0.90
    total_volume: float
    poc: float
    vah: float
    val: float
    range_high: float
    range_low: float
    current_price: float
    status: Literal[
        "INSIDE_RANGE",
        "DEVIATION_ABOVE_VAH",
        "DEVIATION_BELOW_VAL",
        "RECLAIM_SHORT",
        "RECLAIM_LONG",
    ]
    status_detail: str
    candle_timeframe_used: str
    candle_count: int
    bins: list[FrvpBin]


class SavedFrvpRange(BaseModel):
    id: int
    name: str
    feed: BtcFeed
    start_ts: int
    end_ts: int
    extend_right: bool = False
    value_area_pct: float = 0.90
    created_at: float


class CreateFrvpRangeRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    feed: BtcFeed = "binance"
    start_ts: int
    end_ts: int
    extend_right: bool = False
    value_area_pct: float = Field(default=0.90, ge=0.50, le=0.99)


class EcosystemPairInfo(BaseModel):
    pair: str
    price: float
    change_24h_pct: float
    change_7d_pct: float
    above_7d_ema: bool
    trend: Literal["UP", "DOWN", "FLAT"]


class RegimeSummary(BaseModel):
    btc_price: float
    btc_change_24h_pct: float
    btc_change_7d_pct: float
    eth_btc: EcosystemPairInfo
    sol_btc: EcosystemPairInfo
    leader_label: str
    leader_ecosystem: Literal["SOL", "ETH", "BTC_DOM", "MIXED"]
    updated_at: float


class TokenMetrics(BaseModel):
    symbol: str  # e.g. "SOL/USDT:USDT"
    base: str  # e.g. "SOL"
    ecosystem: str
    price: float
    median_7d_volume_usd: float
    volume_24h_usd: float
    ret_24h_pct: float
    ret_3d_pct: float
    ret_7d_pct: float
    rs_vs_btc_3d_pct: float
    rs_vs_btc_7d_pct: float
    vol_adj_momentum: float
    beta_btc: float
    r2_btc: float
    funding_rate_pct: Optional[float] = None  # per interval, in %
    funding_interval_hours: Optional[float] = None
    spread_bps: Optional[float] = None
    daily_vol_pct: Optional[float] = None
    score_long: float
    score_short: float
    why_summary: str
    warnings: list[str] = Field(default_factory=list)
    auto_excluded: bool = False
    exclude_reasons: list[str] = Field(default_factory=list)
    contract_size: float = 1.0
    min_contracts: float = 1.0


class ScannerSnapshot(BaseModel):
    updated_at: float
    universe_count: int
    volume_lookback_days: int
    regime: Optional[RegimeSummary] = None
    tokens: list[TokenMetrics]
    best_5: list[str]
    worst_5: list[str]
    refreshing: bool = False
    error: Optional[str] = None


class SizingPreviewRequest(BaseModel):
    symbols: list[str] = Field(..., min_length=1, max_length=10)
    direction: Direction
    total_risk_pct: float = Field(default=1.0, gt=0.05, le=10.0)
    sl_pct: float = Field(default=7.0, gt=0.5, le=25.0)
    leverage: int = Field(default=7, ge=1, le=20)
    auto_tp_enabled: bool = False
    tp_sl_multiplier: float = Field(default=2.0, gt=0.2, le=10.0)
    entry_mode: EntryMode = "limit_chase"
    equity_override_usdt: Optional[float] = Field(default=None, gt=0.0)


class PreviewLeg(BaseModel):
    symbol: str
    base: str
    direction: Direction
    price: float
    contracts: float
    contract_size: float
    notional_usd: float
    isolated_margin_usd: float
    risk_usd: float
    sl_price: float
    tp_price: Optional[float] = None
    est_maker_fee_usd: float
    est_taker_fee_usd: float
    est_liq_distance_pct: float
    warnings: list[str] = Field(default_factory=list)
    valid: bool = True


class SizingPreviewResponse(BaseModel):
    direction: Direction
    equity_usdt: float
    equity_source: Literal["live_blofin", "dry_run_default", "manual_override"]
    total_risk_pct: float
    total_risk_usd: float
    total_notional_usd: float
    total_margin_usd: float
    margin_pct_of_equity: float
    sl_pct: float
    leverage: int
    auto_tp_enabled: bool
    tp_sl_multiplier: float
    entry_mode: EntryMode
    dry_run: bool
    legs: list[PreviewLeg]
    blocking_errors: list[str] = Field(default_factory=list)


class ExecuteBasketRequest(SizingPreviewRequest):
    chase_timeout_sec: Optional[float] = Field(default=None, ge=3.0, le=300.0)
    chase_max_drift_pct: Optional[float] = Field(default=None, ge=0.05, le=5.0)
    chase_fallback_market: Optional[bool] = None
    auto_manage_mode: AutoManageMode = "none"
    note: str = ""


class DualPreviewRequest(BaseModel):
    long_symbols: list[str] = Field(..., min_length=1, max_length=10)
    short_symbols: list[str] = Field(..., min_length=1, max_length=10)
    total_risk_pct: float = Field(default=1.0, gt=0.05, le=10.0)
    sl_pct: float = Field(default=7.0, gt=0.5, le=25.0)
    leverage: int = Field(default=7, ge=1, le=20)
    auto_tp_enabled: bool = False
    tp_sl_multiplier: float = Field(default=2.0, gt=0.2, le=10.0)
    entry_mode: EntryMode = "limit_chase"
    equity_override_usdt: Optional[float] = Field(default=None, gt=0.0)


class DualPreviewResponse(BaseModel):
    long_preview: SizingPreviewResponse
    short_preview: SizingPreviewResponse
    equity_usdt: float
    equity_source: Literal["live_blofin", "dry_run_default", "manual_override"]
    per_basket_risk_pct: float
    combined_risk_usd: float
    combined_notional_usd: float
    combined_margin_usd: float
    combined_margin_pct_of_equity: float
    dry_run: bool
    blocking_errors: list[str] = Field(default_factory=list)


class ExecuteDualBasketRequest(DualPreviewRequest):
    chase_timeout_sec: Optional[float] = Field(default=None, ge=3.0, le=300.0)
    chase_max_drift_pct: Optional[float] = Field(default=None, ge=0.05, le=5.0)
    chase_fallback_market: Optional[bool] = None
    auto_manage_mode: AutoManageMode = "none"
    note: str = ""


class UpdateAutoManageRequest(BaseModel):
    auto_manage_mode: AutoManageMode


class PortfolioTPConfig(BaseModel):
    enabled: bool = False
    target_pct: float = Field(default=0.2, gt=0.0, le=50.0)
    auto_disarm: bool = True
    tracked_basket_ids: list[int] = Field(default_factory=list)
    last_triggered_at: Optional[float] = None
    last_trigger_pnl_usd: Optional[float] = None


class PortfolioTPStatus(PortfolioTPConfig):
    equity_usdt: float = 0.0
    equity_source: str = "dry_run_default"
    target_usd: float = 0.0
    open_baskets_count: int = 0
    combined_gross_pnl_usd: float = 0.0
    est_exit_fee_usd: float = 0.0
    combined_net_pnl_usd: float = 0.0
    combined_net_pnl_pct: float = 0.0
    in_progress: bool = False


class UpdatePortfolioTPRequest(BaseModel):
    enabled: Optional[bool] = None
    target_pct: Optional[float] = Field(default=None, gt=0.0, le=50.0)
    auto_disarm: Optional[bool] = None


class BasketLegRecord(BaseModel):
    id: int
    basket_id: int
    symbol: str
    base: str
    direction: Direction
    status: str  # OPEN, CLOSED, FAILED, UNPROTECTED
    entry_mode_used: str
    contracts: float
    remaining_contracts: float
    contract_size: float
    entry_price: float
    current_price: Optional[float] = None
    notional_usd: float
    isolated_margin_usd: float
    leverage: int
    sl_price: Optional[float] = None
    sl_order_id: Optional[str] = None
    sl_protected: bool = False
    sl_error: Optional[str] = None
    tp_price: Optional[float] = None
    tp_order_id: Optional[str] = None
    be_moved: bool = False
    scaled_out: bool = False
    trail_active: bool = False
    best_price: Optional[float] = None
    unrealized_pnl_usd: Optional[float] = None
    unrealized_pnl_pct: Optional[float] = None
    distance_to_sl_pct: Optional[float] = None
    opened_at: float
    closed_at: Optional[float] = None
    realized_pnl_usd: float = 0.0


class BasketRecord(BaseModel):
    id: int
    direction: Direction
    status: str  # OPEN, CLOSED, PARTIAL
    dry_run: bool
    leverage: int
    sl_pct: float
    tp_sl_multiplier: Optional[float] = None
    auto_manage_mode: AutoManageMode = "none"
    total_margin_usd: float
    total_notional_usd: float
    total_unrealized_pnl_usd: float = 0.0
    total_realized_pnl_usd: float = 0.0
    unprotected_count: int = 0
    note: str = ""
    created_at: float
    closed_at: Optional[float] = None
    legs: list[BasketLegRecord] = Field(default_factory=list)


class AlertRecord(BaseModel):
    id: int
    severity: Literal["CRITICAL", "WARNING", "INFO"]
    symbol: Optional[str] = None
    basket_id: Optional[int] = None
    leg_id: Optional[int] = None
    message: str
    acknowledged: bool = False
    created_at: float


class AuditLogRecord(BaseModel):
    id: int
    event_type: str
    symbol: Optional[str] = None
    basket_id: Optional[int] = None
    details: str
    created_at: float
