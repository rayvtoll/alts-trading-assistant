"""Top-20 7-day median volume scanner, ecosystem regime tracker, and composite 'Why' ranker."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import numpy as np

from app.config import Settings
from app.exchange.base import extract_base_asset, is_btc_symbol
from app.exchange.blofin import BloFinAdapter
from app.models import EcosystemPairInfo, RegimeSummary, ScannerSnapshot, TokenMetrics

logger = logging.getLogger(__name__)

# Excluded bases: BTC (hard-blacklisted), stables, and TradFi commodity/stock perps on BloFin
EXCLUDED_BASES = {
    "BTC",
    "XBT",
    "USDT",
    "USDC",
    "FDUSD",
    "USDE",
    "DAI",
    "TUSD",
    "PYUSD",
    "USDD",
    "USD1",
    "PAXG",
    "XAUT",
    "XAU",
    "XAG",
    "GOLD",
    "SILVER",
    "WTI",
    "EUR",
    "GBP",
    # BloFin TradFi equity perps
    "SKHYNIX",
    "SNDK",
    "MU",
    "NVDA",
    "TSLA",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOG",
    "GOOGL",
    "META",
    "COIN",
    "MSTR",
    "SPY",
    "QQQ",
    "AMD",
    "PLTR",
    "INTC",
    "NFLX",
    "CRCL",
    "HOOD",
    "TSM",
}

# Curated ecosystem tags for liquid top-volume perpetuals
ECOSYSTEM_MAP: dict[str, str] = {
    # ETH Ecosystem
    "ETH": "ETH",
    "ARB": "ETH",
    "OP": "ETH",
    "STRK": "ETH",
    "ZK": "ETH",
    "MNT": "ETH",
    "LDO": "ETH",
    "AAVE": "ETH",
    "UNI": "ETH",
    "ENA": "ETH",
    "PENDLE": "ETH",
    "ENS": "ETH",
    "EIGEN": "ETH",
    "ETHFI": "ETH",
    "CRV": "ETH",
    "MKR": "ETH",
    "SKY": "ETH",
    "LINK": "ETH",
    "PEPE": "ETH-Meme",
    "SHIB": "ETH-Meme",
    "FLOKI": "ETH-Meme",
    "SPX": "ETH-Meme",
    "ONDO": "ETH",
    "POL": "ETH",
    "MATIC": "ETH",
    # SOL Ecosystem
    "SOL": "SOL",
    "JUP": "SOL",
    "JTO": "SOL",
    "PYTH": "SOL",
    "RAY": "SOL",
    "DRIFT": "SOL",
    "KMNO": "SOL",
    "WIF": "SOL-Meme",
    "BONK": "SOL-Meme",
    "POPCAT": "SOL-Meme",
    "PNUT": "SOL-Meme",
    "FARTCOIN": "SOL-Meme",
    "PENGU": "SOL-Meme",
    "TRUMP": "SOL-Meme",
    "MELANIA": "SOL-Meme",
    "MEW": "SOL-Meme",
    "BOME": "SOL-Meme",
    "AI16Z": "SOL-AI",
    "VIRTUAL": "AI",
    "RENDER": "SOL-AI",
    "RNDR": "SOL-AI",
    "HNT": "SOL",
    # Major L1s & Others
    "XRP": "L1",
    "BNB": "L1",
    "ADA": "L1",
    "SUI": "L1",
    "AVAX": "L1",
    "DOT": "L1",
    "NEAR": "L1",
    "APT": "L1",
    "TON": "L1",
    "TRX": "L1",
    "LTC": "L1",
    "BCH": "L1",
    "HBAR": "L1",
    "XLM": "L1",
    "ALGO": "L1",
    "ATOM": "L1",
    "TIA": "L1",
    "SEI": "L1",
    "INJ": "L1",
    "FTM": "L1",
    "S": "L1",
    "HYPE": "L1",
    "BERA": "L1",
    "IP": "L1",
    "KAS": "L1",
    "ICP": "L1",
    "ETC": "L1",
    "FIL": "Infra",
    "TAO": "AI",
    "FET": "AI",
    "WLD": "AI",
    "ARKM": "AI",
    "DOGE": "Meme",
    "1000PEPE": "ETH-Meme",
    "1000SHIB": "ETH-Meme",
    "1000BONK": "SOL-Meme",
    "1000FLOKI": "ETH-Meme",
    "1000SATS": "BTC-Eco",
    "ORDI": "BTC-Eco",
    "STX": "BTC-Eco",
}


def classify_ecosystem(base: str) -> str:
    b = base.upper()
    if b in ECOSYSTEM_MAP:
        return ECOSYSTEM_MAP[b]
    stripped = b.removeprefix("1000").removeprefix("10000").removeprefix("1M")
    return ECOSYSTEM_MAP.get(stripped, "Alt")


def compute_beta_r2(alt_closes: np.ndarray, btc_closes: np.ndarray) -> tuple[float, float]:
    """Compute rolling OLS beta and R^2 of altcoin log-returns vs BTC log-returns."""
    n = min(len(alt_closes), len(btc_closes))
    if n < 8:
        return 1.0, 0.0
    a = alt_closes[-n:]
    b = btc_closes[-n:]
    if np.any(a <= 0) or np.any(b <= 0):
        return 1.0, 0.0
    ra = np.diff(np.log(a))
    rb = np.diff(np.log(b))
    var_b = float(np.var(rb))
    var_a = float(np.var(ra))
    if var_b <= 1e-12 or var_a <= 1e-12:
        return 1.0, 0.0
    cov = float(np.cov(ra, rb, ddof=0)[0, 1])
    beta = cov / var_b
    corr = cov / (np.sqrt(var_a * var_b))
    r2 = float(np.clip(corr * corr, 0.0, 1.0))
    return round(float(np.clip(beta, -2.0, 6.0)), 2), round(r2, 2)


def _ema(values: np.ndarray, period: int) -> float:
    if len(values) == 0:
        return 0.0
    alpha = 2.0 / (period + 1.0)
    ema = float(values[0])
    for v in values[1:]:
        ema = alpha * float(v) + (1.0 - alpha) * ema
    return ema


def _zscore_list(vals: list[float]) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 2:
        return [0.0] * len(vals)
    std = float(np.std(arr))
    if std < 1e-9:
        return [0.0] * len(vals)
    mean = float(np.mean(arr))
    return [float(np.clip((x - mean) / std, -3.0, 3.0)) for x in arr]


def score_and_rank_tokens(raw_items: list[dict[str, Any]]) -> list[TokenMetrics]:
    """Compute transparent Long/Short composite scores and 'Why' summaries across the Top 20."""
    if not raw_items:
        return []

    rs_blend = [0.4 * x["rs_vs_btc_3d_pct"] + 0.6 * x["rs_vs_btc_7d_pct"] for x in raw_items]
    vol_mom = [x["vol_adj_momentum"] for x in raw_items]

    z_rs = _zscore_list(rs_blend)
    z_mom = _zscore_list(vol_mom)

    results: list[TokenMetrics] = []
    for i, item in enumerate(raw_items):
        beta = item["beta_btc"]
        r2 = item["r2_btc"]
        funding = item["funding_rate_pct"]
        interval_h = item["funding_interval_hours"]
        spread_bps = item["spread_bps"]
        ret_24h = float(item.get("ret_24h_pct") or 0.0)
        ret_7d = float(item.get("ret_7d_pct") or 0.0)
        daily_vol_pct = item.get("daily_vol_pct")

        warnings: list[str] = []
        exclude_reasons: list[str] = []

        # Tracking quality score: strongly penalize decoupled/negative-beta tokens
        # so random news pumps don't crowd out genuine BTC-beta movers in Best/Worst 5.
        beta_bonus = min(1.0, max(-0.5, (beta - 1.0) / 1.5))
        r2_bonus = min(1.0, max(-0.8, (r2 - 0.35) / 0.40))
        track_score = 0.5 * beta_bonus + 0.5 * r2_bonus
        decoupled_penalty = 0.0
        if beta < 0.5 or r2 < 0.20:
            decoupled_penalty = -1.6
            if beta < 0.5:
                warnings.append(f"Low/neg BTC β ({beta:.2f})")

        if beta < 0.45 or r2 < 0.25:
            exclude_reasons.append(f"Weak BTC tracking (β {beta:.2f}, R² {r2:.2f})")

        # Execution & carry health (direction-specific)
        long_carry = 0.0
        short_carry = 0.0

        if interval_h is not None and interval_h < 8.0:
            warnings.append(f"{interval_h:g}h funding")
            long_carry -= 0.35
            short_carry -= 0.35

        if funding is not None:
            # Normalize funding to 8h equivalent for comparison
            mult = (8.0 / interval_h) if (interval_h and interval_h > 0) else 1.0
            f8 = funding * mult
            if abs(f8) > 0.10:
                # Extreme funding mania (short squeeze or blow-off froth): penalize BOTH sides
                warnings.append(f"Extreme funding ({funding:+.3f}%)")
                exclude_reasons.append(f"Extreme funding ({f8:+.2f}%/8h)")
                long_carry -= 0.9
                short_carry -= 0.9
            elif f8 > 0.04:
                warnings.append(f"High long funding ({funding:+.3f}%)")
                long_carry -= 0.8
                short_carry += 0.35
            elif f8 < -0.04:
                warnings.append(f"High short funding ({funding:+.3f}%)")
                short_carry -= 0.8
                long_carry += 0.35

        if spread_bps is not None and spread_bps > 8.0:
            warnings.append(f"Wide spread ({spread_bps:.1f} bps)")
            long_carry -= 0.5
            short_carry -= 0.5
            if spread_bps > 15.0:
                exclude_reasons.append(f"Wide spread ({spread_bps:.1f} bps > 15)")
                long_carry -= 0.8
                short_carry -= 0.8

        if r2 < 0.35:
            warnings.append(f"Low BTC R² ({r2:.2f})")

        # Parabolic blow-off & 7%-SL noise guardrails
        if abs(ret_7d) > 60.0:
            warnings.append(f"Parabolic 7d ({ret_7d:+.0f}%)")
            exclude_reasons.append(f"Parabolic 7d ({ret_7d:+.0f}%)")
        if abs(ret_24h) > 25.0:
            warnings.append(f"Parabolic 24h ({ret_24h:+.0f}%)")
            exclude_reasons.append(f"Parabolic 24h ({ret_24h:+.0f}%)")
        if daily_vol_pct is not None and daily_vol_pct > 12.0:
            warnings.append(f"High vol ({daily_vol_pct:.1f}%/d)")
            exclude_reasons.append(f"High daily vol ({daily_vol_pct:.1f}%/d)")

        if len(warnings) >= 3 and not exclude_reasons:
            exclude_reasons.append(f"{len(warnings)} risk warnings")
        elif len(warnings) >= 3:
            exclude_reasons.append(f"{len(warnings)} warnings")

        auto_excluded = len(exclude_reasons) > 0

        # Weighted composite mapped to intuitive 0..100 scale
        raw_long = (
            0.40 * z_rs[i]
            + 0.30 * z_mom[i]
            + 0.15 * track_score
            + 0.15 * long_carry
            + decoupled_penalty
        )
        raw_short = (
            0.40 * (-z_rs[i])
            + 0.30 * (-z_mom[i])
            + 0.15 * track_score
            + 0.15 * short_carry
            + decoupled_penalty
        )

        score_long = round(float(np.clip(50.0 + raw_long * 18.0, 0.0, 100.0)), 1)
        score_short = round(float(np.clip(50.0 + raw_short * 18.0, 0.0, 100.0)), 1)

        # Build concise human-readable "Why" explanation
        rs7 = item["rs_vs_btc_7d_pct"]
        rs_txt = f"{rs7:+.1f}% vs BTC (7d)"
        beta_txt = f"β {beta:.2f} (R² {r2:.2f})"
        fund_txt = (
            f"F {funding:+.3f}%/{interval_h:g}h"
            if (funding is not None and interval_h is not None)
            else (f"F {funding:+.3f}%" if funding is not None else "F n/a")
        )
        why_summary = f"{rs_txt} · {beta_txt} · {fund_txt}"

        results.append(
            TokenMetrics(
                symbol=item["symbol"],
                base=item["base"],
                ecosystem=item["ecosystem"],
                price=item["price"],
                median_7d_volume_usd=round(item["median_7d_volume_usd"], 0),
                volume_24h_usd=round(item["volume_24h_usd"], 0),
                ret_24h_pct=round(item["ret_24h_pct"], 2),
                ret_3d_pct=round(item["ret_3d_pct"], 2),
                ret_7d_pct=round(item["ret_7d_pct"], 2),
                rs_vs_btc_3d_pct=round(item["rs_vs_btc_3d_pct"], 2),
                rs_vs_btc_7d_pct=round(item["rs_vs_btc_7d_pct"], 2),
                vol_adj_momentum=round(item["vol_adj_momentum"], 2),
                beta_btc=beta,
                r2_btc=r2,
                funding_rate_pct=round(funding, 4) if funding is not None else None,
                funding_interval_hours=interval_h,
                spread_bps=round(spread_bps, 2) if spread_bps is not None else None,
                daily_vol_pct=round(float(daily_vol_pct), 2) if daily_vol_pct is not None else None,
                score_long=score_long,
                score_short=score_short,
                why_summary=why_summary,
                warnings=warnings,
                auto_excluded=auto_excluded,
                exclude_reasons=exclude_reasons,
                contract_size=item["contract_size"],
                min_contracts=item["min_contracts"],
            )
        )

    return results


def select_auto_basket(
    tokens: list[TokenMetrics], direction: str, count: int = 5
) -> list[str]:
    """
    Pick up to `count` tokens for auto Best-5 (long) or Worst-5 (short), prioritizing
    tokens that pass all high-risk eligibility gates (`not auto_excluded`).
    Falls back to least-warned excluded tokens only if fewer than `count` eligible exist.
    """
    score_attr = "score_long" if direction == "long" else "score_short"
    eligible = sorted(
        [t for t in tokens if not t.auto_excluded],
        key=lambda t: getattr(t, score_attr),
        reverse=True,
    )
    picked = [t.symbol for t in eligible[:count]]
    if len(picked) < count:
        excluded = sorted(
            [t for t in tokens if t.auto_excluded],
            key=lambda t: (len(t.warnings), -getattr(t, score_attr)),
        )
        picked.extend(t.symbol for t in excluded[: count - len(picked)])
    return picked


class MarketScanner:
    """Maintains cached Top-20 7d-median-volume universe, Best/Worst 5, and ETH/SOL/BTC regime."""

    def __init__(self, adapter: BloFinAdapter, settings: Settings) -> None:
        self.adapter = adapter
        self.settings = settings
        self._snapshot: Optional[ScannerSnapshot] = None
        self._lock = asyncio.Lock()
        self._refreshing: bool = False
        self._bg_task: Optional[asyncio.Task] = None

    def get_snapshot(self) -> ScannerSnapshot:
        if self._snapshot is None:
            return ScannerSnapshot(
                updated_at=0.0,
                universe_count=0,
                volume_lookback_days=self.settings.volume_lookback_days,
                regime=None,
                tokens=[],
                best_5=[],
                worst_5=[],
                refreshing=self._refreshing,
                error=None,
            )
        snap = self._snapshot.model_copy()
        snap.refreshing = self._refreshing
        return snap

    def get_token_map(self) -> dict[str, TokenMetrics]:
        if not self._snapshot:
            return {}
        return {t.symbol: t for t in self._snapshot.tokens}

    def start_background_loop(self) -> None:
        if self._bg_task is None or self._bg_task.done():
            self._bg_task = asyncio.create_task(self._periodic_loop())

    async def stop_background_loop(self) -> None:
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
            try:
                await self._bg_task
            except asyncio.CancelledError:
                pass

    async def _periodic_loop(self) -> None:
        while True:
            try:
                await self.refresh()
            except Exception as exc:
                logger.error("Scanner background refresh error: %s", exc)
            await asyncio.sleep(self.settings.scanner_refresh_minutes * 60)

    async def refresh(self) -> ScannerSnapshot:
        async with self._lock:
            self._refreshing = True
            try:
                snap = await self._run_scan()
                self._snapshot = snap
                return snap
            except Exception as exc:
                logger.exception("Market scan failed: %s", exc)
                if self._snapshot is not None:
                    self._snapshot.error = str(exc)
                    return self._snapshot
                return ScannerSnapshot(
                    updated_at=time.time(),
                    universe_count=0,
                    volume_lookback_days=self.settings.volume_lookback_days,
                    tokens=[],
                    best_5=[],
                    worst_5=[],
                    refreshing=False,
                    error=str(exc),
                )
            finally:
                self._refreshing = False

    async def _run_scan(self) -> ScannerSnapshot:
        await self.adapter.initialize()
        tickers = await self.adapter.fetch_tickers()
        perp_symbols = set(self.adapter.list_usdt_perp_symbols())

        # Step 1: Pre-filter liquid candidates (top 45 by 24h USD volume, excluding BTC/stables)
        candidates: list[tuple[str, float, dict[str, Any]]] = []
        for sym, t in tickers.items():
            if sym not in perp_symbols:
                continue
            base = extract_base_asset(sym)
            if base in EXCLUDED_BASES or is_btc_symbol(sym):
                continue
            last = float(t.get("last") or t.get("close") or 0.0)
            if last <= 0:
                continue
            quote_vol = float(t.get("quoteVolume") or 0.0)
            if quote_vol <= 0:
                # CCXT BloFin baseVolume is already in base-asset units (not contracts)
                base_vol = float(t.get("baseVolume") or 0.0)
                quote_vol = base_vol * last
            candidates.append((sym, quote_vol, t))

        candidates.sort(key=lambda x: x[1], reverse=True)
        pre_pool = candidates[:45]

        # Always ensure ETH and SOL are fetched for ecosystem regime bar
        btc_sym = "BTC/USDT:USDT"
        eth_sym = "ETH/USDT:USDT"
        sol_sym = "SOL/USDT:USDT"

        sem = asyncio.Semaphore(6)
        lookback_days = self.settings.volume_lookback_days

        async def fetch_daily(sym: str) -> tuple[str, list[list[float]]]:
            async with sem:
                try:
                    rows = await self.adapter.fetch_ohlcv(sym, "1d", limit=max(14, lookback_days + 5))
                    return sym, rows
                except Exception as exc:
                    logger.debug("1d OHLCV failed for %s: %s", sym, exc)
                    return sym, []

        daily_syms = list(
            dict.fromkeys([btc_sym, eth_sym, sol_sym] + [c[0] for c in pre_pool])
        )
        daily_results = await asyncio.gather(*(fetch_daily(s) for s in daily_syms))
        daily_map: dict[str, list[list[float]]] = {s: rows for s, rows in daily_results}

        btc_daily = daily_map.get(btc_sym, [])
        if len(btc_daily) < 4:
            # Fallback to Binance BTC daily candles
            btc_daily = await self.adapter.fetch_btc_ohlcv("binance", "1d", limit=14)

        btc_closes_d = np.array([float(r[4]) for r in btc_daily], dtype=np.float64)
        btc_price = float(tickers.get(btc_sym, {}).get("last") or (btc_closes_d[-1] if len(btc_closes_d) else 0.0))
        btc_ret_24h = self._pct_return(btc_closes_d, 1, btc_price)
        btc_ret_3d = self._pct_return(btc_closes_d, 3, btc_price)
        btc_ret_7d = self._pct_return(btc_closes_d, 7, btc_price)

        # Build RegimeSummary (ETH/BTC and SOL/BTC)
        regime = self._build_regime(
            btc_price=btc_price,
            btc_ret_24h=btc_ret_24h,
            btc_ret_7d=btc_ret_7d,
            btc_daily=btc_daily,
            eth_daily=daily_map.get(eth_sym, []),
            sol_daily=daily_map.get(sol_sym, []),
            tickers=tickers,
        )

        # Step 2: Compute true N-day MEDIAN daily USD volume and select Top 20
        vol_ranked: list[tuple[str, float, float, dict[str, Any]]] = []
        for sym, vol24, ticker in pre_pool:
            rows = daily_map.get(sym, [])
            if len(rows) < 4:
                continue
            # Exclude currently forming partial candle if we have > lookback_days bars
            window = rows[-(lookback_days + 1) : -1] if len(rows) > lookback_days else rows[-lookback_days:]
            # CCXT BloFin OHLCV volume is already in base-asset units -> multiply by close for USD volume
            daily_usd_vols = [float(r[5]) * float(r[4]) for r in window if float(r[4]) > 0]
            if not daily_usd_vols:
                continue
            median_vol = float(np.median(daily_usd_vols))
            vol_ranked.append((sym, median_vol, vol24, ticker))

        vol_ranked.sort(key=lambda x: x[1], reverse=True)
        top_n = vol_ranked[: self.settings.top_n_universe]

        # Step 3: Fetch 4h candles (for Beta & R^2), funding info, and top-of-book spread for Top 20
        async def fetch_4h(sym: str) -> tuple[str, list[list[float]]]:
            async with sem:
                try:
                    rows = await self.adapter.fetch_ohlcv(sym, "4h", limit=48)
                    return sym, rows
                except Exception:
                    return sym, []

        async def fetch_micro(sym: str) -> tuple[str, Optional[float], Optional[float], Optional[float]]:
            async with sem:
                fr_pct, interval_h = await self.adapter.fetch_funding_info(sym)
                spread_bps: Optional[float] = None
                try:
                    tob = await self.adapter.fetch_top_of_book(sym)
                    spread_bps = tob.spread_bps
                except Exception:
                    pass
                return sym, fr_pct, interval_h, spread_bps

        ohlcv_4h_syms = [btc_sym] + [x[0] for x in top_n]
        res_4h, res_micro = await asyncio.gather(
            asyncio.gather(*(fetch_4h(s) for s in ohlcv_4h_syms)),
            asyncio.gather(*(fetch_micro(x[0]) for x in top_n)),
        )
        map_4h = {s: rows for s, rows in res_4h}
        map_micro = {s: (fr, ih, sp) for s, fr, ih, sp in res_micro}

        btc_4h_closes = np.array([float(r[4]) for r in map_4h.get(btc_sym, [])], dtype=np.float64)
        if len(btc_4h_closes) < 10:
            btc_4h_fallback = await self.adapter.fetch_btc_ohlcv("binance", "4h", limit=48)
            btc_4h_closes = np.array([float(r[4]) for r in btc_4h_fallback], dtype=np.float64)

        raw_items: list[dict[str, Any]] = []
        for sym, median_vol, vol24, ticker in top_n:
            rows_d = daily_map.get(sym, [])
            closes_d = np.array([float(r[4]) for r in rows_d], dtype=np.float64)
            price = float(ticker.get("last") or (closes_d[-1] if len(closes_d) else 0.0))

            ret_24h = self._pct_return(closes_d, 1, price)
            ret_3d = self._pct_return(closes_d, 3, price)
            ret_7d = self._pct_return(closes_d, 7, price)
            rs_3d = ret_3d - btc_ret_3d
            rs_7d = ret_7d - btc_ret_7d

            # 7d realized volatility from daily log returns (in %)
            recent_c = closes_d[-8:] if len(closes_d) >= 8 else closes_d
            if len(recent_c) >= 3 and np.all(recent_c > 0):
                daily_vol_1d = float(np.std(np.diff(np.log(recent_c)))) * 100.0
                daily_std = daily_vol_1d * np.sqrt(7.0)
            else:
                daily_vol_1d = None
                daily_std = 10.0
            vol_adj_mom = ret_7d / max(daily_std, 2.0)

            alt_4h_closes = np.array([float(r[4]) for r in map_4h.get(sym, [])], dtype=np.float64)
            beta, r2 = compute_beta_r2(alt_4h_closes, btc_4h_closes)

            fr_pct, interval_h, spread_bps = map_micro.get(sym, (None, None, None))
            spec = self.adapter.get_market_spec(sym)
            base = spec.base if spec else extract_base_asset(sym)

            raw_items.append(
                {
                    "symbol": sym,
                    "base": base,
                    "ecosystem": classify_ecosystem(base),
                    "price": price,
                    "median_7d_volume_usd": median_vol,
                    "volume_24h_usd": vol24,
                    "ret_24h_pct": ret_24h,
                    "ret_3d_pct": ret_3d,
                    "ret_7d_pct": ret_7d,
                    "rs_vs_btc_3d_pct": rs_3d,
                    "rs_vs_btc_7d_pct": rs_7d,
                    "vol_adj_momentum": vol_adj_mom,
                    "beta_btc": beta,
                    "r2_btc": r2,
                    "funding_rate_pct": fr_pct,
                    "funding_interval_hours": interval_h,
                    "spread_bps": spread_bps,
                    "daily_vol_pct": daily_vol_1d,
                    "contract_size": spec.contract_size if spec else 1.0,
                    "min_contracts": spec.min_contracts if spec else 1.0,
                }
            )

        tokens = score_and_rank_tokens(raw_items)
        by_long = sorted(tokens, key=lambda t: t.score_long, reverse=True)

        best_5 = select_auto_basket(tokens, "long", self.settings.default_basket_size)
        worst_5 = select_auto_basket(tokens, "short", self.settings.default_basket_size)

        logger.info(
            "Scanner updated: %d tokens | Best 5: %s | Worst 5: %s",
            len(tokens),
            [extract_base_asset(s) for s in best_5],
            [extract_base_asset(s) for s in worst_5],
        )

        return ScannerSnapshot(
            updated_at=time.time(),
            universe_count=len(tokens),
            volume_lookback_days=lookback_days,
            regime=regime,
            tokens=by_long,
            best_5=best_5,
            worst_5=worst_5,
            refreshing=False,
            error=None,
        )

    @staticmethod
    def _pct_return(closes: np.ndarray, days_back: int, current_price: float) -> float:
        if len(closes) == 0 or current_price <= 0:
            return 0.0
        idx = max(0, len(closes) - 1 - days_back)
        ref = float(closes[idx])
        if ref <= 0:
            return 0.0
        return (current_price - ref) / ref * 100.0

    def _build_regime(
        self,
        btc_price: float,
        btc_ret_24h: float,
        btc_ret_7d: float,
        btc_daily: list[list[float]],
        eth_daily: list[list[float]],
        sol_daily: list[list[float]],
        tickers: dict[str, dict[str, Any]],
    ) -> RegimeSummary:
        eth_info = self._ratio_info("ETH/BTC", eth_daily, btc_daily, tickers.get("ETH/USDT:USDT", {}), btc_price)
        sol_info = self._ratio_info("SOL/BTC", sol_daily, btc_daily, tickers.get("SOL/USDT:USDT", {}), btc_price)

        if sol_info.change_7d_pct > 1.5 and sol_info.change_7d_pct >= eth_info.change_7d_pct + 1.0:
            leader_eco = "SOL"
            leader_label = "SOL Ecosystem Leading"
        elif eth_info.change_7d_pct > 1.5 and eth_info.change_7d_pct >= sol_info.change_7d_pct + 1.0:
            leader_eco = "ETH"
            leader_label = "ETH Ecosystem Leading"
        elif eth_info.change_7d_pct < -1.5 and sol_info.change_7d_pct < -1.5:
            leader_eco = "BTC_DOM"
            leader_label = "BTC Dominance Squeezing Alts"
        elif sol_info.above_7d_ema and eth_info.above_7d_ema:
            leader_eco = "SOL" if sol_info.change_7d_pct >= eth_info.change_7d_pct else "ETH"
            leader_label = "Broad Alt Risk-On (ETH & SOL > BTC)"
        else:
            leader_eco = "MIXED"
            leader_label = "Mixed Ecosystem Rotation"

        return RegimeSummary(
            btc_price=round(btc_price, 2),
            btc_change_24h_pct=round(btc_ret_24h, 2),
            btc_change_7d_pct=round(btc_ret_7d, 2),
            eth_btc=eth_info,
            sol_btc=sol_info,
            leader_label=leader_label,
            leader_ecosystem=leader_eco,  # type: ignore[arg-type]
            updated_at=time.time(),
        )

    @staticmethod
    def _ratio_info(
        pair_label: str,
        alt_daily: list[list[float]],
        btc_daily: list[list[float]],
        alt_ticker: dict[str, Any],
        btc_price: float,
    ) -> EcosystemPairInfo:
        btc_map = {int(r[0]): float(r[4]) for r in btc_daily if float(r[4]) > 0}
        ratios: list[float] = []
        for r in alt_daily:
            ts = int(r[0])
            b_px = btc_map.get(ts)
            if b_px and float(r[4]) > 0:
                ratios.append(float(r[4]) / b_px)

        alt_last = float(alt_ticker.get("last") or 0.0)
        cur_ratio = (alt_last / btc_price) if (alt_last > 0 and btc_price > 0) else (ratios[-1] if ratios else 0.0)
        arr = np.array(ratios, dtype=np.float64) if ratios else np.array([cur_ratio])
        ema7 = _ema(arr[-10:], 7) if len(arr) else cur_ratio

        c24 = ((cur_ratio - float(arr[-2])) / float(arr[-2]) * 100.0) if len(arr) >= 2 and arr[-2] > 0 else 0.0
        idx7 = max(0, len(arr) - 8)
        c7d = ((cur_ratio - float(arr[idx7])) / float(arr[idx7]) * 100.0) if len(arr) >= 2 and arr[idx7] > 0 else 0.0

        above = cur_ratio >= ema7
        if c7d > 1.0 and above:
            trend = "UP"
        elif c7d < -1.0 and not above:
            trend = "DOWN"
        else:
            trend = "FLAT"

        return EcosystemPairInfo(
            pair=pair_label,
            price=round(cur_ratio, 6),
            change_24h_pct=round(c24, 2),
            change_7d_pct=round(c7d, 2),
            above_7d_ema=above,
            trend=trend,  # type: ignore[arg-type]
        )
