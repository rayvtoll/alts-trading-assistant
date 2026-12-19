"""Unit tests for beta/R^2 math, ecosystem classification, and Best/Worst 5 composite scoring."""

from __future__ import annotations

import numpy as np

from app.services.scanner import (
    classify_ecosystem,
    compute_beta_r2,
    score_and_rank_tokens,
    select_auto_basket,
)


def test_compute_beta_and_r2_high_beta_tracker():
    rng = np.random.default_rng(42)
    btc_rets = rng.normal(0.001, 0.015, size=40)
    btc_closes = 90_000.0 * np.exp(np.cumsum(btc_rets))
    # Synthetic 2.0x beta altcoin with small noise
    alt_rets = 2.0 * btc_rets + rng.normal(0.0, 0.004, size=40)
    alt_closes = 100.0 * np.exp(np.cumsum(alt_rets))

    beta, r2 = compute_beta_r2(alt_closes, btc_closes)
    assert 1.8 <= beta <= 2.2
    assert r2 > 0.90


def test_ecosystem_classification():
    assert classify_ecosystem("SOL") == "SOL"
    assert classify_ecosystem("JUP") == "SOL"
    assert classify_ecosystem("WIF") == "SOL-Meme"
    assert classify_ecosystem("AAVE") == "ETH"
    assert classify_ecosystem("1000PEPE") == "ETH-Meme"


def test_composite_scoring_orders_best_and_worst_and_flags_warnings():
    raw = [
        {
            "symbol": "SOL/USDT:USDT",
            "base": "SOL",
            "ecosystem": "SOL",
            "price": 180.0,
            "median_7d_volume_usd": 500_000_000,
            "volume_24h_usd": 520_000_000,
            "ret_24h_pct": 5.0,
            "ret_3d_pct": 10.0,
            "ret_7d_pct": 18.0,
            "rs_vs_btc_3d_pct": 7.0,
            "rs_vs_btc_7d_pct": 13.0,
            "vol_adj_momentum": 2.4,
            "beta_btc": 1.9,
            "r2_btc": 0.78,
            "funding_rate_pct": 0.01,
            "funding_interval_hours": 8.0,
            "spread_bps": 1.5,
            "contract_size": 0.1,
            "min_contracts": 0.1,
        },
        {
            "symbol": "WEAK/USDT:USDT",
            "base": "WEAK",
            "ecosystem": "Alt",
            "price": 1.2,
            "median_7d_volume_usd": 80_000_000,
            "volume_24h_usd": 75_000_000,
            "ret_24h_pct": -6.0,
            "ret_3d_pct": -11.0,
            "ret_7d_pct": -22.0,
            "rs_vs_btc_3d_pct": -14.0,
            "rs_vs_btc_7d_pct": -27.0,
            "vol_adj_momentum": -2.1,
            "beta_btc": 2.2,
            "r2_btc": 0.68,
            "funding_rate_pct": 0.06,
            "funding_interval_hours": 1.0,
            "spread_bps": 12.0,
            "contract_size": 1.0,
            "min_contracts": 1.0,
        },
    ]
    ranked = score_and_rank_tokens(raw)
    sol = next(t for t in ranked if t.base == "SOL")
    weak = next(t for t in ranked if t.base == "WEAK")

    assert sol.score_long > weak.score_long
    assert weak.score_short > sol.score_short
    assert any("1h funding" in w for w in weak.warnings)
    assert any("Wide spread" in w for w in weak.warnings)
    assert "vs BTC" in sol.why_summary


def test_decoupled_negative_beta_token_penalized_and_warned():
    raw = [
        {
            "symbol": "SOL/USDT:USDT",
            "base": "SOL",
            "ecosystem": "SOL",
            "price": 180.0,
            "median_7d_volume_usd": 500_000_000,
            "volume_24h_usd": 520_000_000,
            "ret_24h_pct": 4.0,
            "ret_3d_pct": 8.0,
            "ret_7d_pct": 14.0,
            "rs_vs_btc_3d_pct": 5.0,
            "rs_vs_btc_7d_pct": 10.0,
            "vol_adj_momentum": 2.0,
            "beta_btc": 1.8,
            "r2_btc": 0.75,
            "funding_rate_pct": 0.01,
            "funding_interval_hours": 8.0,
            "spread_bps": 1.5,
            "contract_size": 1.0,
            "min_contracts": 0.1,
        },
        {
            "symbol": "DECOUPLED/USDT:USDT",
            "base": "DECOUPLED",
            "ecosystem": "Alt",
            "price": 0.5,
            "median_7d_volume_usd": 10_000_000,
            "volume_24h_usd": 12_000_000,
            "ret_24h_pct": 15.0,
            "ret_3d_pct": 25.0,
            "ret_7d_pct": 40.0,
            "rs_vs_btc_3d_pct": 22.0,
            "rs_vs_btc_7d_pct": 36.0,
            "vol_adj_momentum": 1.8,
            "beta_btc": -0.2,
            "r2_btc": 0.02,
            "funding_rate_pct": 0.12,
            "funding_interval_hours": 4.0,
            "spread_bps": 10.0,
            "contract_size": 1.0,
            "min_contracts": 1.0,
        },
    ]
    ranked = score_and_rank_tokens(raw)
    sol = next(t for t in ranked if t.base == "SOL")
    dec = next(t for t in ranked if t.base == "DECOUPLED")
    assert sol.score_long > dec.score_long
    assert any("Low/neg BTC β" in w for w in dec.warnings)
    assert any("Low BTC R²" in w for w in dec.warnings)
    assert dec.auto_excluded is True


def test_parabolic_wide_spread_token_like_init_excluded_from_auto_best_5():
    clean_names = ["PEPE", "HYPE", "ETH", "SOL", "DOGE", "LINK"]
    raw = [
        {
            "symbol": f"{name}/USDT:USDT",
            "base": name,
            "ecosystem": "Alt",
            "price": 10.0,
            "median_7d_volume_usd": 10_000_000,
            "volume_24h_usd": 12_000_000,
            "ret_24h_pct": 3.0,
            "ret_3d_pct": 6.0,
            "ret_7d_pct": 12.0 - idx,
            "rs_vs_btc_3d_pct": 4.0,
            "rs_vs_btc_7d_pct": 10.0 - idx,
            "vol_adj_momentum": 1.8 - idx * 0.1,
            "beta_btc": 1.1,
            "r2_btc": 0.65,
            "funding_rate_pct": 0.01,
            "funding_interval_hours": 8.0,
            "spread_bps": 1.5,
            "daily_vol_pct": 4.2,
            "contract_size": 1.0,
            "min_contracts": 1.0,
        }
        for idx, name in enumerate(clean_names)
    ]
    # Add an INIT-like parabolic blow-off / wide-spread / extreme-funding token
    raw.append(
        {
            "symbol": "INIT/USDT:USDT",
            "base": "INIT",
            "ecosystem": "Alt",
            "price": 0.85,
            "median_7d_volume_usd": 1_800_000,
            "volume_24h_usd": 2_100_000,
            "ret_24h_pct": 10.7,
            "ret_3d_pct": 45.0,
            "ret_7d_pct": 98.4,
            "rs_vs_btc_3d_pct": 44.0,
            "rs_vs_btc_7d_pct": 99.5,
            "vol_adj_momentum": 3.5,
            "beta_btc": 1.0,
            "r2_btc": 0.15,
            "funding_rate_pct": -0.1101,
            "funding_interval_hours": 4.0,
            "spread_bps": 56.2,
            "daily_vol_pct": 18.5,
            "contract_size": 1.0,
            "min_contracts": 1.0,
        }
    )

    ranked = score_and_rank_tokens(raw)
    init_tok = next(t for t in ranked if t.base == "INIT")
    assert init_tok.auto_excluded is True
    assert any("Wide spread" in r for r in init_tok.exclude_reasons)
    assert any("Parabolic 7d" in r for r in init_tok.exclude_reasons)
    assert any("Extreme funding" in r for r in init_tok.exclude_reasons)

    best_5 = select_auto_basket(ranked, "long", count=5)
    assert len(best_5) == 5
    assert "INIT/USDT:USDT" not in best_5
    assert best_5 == [f"{n}/USDT:USDT" for n in clean_names[:5]]
