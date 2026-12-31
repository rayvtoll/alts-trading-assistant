# Alts Trading Assistant

Local semi-automated trading cockpit for **watching BTC on a 90% Fixed Range Volume Profile (FRVP)** (spotting range deviations, reclaims, and S/R levels) while **selecting and executing 5-coin high-beta altcoin baskets** on **BloFin USDT-M Perpetual Futures (Hedge Mode)**.

## Key Features
- **Hard BTC Safety Blacklist:** `BTC` is blocked at the exchange-adapter layer (`ForbiddenSymbolError`) so this tool can never place, cancel, close, or alter leverage on your running BTC algorithm.
- **Hedge Mode Safe:** Never mutates BloFin's account position mode; verifies `long_short_mode` on startup and passes explicit `positionSide` (`long`/`short`) and `marginMode: isolated` on every alt order.
- **BTC Chart + 90% FRVP (TradingView Lightweight Charts):**
  - Default **Binance** BTC perpetual feed for deep volume profile accuracy, with a 1-click toggle to **BloFin**.
  - Interactive **2-click custom range drawing** plus `3D / 7D / 14D / 30D` presets and SQLite-saved ranges.
  - Real-time **VAH (90%)**, **POC**, **VAL (90%)**, horizontal dual-tone volume histogram, and automatic **Deviation / Reclaim** status indicator.
- **Top-20 7-Day Median Volume Scanner + "Why" Ranker:**
  - Filters out one-day meme/news volume spikes by ranking BloFin perps on **7-day median daily USD volume** (excluding BTC, stables, gold pegs).
  - Live **`ETH/BTC`** & **`SOL/BTC`** regime bar with ecosystem leadership detection (`SOL`, `ETH`, `BTC_DOM`, `MIXED`).
  - Transparent **Best 5 (Long)** / **Worst 5 (Short)** composite scores (Relative Strength vs. BTC, Vol-Adjusted Momentum, Rolling Beta & R² to BTC, Funding Rate/Interval & Spread health) with **manual override checkboxes**.
- **Risk-Normalized Execution & Basket Lifecycle:**
  - Default **1% combined account risk**, **7% mandatory server-side SL**, **7x isolated leverage** (~2.0% total account margin for all 5 trades combined, ~5.5–6.5% liquidation buffer past SL).
  - **Limit Chase (0.02% maker)** with configurable timeout/drift **fallback to Market**, or **Instant Market**.
  - **Auto Take-Profit** (`n × SL`, default `2.0x`) is **OFF by default** and toggleable per basket.
  - **SL Failure Failsafe:** If a server-side SL fails after 3 retries, leaves the leg open with a prominent **Red Alert Banner** offering 1-click **Retry SL** and **Emergency Close**.
  - **Active Basket Controls:** 1-click **Move All SLs → Breakeven**, **Scale Out 50%**, and **Close Entire Basket** (strictly scoped to app-tracked alt legs).

## Quick Start
Requires [uv](https://docs.astral.sh/uv/) (`brew install uv` on macOS).

```bash
cd alts-trading-assistant
cp .env.example .env
uv sync
./run.sh
```
Open **http://127.0.0.1:8088** in your browser.

> **Going Live on BloFin:**
> 1. Create a BloFin API key with **Trade-only permissions (NO Withdrawals)** and IP restriction if possible.
> 2. Add `BLOFIN_API_KEY`, `BLOFIN_SECRET`, and `BLOFIN_PASSWORD` to `.env`.
> 3. Test in `DRY_RUN=true` first, verify the header shows `Hedge Mode ✓`, then set `DRY_RUN=false` and restart `./run.sh`.

## Running Tests & Scripts
```bash
uv run pytest -v
uv run python scripts/research_universe_and_basket_size.py
```
