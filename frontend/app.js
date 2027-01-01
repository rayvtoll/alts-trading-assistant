/* Alts Trading Assistant — Frontend Cockpit (Lightweight Charts + 90% FRVP + Basket Execution) */

(() => {
  "use strict";

  const state = {
    status: null,
    scanner: null,
    signal3f: null,
    btcFeed: "binance",
    timeframe: "15m",
    candles: [],
    frvp: null,
    frvpStartTs: null,
    frvpEndTs: null,
    extendRight: true, // true = extends right to 'now' + 15s auto-recalc; false = bounded fixed range
    activePresetDays: 7,
    savedRanges: [],
    drawMode: null, // null | "one_click" | "two_click"
    drawStartTs: null,
    frvpLoading: false,

    scannerTab: "best", // "best" | "worst" | "all"
    direction: "long",  // "long" | "short"
    entryMode: "limit_chase",
    selectedSymbols: new Set(),
    userCustomizedSelection: false,

    bottomTab: "open", // "open" | "history" | "audit"
    baskets: [],
    alerts: [],
    auditLogs: [],
    portfolioTp: null,
    lastPreview: null,
  };

  // Lightweight Charts handles
  let chart = null;
  let candleSeries = null;
  let volumeSeries = null;
  let priceLines = [];
  let overlayCanvas = null;
  let overlayCtx = null;

  // =========================================================================
  // Helpers & API
  // =========================================================================
  const $ = (id) => document.getElementById(id);

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      throw new Error((data && data.detail) || `HTTP ${res.status}`);
    }
    return data;
  }

  function toast(msg, kind = "ok") {
    const c = $("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s";
      setTimeout(() => el.remove(), 260);
    }, 3800);
  }

  function fmtPx(px) {
    if (px === null || px === undefined || Number.isNaN(px)) return "--";
    const n = Number(px);
    if (n >= 1000) return "$" + n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    if (n >= 10) return "$" + n.toFixed(3);
    if (n >= 0.1) return "$" + n.toFixed(4);
    return "$" + n.toFixed(6);
  }

  function fmtUsd(v, signed = false) {
    if (v === null || v === undefined || Number.isNaN(v)) return "--";
    const n = Number(v);
    const sign = signed ? (n >= 0 ? "+" : "-") : (n < 0 ? "-" : "");
    return `${sign}$${Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function fmtCompactUsd(v) {
    if (!v) return "$0";
    if (v >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
    if (v >= 1e6) return `$${(v / 1e6).toFixed(1)}M`;
    if (v >= 1e3) return `$${(v / 1e3).toFixed(0)}K`;
    return `$${v.toFixed(0)}`;
  }

  function fmtPct(v, signed = true) {
    if (v === null || v === undefined || Number.isNaN(v)) return "--";
    const n = Number(v);
    const sign = signed && n > 0 ? "+" : "";
    return `${sign}${n.toFixed(2)}%`;
  }

  function fmtTime(ts) {
    if (!ts) return "--";
    const d = new Date(ts * 1000);
    return d.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // =========================================================================
  // Lightweight Charts + Synchronized 90% FRVP Canvas Overlay
  // =========================================================================
  function initChart() {
    const container = $("btc-chart-container");
    overlayCanvas = $("frvp-overlay-canvas");
    overlayCtx = overlayCanvas.getContext("2d");

    chart = LightweightCharts.createChart(container, {
      layout: {
        background: { color: "#080d16" },
        textColor: "#94a3b8",
        fontFamily: 'ui-monospace, "SF Mono", Menlo, monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(30, 42, 63, 0.45)" },
        horzLines: { color: "rgba(30, 42, 63, 0.45)" },
      },
      crosshair: {
        mode: LightweightCharts.CrosshairMode.Normal,
        vertLine: { color: "rgba(56, 189, 248, 0.45)", labelBackgroundColor: "#1e293b" },
        horzLine: { color: "rgba(56, 189, 248, 0.45)", labelBackgroundColor: "#1e293b" },
      },
      rightPriceScale: {
        borderColor: "#1e2a3f",
        scaleMargins: { top: 0.08, bottom: 0.18 },
      },
      timeScale: {
        borderColor: "#1e2a3f",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 2,
      },
    });

    candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#f43f5e",
      borderUpColor: "#10b981",
      borderDownColor: "#f43f5e",
      wickUpColor: "#10b981",
      wickDownColor: "#f43f5e",
    });

    volumeSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.84, bottom: 0 },
    });

    // Redraw FRVP overlay on pan, zoom, resize
    chart.timeScale().subscribeVisibleLogicalRangeChange(() => requestAnimationFrame(drawFrvpOverlay));
    chart.subscribeCrosshairMove(() => {
      if (state.drawMode) requestAnimationFrame(drawFrvpOverlay);
    });

    chart.subscribeClick((param) => {
      if (!state.drawMode || !param.time) return;
      const clickedTs = Number(param.time);

      if (state.drawMode === "one_click") {
        const nowTs = Math.max(
          Math.floor(Date.now() / 1000),
          state.candles.length ? state.candles[state.candles.length - 1].time : 0
        );
        exitDrawMode();
        if (nowTs - clickedTs < 300) {
          toast("Pick a starting candle earlier than the current candle.", "err");
          return;
        }
        state.activePresetDays = null;
        highlightPresetBtn(null);
        state.frvpStartTs = clickedTs;
        state.frvpEndTs = nowTs;
        state.extendRight = true;
        syncExtendRightUI();
        loadFrvp();
        toast(`90% FRVP anchored at ${fmtTime(clickedTs)} → Now (auto-updating every 15s)`);
        return;
      }

      // Two-click fixed range (Extend Right OFF, lines bounded to range)
      if (state.drawStartTs === null) {
        state.drawStartTs = clickedTs;
        $("draw-hint-text").textContent = `Start set (${fmtTime(clickedTs)}) — now click END candle`;
        drawFrvpOverlay();
      } else {
        const startTs = Math.min(state.drawStartTs, clickedTs);
        const endTs = Math.max(state.drawStartTs, clickedTs);
        exitDrawMode();
        if (endTs - startTs < 300) {
          toast("Select two distinct candles for FRVP range.", "err");
          return;
        }
        state.activePresetDays = null;
        highlightPresetBtn(null);
        state.frvpStartTs = startTs;
        state.frvpEndTs = endTs;
        state.extendRight = false;
        syncExtendRightUI();
        loadFrvp();
      }
    });

    const stage = $("chart-stage");
    const ro = new ResizeObserver(() => {
      const rect = stage.getBoundingClientRect();
      chart.applyOptions({ width: Math.floor(rect.width), height: Math.floor(rect.height) });
      syncOverlaySize();
      drawFrvpOverlay();
    });
    ro.observe(stage);
    syncOverlaySize();
  }

  function syncOverlaySize() {
    if (!overlayCanvas) return;
    const stage = $("chart-stage");
    const rect = stage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    overlayCanvas.width = Math.floor(rect.width * dpr);
    overlayCanvas.height = Math.floor(rect.height * dpr);
    overlayCanvas.style.width = `${rect.width}px`;
    overlayCanvas.style.height = `${rect.height}px`;
    overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function enterDrawMode(mode) {
    state.drawMode = mode; // "one_click" | "two_click"
    state.drawStartTs = null;
    $("btn-draw-frvp-1click").classList.toggle("btn-active", mode === "one_click");
    $("btn-draw-frvp-2click").classList.toggle("btn-active", mode === "two_click");
    $("draw-hint-text").textContent =
      mode === "one_click"
        ? "Click START candle on chart — 90% FRVP will extend right to Now"
        : "Click START candle on chart for fixed 90% FRVP range";
    $("draw-hint-toast").classList.add("visible");
  }

  function exitDrawMode() {
    state.drawMode = null;
    state.drawStartTs = null;
    $("btn-draw-frvp-1click").classList.remove("btn-active");
    $("btn-draw-frvp-2click").classList.remove("btn-active");
    $("draw-hint-toast").classList.remove("visible");
    drawFrvpOverlay();
  }

  function syncExtendRightUI() {
    const btn = $("btn-extend-right");
    if (!btn) return;
    btn.textContent = state.extendRight ? "Extend Right: ON (15s)" : "Extend Right: OFF";
    btn.classList.toggle("btn-active", state.extendRight);
  }

  function timeToX(ts) {
    if (!chart || !state.candles.length) return null;
    const exact = chart.timeScale().timeToCoordinate(ts);
    if (exact !== null) return exact;

    // Interpolate cleanly when ts falls between candles or outside loaded candles
    const first = state.candles[0].time;
    const last = state.candles[state.candles.length - 1].time;
    const firstX = chart.timeScale().timeToCoordinate(first);
    const lastX = chart.timeScale().timeToCoordinate(last);
    if (ts <= first) return firstX !== null ? firstX : 0;
    if (ts >= last) return lastX !== null ? lastX : $("chart-stage").clientWidth - 65;

    // Binary search nearest candle
    let lo = 0, hi = state.candles.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (state.candles[mid].time < ts) lo = mid + 1;
      else hi = mid;
    }
    return chart.timeScale().timeToCoordinate(state.candles[lo].time);
  }

  function clearPriceLines() {
    for (const pl of priceLines) {
      try { candleSeries.removePriceLine(pl); } catch {}
    }
    priceLines = [];
  }

  function updateFrvpPriceLines() {
    clearPriceLines();
    const f = state.frvp;
    if (!f || !candleSeries) return;

    // Only show full-width right-axis price lines when Extend Right is ON.
    // When Extend Right is OFF (2-click fixed range), VAH/POC/VAL lines are drawn
    // strictly inside the fixed range on the canvas overlay so they never bleed right.
    if (!state.extendRight) return;

    priceLines.push(
      candleSeries.createPriceLine({
        price: f.vah,
        color: "#38bdf8",
        lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        axisLabelVisible: true,
        title: "VAH 90%",
      }),
      candleSeries.createPriceLine({
        price: f.poc,
        color: "#f59e0b",
        lineWidth: 2,
        lineStyle: LightweightCharts.LineStyle.Solid,
        axisLabelVisible: true,
        title: "POC",
      }),
      candleSeries.createPriceLine({
        price: f.val,
        color: "#38bdf8",
        lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        axisLabelVisible: true,
        title: "VAL 90%",
      })
    );
  }

  function drawBoundedLevelLine(y, leftX, rightX, color, label, dashed = false, lineWidth = 1.5) {
    if (y === null || rightX <= leftX + 2) return;
    overlayCtx.save();
    overlayCtx.strokeStyle = color;
    overlayCtx.lineWidth = lineWidth;
    if (dashed) overlayCtx.setLineDash([5, 4]);
    overlayCtx.beginPath();
    overlayCtx.moveTo(leftX, y);
    overlayCtx.lineTo(rightX, y);
    overlayCtx.stroke();
    overlayCtx.setLineDash([]);

    // Compact inline price pill pinned neatly inside the right edge of the fixed range
    overlayCtx.font = '600 10px ui-monospace, "SF Mono", Menlo, monospace';
    const padX = 5;
    const textW = overlayCtx.measureText(label).width;
    const boxW = textW + padX * 2;
    const boxH = 15;
    const bx = Math.max(leftX + 2, rightX - boxW - 3);
    const by = y - boxH - 2;
    overlayCtx.fillStyle = "rgba(8, 13, 22, 0.88)";
    overlayCtx.fillRect(bx, by, boxW, boxH);
    overlayCtx.strokeStyle = color;
    overlayCtx.lineWidth = 1;
    overlayCtx.strokeRect(bx, by, boxW, boxH);
    overlayCtx.fillStyle = color;
    overlayCtx.fillText(label, bx + padX, by + 11);
    overlayCtx.restore();
  }

  function drawFrvpOverlay() {
    if (!overlayCtx || !overlayCanvas || !chart || !candleSeries) return;
    const stage = $("chart-stage");
    const width = stage.clientWidth;
    const height = stage.clientHeight;
    const plotRight = Math.max(0, width - 66); // Reserve right price scale width
    const plotBottom = Math.max(0, height - 28); // Reserve time scale height

    overlayCtx.clearRect(0, 0, width, height);
    overlayCtx.save();
    overlayCtx.beginPath();
    overlayCtx.rect(0, 0, plotRight, plotBottom);
    overlayCtx.clip();

    // Draw anchor vertical line if user picked start candle in 2-click draw mode
    if (state.drawMode === "two_click" && state.drawStartTs !== null) {
      const sx = timeToX(state.drawStartTs);
      if (sx !== null) {
        overlayCtx.strokeStyle = "#38bdf8";
        overlayCtx.lineWidth = 1.5;
        overlayCtx.setLineDash([4, 4]);
        overlayCtx.beginPath();
        overlayCtx.moveTo(sx, 0);
        overlayCtx.lineTo(sx, plotBottom);
        overlayCtx.stroke();
        overlayCtx.setLineDash([]);
      }
    }

    const f = state.frvp;
    if (!f || !f.bins || !f.bins.length) {
      overlayCtx.restore();
      return;
    }

    const rawX1 = timeToX(f.start_ts);
    const rawX2 = state.extendRight ? plotRight : timeToX(f.end_ts);
    const x1 = rawX1 !== null ? Math.max(0, Math.min(plotRight, rawX1)) : 0;
    const x2 = rawX2 !== null ? Math.max(0, Math.min(plotRight, rawX2)) : plotRight;
    const leftX = Math.min(x1, x2);
    const rightX = state.extendRight ? plotRight : Math.max(x1, x2);
    const rangePxW = Math.max(60, rightX - leftX);

    // Subtle shaded 90% Value Area window
    const vahY = candleSeries.priceToCoordinate(f.vah);
    const pocY = candleSeries.priceToCoordinate(f.poc);
    const valY = candleSeries.priceToCoordinate(f.val);
    if (vahY !== null && valY !== null && rightX > leftX) {
      overlayCtx.fillStyle = "rgba(56, 189, 248, 0.045)";
      overlayCtx.fillRect(leftX, Math.min(vahY, valY), rightX - leftX, Math.abs(valY - vahY));
    }

    // Range boundary vertical lines (only draw right boundary if Extend Right is OFF)
    overlayCtx.strokeStyle = state.extendRight
      ? "rgba(56, 189, 248, 0.45)"
      : "rgba(148, 163, 184, 0.38)";
    overlayCtx.lineWidth = 1;
    overlayCtx.setLineDash([3, 4]);
    const boundaryXs = state.extendRight ? [rawX1] : [rawX1, rawX2];
    for (const bx of boundaryXs) {
      if (bx !== null && bx >= 0 && bx <= plotRight) {
        overlayCtx.beginPath();
        overlayCtx.moveTo(bx, 0);
        overlayCtx.lineTo(bx, plotBottom);
        overlayCtx.stroke();
      }
    }
    overlayCtx.setLineDash([]);

    // Volume Profile Horizontal Histogram Bars anchored to left edge of range
    const maxVol = Math.max(...f.bins.map((b) => b.volume), 1e-9);
    const maxBarW = Math.min(rangePxW * 0.42, plotRight * 0.32, 220);

    for (const bin of f.bins) {
      if (bin.volume <= 0) continue;
      const yTop = candleSeries.priceToCoordinate(bin.price_high);
      const yBot = candleSeries.priceToCoordinate(bin.price_low);
      if (yTop === null || yBot === null) continue;

      const barH = Math.max(1.5, Math.abs(yBot - yTop) - 0.6);
      const y = Math.min(yTop, yBot);
      const totalW = (bin.volume / maxVol) * maxBarW;
      const buyW = (bin.buy_volume / bin.volume) * totalW;
      const sellW = totalW - buyW;

      if (bin.is_poc) {
        overlayCtx.fillStyle = "rgba(245, 158, 11, 0.72)";
        overlayCtx.fillRect(leftX, y, totalW, barH);
      } else if (bin.in_value_area) {
        overlayCtx.fillStyle = "rgba(16, 185, 129, 0.32)";
        overlayCtx.fillRect(leftX, y, buyW, barH);
        overlayCtx.fillStyle = "rgba(56, 189, 248, 0.28)";
        overlayCtx.fillRect(leftX + buyW, y, sellW, barH);
      } else {
        overlayCtx.fillStyle = "rgba(100, 116, 139, 0.22)";
        overlayCtx.fillRect(leftX, y, totalW, barH);
      }
    }

    // When Extend Right is OFF (2-click fixed range), draw bounded VAH / POC / VAL lines strictly inside [leftX, rightX]
    if (!state.extendRight) {
      drawBoundedLevelLine(vahY, leftX, rightX, "#38bdf8", `VAH ${fmtPx(f.vah)}`, true, 1.2);
      drawBoundedLevelLine(pocY, leftX, rightX, "#f59e0b", `POC ${fmtPx(f.poc)}`, false, 2.0);
      drawBoundedLevelLine(valY, leftX, rightX, "#38bdf8", `VAL ${fmtPx(f.val)}`, true, 1.2);
    }

    overlayCtx.restore();
  }

  async function loadBtcCandles(fitContent = false) {
    try {
      const limit = state.timeframe === "5m" ? 600 : 400;
      const rows = await api(
        `/api/market/btc/candles?timeframe=${state.timeframe}&feed=${state.btcFeed}&limit=${limit}`
      );
      state.candles = rows;
      candleSeries.setData(rows);
      volumeSeries.setData(
        rows.map((r) => ({
          time: r.time,
          value: r.volume,
          color: r.close >= r.open ? "rgba(16,185,129,0.22)" : "rgba(244,63,94,0.22)",
        }))
      );
      if (fitContent && rows.length) {
        const visibleBars = Math.min(rows.length, 140);
        chart.timeScale().setVisibleLogicalRange({
          from: Math.max(0, rows.length - visibleBars),
          to: rows.length - 1 + 2,
        });
      }
      if (state.extendRight && rows.length) {
        const nowTs = Math.max(Math.floor(Date.now() / 1000), rows[rows.length - 1].time);
        state.frvpEndTs = nowTs;
        if (state.activePresetDays !== null) {
          state.frvpStartTs = nowTs - state.activePresetDays * 86400;
        }
      }
      drawFrvpOverlay();
    } catch (err) {
      toast(`BTC candle load error: ${err.message}`, "err");
    }
  }

  async function loadFrvp(silent = false) {
    if (state.frvpLoading) return;
    const nowSec = Math.floor(Date.now() / 1000);
    if (state.extendRight) {
      state.frvpEndTs = nowSec;
      if (!state.frvpStartTs) {
        state.frvpStartTs = nowSec - (state.activePresetDays || 7) * 86400;
      }
    } else if (!state.frvpStartTs || !state.frvpEndTs) {
      state.frvpEndTs = nowSec;
      state.frvpStartTs = nowSec - (state.activePresetDays || 7) * 86400;
    }

    state.frvpLoading = true;
    if (!silent) {
      $("frvp-status-pill").textContent = "Computing…";
    }
    try {
      const url =
        `/api/market/btc/frvp?start_ts=${state.frvpStartTs}&end_ts=${state.frvpEndTs}` +
        `&feed=${state.btcFeed}&value_area_pct=0.90&bins=96&chart_timeframe=${state.timeframe}`;
      const res = await api(url);
      state.frvp = res;
      renderFrvpStatus();
      updateFrvpPriceLines();
      drawFrvpOverlay();
    } catch (err) {
      if (!silent) {
        $("frvp-status-pill").textContent = "FRVP Error";
        $("frvp-status-detail").textContent = err.message;
      }
    } finally {
      state.frvpLoading = false;
    }
  }

  function renderFrvpStatus() {
    const f = state.frvp;
    if (!f) return;
    $("lvl-vah").textContent = fmtPx(f.vah);
    $("lvl-poc").textContent = fmtPx(f.poc);
    $("lvl-val").textContent = fmtPx(f.val);
    const modeTag = state.extendRight ? "→ NOW" : "FIXED";
    $("frvp-meta-pill").textContent = `90% VA · ${modeTag} · ${f.feed.toUpperCase()} · ${f.candle_timeframe_used} (${f.candle_count} bars)`;
    $("frvp-status-detail").textContent = f.status_detail;

    const pill = $("frvp-status-pill");
    const statusMap = {
      RECLAIM_LONG: ["RECLAIM LONG", "pill pill-green"],
      RECLAIM_SHORT: ["RECLAIM SHORT", "pill pill-red"],
      DEVIATION_ABOVE_VAH: ["DEVIATION > VAH", "pill pill-dry"],
      DEVIATION_BELOW_VAL: ["DEVIATION < VAL", "pill pill-dry"],
      INSIDE_RANGE: ["INSIDE 90% RANGE", "pill pill-cyan"],
    };
    const [label, cls] = statusMap[f.status] || [f.status, "pill"];
    pill.textContent = label;
    pill.className = cls;
  }

  async function loadSavedRanges() {
    try {
      state.savedRanges = await api("/api/market/frvp-ranges");
      renderSavedRanges();
    } catch {}
  }

  function renderSavedRanges() {
    const box = $("saved-ranges-list");
    if (!state.savedRanges.length) {
      box.innerHTML = `<span style="color:var(--text-muted);font-size:11px;">None saved yet — draw or pick a preset and click Save Range</span>`;
      return;
    }
    box.innerHTML = state.savedRanges
      .map(
        (r) => `
      <span class="saved-range-chip" data-load-range="${r.id}" title="${fmtTime(r.start_ts)} → ${r.extend_right ? "NOW (Extend Right)" : fmtTime(r.end_ts)} (${r.feed})">
        <span>${escapeHtml(r.name)}</span>
        <span style="color:${r.extend_right ? "var(--cyan)" : "var(--text-muted)"};font-weight:600;">${r.extend_right ? "→ NOW" : "FIXED"}</span>
        <span style="color:var(--text-muted);">${r.feed}</span>
        <span class="del-x" data-del-range="${r.id}">×</span>
      </span>`
      )
      .join("");
  }

  function highlightPresetBtn(days) {
    document.querySelectorAll("[data-preset-days]").forEach((btn) => {
      const d = Number(btn.getAttribute("data-preset-days"));
      btn.classList.toggle("btn-active", days !== null && d === days);
    });
  }

  // =========================================================================
  // Status, Regime Bar & Red Alert Banner
  // =========================================================================
  async function loadStatus() {
    try {
      const st = await api("/api/market/status");
      state.status = st;

      const modePill = $("mode-pill");
      if (st.dry_run) {
        modePill.textContent = "DRY RUN (PAPER)";
        modePill.className = "pill pill-dry";
      } else {
        modePill.textContent = "LIVE BLOFIN";
        modePill.className = "pill pill-live";
      }

      const hm = st.hedge_mode || {};
      const hedgePill = $("hedge-pill");
      if (hm.is_hedge === true) {
        hedgePill.textContent = "Hedge Mode ✓";
        hedgePill.className = "pill pill-green";
      } else if (hm.is_hedge === false) {
        hedgePill.textContent = `Mode: ${hm.mode} (!)` ;
        hedgePill.className = "pill pill-red";
      } else {
        hedgePill.textContent = st.has_credentials ? "Hedge Mode (unverified)" : "Hedge Mode (Paper)";
        hedgePill.className = "pill";
      }

      $("equity-val").textContent = fmtUsd(st.equity_usdt);
      const srcLabel = {
        live_blofin: "Live BloFin Equity",
        dry_run_default: "Dry-Run Equity",
        manual_override: "Manual Equity",
      };
      $("equity-source-label").textContent = srcLabel[st.equity_source] || "Equity";
      renderTopbarOpenPnl();

      // Apply backend defaults on first boot
      if (!window.__defaultsApplied && st.defaults) {
        window.__defaultsApplied = true;
        $("inp-risk").value = st.defaults.total_risk_pct;
        $("inp-sl").value = st.defaults.sl_pct;
        $("inp-lev").value = st.defaults.leverage;
        $("chk-auto-tp").checked = Boolean(st.defaults.auto_tp_enabled); // default OFF
        $("inp-tp-mult").value = st.defaults.tp_sl_multiplier;
        $("inp-tp-mult").disabled = !Boolean(st.defaults.auto_tp_enabled);
        state.btcFeed = st.defaults.btc_feed || "binance";
        syncFeedToggleUI();
      }
      updateLiveSizingSummary();
    } catch (err) {
      console.error("Status error:", err);
    }
  }

  function renderRegime(regime) {
    if (!regime) return;
    $("reg-btc-px").textContent = fmtPx(regime.btc_price);
    const b24 = $("reg-btc-24h");
    b24.textContent = fmtPct(regime.btc_change_24h_pct);
    b24.className = `mono ${regime.btc_change_24h_pct >= 0 ? "pos" : "neg"}`;

    $("reg-ethbtc-px").textContent = regime.eth_btc.price.toFixed(5);
    const e7 = $("reg-ethbtc-7d");
    e7.textContent = `${fmtPct(regime.eth_btc.change_7d_pct)} (7d)`;
    e7.className = `mono ${regime.eth_btc.change_7d_pct >= 0 ? "pos" : "neg"}`;

    $("reg-solbtc-px").textContent = regime.sol_btc.price.toFixed(5);
    const s7 = $("reg-solbtc-7d");
    s7.textContent = `${fmtPct(regime.sol_btc.change_7d_pct)} (7d)`;
    s7.className = `mono ${regime.sol_btc.change_7d_pct >= 0 ? "pos" : "neg"}`;

    const lp = $("reg-leader-pill");
    lp.textContent = regime.leader_label;
    if (regime.leader_ecosystem === "SOL") lp.className = "pill pill-violet";
    else if (regime.leader_ecosystem === "ETH") lp.className = "pill pill-cyan";
    else if (regime.leader_ecosystem === "BTC_DOM") lp.className = "pill pill-dry";
    else lp.className = "pill";
  }

  async function loadAlerts() {
    try {
      state.alerts = await api("/api/trading/alerts?only_unacknowledged=true");
      renderAlerts();
    } catch {}
  }

  function renderAlerts() {
    const stack = $("alert-banner-stack");
    if (!state.alerts.length) {
      stack.innerHTML = "";
      return;
    }
    stack.innerHTML = state.alerts
      .map((a) => {
        const isCrit = a.severity === "CRITICAL";
        const isInfo = a.severity === "INFO";
        const alertTitle = isCrit
          ? (a.leg_id ? "UNPROTECTED POSITION ALERT" : "CRITICAL ALERT")
          : (isInfo ? "INFO" : "WARNING");
        const legBtns = a.leg_id
          ? `<button class="btn btn-xs btn-amber" data-retry-sl="${a.leg_id}">Retry SL Now</button>
             <button class="btn btn-xs btn-short" data-emergency-close-leg="${a.leg_id}">Emergency Close Leg</button>`
          : "";
        return `
          <div class="${isCrit ? "critical-banner" : "warning-banner"}">
            <div style="font-size:12px;">
              <strong>${alertTitle}:</strong>
              <span>${escapeHtml(a.message)}</span>
            </div>
            <div class="banner-actions">
              ${legBtns}
              <button class="btn btn-xs" data-ack-alert="${a.id}">Dismiss</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // =========================================================================
  // Live 3F Signal Strip (Daily 20 EMA + 4H 8/21 EMA + 7d POC + Eco Gate)
  // =========================================================================
  async function load3fSignal(force = false) {
    try {
      const sig = await api(`/api/market/signals/3f?feed=${state.btcFeed}${force ? "&force=true" : ""}`);
      state.signal3f = sig;
      render3fSignal();
    } catch (err) {
      $("sig3f-hero").textContent = "3F: ERROR";
      $("sig3f-summary").textContent = err.message;
    }
  }

  function render3fSignal() {
    const s = state.signal3f;
    if (!s) return;
    const hero = $("sig3f-hero");
    const loadBtn = $("btn-load-3f-basket");

    if (s.signal === "LONG") {
      hero.textContent = s.actionable ? "3F: LONG BEST-5" : "3F: LONG (WEEKEND)";
      hero.className = "signal-hero signal-hero-long";
      loadBtn.style.display = "inline-flex";
      loadBtn.textContent = "Load Best-5 Long";
      loadBtn.className = "btn btn-xs btn-long";
    } else if (s.signal === "SHORT") {
      hero.textContent = s.actionable ? "3F: SHORT WORST-5" : "3F: SHORT (WEEKEND)";
      hero.className = "signal-hero signal-hero-short";
      loadBtn.style.display = "inline-flex";
      loadBtn.textContent = "Load Worst-5 Short";
      loadBtn.className = "btn btn-xs btn-short";
    } else {
      hero.textContent = "3F: FLAT / WAIT";
      hero.className = "signal-hero";
      loadBtn.style.display = "none";
    }

    $("sig3f-summary").textContent = s.summary;
    $("sig3f-gates").innerHTML = (s.gates || [])
      .map(
        (g) => `
      <span class="gate-chip ${g.passed ? "gate-ok" : "gate-no"}" title="${escapeHtml(g.detail)}">
        <span>${g.passed ? "✓" : "·"}</span>
        <strong>${escapeHtml(g.label)}:</strong>
        <span class="mono">${escapeHtml(g.value)}</span>
      </span>`
      )
      .join("");
  }

  // =========================================================================
  // Top-20 Scanner & Manual Override Checkboxes
  // =========================================================================
  async function loadScanner(forceRefresh = false) {
    const btn = $("btn-refresh-scan");
    if (forceRefresh) {
      btn.disabled = true;
      btn.textContent = "Scanning…";
    }
    try {
      const snap = forceRefresh
        ? await api("/api/scanner/refresh", { method: "POST" })
        : await api("/api/scanner");
      state.scanner = snap;
      if (snap.regime) renderRegime(snap.regime);

      // Auto-select Best 5 or Worst 5 if user hasn't manually overridden yet
      if (!state.userCustomizedSelection && snap.tokens && snap.tokens.length) {
        applyAutoSelection();
      }
      renderScannerList();
      updateLiveSizingSummary();
    } catch (err) {
      toast(`Scanner error: ${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "Refresh Scan";
    }
  }

  function applyAutoSelection() {
    if (!state.scanner) return;
    const list = state.direction === "long" ? state.scanner.best_5 : state.scanner.worst_5;
    state.selectedSymbols = new Set(list || []);
    state.userCustomizedSelection = false;
  }

  function getDisplayedSections() {
    if (!state.scanner || !state.scanner.tokens) return [];
    const tokens = [...state.scanner.tokens];

    if (state.scannerTab === "best" || state.scannerTab === "worst") {
      const isBest = state.scannerTab === "best";
      const autoList = isBest ? (state.scanner.best_5 || []) : (state.scanner.worst_5 || []);
      const autoSet = new Set(autoList);
      const scoreKey = isBest ? "score_long" : "score_short";
      const bySym = new Map(tokens.map((t) => [t.symbol, t]));

      // 1) Auto-selected top 5 (preserving auto-selection order)
      const topPicked = autoList.map((sym) => bySym.get(sym)).filter(Boolean);
      // 2) Remaining eligible tokens sorted by directional score desc
      const otherEligible = tokens
        .filter((t) => !autoSet.has(t.symbol) && !t.auto_excluded)
        .sort((a, b) => b[scoreKey] - a[scoreKey]);
      // 3) Auto-skipped high-risk tokens sorted by fewest warnings, then score desc
      const skipped = tokens
        .filter((t) => !autoSet.has(t.symbol) && t.auto_excluded)
        .sort((a, b) => (a.warnings.length - b.warnings.length) || (b[scoreKey] - a[scoreKey]));

      const sections = [{ label: null, items: topPicked }];
      if (otherEligible.length) {
        sections.push({ label: "Other Ranked Candidates · click to toggle", items: otherEligible });
      }
      if (skipped.length) {
        sections.push({ label: "Auto-Skipped High-Risk · manual override", items: skipped });
      }
      return sections;
    }

    // All 20 sorted by 7d median volume descending
    return [
      {
        label: null,
        items: tokens.sort((a, b) => b.median_7d_volume_usd - a.median_7d_volume_usd),
      },
    ];
  }

  function renderScannerList() {
    const container = $("scanner-list");
    const snap = state.scanner;
    if (!snap || !snap.tokens || !snap.tokens.length) {
      container.innerHTML = `<div class="empty-state">${
        snap && snap.refreshing
          ? "Scanning BloFin Top-20 perpetuals by 7-day median volume (10–15s on first boot)…"
          : (snap && snap.error) || "No scanner data yet. Click Refresh Scan."
      }</div>`;
      return;
    }

    const sections = getDisplayedSections();
    const isLong = state.scannerTab === "best" ? true : (state.scannerTab === "worst" ? false : state.direction === "long");

    const renderRow = (t) => {
      const checked = state.selectedSymbols.has(t.symbol);
      const selClass = checked ? (state.direction === "long" ? "selected-long" : "selected-short") : "";
      const exclClass = t.auto_excluded ? "auto-excluded" : "";
      const score = isLong ? t.score_long : t.score_short;
      const scoreBg = isLong
        ? "background:var(--green-soft);color:var(--green);"
        : "background:var(--red-soft);color:var(--red);";
      const rsCls = t.rs_vs_btc_7d_pct >= 0 ? "pos" : "neg";
      const warnsHtml = t.warnings.length
        ? `<div class="token-warns">${t.warnings.map((w) => `<span class="warn-tag">${escapeHtml(w)}</span>`).join("")}</div>`
        : "";
      const skipBadge = t.auto_excluded
        ? `<span class="skip-tag" title="Auto-skipped: ${escapeHtml((t.exclude_reasons || []).join(" · "))}">SKIPPED</span>`
        : "";

      return `
        <div class="token-row ${selClass} ${exclClass}" data-toggle-sym="${escapeHtml(t.symbol)}">
          <input type="checkbox" ${checked ? "checked" : ""} data-chk-sym="${escapeHtml(t.symbol)}" />
          <div>
            <div class="token-top">
              <span class="token-sym">${escapeHtml(t.base)}</span>
              <span class="eco-tag eco-${escapeHtml(t.ecosystem)}">${escapeHtml(t.ecosystem)}</span>
              ${skipBadge}
              <span class="mono" style="font-size:11px;color:var(--text-dim);">${fmtPx(t.price)}</span>
              <span class="mono" style="font-size:11px;color:var(--text-muted);" title="7-day median daily USD volume">
                7dMed ${fmtCompactUsd(t.median_7d_volume_usd)}
              </span>
            </div>
            <div class="token-why mono">${escapeHtml(t.why_summary)}</div>
            ${warnsHtml}
          </div>
          <div class="token-right mono">
            <span class="score-badge" style="${scoreBg}">${isLong ? "L" : "S"} ${score.toFixed(0)}</span>
            <span class="${rsCls}" style="font-size:11px;font-weight:600;">${fmtPct(t.rs_vs_btc_7d_pct)} RS</span>
            <span style="font-size:10px;color:var(--text-muted);">7d ${fmtPct(t.ret_7d_pct)}</span>
          </div>
        </div>
      `;
    };

    container.innerHTML = sections
      .map((sec) => {
        const header = sec.label ? `<div class="scanner-divider">${escapeHtml(sec.label)}</div>` : "";
        return header + sec.items.map(renderRow).join("");
      })
      .join("");

    $("selected-count-pill").textContent = `${state.selectedSymbols.size} selected`;
  }

  // =========================================================================
  // Execution Panel Math & Confirmation Modal
  // =========================================================================
  const AUTO_MANAGE_LABELS = {
    none: "Manual",
    be_1r: "Auto-BE @ +1R",
    trail_7: "Trail 7% @ +1R",
    trail_5: "Trail 5% @ +1R",
    scale50_be: "Scale 50% + BE @ +1R",
  };

  function getExecInputs() {
    const riskPct = Math.max(0.05, Number($("inp-risk").value) || 1.0);
    const slPct = Math.max(0.5, Number($("inp-sl").value) || 7.0);
    const leverage = Math.max(1, Math.round(Number($("inp-lev").value) || 7));
    const autoTp = $("chk-auto-tp").checked;
    const tpMult = Math.max(0.25, Number($("inp-tp-mult").value) || 2.0);
    const eqRaw = $("inp-eq-override").value.trim();
    const equityOverride = eqRaw ? Number(eqRaw) : null;
    const autoManageMode = $("sel-auto-manage") ? $("sel-auto-manage").value : "none";
    return { riskPct, slPct, leverage, autoTp, tpMult, equityOverride, autoManageMode };
  }

  function updateLiveSizingSummary() {
    const { riskPct, slPct, leverage, autoTp, tpMult, equityOverride } = getExecInputs();
    const n = state.selectedSymbols.size;
    const eq = equityOverride || (state.status ? state.status.equity_usdt : 10000);

    $("tp-pct-preview").textContent = `${(slPct * tpMult).toFixed(1)}%`;
    const estLiq = Math.max(0, (1 / leverage - 0.01) * 100);
    $("liq-est-hint").textContent = `Liq ~${estLiq.toFixed(1)}%`;

    if (n === 0) {
      $("sum-risk-coin").textContent = "--";
      $("sum-notional-coin").textContent = "--";
      $("sum-total-margin").textContent = "--";
      $("sum-margin-pct").textContent = "--";
    } else {
      const totalRiskUsd = eq * (riskPct / 100);
      const riskPerCoin = totalRiskUsd / n;
      const notionalPerCoin = riskPerCoin / (slPct / 100);
      const totalMargin = (notionalPerCoin * n) / leverage;
      const marginPctEq = (totalMargin / eq) * 100;

      $("sum-risk-coin").textContent = fmtUsd(riskPerCoin);
      $("sum-notional-coin").textContent = fmtUsd(notionalPerCoin);
      $("sum-total-margin").textContent = fmtUsd(totalMargin);
      $("sum-margin-pct").textContent = `${marginPctEq.toFixed(2)}%`;
    }

    const cta = $("btn-preview-execute");
    const dirUpper = state.direction.toUpperCase();
    cta.textContent = `Preview & Execute ${dirUpper} Basket (${n})`;
    cta.className = `btn cta-btn ${state.direction === "long" ? "btn-long" : "btn-short"}`;
    cta.disabled = n === 0;
    $("selected-count-pill").textContent = `${n} selected`;

    const dualBtn = $("btn-preview-dual");
    if (dualBtn) {
      const hasBest = state.scanner && Array.isArray(state.scanner.best_5) && state.scanner.best_5.length > 0;
      const hasWorst = state.scanner && Array.isArray(state.scanner.worst_5) && state.scanner.worst_5.length > 0;
      const lCount = state.userCustomizedSelection && state.direction === "long" ? n : (hasBest ? state.scanner.best_5.length : 0);
      const sCount = state.userCustomizedSelection && state.direction === "short" ? n : (hasWorst ? state.scanner.worst_5.length : 0);
      dualBtn.textContent = `Preview & Execute BOTH (${lCount} LONG + ${sCount} SHORT)`;
      dualBtn.disabled = !(lCount > 0 && sCount > 0);
    }
  }

  async function openPreviewModal() {
    const symbols = Array.from(state.selectedSymbols);
    if (!symbols.length) return;
    const { riskPct, slPct, leverage, autoTp, tpMult, equityOverride, autoManageMode } = getExecInputs();

    const btn = $("btn-preview-execute");
    btn.disabled = true;
    btn.textContent = "Computing live preview…";

    try {
      const payload = {
        symbols,
        direction: state.direction,
        total_risk_pct: riskPct,
        sl_pct: slPct,
        leverage,
        auto_tp_enabled: autoTp,
        tp_sl_multiplier: tpMult,
        entry_mode: state.entryMode,
        equity_override_usdt: equityOverride,
        auto_manage_mode: autoManageMode,
      };
      const prev = await api("/api/trading/preview", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.lastPreview = { isDual: false, payload, preview: prev };
      renderPreviewModal(prev, autoManageMode);
      $("preview-modal").classList.add("open");
    } catch (err) {
      toast(`Preview failed: ${err.message}`, "err");
    } finally {
      updateLiveSizingSummary();
    }
  }

  async function openDualPreviewModal() {
    if (!state.scanner) return;
    const best5 = state.scanner.best_5 || [];
    const worst5 = state.scanner.worst_5 || [];
    const longSymbols =
      state.userCustomizedSelection && state.direction === "long" && state.selectedSymbols.size > 0
        ? Array.from(state.selectedSymbols)
        : best5;
    const shortSymbols =
      state.userCustomizedSelection && state.direction === "short" && state.selectedSymbols.size > 0
        ? Array.from(state.selectedSymbols)
        : worst5;
    if (!longSymbols.length || !shortSymbols.length) {
      toast("Wait for scanner Top-20 Best 5 & Worst 5 to finish loading.", "err");
      return;
    }

    const { riskPct, slPct, leverage, autoTp, tpMult, equityOverride, autoManageMode } = getExecInputs();
    const btn = $("btn-preview-dual");
    btn.disabled = true;
    btn.textContent = "Computing dual preview…";

    try {
      const payload = {
        long_symbols: longSymbols,
        short_symbols: shortSymbols,
        total_risk_pct: riskPct,
        sl_pct: slPct,
        leverage,
        auto_tp_enabled: autoTp,
        tp_sl_multiplier: tpMult,
        entry_mode: state.entryMode,
        equity_override_usdt: equityOverride,
        auto_manage_mode: autoManageMode,
      };
      const dual = await api("/api/trading/preview-dual", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.lastPreview = { isDual: true, payload, preview: dual };
      renderDualPreviewModal(dual, autoManageMode);
      $("preview-modal").classList.add("open");
    } catch (err) {
      toast(`Dual preview failed: ${err.message}`, "err");
    } finally {
      updateLiveSizingSummary();
    }
  }

  function renderDualPreviewModal(dual, autoManageMode = "none") {
    const lp = dual.long_preview;
    const sp = dual.short_preview;
    const totalLegs = lp.legs.length + sp.legs.length;
    const autoLabel = AUTO_MANAGE_LABELS[autoManageMode] || "Manual";
    $("modal-title").textContent = `Confirm DUAL Baskets (${lp.legs.length} LONG + ${sp.legs.length} SHORT) — ${
      dual.dry_run ? "DRY RUN" : "LIVE BLOFIN"
    }`;
    $("modal-subtitle").textContent =
      `${lp.leverage}x Isolated · Hedge Mode · ${
        lp.entry_mode === "limit_chase"
          ? "Background Limit Chase (up to 120s maker → Market fallback)"
          : "Instant Market"
      } · Auto-SL ${lp.sl_pct}%${lp.auto_tp_enabled ? ` · Auto-TP ${(lp.sl_pct * lp.tp_sl_multiplier).toFixed(1)}%` : " · Auto-TP OFF"} · Watcher: ${autoLabel}`;

    if (dual.blocking_errors.length) {
      $("modal-errors").innerHTML = `
        <div class="critical-banner" style="animation:none;">
          <div><strong>BLOCKED:</strong> ${dual.blocking_errors.map(escapeHtml).join(" | ")}</div>
        </div>`;
    } else {
      $("modal-errors").innerHTML = "";
    }

    $("modal-summary").innerHTML = `
      <div class="sum-cell"><span class="sum-label">Equity Used</span><span class="sum-val">${fmtUsd(dual.equity_usdt)}</span></div>
      <div class="sum-cell"><span class="sum-label">2-Basket Risk</span><span class="sum-val">${fmtUsd(dual.combined_risk_usd)} (${dual.per_basket_risk_pct}%/ea)</span></div>
      <div class="sum-cell"><span class="sum-label">Combined Notional</span><span class="sum-val">${fmtUsd(dual.combined_notional_usd)}</span></div>
      <div class="sum-cell"><span class="sum-label">Combined Margin</span><span class="sum-val">${fmtUsd(dual.combined_margin_usd)} (${dual.combined_margin_pct_of_equity}%)</span></div>
    `;

    const allLegs = [...lp.legs, ...sp.legs];
    $("modal-legs-tbody").innerHTML = allLegs
      .map(
        (l) => `
      <tr class="${l.valid ? "" : "unprotected-row"}">
        <td>
          <strong>${escapeHtml(l.base)}</strong>
          <span class="pill ${l.direction === "long" ? "pill-green" : "pill-red"}" style="margin-left:4px;font-size:9px;padding:1px 5px;">${l.direction.toUpperCase()}</span>
        </td>
        <td class="mono">${fmtPx(l.price)}</td>
        <td class="mono">${l.contracts}</td>
        <td class="mono">${fmtUsd(l.notional_usd)}</td>
        <td class="mono">${fmtUsd(l.isolated_margin_usd)}</td>
        <td class="mono">${fmtUsd(l.risk_usd)}</td>
        <td class="mono neg">${fmtPx(l.sl_price)}</td>
        <td class="mono pos">${l.tp_price ? fmtPx(l.tp_price) : "OFF"}</td>
        <td class="mono" style="color:var(--text-dim);">$${l.est_maker_fee_usd.toFixed(2)} / $${l.est_taker_fee_usd.toFixed(2)}</td>
      </tr>`
      )
      .join("");

    const confirmBtn = $("btn-modal-confirm");
    confirmBtn.disabled = dual.blocking_errors.length > 0;
    confirmBtn.className = "btn btn-dual";
    confirmBtn.textContent = dual.dry_run
      ? `Execute Paper BOTH (${totalLegs} legs)`
      : `FIRE LIVE BOTH (${lp.legs.length} LONG + ${sp.legs.length} SHORT)`;
  }

  function renderPreviewModal(prev, autoManageMode = "none") {
    const dirUpper = prev.direction.toUpperCase();
    const autoLabel = AUTO_MANAGE_LABELS[autoManageMode] || "Manual";
    $("modal-title").textContent = `Confirm ${dirUpper} Basket (${prev.legs.length} Coins) — ${
      prev.dry_run ? "DRY RUN" : "LIVE BLOFIN"
    }`;
    $("modal-subtitle").textContent =
      `${prev.leverage}x Isolated · Hedge Mode (${prev.direction}) · ${
        prev.entry_mode === "limit_chase"
          ? "Background Limit Chase (up to 120s maker → Market fallback)"
          : "Instant Market"
      } · Auto-SL ${prev.sl_pct}%${prev.auto_tp_enabled ? ` · Auto-TP ${(prev.sl_pct * prev.tp_sl_multiplier).toFixed(1)}%` : " · Auto-TP OFF"} · Watcher: ${autoLabel}`;

    if (prev.blocking_errors.length) {
      $("modal-errors").innerHTML = `
        <div class="critical-banner" style="animation:none;">
          <div><strong>BLOCKED:</strong> ${prev.blocking_errors.map(escapeHtml).join(" | ")}</div>
        </div>`;
    } else {
      $("modal-errors").innerHTML = "";
    }

    $("modal-summary").innerHTML = `
      <div class="sum-cell"><span class="sum-label">Equity Used</span><span class="sum-val">${fmtUsd(prev.equity_usdt)}</span></div>
      <div class="sum-cell"><span class="sum-label">Combined Risk</span><span class="sum-val">${fmtUsd(prev.total_risk_usd)} (${prev.total_risk_pct}%)</span></div>
      <div class="sum-cell"><span class="sum-label">Total Notional</span><span class="sum-val">${fmtUsd(prev.total_notional_usd)}</span></div>
      <div class="sum-cell"><span class="sum-label">Total Iso Margin</span><span class="sum-val">${fmtUsd(prev.total_margin_usd)} (${prev.margin_pct_of_equity}%)</span></div>
    `;

    $("modal-legs-tbody").innerHTML = prev.legs
      .map(
        (l) => `
      <tr class="${l.valid ? "" : "unprotected-row"}">
        <td><strong>${escapeHtml(l.base)}</strong></td>
        <td class="mono">${fmtPx(l.price)}</td>
        <td class="mono">${l.contracts}</td>
        <td class="mono">${fmtUsd(l.notional_usd)}</td>
        <td class="mono">${fmtUsd(l.isolated_margin_usd)}</td>
        <td class="mono">${fmtUsd(l.risk_usd)}</td>
        <td class="mono neg">${fmtPx(l.sl_price)}</td>
        <td class="mono pos">${l.tp_price ? fmtPx(l.tp_price) : "OFF"}</td>
        <td class="mono" style="color:var(--text-dim);">$${l.est_maker_fee_usd.toFixed(2)} / $${l.est_taker_fee_usd.toFixed(2)}</td>
      </tr>`
      )
      .join("");

    const confirmBtn = $("btn-modal-confirm");
    confirmBtn.disabled = prev.blocking_errors.length > 0;
    confirmBtn.className = `btn ${prev.direction === "long" ? "btn-long" : "btn-short"}`;
    confirmBtn.textContent = prev.dry_run
      ? `Execute Paper ${dirUpper} (${prev.legs.length})`
      : `FIRE LIVE ${dirUpper} ORDERS (${prev.legs.length})`;
  }

  async function confirmExecuteBasket() {
    if (!state.lastPreview) return;
    const btn = $("btn-modal-confirm");
    btn.disabled = true;
    btn.textContent = "Starting execution…";

    try {
      const body = {
        ...state.lastPreview.payload,
        note: $("inp-basket-note").value.trim(),
      };
      const useBg = body.entry_mode === "limit_chase";

      if (state.lastPreview.isDual) {
        const baskets = await api(`/api/trading/execute-dual?background=${useBg ? "true" : "false"}`, {
          method: "POST",
          body: JSON.stringify(body),
        });
        $("preview-modal").classList.remove("open");
        $("inp-basket-note").value = "";
        const idsStr = baskets.map((b) => `#${b.id} (${b.direction.toUpperCase()})`).join(" + ");
        toast(
          useBg
            ? `Chasing ${idsStr} in background (up to 120s maker limit)…`
            : `Opened ${idsStr}!`,
          baskets.some((b) => b.unprotected_count > 0) ? "err" : "ok"
        );
      } else {
        const basket = await api(`/api/trading/execute?background=${useBg ? "true" : "false"}`, {
          method: "POST",
          body: JSON.stringify(body),
        });
        $("preview-modal").classList.remove("open");
        $("inp-basket-note").value = "";
        toast(
          useBg
            ? `Basket #${basket.id} (${basket.direction.toUpperCase()}) chasing in background (up to 120s maker limit)…`
            : `Basket #${basket.id} (${basket.direction.toUpperCase()}) opened with ${basket.legs.length} legs!`,
          basket.unprotected_count > 0 ? "err" : "ok"
        );
      }
      await Promise.all([loadBaskets(), loadAlerts(), loadStatus()]);
    } catch (err) {
      toast(`Execution failed: ${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  }

  // =========================================================================
  // Active Baskets, History & Audit Log
  // =========================================================================
  async function loadPortfolioTp() {
    try {
      state.portfolioTp = await api("/api/trading/portfolio-tp");
      renderPortfolioTpBar();
    } catch (err) {
      console.error("Portfolio TP fetch error:", err);
    }
  }

  async function savePortfolioTp(patch) {
    try {
      state.portfolioTp = await api("/api/trading/portfolio-tp", {
        method: "POST",
        body: JSON.stringify(patch),
      });
      renderPortfolioTpBar();
      const s = state.portfolioTp;
      if (patch.enabled !== undefined) {
        toast(
          s.enabled
            ? `Auto Limit-Close ARMED at +${s.target_pct}% equity (${fmtUsd(s.target_usd, true)}).`
            : "Auto Limit-Close disarmed.",
          "ok"
        );
      } else {
        toast(`Auto Limit-Close target updated to +${s.target_pct}% (${fmtUsd(s.target_usd, true)}).`);
      }
    } catch (err) {
      toast(`Failed updating Auto Limit-Close: ${err.message}`, "err");
      await loadPortfolioTp();
    }
  }

  function renderPortfolioTpBar() {
    const s = state.portfolioTp;
    const bar = $("portfolio-tp-bar");
    if (!s || !bar) return;

    bar.classList.toggle("armed", Boolean(s.enabled));
    $("chk-portfolio-tp-enabled").checked = Boolean(s.enabled);
    $("chk-portfolio-tp-disarm").checked = Boolean(s.auto_disarm);

    const inp = $("inp-portfolio-tp-pct");
    if (document.activeElement !== inp) {
      inp.value = String(s.target_pct);
    }

    $("ptp-target-usd").textContent =
      s.equity_usdt > 0 ? `(≈ ${fmtUsd(s.target_usd, true)} of ${fmtUsd(s.equity_usdt)})` : "(--)";

    const prog = $("ptp-progress");
    const tracked = Array.isArray(s.tracked_basket_ids) ? s.tracked_basket_ids : [];
    if (s.open_baskets_count > 0 || (s.enabled && tracked.length > 0)) {
      const cls = s.combined_net_pnl_usd >= 0 ? "pos" : "neg";
      const pctSign = s.combined_net_pnl_pct >= 0 ? "+" : "";
      const scopeLabel =
        s.enabled && tracked.length > 0
          ? `Tracked (${tracked.map((id) => `#${id}`).join(", ")})`
          : `Open Net (${s.open_baskets_count})`;
      prog.innerHTML =
        `${scopeLabel}: <strong class="${cls}">${fmtUsd(s.combined_net_pnl_usd, true)}</strong> ` +
        `<span class="${cls}">(${pctSign}${s.combined_net_pnl_pct.toFixed(2)}%)</span> ` +
        `<span style="color:var(--text-muted);">/ ${fmtUsd(s.target_usd, true)}</span>`;
    } else {
      prog.innerHTML = `<span style="color:var(--text-muted);">No open baskets</span>`;
    }

    const pill = $("ptp-state-pill");
    if (s.in_progress) {
      pill.className = "pill pill-amber";
      pill.textContent = "CLOSING…";
    } else if (s.enabled) {
      pill.className = "pill pill-green";
      pill.textContent = "ARMED";
    } else {
      pill.className = "pill";
      pill.textContent = "OFF";
    }
    renderTopbarOpenPnl();
  }

  function renderTopbarOpenPnl() {
    const valEl = $("topbar-open-pnl-val");
    const lblEl = $("topbar-open-pnl-label");
    const boxEl = $("topbar-open-pnl-box");
    if (!valEl || !lblEl) return;

    const s = state.portfolioTp;
    if (!s) return;

    const tracked = Array.isArray(s.tracked_basket_ids) ? s.tracked_basket_ids : [];
    const hasScope = s.open_baskets_count > 0 || (s.enabled && tracked.length > 0);
    if (!hasScope) {
      lblEl.textContent = "Open Net PnL";
      valEl.textContent = "$0.00";
      valEl.className = "equity-val mono";
      valEl.style.color = "var(--text-muted)";
      if (boxEl) boxEl.title = "No open alt baskets";
      return;
    }

    const netPnl = Number(s.combined_net_pnl_usd || 0);
    const netPct = Number(s.combined_net_pnl_pct || 0);
    const pctSign = netPct >= 0 ? "+" : "";
    lblEl.textContent =
      s.enabled && tracked.length > 0
        ? `Tracked Net (${tracked.map((id) => `#${id}`).join(", ")})`
        : `Open Net (${s.open_baskets_count})`;
    valEl.textContent = `${fmtUsd(netPnl, true)} (${pctSign}${netPct.toFixed(2)}%)`;
    valEl.style.color = "";
    valEl.className = `equity-val mono ${netPnl >= 0 ? "pos" : "neg"}`;
    if (boxEl) {
      boxEl.title = `Net PnL: ${fmtUsd(netPnl, true)} (Gross ${fmtUsd(s.combined_gross_pnl_usd, true)} − est. 0.02% maker exit fee ${fmtUsd(s.est_exit_fee_usd)})`;
    }
  }

  async function loadBaskets() {
    try {
      state.baskets = await api("/api/trading/baskets?include_closed=true");
      if (state.bottomTab === "audit") {
        state.auditLogs = await api("/api/trading/audit?limit=50");
      }
      renderTopbarOpenPnl();
      renderBottomPanel();
      await loadPortfolioTp();
    } catch (err) {
      console.error("Baskets fetch error:", err);
    }
  }

  function renderBottomPanel() {
    const container = $("baskets-container");

    if (state.bottomTab === "audit") {
      if (!state.auditLogs.length) {
        container.innerHTML = `<div class="empty-state">No audit events recorded yet.</div>`;
        return;
      }
      container.innerHTML = `
        <table class="data-table">
          <thead><tr><th>Time</th><th>Event</th><th>Basket</th><th>Symbol</th><th>Details</th></tr></thead>
          <tbody>
            ${state.auditLogs
              .map(
                (a) => `
              <tr>
                <td class="mono" style="color:var(--text-dim);">${fmtTime(a.created_at)}</td>
                <td><span class="pill">${escapeHtml(a.event_type)}</span></td>
                <td class="mono">${a.basket_id ? "#" + a.basket_id : "--"}</td>
                <td class="mono">${escapeHtml(a.symbol || "--")}</td>
                <td class="mono" style="font-size:11px;color:var(--text-dim);word-break:break-all;">${escapeHtml(a.details)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
      return;
    }

    const filtered = state.baskets.filter((b) =>
      state.bottomTab === "open" ? b.status !== "CLOSED" : b.status === "CLOSED"
    );

    if (!filtered.length) {
      container.innerHTML = `<div class="empty-state">${
        state.bottomTab === "open"
          ? "No open alt baskets. Watch BTC on the 90% FRVP above and fire when your trigger prints."
          : "No closed baskets in history yet."
      }</div>`;
      return;
    }

    container.innerHTML = filtered
      .map((b) => {
        const isOpen = b.status !== "CLOSED";
        const isBusy = b.status === "OPENING" || b.status === "CLOSING";
        const upnlCls = b.total_unrealized_pnl_usd >= 0 ? "pos" : "neg";
        const rpnlCls = b.total_realized_pnl_usd >= 0 ? "pos" : "neg";
        const dirPill =
          b.direction === "long"
            ? `<span class="pill pill-green">LONG</span>`
            : `<span class="pill pill-red">SHORT</span>`;
        const modePill = b.dry_run
          ? `<span class="pill pill-dry">DRY RUN</span>`
          : `<span class="pill pill-live">LIVE</span>`;
        const busyPill = isBusy
          ? `<span class="pill pill-chasing">${b.status === "OPENING" ? "OPENING (Limit Chase)…" : "CLOSING (Limit Chase)…"}</span>`
          : "";

        const curAuto = b.auto_manage_mode || "none";
        const autoSelectHtml = isOpen
          ? `<select class="auto-manage-select" data-basket-auto="${b.id}" ${isBusy ? "disabled" : ""} title="Change live background auto-exit watcher for this basket">
               <option value="none" ${curAuto === "none" ? "selected" : ""}>Watcher: Manual</option>
               <option value="trail_7" ${curAuto === "trail_7" ? "selected" : ""}>Watcher: Trail 7% @ +1R</option>
               <option value="trail_5" ${curAuto === "trail_5" ? "selected" : ""}>Watcher: Trail 5% @ +1R</option>
               <option value="scale50_be" ${curAuto === "scale50_be" ? "selected" : ""}>Watcher: Scale 50% + BE</option>
               <option value="be_1r" ${curAuto === "be_1r" ? "selected" : ""}>Watcher: Auto-BE @ +1R</option>
             </select>`
          : "";

        const actionBtns = isOpen
          ? `<div class="toolbar-group">
               ${autoSelectHtml}
               <button class="btn btn-xs btn-amber" data-basket-be="${b.id}" ${isBusy ? "disabled" : ""}>Move All SLs → BE</button>
               <button class="btn btn-xs" data-basket-scale="${b.id}" ${isBusy ? "disabled" : ""}>Scale Out 50%</button>
               <button class="btn btn-xs btn-active" data-basket-close-limit="${b.id}" ${isBusy ? "disabled" : ""} title="Close all legs in background via postOnly maker Limit Chase (up to 120s -> Market fallback)">${b.status === "CLOSING" ? "Chasing…" : "Close Limit"}</button>
               <button class="btn btn-xs btn-danger" data-basket-close="${b.id}" ${isBusy ? "disabled" : ""} title="Close all legs immediately at Market (0.06% taker fee)">Close Market</button>
             </div>`
          : `<span class="pill">CLOSED · ${fmtTime(b.closed_at)}</span>`;

        const rowsHtml = b.legs
          .map((l) => {
            const unprot = l.status === "UNPROTECTED";
            const legBusy = l.status === "OPENING" || l.status === "CLOSING";
            const stCls =
              l.status === "OPEN"
                ? "pill pill-green"
                : legBusy
                ? "pill pill-chasing"
                : unprot
                ? "pill pill-red"
                : "pill";
            const pnlStr =
              l.status === "OPENING"
                ? `<span class="mono" style="color:var(--text-muted);">Chasing…</span>`
                : l.status === "CLOSED"
                ? `<span class="mono ${l.realized_pnl_usd >= 0 ? "pos" : "neg"}">${fmtUsd(l.realized_pnl_usd, true)} (real)</span>`
                : `<span class="mono ${(l.unrealized_pnl_usd || 0) >= 0 ? "pos" : "neg"}">${fmtUsd(l.unrealized_pnl_usd, true)} (${fmtPct(l.unrealized_pnl_pct)})</span>`;

            const legActions =
              l.status === "OPEN" || unprot
                ? `${unprot ? `<button class="btn btn-xs btn-amber" data-retry-sl="${l.id}">Retry SL</button> ` : ""}
                   <button class="btn btn-xs btn-active" data-close-leg-limit="${l.id}" title="Close leg in background via maker Limit Chase">Limit</button>
                   <button class="btn btn-xs btn-danger" data-emergency-close-leg="${l.id}" title="Close leg immediately at Market">Mkt</button>`
                : (legBusy ? `<span style="font-size:10px;color:var(--cyan);">Chasing…</span>` : "--");

            return `
              <tr class="${unprot ? "unprotected-row" : ""}">
                <td><strong>${escapeHtml(l.base)}</strong></td>
                <td><span class="${stCls}">${escapeHtml(l.status)}</span></td>
                <td class="mono" style="font-size:11px;color:var(--text-dim);">${escapeHtml(l.entry_mode_used)}</td>
                <td class="mono">${l.remaining_contracts} / ${l.contracts}</td>
                <td class="mono">${fmtPx(l.entry_price)}</td>
                <td class="mono">${l.current_price ? fmtPx(l.current_price) : "--"}</td>
                <td class="mono">
                  ${l.sl_price ? fmtPx(l.sl_price) : "--"}
                  ${l.trail_active ? `<span class="pill pill-violet" style="margin-left:4px;">TRAIL</span>` : (l.be_moved ? `<span class="pill pill-cyan" style="margin-left:4px;">BE</span>` : "")}
                  ${l.scaled_out ? `<span class="pill pill-dry" style="margin-left:4px;">50%</span>` : ""}
                  ${l.distance_to_sl_pct !== null && l.distance_to_sl_pct !== undefined ? `<span style="color:var(--text-muted);font-size:10px;"> (${l.distance_to_sl_pct.toFixed(1)}%)</span>` : ""}
                </td>
                <td class="mono">${l.tp_price ? fmtPx(l.tp_price) : "OFF"}</td>
                <td>${pnlStr}</td>
                <td>${legActions}</td>
              </tr>`;
          })
          .join("");

        const totalPnl = (b.total_unrealized_pnl_usd || 0) + (b.total_realized_pnl_usd || 0);
        const totalPnlCls = totalPnl >= 0 ? "pos" : "neg";
        const pnlHeaderHtml = isOpen
          ? `<span class="mono ${totalPnlCls}" style="font-weight:700;" title="Combined basket PnL (open unrealized + closed realized)">Total ${fmtUsd(totalPnl, true)}</span>
             <span class="mono" style="font-size:11px;color:var(--text-muted);">(open <span class="${upnlCls}">${fmtUsd(b.total_unrealized_pnl_usd, true)}</span> · closed <span class="${rpnlCls}">${fmtUsd(b.total_realized_pnl_usd, true)}</span>)</span>`
          : `<span class="mono ${rpnlCls}" style="font-weight:700;">Total ${fmtUsd(b.total_realized_pnl_usd, true)}</span>`;

        return `
          <div class="basket-card ${b.unprotected_count > 0 ? "has-unprotected" : ""}">
            <div class="basket-head">
              <div class="toolbar-group">
                <strong class="mono">Basket #${b.id}</strong>
                ${dirPill}
                ${modePill}
                ${busyPill}
                <span class="pill">${b.leverage}x Iso · SL ${b.sl_pct}%${b.tp_sl_multiplier ? ` · TP ${b.tp_sl_multiplier}x` : ""}</span>
                <span class="mono" style="color:var(--text-dim);font-size:11px;">
                  Margin ${fmtUsd(b.total_margin_usd)} · Notional ${fmtUsd(b.total_notional_usd)}
                </span>
                ${pnlHeaderHtml}
                ${b.note ? `<span style="color:var(--text-muted);font-size:11px;">“${escapeHtml(b.note)}”</span>` : ""}
              </div>
              ${actionBtns}
            </div>
            <div style="overflow-x:auto;">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Coin</th>
                    <th>Status</th>
                    <th>Fill Mode</th>
                    <th>Rem / Init Qty</th>
                    <th>Entry</th>
                    <th>Live Px</th>
                    <th>Server SL</th>
                    <th>Server TP</th>
                    <th>PnL</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
              </table>
            </div>
          </div>`;
      })
      .join("");
  }

  // =========================================================================
  // Event Wiring
  // =========================================================================
  function syncFeedToggleUI() {
    document.querySelectorAll("#feed-toggle .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-feed") === state.btcFeed);
    });
  }

  function syncDirectionUI() {
    document.querySelectorAll("#dir-toggle .seg-btn").forEach((b) => {
      const d = b.getAttribute("data-dir");
      b.className = "seg-btn" + (d === state.direction ? (d === "long" ? " active-long" : " active-short") : "");
    });
  }

  function bindEvents() {
    // BTC Feed toggle (Binance default vs BloFin)
    $("feed-toggle").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-feed]");
      if (!btn) return;
      state.btcFeed = btn.getAttribute("data-feed");
      syncFeedToggleUI();
      await loadBtcCandles(false);
      await Promise.all([loadFrvp(), load3fSignal(true)]);
    });

    // 3F Signal Strip buttons
    $("btn-refresh-3f").addEventListener("click", () => load3fSignal(true));
    $("btn-load-3f-basket").addEventListener("click", () => {
      if (!state.signal3f || state.signal3f.signal === "FLAT") return;
      const isLong = state.signal3f.signal === "LONG";
      state.direction = isLong ? "long" : "short";
      state.scannerTab = isLong ? "best" : "worst";
      document.querySelectorAll("#scanner-tabs .seg-btn").forEach((b) => {
        const t = b.getAttribute("data-tab");
        b.className = "seg-btn";
        if (t === state.scannerTab) {
          b.classList.add(t === "best" ? "active-long" : "active-short");
        }
      });
      syncDirectionUI();
      applyAutoSelection();
      renderScannerList();
      updateLiveSizingSummary();
      toast(`Loaded 3F ${isLong ? "LONG Best-5" : "SHORT Worst-5"} basket ready to preview.`);
    });

    // Live per-basket Auto-Manage mode switcher
    document.body.addEventListener("change", async (e) => {
      if (e.target && e.target.id === "chk-portfolio-tp-enabled") {
        const val = parseFloat($("inp-portfolio-tp-pct").value);
        const patch = { enabled: e.target.checked };
        if (Number.isFinite(val) && val > 0 && val <= 50) {
          patch.target_pct = val;
        }
        await savePortfolioTp(patch);
        return;
      }
      if (e.target && e.target.id === "chk-portfolio-tp-disarm") {
        await savePortfolioTp({ auto_disarm: e.target.checked });
        return;
      }
      if (e.target && e.target.id === "inp-portfolio-tp-pct") {
        const val = parseFloat(e.target.value);
        if (!Number.isFinite(val) || val <= 0 || val > 50) {
          toast("Target % must be between 0.05 and 50.", "err");
          renderPortfolioTpBar();
          return;
        }
        await savePortfolioTp({ target_pct: val });
        return;
      }

      const sel = e.target.closest("[data-basket-auto]");
      if (!sel) return;
      const bid = Number(sel.getAttribute("data-basket-auto"));
      const mode = sel.value;
      try {
        await api(`/api/trading/baskets/${bid}/auto-manage`, {
          method: "POST",
          body: JSON.stringify({ auto_manage_mode: mode }),
        });
        toast(`Basket #${bid} watcher set to ${AUTO_MANAGE_LABELS[mode] || mode}.`);
        await loadBaskets();
      } catch (err) {
        toast(`Watcher update failed: ${err.message}`, "err");
      }
    });

    // Timeframe toggle
    $("tf-toggle").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-tf]");
      if (!btn) return;
      state.timeframe = btn.getAttribute("data-tf");
      document.querySelectorAll("#tf-toggle .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      await loadBtcCandles(true);
      await loadFrvp();
    });

    // FRVP Preset buttons (3D, 7D, 14D, 30D — rolling with Extend Right ON)
    document.querySelectorAll("[data-preset-days]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        exitDrawMode();
        const days = Number(btn.getAttribute("data-preset-days"));
        state.activePresetDays = days;
        state.extendRight = true;
        highlightPresetBtn(days);
        syncExtendRightUI();
        const endTs = Math.floor(Date.now() / 1000);
        state.frvpEndTs = endTs;
        state.frvpStartTs = endTs - days * 86400;
        await loadFrvp();
      });
    });

    $("btn-draw-frvp-1click").addEventListener("click", () => {
      if (state.drawMode === "one_click") exitDrawMode();
      else enterDrawMode("one_click");
    });

    $("btn-draw-frvp-2click").addEventListener("click", () => {
      if (state.drawMode === "two_click") exitDrawMode();
      else enterDrawMode("two_click");
    });

    $("btn-extend-right").addEventListener("click", async () => {
      state.extendRight = !state.extendRight;
      syncExtendRightUI();
      if (state.extendRight) {
        state.frvpEndTs = Math.floor(Date.now() / 1000);
        await loadFrvp();
      } else {
        state.activePresetDays = null;
        highlightPresetBtn(null);
        renderFrvpStatus();
        updateFrvpPriceLines();
        drawFrvpOverlay();
      }
    });

    $("btn-cancel-draw").addEventListener("click", exitDrawMode);
    $("btn-recompute-frvp").addEventListener("click", () => loadFrvp());

    $("btn-save-range").addEventListener("click", async () => {
      if (!state.frvpStartTs || !state.frvpEndTs) return;
      const defaultName = state.activePresetDays
        ? `BTC ${state.activePresetDays}D (${state.btcFeed})`
        : state.extendRight
        ? `From ${fmtTime(state.frvpStartTs)} → Now`
        : `Fixed ${fmtTime(state.frvpStartTs)}`;
      const name = window.prompt("Name this 90% FRVP range:", defaultName);
      if (!name || !name.trim()) return;
      try {
        await api("/api/market/frvp-ranges", {
          method: "POST",
          body: JSON.stringify({
            name: name.trim(),
            feed: state.btcFeed,
            start_ts: state.frvpStartTs,
            end_ts: state.frvpEndTs,
            extend_right: state.extendRight,
            value_area_pct: 0.90,
          }),
        });
        toast(`Saved FRVP range "${name.trim()}"`);
        await loadSavedRanges();
      } catch (err) {
        toast(`Save failed: ${err.message}`, "err");
      }
    });

    $("saved-ranges-list").addEventListener("click", async (e) => {
      const del = e.target.closest("[data-del-range]");
      if (del) {
        e.stopPropagation();
        const id = Number(del.getAttribute("data-del-range"));
        try {
          await api(`/api/market/frvp-ranges/${id}`, { method: "DELETE" });
          await loadSavedRanges();
        } catch (err) {
          toast(`Delete failed: ${err.message}`, "err");
        }
        return;
      }
      const chip = e.target.closest("[data-load-range]");
      if (chip) {
        const id = Number(chip.getAttribute("data-load-range"));
        const r = state.savedRanges.find((x) => x.id === id);
        if (!r) return;
        state.activePresetDays = null;
        highlightPresetBtn(null);
        state.btcFeed = r.feed;
        syncFeedToggleUI();
        state.extendRight = Boolean(r.extend_right);
        syncExtendRightUI();
        state.frvpStartTs = r.start_ts;
        state.frvpEndTs = state.extendRight ? Math.floor(Date.now() / 1000) : r.end_ts;
        await loadBtcCandles(false);
        await loadFrvp();
        toast(`Loaded "${r.name}" (${state.extendRight ? "Extend Right ON" : "Fixed Range"})`);
      }
    });

    // Scanner Tabs (Best 5 / Worst 5 / All 20)
    $("scanner-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-tab]");
      if (!btn) return;
      state.scannerTab = btn.getAttribute("data-tab");
      document.querySelectorAll("#scanner-tabs .seg-btn").forEach((b) => {
        const t = b.getAttribute("data-tab");
        b.className = "seg-btn";
        if (t === state.scannerTab) {
          b.classList.add(t === "best" ? "active-long" : t === "worst" ? "active-short" : "active");
        }
      });
      if (state.scannerTab === "best") {
        state.direction = "long";
        syncDirectionUI();
        applyAutoSelection();
      } else if (state.scannerTab === "worst") {
        state.direction = "short";
        syncDirectionUI();
        applyAutoSelection();
      }
      renderScannerList();
      updateLiveSizingSummary();
    });

    $("btn-reset-selection").addEventListener("click", () => {
      applyAutoSelection();
      renderScannerList();
      updateLiveSizingSummary();
      toast(`Reset selection to algorithmic ${state.direction === "long" ? "Best 5" : "Worst 5"}.`);
    });

    // Manual override checkboxes
    $("scanner-list").addEventListener("click", (e) => {
      const row = e.target.closest("[data-toggle-sym]");
      if (!row) return;
      const sym = row.getAttribute("data-toggle-sym");
      if (state.selectedSymbols.has(sym)) {
        state.selectedSymbols.delete(sym);
      } else {
        if (state.selectedSymbols.size >= 10) {
          toast("Max 10 tokens per basket.", "err");
          return;
        }
        state.selectedSymbols.add(sym);
      }
      state.userCustomizedSelection = true;
      renderScannerList();
      updateLiveSizingSummary();
    });

    // Execution Direction Toggle
    $("dir-toggle").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-dir]");
      if (!btn) return;
      state.direction = btn.getAttribute("data-dir");
      syncDirectionUI();
      if (!state.userCustomizedSelection) {
        applyAutoSelection();
      }
      renderScannerList();
      updateLiveSizingSummary();
    });

    // Entry mode toggle
    $("entry-mode-toggle").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mode]");
      if (!btn) return;
      state.entryMode = btn.getAttribute("data-mode");
      document.querySelectorAll("#entry-mode-toggle .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
    });

    // Auto TP checkbox (OFF by default)
    $("chk-auto-tp").addEventListener("change", () => {
      $("inp-tp-mult").disabled = !$("chk-auto-tp").checked;
      updateLiveSizingSummary();
    });

    ["inp-risk", "inp-sl", "inp-lev", "inp-tp-mult", "inp-eq-override"].forEach((id) => {
      $(id).addEventListener("input", updateLiveSizingSummary);
    });

    $("btn-refresh-scan").addEventListener("click", () => loadScanner(true));
    $("btn-preview-execute").addEventListener("click", openPreviewModal);
    if ($("btn-preview-dual")) {
      $("btn-preview-dual").addEventListener("click", openDualPreviewModal);
    }
    $("btn-modal-close").addEventListener("click", () => $("preview-modal").classList.remove("open"));
    $("btn-modal-cancel").addEventListener("click", () => $("preview-modal").classList.remove("open"));
    $("btn-modal-confirm").addEventListener("click", confirmExecuteBasket);

    // Bottom tabs
    $("bottom-tabs").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-btab]");
      if (!btn) return;
      state.bottomTab = btn.getAttribute("data-btab");
      document.querySelectorAll("#bottom-tabs .seg-btn").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      await loadBaskets();
    });

    $("btn-refresh-baskets").addEventListener("click", () => loadBaskets());
    $("btn-sync-pnl").addEventListener("click", async () => {
      const btn = $("btn-sync-pnl");
      btn.disabled = true;
      btn.textContent = "Syncing…";
      try {
        const res = await api("/api/trading/baskets/sync-pnl", { method: "POST" });
        toast(`Synced BloFin PnL: ${res.updated_legs} updated, ${res.auto_closed_legs} externally closed.`);
        await Promise.all([loadBaskets(), loadAlerts(), loadStatus()]);
      } catch (err) {
        toast(`Sync failed: ${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "Sync BloFin PnL";
      }
    });

    // Delegated actions for Active Baskets & Red Alert Banner
    document.body.addEventListener("click", async (e) => {
      const beBtn = e.target.closest("[data-basket-be]");
      if (beBtn) {
        const id = Number(beBtn.getAttribute("data-basket-be"));
        beBtn.disabled = true;
        try {
          await api(`/api/trading/baskets/${id}/breakeven`, { method: "POST" });
          toast(`Basket #${id}: moved all SLs to Breakeven (+0.10% fee buffer).`);
          await Promise.all([loadBaskets(), loadAlerts()]);
        } catch (err) {
          toast(`Breakeven failed: ${err.message}`, "err");
        }
        return;
      }

      const scaleBtn = e.target.closest("[data-basket-scale]");
      if (scaleBtn) {
        const id = Number(scaleBtn.getAttribute("data-basket-scale"));
        if (!window.confirm(`Scale out 50% of all open legs in Basket #${id}?`)) return;
        scaleBtn.disabled = true;
        try {
          await api(`/api/trading/baskets/${id}/scale-out?fraction=0.5`, { method: "POST" });
          toast(`Basket #${id}: scaled out 50% across open legs.`);
          await Promise.all([loadBaskets(), loadAlerts()]);
        } catch (err) {
          toast(`Scale out failed: ${err.message}`, "err");
        }
        return;
      }

      const closeLimitBtn = e.target.closest("[data-basket-close-limit]");
      if (closeLimitBtn) {
        const id = Number(closeLimitBtn.getAttribute("data-basket-close-limit"));
        if (!window.confirm(`Close ALL open alt legs in Basket #${id} in background via Limit Chase (up to 120s maker → Market fallback)? (Never touches BTC)`)) return;
        closeLimitBtn.disabled = true;
        closeLimitBtn.textContent = "Chasing…";
        try {
          await api(`/api/trading/baskets/${id}/close?mode=limit_chase&background=true`, { method: "POST" });
          toast(`Basket #${id} closing in background (up to 120s maker limit chase)…`);
          await Promise.all([loadBaskets(), loadAlerts(), loadStatus()]);
        } catch (err) {
          toast(`Limit close failed: ${err.message}`, "err");
          closeLimitBtn.disabled = false;
          closeLimitBtn.textContent = "Close Limit";
        }
        return;
      }

      const closeBtn = e.target.closest("[data-basket-close]");
      if (closeBtn) {
        const id = Number(closeBtn.getAttribute("data-basket-close"));
        if (!window.confirm(`Close ALL open alt legs in Basket #${id} at MARKET? (Never touches BTC)`)) return;
        closeBtn.disabled = true;
        try {
          await api(`/api/trading/baskets/${id}/close?mode=market`, { method: "POST" });
          toast(`Basket #${id} closed at Market.`);
          await Promise.all([loadBaskets(), loadAlerts(), loadStatus()]);
        } catch (err) {
          toast(`Close basket failed: ${err.message}`, "err");
        }
        return;
      }

      const closeLegLimitBtn = e.target.closest("[data-close-leg-limit]");
      if (closeLegLimitBtn) {
        const legId = Number(closeLegLimitBtn.getAttribute("data-close-leg-limit"));
        if (!window.confirm(`Close leg #${legId} in background via Limit Chase (up to 120s maker → Market fallback)?`)) return;
        closeLegLimitBtn.disabled = true;
        try {
          await api(`/api/trading/legs/${legId}/close?mode=limit_chase&background=true`, { method: "POST" });
          toast(`Leg #${legId} closing in background via Limit Chase…`);
          await Promise.all([loadBaskets(), loadAlerts(), loadStatus()]);
        } catch (err) {
          toast(`Limit close leg failed: ${err.message}`, "err");
          closeLegLimitBtn.disabled = false;
        }
        return;
      }

      const retryBtn = e.target.closest("[data-retry-sl]");
      if (retryBtn) {
        const legId = Number(retryBtn.getAttribute("data-retry-sl"));
        retryBtn.disabled = true;
        try {
          await api(`/api/trading/legs/${legId}/retry-sl`, { method: "POST" });
          toast(`Stop-loss attached on leg #${legId}!`);
          await Promise.all([loadBaskets(), loadAlerts()]);
        } catch (err) {
          toast(`Retry SL failed: ${err.message}`, "err");
          retryBtn.disabled = false;
        }
        return;
      }

      const closeLegBtn = e.target.closest("[data-emergency-close-leg]");
      if (closeLegBtn) {
        const legId = Number(closeLegBtn.getAttribute("data-emergency-close-leg"));
        if (!window.confirm(`Close leg #${legId} at market now?`)) return;
        closeLegBtn.disabled = true;
        try {
          await api(`/api/trading/legs/${legId}/close`, { method: "POST" });
          toast(`Leg #${legId} closed.`);
          await Promise.all([loadBaskets(), loadAlerts()]);
        } catch (err) {
          toast(`Close leg failed: ${err.message}`, "err");
          closeLegBtn.disabled = false;
        }
        return;
      }

      const ackBtn = e.target.closest("[data-ack-alert]");
      if (ackBtn) {
        const alertId = Number(ackBtn.getAttribute("data-ack-alert"));
        try {
          await api(`/api/trading/alerts/${alertId}/ack`, { method: "POST" });
          await loadAlerts();
        } catch {}
      }
    });
  }

  // =========================================================================
  // Boot & Live Polling Loops
  // =========================================================================
  async function boot() {
    initChart();
    bindEvents();
    syncExtendRightUI();

    await loadStatus();
    await Promise.all([
      loadBtcCandles(true).then(() => loadFrvp()),
      loadSavedRanges(),
      loadScanner(false),
      load3fSignal(false),
      loadBaskets(),
      loadAlerts(),
    ]);

    // If initial background scan is still running on fresh startup, poll until ready
    const warmPoll = setInterval(async () => {
      if (state.scanner && state.scanner.tokens && state.scanner.tokens.length > 0) {
        clearInterval(warmPoll);
        load3fSignal(true);
        return;
      }
      await loadScanner(false);
    }, 3000);

    // Periodic live updates (~15s BTC candle + live 90% FRVP auto-recalc when Extend Right is ON)
    setInterval(async () => {
      await loadBtcCandles(false);
      if (state.extendRight && !state.drawMode) {
        await loadFrvp(true);
      }
    }, 15000);
    // Adaptive basket polling: every 2.5s while any basket is OPENING/CLOSING, else every 6s
    let basketPollTicks = 0;
    setInterval(() => {
      basketPollTicks += 1;
      const hasTransition = (state.baskets || []).some(
        (b) => b.status === "OPENING" || b.status === "CLOSING"
      );
      if (hasTransition || basketPollTicks % 2 === 0) {
        loadBaskets();
        loadAlerts();
      }
    }, 3000);
    setInterval(() => loadScanner(false), 45000);
    setInterval(() => load3fSignal(false), 60000);
    setInterval(() => {
      if (document.visibilityState === "visible") {
        loadStatus();
      }
    }, 30000);
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
