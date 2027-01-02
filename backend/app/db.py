"""Async SQLite persistence for FRVP ranges, tracked alt baskets, alerts, and audit log."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import aiosqlite

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS frvp_ranges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    feed TEXT NOT NULL DEFAULT 'binance',
    start_ts INTEGER NOT NULL,
    end_ts INTEGER NOT NULL,
    extend_right INTEGER NOT NULL DEFAULT 0,
    value_area_pct REAL NOT NULL DEFAULT 0.90,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS baskets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    direction TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    dry_run INTEGER NOT NULL DEFAULT 1,
    leverage INTEGER NOT NULL,
    sl_pct REAL NOT NULL,
    tp_sl_multiplier REAL,
    auto_manage_mode TEXT NOT NULL DEFAULT 'none',
    total_margin_usd REAL NOT NULL DEFAULT 0.0,
    total_notional_usd REAL NOT NULL DEFAULT 0.0,
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    closed_at REAL
);

CREATE TABLE IF NOT EXISTS basket_legs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    basket_id INTEGER NOT NULL REFERENCES baskets(id) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    base TEXT NOT NULL,
    direction TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    entry_mode_used TEXT NOT NULL DEFAULT 'limit_chase',
    contracts REAL NOT NULL,
    remaining_contracts REAL NOT NULL,
    contract_size REAL NOT NULL DEFAULT 1.0,
    entry_price REAL NOT NULL,
    notional_usd REAL NOT NULL,
    isolated_margin_usd REAL NOT NULL,
    leverage INTEGER NOT NULL,
    sl_price REAL,
    sl_order_id TEXT,
    sl_protected INTEGER NOT NULL DEFAULT 0,
    sl_error TEXT,
    tp_price REAL,
    tp_order_id TEXT,
    be_moved INTEGER NOT NULL DEFAULT 0,
    scaled_out INTEGER NOT NULL DEFAULT 0,
    trail_active INTEGER NOT NULL DEFAULT 0,
    best_price REAL,
    realized_pnl_usd REAL NOT NULL DEFAULT 0.0,
    opened_at REAL NOT NULL,
    closed_at REAL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    severity TEXT NOT NULL,
    symbol TEXT,
    basket_id INTEGER,
    leg_id INTEGER,
    message TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    symbol TEXT,
    basket_id INTEGER,
    details TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        # Safe migrations for existing databases
        cur = await self._conn.execute("PRAGMA table_info(frvp_ranges)")
        cols = {row["name"] for row in await cur.fetchall()}
        if "extend_right" not in cols:
            await self._conn.execute(
                "ALTER TABLE frvp_ranges ADD COLUMN extend_right INTEGER NOT NULL DEFAULT 0"
            )

        cur_b = await self._conn.execute("PRAGMA table_info(baskets)")
        b_cols = {row["name"] for row in await cur_b.fetchall()}
        if "auto_manage_mode" not in b_cols:
            await self._conn.execute(
                "ALTER TABLE baskets ADD COLUMN auto_manage_mode TEXT NOT NULL DEFAULT 'none'"
            )

        cur_l = await self._conn.execute("PRAGMA table_info(basket_legs)")
        l_cols = {row["name"] for row in await cur_l.fetchall()}
        if "trail_active" not in l_cols:
            await self._conn.execute(
                "ALTER TABLE basket_legs ADD COLUMN trail_active INTEGER NOT NULL DEFAULT 0"
            )
        if "best_price" not in l_cols:
            await self._conn.execute(
                "ALTER TABLE basket_legs ADD COLUMN best_price REAL"
            )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    # ------------------------------------------------------------------
    # FRVP Ranges
    # ------------------------------------------------------------------

    async def list_frvp_ranges(self) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM frvp_ranges ORDER BY created_at DESC"
        )
        rows = await cur.fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["extend_right"] = bool(d.get("extend_right", 0))
            out.append(d)
        return out

    async def create_frvp_range(
        self,
        name: str,
        feed: str,
        start_ts: int,
        end_ts: int,
        extend_right: bool = False,
        value_area_pct: float = 0.90,
    ) -> dict[str, Any]:
        now = time.time()
        cur = await self.conn.execute(
            """
            INSERT INTO frvp_ranges (name, feed, start_ts, end_ts, extend_right, value_area_pct, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (name, feed, start_ts, end_ts, 1 if extend_right else 0, value_area_pct, now),
        )
        await self.conn.commit()
        return {
            "id": cur.lastrowid,
            "name": name,
            "feed": feed,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "extend_right": extend_right,
            "value_area_pct": value_area_pct,
            "created_at": now,
        }

    async def delete_frvp_range(self, range_id: int) -> bool:
        cur = await self.conn.execute("DELETE FROM frvp_ranges WHERE id = ?", (range_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Baskets & Legs
    # ------------------------------------------------------------------

    async def create_basket(
        self,
        direction: str,
        dry_run: bool,
        leverage: int,
        sl_pct: float,
        tp_sl_multiplier: Optional[float],
        auto_manage_mode: str = "none",
        note: str = "",
        status: str = "OPEN",
    ) -> int:
        now = time.time()
        cur = await self.conn.execute(
            """
            INSERT INTO baskets (
                direction, status, dry_run, leverage, sl_pct, tp_sl_multiplier,
                auto_manage_mode, note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (direction, status, 1 if dry_run else 0, leverage, sl_pct, tp_sl_multiplier, auto_manage_mode, note, now),
        )
        await self.conn.commit()
        return int(cur.lastrowid)

    async def update_basket_auto_manage(self, basket_id: int, auto_manage_mode: str) -> None:
        await self.conn.execute(
            "UPDATE baskets SET auto_manage_mode = ? WHERE id = ?",
            (auto_manage_mode, basket_id),
        )
        await self.conn.commit()

    async def update_basket_totals(
        self, basket_id: int, total_margin: float, total_notional: float
    ) -> None:
        await self.conn.execute(
            "UPDATE baskets SET total_margin_usd = ?, total_notional_usd = ? WHERE id = ?",
            (total_margin, total_notional, basket_id),
        )
        await self.conn.commit()

    async def create_leg(self, leg: dict[str, Any]) -> int:
        payload = dict(leg)
        payload.setdefault("trail_active", 0)
        payload.setdefault("best_price", payload.get("entry_price"))
        cur = await self.conn.execute(
            """
            INSERT INTO basket_legs (
                basket_id, symbol, base, direction, status, entry_mode_used,
                contracts, remaining_contracts, contract_size, entry_price,
                notional_usd, isolated_margin_usd, leverage,
                sl_price, sl_order_id, sl_protected, sl_error,
                tp_price, tp_order_id, be_moved, scaled_out,
                trail_active, best_price, realized_pnl_usd, opened_at
            ) VALUES (
                :basket_id, :symbol, :base, :direction, :status, :entry_mode_used,
                :contracts, :remaining_contracts, :contract_size, :entry_price,
                :notional_usd, :isolated_margin_usd, :leverage,
                :sl_price, :sl_order_id, :sl_protected, :sl_error,
                :tp_price, :tp_order_id, :be_moved, :scaled_out,
                :trail_active, :best_price, :realized_pnl_usd, :opened_at
            )
            """,
            payload,
        )
        await self.conn.commit()
        return int(cur.lastrowid)

    async def update_leg(self, leg_id: int, fields: dict[str, Any]) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = :{k}" for k in fields)
        params = dict(fields)
        params["leg_id"] = leg_id
        await self.conn.execute(
            f"UPDATE basket_legs SET {cols} WHERE id = :leg_id", params
        )
        await self.conn.commit()

    async def get_leg(self, leg_id: int) -> Optional[dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM basket_legs WHERE id = ?", (leg_id,))
        row = await cur.fetchone()
        return dict(row) if row else None

    async def has_other_open_leg(
        self, symbol: str, direction: str, exclude_leg_id: int
    ) -> bool:
        """Return True if another OPEN/UNPROTECTED tracked leg shares (symbol, direction)."""
        cur = await self.conn.execute(
            """
            SELECT 1 FROM basket_legs
            WHERE symbol = ? AND direction = ? AND id != ?
              AND status IN ('OPEN', 'UNPROTECTED') AND remaining_contracts > 0
            LIMIT 1
            """,
            (symbol, direction, exclude_leg_id),
        )
        return (await cur.fetchone()) is not None

    async def has_overlapping_leg(
        self,
        symbol: str,
        direction: str,
        exclude_leg_id: int,
        opened_at: float,
        closed_at: Optional[float] = None,
    ) -> bool:
        """
        Return True if another non-FAILED live leg with the same (symbol, direction)
        had an overlapping lifetime [opened_at, closed_at].
        When True, BloFin merged those legs into one exchange position, so BloFin's
        positions-history openAveragePrice / realizedPnl reflects the MERGED position
        and must NOT overwrite this individual leg's entry_price or realized_pnl_usd.
        """
        end_ts = float(closed_at) if closed_at else time.time()
        cur = await self.conn.execute(
            """
            SELECT 1 FROM basket_legs l
            JOIN baskets b ON b.id = l.basket_id
            WHERE b.dry_run = 0
              AND l.symbol = ? AND l.direction = ? AND l.id != ?
              AND l.status != 'FAILED'
              AND l.contracts > 0
              AND l.opened_at <= ?
              AND (l.closed_at IS NULL OR l.closed_at >= ?)
            LIMIT 1
            """,
            (symbol, direction, exclude_leg_id, end_ts + 5.0, opened_at - 5.0),
        )
        return (await cur.fetchone()) is not None

    async def get_basket(self, basket_id: int) -> Optional[dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM baskets WHERE id = ?", (basket_id,))
        row = await cur.fetchone()
        if not row:
            return None
        b = dict(row)
        cur_legs = await self.conn.execute(
            "SELECT * FROM basket_legs WHERE basket_id = ? ORDER BY id ASC",
            (basket_id,),
        )
        b["legs"] = [dict(r) for r in await cur_legs.fetchall()]
        return b

    async def list_baskets(self, include_closed: bool = True) -> list[dict[str, Any]]:
        if include_closed:
            cur = await self.conn.execute("SELECT * FROM baskets ORDER BY created_at DESC LIMIT 30")
        else:
            cur = await self.conn.execute(
                "SELECT * FROM baskets WHERE status != 'CLOSED' ORDER BY created_at DESC"
            )
        baskets = [dict(r) for r in await cur.fetchall()]
        for b in baskets:
            cur_legs = await self.conn.execute(
                "SELECT * FROM basket_legs WHERE basket_id = ? ORDER BY id ASC",
                (b["id"],),
            )
            b["legs"] = [dict(r) for r in await cur_legs.fetchall()]
        return baskets

    async def refresh_basket_status(self, basket_id: int) -> None:
        cur = await self.conn.execute(
            "SELECT status FROM basket_legs WHERE basket_id = ?", (basket_id,)
        )
        statuses = [r["status"] for r in await cur.fetchall()]
        if not statuses:
            new_status = "CLOSED"
        elif any(s == "OPENING" for s in statuses):
            new_status = "OPENING"
        elif any(s == "CLOSING" for s in statuses):
            new_status = "CLOSING"
        elif all(s in ("CLOSED", "FAILED") for s in statuses):
            new_status = "CLOSED"
        elif any(s == "CLOSED" for s in statuses):
            new_status = "PARTIAL"
        else:
            new_status = "OPEN"

        closed_at = time.time() if new_status == "CLOSED" else None
        await self.conn.execute(
            "UPDATE baskets SET status = ?, closed_at = COALESCE(closed_at, ?) WHERE id = ?",
            (new_status, closed_at, basket_id),
        )
        await self.conn.commit()

    # ------------------------------------------------------------------
    # Alerts & Audit Log
    # ------------------------------------------------------------------

    async def create_alert(
        self,
        severity: str,
        message: str,
        symbol: Optional[str] = None,
        basket_id: Optional[int] = None,
        leg_id: Optional[int] = None,
    ) -> int:
        now = time.time()
        cur = await self.conn.execute(
            """
            INSERT INTO alerts (severity, symbol, basket_id, leg_id, message, acknowledged, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (severity, symbol, basket_id, leg_id, message, now),
        )
        await self.conn.commit()
        return int(cur.lastrowid)

    async def list_alerts(self, only_unacknowledged: bool = True) -> list[dict[str, Any]]:
        if only_unacknowledged:
            cur = await self.conn.execute(
                "SELECT * FROM alerts WHERE acknowledged = 0 ORDER BY created_at DESC LIMIT 50"
            )
        else:
            cur = await self.conn.execute(
                "SELECT * FROM alerts ORDER BY created_at DESC LIMIT 100"
            )
        return [dict(r) for r in await cur.fetchall()]

    async def acknowledge_alert(self, alert_id: int) -> bool:
        cur = await self.conn.execute(
            "UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,)
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def acknowledge_leg_alerts(self, leg_id: int) -> None:
        await self.conn.execute(
            "UPDATE alerts SET acknowledged = 1 WHERE leg_id = ?", (leg_id,)
        )
        await self.conn.commit()

    async def log_audit(
        self,
        event_type: str,
        details: Any,
        symbol: Optional[str] = None,
        basket_id: Optional[int] = None,
    ) -> None:
        detail_str = details if isinstance(details, str) else json.dumps(details, default=str)
        await self.conn.execute(
            """
            INSERT INTO audit_log (event_type, symbol, basket_id, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, symbol, basket_id, detail_str, time.time()),
        )
        await self.conn.commit()

    async def list_audit_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in await cur.fetchall()]

    # ------------------------------------------------------------------
    # Persistent App Settings (JSON key-value)
    # ------------------------------------------------------------------

    async def get_app_setting(
        self, key: str, default: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        cur = await self.conn.execute(
            "SELECT value FROM app_settings WHERE key = ?", (key,)
        )
        row = await cur.fetchone()
        if not row:
            return dict(default) if default is not None else {}
        try:
            parsed = json.loads(row["value"])
            if isinstance(parsed, dict):
                merged = dict(default) if default is not None else {}
                merged.update(parsed)
                return merged
        except Exception:
            pass
        return dict(default) if default is not None else {}

    async def set_app_setting(self, key: str, value: dict[str, Any]) -> None:
        await self.conn.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, json.dumps(value, default=str), time.time()),
        )
        await self.conn.commit()
