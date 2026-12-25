from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Optional


class MockOrdersDB:
    """Mock Tomato food-delivery orders DB + deterministic refund policy rules."""

    AUTO_REFUND_LIMIT_INR = 500.0
    AUTO_REFUND_WINDOW_HOURS = 24.0

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_and_seed()

    def _init_and_seed(self) -> None:
        now = time.time()
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    restaurant TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    amount_inr REAL NOT NULL,
                    status TEXT NOT NULL,
                    delivered_at REAL NOT NULL,
                    refunded_amount_inr REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS escalations (
                    ticket_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            seed_orders = [
                ("ORD-1001", "Aarav", "Pune Spice Kitchen", json.dumps(["Paneer Tikka", "Garlic Naan"]), 340.0, "DELIVERED", now - 2 * 3600),
                ("ORD-1002", "Meera", "Royal Biryani House", json.dumps(["Family Biryani Bucket", "Kebabs"]), 1180.0, "DELIVERED", now - 3 * 3600),
                ("ORD-1003", "Kabir", "Cafe Goodluck", json.dumps(["Bun Maska", "Irani Chai"]), 190.0, "DELIVERED", now - 72 * 3600),
            ]
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO orders (order_id, customer_name, restaurant, items_json, amount_inr, status, delivered_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                seed_orders,
            )
            self._conn.commit()

    def lookup_order(self, order_id: str) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.upper(),)).fetchone()
        if not row:
            return {"found": False, "order_id": order_id}
        hours_since = round((time.time() - float(row["delivered_at"])) / 3600.0, 2)
        return {
            "found": True,
            "order_id": row["order_id"],
            "customer_name": row["customer_name"],
            "restaurant": row["restaurant"],
            "items": json.loads(row["items_json"]),
            "amount_inr": float(row["amount_inr"]),
            "status": row["status"],
            "hours_since_delivery": hours_since,
            "refunded_amount_inr": float(row["refunded_amount_inr"]),
        }

    def check_refund_policy(self, order_id: str, reason: str) -> Dict[str, Any]:
        order = self.lookup_order(order_id)
        if not order.get("found"):
            return {"eligible": False, "reason": reason, "explanation": "Order not found"}
        if order["status"] == "REFUNDED":
            return {"eligible": False, "reason": reason, "explanation": "Order already refunded"}
        if order["hours_since_delivery"] > self.AUTO_REFUND_WINDOW_HOURS:
            return {
                "eligible": False,
                "reason": reason,
                "explanation": f"Delivered {order['hours_since_delivery']}h ago (>24h auto-refund window). Escalate.",
            }
        if order["amount_inr"] > self.AUTO_REFUND_LIMIT_INR:
            return {
                "eligible": False,
                "reason": reason,
                "explanation": f"Amount ₹{order['amount_inr']} exceeds ₹{self.AUTO_REFUND_LIMIT_INR} auto-refund cap. Escalate.",
            }
        return {
            "eligible": True,
            "reason": reason,
            "refund_amount_inr": order["amount_inr"],
            "explanation": "Eligible for instant auto-refund under Tomato 24h / ₹500 policy.",
        }

    def process_refund(self, order_id: str, amount_inr: float, reason: str) -> Dict[str, Any]:
        oid = order_id.upper()
        with self._lock:
            row = self._conn.execute("SELECT status, amount_inr FROM orders WHERE order_id = ?", (oid,)).fetchone()
            if not row:
                return {"success": False, "error": "Order not found"}
            if row["status"] == "REFUNDED":
                return {"success": True, "idempotent": True, "order_id": oid, "status": "REFUNDED"}
            capped = min(float(amount_inr), float(row["amount_inr"]))
            self._conn.execute(
                "UPDATE orders SET status = 'REFUNDED', refunded_amount_inr = ? WHERE order_id = ?",
                (capped, oid),
            )
            self._conn.commit()
        return {
            "success": True,
            "order_id": oid,
            "refunded_amount_inr": capped,
            "reason": reason,
            "status": "REFUNDED",
        }

    def escalate_ticket(self, order_id: str, summary: str) -> Dict[str, Any]:
        tid = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        with self._lock:
            self._conn.execute(
                "INSERT INTO escalations (ticket_id, order_id, summary, created_at) VALUES (?, ?, ?, ?)",
                (tid, order_id.upper(), summary, time.time()),
            )
            self._conn.commit()
        return {"escalated": True, "ticket_id": tid, "order_id": order_id.upper(), "summary": summary}
