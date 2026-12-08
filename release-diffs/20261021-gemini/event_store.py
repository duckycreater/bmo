"""Durable local SQLite event store and score ledger."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional


class EventStore:
    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def save(self, event: dict) -> bool:
        """Insert an event by event_key. Returns False for a duplicate key."""
        fields = (
            "event_key", "occurred_at", "student_name", "class_name",
            "waste_name", "waste_category", "actual_side", "expected_side",
            "is_correct", "score_delta", "confidence", "source", "device_id",
            "image_url", "metadata_json",
        )
        values = [event.get(name) for name in fields]
        values[8] = None if event.get("is_correct") is None else int(bool(event["is_correct"]))
        values[14] = json.dumps(event.get("metadata") or {}, ensure_ascii=False)
        placeholders = ",".join("?" for _ in fields)
        with self._lock:
            try:
                self._conn.execute(
                    f"INSERT INTO events ({','.join(fields)}) VALUES ({placeholders})",
                    values,
                )
                self._conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def total_score(self, student_name: str, class_name: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(score_delta), 0) AS total FROM events "
                "WHERE student_name=? AND class_name=?",
                (student_name, class_name),
            ).fetchone()
        return int(row["total"] if row else 0)

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events ORDER BY occurred_at DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [dict(row) for row in rows]

    def save_evidence_session(self, session: dict) -> None:
        """Upsert one local-only computational-vision evidence manifest."""
        fields = (
            "session_id", "started_at", "completed_at", "status", "side",
            "quality", "confidence", "reason", "evidence_path", "protected",
            "event_key", "manifest_json",
        )
        values = [session.get(name) for name in fields]
        values[9] = int(bool(session.get("protected", False)))
        values[11] = json.dumps(session.get("manifest") or {}, ensure_ascii=False)
        placeholders = ",".join("?" for _ in fields)
        updates = ",".join(
            f"{field}=excluded.{field}" for field in fields if field != "session_id"
        )
        with self._lock:
            self._conn.execute(
                f"INSERT INTO evidence_sessions ({','.join(fields)}) VALUES ({placeholders}) "
                f"ON CONFLICT(session_id) DO UPDATE SET {updates}", values,
            )
            self._conn.commit()

    def protect_evidence(self, session_id: str, protected: bool = True) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT evidence_path, manifest_json FROM evidence_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
            manifest = json.loads(row["manifest_json"] or "{}") if row else {}
            manifest["protected"] = bool(protected)
            self._conn.execute(
                "UPDATE evidence_sessions SET protected=?, manifest_json=? WHERE session_id=?",
                (int(protected), json.dumps(manifest, ensure_ascii=False), session_id),
            )
            self._conn.commit()
        if row and row["evidence_path"]:
            try:
                manifest_path = Path(row["evidence_path"]) / "manifest.json"
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                payload["protected"] = bool(protected)
                manifest_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception:
                # Database remains authoritative; a missing evidence directory
                # should not make the application fail.
                pass

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_key TEXT PRIMARY KEY,
    occurred_at TEXT NOT NULL,
    student_name TEXT NOT NULL,
    class_name TEXT NOT NULL,
    waste_name TEXT NOT NULL,
    waste_category TEXT NOT NULL,
    actual_side TEXT NOT NULL,
    expected_side TEXT,
    is_correct INTEGER,
    score_delta INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL,
    source TEXT NOT NULL,
    device_id TEXT NOT NULL,
    image_url TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_student_idx
ON events (class_name, student_name, occurred_at DESC);
CREATE TABLE IF NOT EXISTS evidence_sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    status TEXT NOT NULL,
    side TEXT,
    quality REAL NOT NULL DEFAULT 0,
    confidence REAL NOT NULL DEFAULT 0,
    reason TEXT NOT NULL,
    evidence_path TEXT NOT NULL,
    protected INTEGER NOT NULL DEFAULT 0,
    event_key TEXT,
    manifest_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS evidence_sessions_time_idx
ON evidence_sessions (completed_at DESC);
"""
