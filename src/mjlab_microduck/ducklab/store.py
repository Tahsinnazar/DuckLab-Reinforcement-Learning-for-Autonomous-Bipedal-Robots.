"""SQLite persistence for independent physical metrics."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from mjlab_microduck.ducklab.paths import DB_PATH, DUCKLAB_DATA

_LOCK = threading.Lock()


def connect(path: Path | None = None) -> sqlite3.Connection:
    db = Path(path) if path is not None else DB_PATH
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db(path: Path | None = None) -> None:
    DUCKLAB_DATA.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        conn = connect(path)
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    wall_time REAL NOT NULL,
                    iteration INTEGER,
                    transitions INTEGER,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_samples_run_time
                    ON samples(run_id, wall_time);
                CREATE TABLE IF NOT EXISTS live (
                    run_id TEXT PRIMARY KEY,
                    wall_time REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def insert_sample(run_id: str, payload: dict[str, Any], path: Path | None = None) -> None:
    init_db(path)
    with _LOCK:
        conn = connect(path)
        try:
            conn.execute(
                "INSERT INTO samples(run_id, wall_time, iteration, transitions, payload) VALUES (?,?,?,?,?)",
                (
                    run_id,
                    float(payload.get("wall_time", time.time())),
                    payload.get("iteration"),
                    payload.get("transitions"),
                    json.dumps(payload),
                ),
            )
            conn.execute(
                "INSERT INTO live(run_id, wall_time, payload) VALUES (?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET wall_time=excluded.wall_time, payload=excluded.payload",
                (run_id, float(payload.get("wall_time", time.time())), json.dumps(payload)),
            )
            conn.commit()
        finally:
            conn.close()


def latest_live(path: Path | None = None) -> dict[str, Any] | None:
    init_db(path)
    conn = connect(path)
    try:
        row = conn.execute("SELECT payload, wall_time FROM live ORDER BY wall_time DESC LIMIT 1").fetchone()
        if row is None:
            return None
        data = json.loads(row["payload"])
        data["_stored_wall_time"] = row["wall_time"]
        return data
    finally:
        conn.close()


def samples_for(run_id: str, limit: int = 5000, path: Path | None = None) -> list[dict[str, Any]]:
    init_db(path)
    conn = connect(path)
    try:
        rows = conn.execute(
            "SELECT payload FROM samples WHERE run_id=? ORDER BY wall_time ASC LIMIT ?",
            (run_id, int(limit)),
        ).fetchall()
        return [json.loads(r["payload"]) for r in rows]
    finally:
        conn.close()
