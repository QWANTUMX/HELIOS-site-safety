import sqlite3
import time

DB_PATH = "safety_logs.db"

def init_db():
    """Creates the incidents table if it doesn't already exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                zone_mode TEXT NOT NULL,
                violation_type TEXT NOT NULL,
                snapshot_path TEXT NOT NULL,
                synced INTEGER DEFAULT 0
            )
        """)
        conn.commit()

def log_incident(track_id: int, zone_mode: str, violation_type: str, snapshot_path: str):
    """Inserts a confirmed safety violation record into local SQLite storage."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO incidents (timestamp, track_id, zone_mode, violation_type, snapshot_path)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ts, track_id, zone_mode, violation_type, snapshot_path),
        )
        conn.commit()
    print(f"[DB LOGGED] {ts} | ID {track_id} | {violation_type} -> {snapshot_path}")