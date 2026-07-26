"""
Database Manager — SQLite CRUD for vehicle_events table.

Handles creation, insertion, querying, and exporting of event records.
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

import pandas as pd

import config
from utils.helpers import logger, ensure_directory


class DatabaseManager:
    """Manages all SQLite operations for the vehicle_events table."""

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize the database manager.

        Args:
            db_path: Path to the SQLite database file.
                     Defaults to config.DATABASE_PATH.
        """
        self.db_path = db_path or config.DATABASE_PATH
        ensure_directory(self.db_path.parent)
        self._create_table()
        logger.info("DatabaseManager initialized — db={}", self.db_path)

    # --------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------

    def _get_connection(self) -> sqlite3.Connection:
        """Return a new database connection with row_factory set."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _create_table(self) -> None:
        """Create the vehicle_events table if it does not exist."""
        ddl = """
        CREATE TABLE IF NOT EXISTS vehicle_events (
            event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id  INTEGER NOT NULL,
            vehicle_type TEXT    NOT NULL,
            confidence  REAL    NOT NULL,
            direction   TEXT    NOT NULL,
            timestamp   TEXT    NOT NULL,
            image_path  TEXT,
            video_path  TEXT
        );
        """
        with self._get_connection() as conn:
            conn.execute(ddl)
            conn.commit()
        logger.debug("Table vehicle_events ready.")

    # --------------------------------------------------------
    # CREATE
    # --------------------------------------------------------

    def insert_event(
        self,
        vehicle_id: int,
        vehicle_type: str,
        confidence: float,
        direction: str,
        image_path: Optional[str] = None,
        video_path: Optional[str] = None,
    ) -> int:
        """
        Insert a new vehicle crossing event.

        Returns:
            The auto-generated event_id.
        """
        sql = """
        INSERT INTO vehicle_events
            (vehicle_id, vehicle_type, confidence, direction, timestamp, image_path, video_path)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with self._get_connection() as conn:
            cursor = conn.execute(sql, (
                vehicle_id, vehicle_type, confidence,
                direction, timestamp, image_path, video_path,
            ))
            conn.commit()
            event_id = cursor.lastrowid
        logger.info(
            "Inserted event {} — vehicle_id={} type={} dir={}",
            event_id, vehicle_id, vehicle_type, direction,
        )
        return event_id

    # --------------------------------------------------------
    # READ
    # --------------------------------------------------------

    def get_all_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return the most recent events ordered by timestamp desc."""
        sql = "SELECT * FROM vehicle_events ORDER BY event_id DESC LIMIT ?;"
        with self._get_connection() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        return [dict(row) for row in rows]

    def get_event_by_id(self, event_id: int) -> Optional[Dict[str, Any]]:
        """Return a single event dict or None."""
        sql = "SELECT * FROM vehicle_events WHERE event_id = ?;"
        with self._get_connection() as conn:
            row = conn.execute(sql, (event_id,)).fetchone()
        return dict(row) if row else None

    def get_events_by_date(self, date_str: str) -> List[Dict[str, Any]]:
        """
        Return events for a specific date.

        Args:
            date_str: Date in 'YYYY-MM-DD' format.
        """
        sql = """
        SELECT * FROM vehicle_events
        WHERE timestamp LIKE ?
        ORDER BY event_id DESC;
        """
        with self._get_connection() as conn:
            rows = conn.execute(sql, (f"{date_str}%",)).fetchall()
        return [dict(row) for row in rows]

    def get_vehicle_type_counts(self) -> Dict[str, int]:
        """Return a dict of {vehicle_type: count} for all events."""
        sql = """
        SELECT vehicle_type, COUNT(*) as cnt
        FROM vehicle_events
        GROUP BY vehicle_type;
        """
        with self._get_connection() as conn:
            rows = conn.execute(sql).fetchall()
        return {row["vehicle_type"]: row["cnt"] for row in rows}

    def get_direction_counts(self) -> Dict[str, int]:
        """Return a dict of {direction: count}."""
        sql = """
        SELECT direction, COUNT(*) as cnt
        FROM vehicle_events
        GROUP BY direction;
        """
        with self._get_connection() as conn:
            rows = conn.execute(sql).fetchall()
        return {row["direction"]: row["cnt"] for row in rows}

    def get_daily_summary(self, days: int = 7) -> List[Dict[str, Any]]:
        """
        Return per-day event counts for the last N days.

        Returns:
            List of dicts with 'date', 'total', 'IN', 'OUT' keys.
        """
        sql = """
        SELECT
            DATE(timestamp) as date,
            COUNT(*) as total,
            SUM(CASE WHEN direction = 'IN' THEN 1 ELSE 0 END) as "IN",
            SUM(CASE WHEN direction = 'OUT' THEN 1 ELSE 0 END) as "OUT"
        FROM vehicle_events
        WHERE timestamp >= ?
        GROUP BY DATE(timestamp)
        ORDER BY date;
        """
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        with self._get_connection() as conn:
            rows = conn.execute(sql, (cutoff,)).fetchall()
        return [dict(row) for row in rows]

    def get_total_count(self) -> int:
        """Return the total number of events."""
        sql = "SELECT COUNT(*) as cnt FROM vehicle_events;"
        with self._get_connection() as conn:
            row = conn.execute(sql).fetchone()
        return row["cnt"] if row else 0

    # --------------------------------------------------------
    # UPDATE
    # --------------------------------------------------------

    def update_event_paths(
        self,
        event_id: int,
        image_path: Optional[str] = None,
        video_path: Optional[str] = None,
    ) -> None:
        """Update image/video paths for an existing event."""
        fields, values = [], []
        if image_path is not None:
            fields.append("image_path = ?")
            values.append(image_path)
        if video_path is not None:
            fields.append("video_path = ?")
            values.append(video_path)
        if not fields:
            return
        values.append(event_id)
        sql = f"UPDATE vehicle_events SET {', '.join(fields)} WHERE event_id = ?;"
        with self._get_connection() as conn:
            conn.execute(sql, values)
            conn.commit()
        logger.debug("Updated event {} paths.", event_id)

    # --------------------------------------------------------
    # DELETE
    # --------------------------------------------------------

    def delete_event(self, event_id: int) -> bool:
        """Delete an event by ID. Returns True if a row was deleted."""
        sql = "DELETE FROM vehicle_events WHERE event_id = ?;"
        with self._get_connection() as conn:
            cursor = conn.execute(sql, (event_id,))
            conn.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.info("Deleted event {}", event_id)
        return deleted

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    def to_dataframe(self, limit: Optional[int] = None) -> pd.DataFrame:
        """Return all events as a Pandas DataFrame."""
        sql = "SELECT * FROM vehicle_events ORDER BY event_id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        sql += ";"
        with self._get_connection() as conn:
            df = pd.read_sql_query(sql, conn)
        return df

    def export_csv(self, output_path: Path) -> Path:
        """Export all events to a CSV file."""
        df = self.to_dataframe()
        df.to_csv(output_path, index=False)
        logger.info("Exported CSV → {}", output_path)
        return output_path

    def export_excel(self, output_path: Path) -> Path:
        """Export all events to an Excel file."""
        df = self.to_dataframe()
        df.to_excel(output_path, index=False, engine="openpyxl")
        logger.info("Exported Excel → {}", output_path)
        return output_path

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    def clear_all_events(self) -> int:
        """Delete all events. Returns the number of rows deleted."""
        sql = "SELECT COUNT(*) as cnt FROM vehicle_events;"
        with self._get_connection() as conn:
            count = conn.execute(sql).fetchone()["cnt"]
        sql = "DELETE FROM vehicle_events;"
        with self._get_connection() as conn:
            conn.execute(sql)
            conn.commit()
        logger.warning("Cleared ALL events ({} rows).", count)
        return count


# ============================================================
# Convenience singleton
# ============================================================

_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Return (and lazily create) the global DatabaseManager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager
