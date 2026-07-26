"""
Unit tests for the project.

Run:  pytest tests/ -v
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_config_imports():
    """Verify that config module loads without errors."""
    import config
    assert config.DATABASE_PATH.name == "vehicle_events.db"
    assert config.DETECTION.confidence_threshold > 0


def test_database_manager():
    """Test basic DB operations with an in-memory database."""
    import tempfile, os
    from database_manager.db_manager import DatabaseManager

    tmp = Path(tempfile.mktemp(suffix=".db"))
    try:
        db = DatabaseManager(tmp)
        eid = db.insert_event(
            vehicle_id=1, vehicle_type="car",
            confidence=0.92, direction="IN",
        )
        assert eid == 1

        event = db.get_event_by_id(eid)
        assert event is not None
        assert event["vehicle_type"] == "car"
        assert event["direction"] == "IN"

        counts = db.get_vehicle_type_counts()
        assert counts.get("car", 0) == 1

        total = db.get_total_count()
        assert total == 1

        deleted = db.delete_event(eid)
        assert deleted is True
    finally:
        tmp.unlink(missing_ok=True)


def test_utils_helpers():
    """Test utility helper functions."""
    from utils.helpers import (
        format_confidence,
        class_id_to_label,
        is_vehicle,
        current_timestamp,
    )
    assert format_confidence(0.85) == "85.0%"
    assert class_id_to_label(2) == "car"
    assert class_id_to_label(5) == "bus"
    assert class_id_to_label(99) == "unknown"
    assert is_vehicle(3) is True
    assert is_vehicle(0) is False
    ts = current_timestamp()
    assert len(ts) == 19  # "YYYY-MM-DD HH:MM:SS"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
