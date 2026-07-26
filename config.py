"""
Configuration file for Smart Vehicle Line Crossing Detection System.
All project-wide settings, paths, and tunable parameters live here.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


# ============================================================
# Base Paths
# ============================================================

BASE_DIR: Path = Path(__file__).resolve().parent

PATHS = {
    "models":       BASE_DIR / "models",
    "videos":       BASE_DIR / "videos",
    "recordings":   BASE_DIR / "recordings",
    "screenshots":  BASE_DIR / "screenshots",
    "database":     BASE_DIR / "database",
    "logs":         BASE_DIR / "logs",
    "static":       BASE_DIR / "static",
    "templates":    BASE_DIR / "templates",
    "dashboard":    BASE_DIR / "dashboard",
}

# Ensure all directories exist at import time
for _path in PATHS.values():
    _path.mkdir(parents=True, exist_ok=True)


# ============================================================
# Database
# ============================================================

DATABASE_PATH: Path = BASE_DIR / "database" / "vehicle_events.db"


# ============================================================
# Logging
# ============================================================

LOG_DIR: Path = BASE_DIR / "logs"
LOG_LEVEL: str = "INFO"
LOG_ROTATION: str = "10 MB"
LOG_RETENTION: str = "30 days"


# ============================================================
# Detection Settings
# ============================================================

@dataclass
class DetectionConfig:
    """YOLOv8 detection hyper-parameters."""

    model_name: str = "yolov8n.pt"          # nano model for speed
    confidence_threshold: float = 0.45
    iou_threshold: float = 0.5
    device: str = "cpu"                       # "cpu", "cuda", "0"
    image_size: int = 640

    # COCO class IDs we care about
    # car=2, motorcycle=3, bus=5, truck=7
    vehicle_class_ids: List[int] = field(
        default_factory=lambda: [2, 3, 5, 7]
    )

    # Human-readable mapping
    class_names: dict = field(
        default_factory=lambda: {
            2: "car",
            3: "bike",
            5: "bus",
            7: "truck",
        }
    )


DETECTION = DetectionConfig()


# ============================================================
# Tracker Settings (ByteTrack)
# ============================================================

@dataclass
class TrackerConfig:
    """ByteTrack tracker parameters."""

    track_thresh: float = 0.45
    track_buffer: int = 60          # frames to keep lost track
    match_thresh: float = 0.8
    frame_rate: int = 30


TRACKER = TrackerConfig()


# ============================================================
# Virtual Line Settings
# ============================================================

@dataclass
class LineConfig:
    """Configurable virtual counting line."""

    # Two endpoints (x1, y1) -> (x2, y2) in frame coordinates.
    # These are defaults; overridden at runtime via settings or UI.
    start_point: Tuple[int, int] = (0, 360)
    end_point: Tuple[int, int] = (1280, 360)
    color: Tuple[int, int, int] = (0, 255, 0)   # BGR green
    thickness: int = 3


LINE = LineConfig()


# ============================================================
# Recording Settings
# ============================================================

@dataclass
class RecordingConfig:
    """Parameters for event recording (screenshots & clips)."""

    clip_duration_sec: float = 5.0
    fps: int = 30
    codec: str = "mp4v"
    screenshot_format: str = "png"
    max_recordings: int = 1000       # auto-cleanup threshold


RECORDING = RecordingConfig()


# ============================================================
# Video Source Settings
# ============================================================

@dataclass
class VideoSourceConfig:
    """Supported input sources."""

    default_source: str = "0"        # webcam index, file path, or RTSP URL
    rtsp_transport: str = "tcp"
    reconnect_attempts: int = 5
    reconnect_delay_sec: float = 2.0


VIDEO_SOURCE = VideoSourceConfig()


# ============================================================
# Flask / API Settings
# ============================================================

@dataclass
class ServerConfig:
    """Flask REST API configuration."""

    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    secret_key: str = os.getenv("FLASK_SECRET_KEY", "change-me-in-production")


SERVER = ServerConfig()


# ============================================================
# Streamlit Dashboard Settings
# ============================================================

@dataclass
class DashboardConfig:
    """Streamlit dashboard configuration."""

    page_title: str = "Vehicle Line Crossing Dashboard"
    page_icon: str = "🚗"
    layout: str = "wide"
    refresh_interval_ms: int = 1000


DASHBOARD = DashboardConfig()


# ============================================================
# Utility: pretty-print current config
# ============================================================

def print_config() -> None:
    """Print the active configuration to stdout."""
    print("=" * 60)
    print("  Smart Vehicle Line Crossing — Active Configuration")
    print("=" * 60)
    print(f"  Base Directory   : {BASE_DIR}")
    print(f"  Database         : {DATABASE_PATH}")
    print(f"  Model            : {DETECTION.model_name}")
    print(f"  Confidence       : {DETECTION.confidence_threshold}")
    print(f"  Device           : {DETECTION.device}")
    print(f"  Line             : {LINE.start_point} -> {LINE.end_point}")
    print(f"  Clip Duration    : {RECORDING.clip_duration_sec}s")
    print(f"  Server           : {SERVER.host}:{SERVER.port}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
