"""
Utility helper functions shared across all modules.
Includes logging setup, path helpers, timestamp formatting, etc.
"""

import sys
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

from loguru import logger

import config


# ============================================================
# Logging Setup
# ============================================================

def setup_logging() -> None:
    """
    Configure loguru logger with file rotation and console output.
    Called once at application startup.
    """
    # Remove default loguru handler
    logger.remove()

    # Console handler — INFO and above
    logger.add(
        sys.stdout,
        level=config.LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler — DEBUG and above, with rotation
    log_file = config.LOG_DIR / "app_{time:YYYY-MM-DD}.log"
    logger.add(
        str(log_file),
        level="DEBUG",
        rotation=config.LOG_ROTATION,
        retention=config.LOG_RETENTION,
        encoding="utf-8",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
    )

    logger.info("Logging initialized — level={}", config.LOG_LEVEL)


# ============================================================
# Path Helpers
# ============================================================

def ensure_directory(path: Path) -> Path:
    """Create directory if it does not exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_screenshot_path(event_id: int) -> Path:
    """Return the full path for a new screenshot file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"event_{event_id}_{timestamp}.{config.RECORDING.screenshot_format}"
    return ensure_directory(config.PATHS["screenshots"]) / filename


def get_recording_path(event_id: int) -> Path:
    """Return the full path for a new video-clip file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"event_{event_id}_{timestamp}.{config.RECORDING.codec.replace('mp4v', 'mp4')}"
    return ensure_directory(config.PATHS["recordings"]) / filename


# ============================================================
# Timestamp / Formatting
# ============================================================

def current_timestamp() -> str:
    """Return a human-readable timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def current_timestamp_ms() -> str:
    """Return a timestamp string with milliseconds."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def format_confidence(confidence: float) -> str:
    """Format a confidence score as a percentage string."""
    return f"{confidence * 100:.1f}%"


# ============================================================
# Timing Decorator
# ============================================================

def timer(func):
    """Decorator that logs the execution time of a function."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug("{} executed in {:.3f}s", func.__name__, elapsed)
        return result
    return wrapper


# ============================================================
# Frame Helpers
# ============================================================

def get_frame_dimensions(frame) -> tuple:
    """Return (height, width, channels) of a NumPy frame."""
    if frame is None:
        return (0, 0, 0)
    return frame.shape


def resize_frame(frame, width: Optional[int] = None, height: Optional[int] = None):
    """
    Resize a frame maintaining aspect ratio.
    Specify either width or height (not both) to auto-calculate the other.
    """
    import cv2
    h, w = frame.shape[:2]
    if width and not height:
        ratio = width / w
        height = int(h * ratio)
    elif height and not width:
        ratio = height / h
        width = int(w * ratio)
    elif width and height:
        pass  # use both as-is
    else:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


# ============================================================
# Vehicle Class Helpers
# ============================================================

VEHICLE_LABELS = config.DETECTION.class_names


def class_id_to_label(class_id: int) -> str:
    """Convert a COCO class ID to a human-readable vehicle label."""
    return VEHICLE_LABELS.get(class_id, "unknown")


def is_vehicle(class_id: int) -> bool:
    """Return True if the class_id corresponds to a vehicle."""
    return class_id in VEHICLE_LABELS
