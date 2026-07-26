"""
Event Recorder — saves screenshots and video clips when crossings occur.

Maintains a circular buffer of recent frames for clip extraction.
"""

import time
from pathlib import Path
from typing import Optional, Deque
from collections import deque
from datetime import datetime

import cv2
import numpy as np

import config
from utils.helpers import (
    logger,
    timer,
    ensure_directory,
    get_screenshot_path,
    get_recording_path,
)


class EventRecorder:
    """
    Records screenshots and video clips on line-crossing events.

    Maintains a ring buffer of recent frames so that when an event
    fires we can save a clip spanning a few seconds before and after.

    Usage:
        recorder = EventRecorder()
        # In the processing loop:
        recorder.push_frame(frame)
        # On crossing event:
        img_path = recorder.save_screenshot(frame, event_id)
        vid_path = recorder.save_clip(event_id)
    """

    def __init__(
        self,
        buffer_size: Optional[int] = None,
        fps: Optional[int] = None,
    ):
        """
        Initialize the recorder.

        Args:
            buffer_size: Number of frames to keep in the ring buffer.
                         Defaults to clip_duration * fps.
            fps:         Frames per second of the source video.
        """
        self.fps = fps or config.RECORDING.fps
        clip_frames = int(config.RECORDING.clip_duration_sec * self.fps)
        self.buffer_size = buffer_size or clip_frames
        self.codec = config.RECORDING.codec

        # Circular buffer: stores (timestamp, frame) tuples
        self._frame_buffer: Deque[tuple] = deque(maxlen=self.buffer_size)

        # Output directories
        self.screenshot_dir = ensure_directory(config.PATHS["screenshots"])
        self.recording_dir = ensure_directory(config.PATHS["recordings"])

        logger.info(
            "EventRecorder initialized — buffer={} frames, fps={}, codec={}",
            self.buffer_size,
            self.fps,
            self.codec,
        )

    def push_frame(self, frame: np.ndarray) -> None:
        """
        Add a frame to the circular buffer.

        Args:
            frame: BGR image as NumPy array.
        """
        timestamp = time.time()
        self._frame_buffer.append((timestamp, frame))

    @timer
    def save_screenshot(
        self,
        frame: np.ndarray,
        event_id: int,
    ) -> Optional[Path]:
        """
        Save a screenshot of the current frame.

        Args:
            frame:    BGR image to save.
            event_id: The event ID (used in filename).

        Returns:
            Path to the saved screenshot, or None on failure.
        """
        try:
            filepath = get_screenshot_path(event_id)
            cv2.imwrite(str(filepath), frame)
            logger.info("Screenshot saved → {}", filepath)
            return filepath
        except Exception as e:
            logger.exception("Failed to save screenshot: {}", e)
            return None

    @timer
    def save_clip(
        self,
        event_id: int,
    ) -> Optional[Path]:
        """
        Save a video clip from the frame buffer.

        Args:
            event_id: The event ID (used in filename).

        Returns:
            Path to the saved video file, or None on failure.
        """
        if not self._frame_buffer:
            logger.warning("Frame buffer empty — cannot save clip for event {}", event_id)
            return None

        try:
            filepath = get_recording_path(event_id)
            frames = list(self._frame_buffer)

            if not frames:
                return None

            # Get frame dimensions from the first frame
            h, w = frames[0][1].shape[:2]

            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            writer = cv2.VideoWriter(str(filepath), fourcc, self.fps, (w, h))

            if not writer.isOpened():
                logger.error("VideoWriter failed to open: {}", filepath)
                return None

            for _, f in frames:
                # Ensure frame matches expected dimensions
                if f.shape[:2] != (h, w):
                    f = cv2.resize(f, (w, h))
                writer.write(f)

            writer.release()
            logger.info(
                "Video clip saved → {} ({} frames, {:.1f}s)",
                filepath,
                len(frames),
                len(frames) / self.fps,
            )
            return filepath

        except Exception as e:
            logger.exception("Failed to save video clip: {}", e)
            return None

    def get_buffer_size(self) -> int:
        """Return the current number of frames in the buffer."""
        return len(self._frame_buffer)

    def clear_buffer(self) -> None:
        """Empty the frame buffer."""
        self._frame_buffer.clear()
        logger.debug("Frame buffer cleared.")

    def set_fps(self, fps: int) -> None:
        """Update the FPS value and recalculate buffer size."""
        self.fps = fps
        new_size = int(config.RECORDING.clip_duration_sec * fps)
        self._frame_buffer = deque(self._frame_buffer, maxlen=new_size)
        self.buffer_size = new_size
        logger.info("FPS updated → {} (buffer_size={})", fps, new_size)
