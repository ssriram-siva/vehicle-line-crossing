"""
Vehicle Tracker — ByteTrack multi-object tracking wrapper.

Takes per-frame detections and assigns persistent track IDs.
"""

from typing import List, Dict, Any, Optional

import numpy as np

import config
from utils.helpers import logger, timer


class VehicleTracker:
    """
    Wraps ByteTrack (via supervision library) for vehicle tracking.

    Usage:
        tracker = VehicleTracker()
        tracked = tracker.update(detections, frame)
    """

    def __init__(self, tracker_config: Optional[Dict[str, Any]] = None):
        """
        Initialize the ByteTrack tracker.

        Args:
            tracker_config: Optional override for ByteTrack parameters.
        """
        self.cfg = tracker_config or {}
        self.tracker = None
        self._init_tracker()

    def _init_tracker(self) -> None:
        """Create the ByteTrack tracker instance."""
        try:
            from supervision.tracker.byte_tracker.core import ByteTrack

            self.tracker = ByteTrack(
                track_activation_threshold=self.cfg.get(
                    "track_thresh", config.TRACKER.track_thresh
                ),
                lost_track_buffer=self.cfg.get(
                    "track_buffer", config.TRACKER.track_buffer
                ),
                minimum_matching_threshold=self.cfg.get(
                    "match_thresh", config.TRACKER.match_thresh
                ),
                frame_rate=self.cfg.get(
                    "frame_rate", config.TRACKER.frame_rate
                ),
            )
            logger.info(
                "ByteTrack initialized — track_activation_threshold={} lost_buffer={}",
                self.cfg.get("track_thresh", config.TRACKER.track_thresh),
                self.cfg.get("track_buffer", config.TRACKER.track_buffer),
            )
        except ImportError:
            logger.warning(
                "supervision ByteTrack not available — "
                "falling back to naive tracking."
            )
            self.tracker = None

    @timer
    def update(
        self,
        detections: List[Dict[str, Any]],
        frame: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Update tracker with new detections and return tracked objects.

        Args:
            detections: List of detection dicts from VehicleDetector.
            frame:      Current frame (needed by some tracker implementations).

        Returns:
            List of tracked object dicts:
                {
                    "track_id":    int,
                    "bbox":        [x1, y1, x2, y2],
                    "confidence":  float,
                    "class_id":    int,
                    "class_name":  str,
                }
        """
        if not detections:
            return []

        if self.tracker is not None:
            return self._update_with_supervision(detections, frame)
        else:
            return self._update_naive(detections)

    def _update_with_supervision(
        self,
        detections: List[Dict[str, Any]],
        frame: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """Update using the supervision ByteTrack library."""
        try:
            from supervision import Detections

            # Convert to supervision Detections
            bboxes = np.array([d["bbox"] for d in detections], dtype=np.float32)
            confs = np.array([d["confidence"] for d in detections], dtype=np.float32)
            cls_ids = np.array([d["class_id"] for d in detections], dtype=int)

            det = Detections(
                xyxy=bboxes,
                confidence=confs,
                class_id=cls_ids,
            )

            # Update tracker
            tracked = self.tracker.update_with_detections(det)

            # Convert back to our dict format
            results: List[Dict[str, Any]] = []
            for i in range(len(tracked)):
                if tracked.tracker_id is None:
                    continue
                track_id = int(tracked.tracker_id[i])
                if track_id is None:
                    continue

                results.append({
                    "track_id": track_id,
                    "bbox": tracked.xyxy[i].tolist(),
                    "confidence": float(tracked.confidence[i]) if tracked.confidence is not None else 0.0,
                    "class_id": int(tracked.class_id[i]) if tracked.class_id is not None else -1,
                    "class_name": config.DETECTION.class_names.get(
                        int(tracked.class_id[i]) if tracked.class_id is not None else -1,
                        "unknown"
                    ),
                })

            logger.debug("Tracked {} objects.", len(results))
            return results

        except Exception as e:
            logger.warning("ByteTrack update failed, using naive: {}", e)
            return self._update_naive(detections)

    def _update_naive(
        self,
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Fallback naive tracker — assigns sequential IDs.
        No real association; just for development/testing.
        """
        results: List[Dict[str, Any]] = []
        for i, det in enumerate(detections):
            results.append({
                "track_id": i + 1,
                "bbox": det["bbox"],
                "confidence": det["confidence"],
                "class_id": det["class_id"],
                "class_name": det["class_name"],
            })
        return results

    def reset(self) -> None:
        """Reset the tracker state (e.g., on video loop)."""
        if self.tracker is not None and hasattr(self.tracker, "reset"):
            self.tracker.reset()
        logger.info("Tracker reset.")
