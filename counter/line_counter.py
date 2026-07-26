"""
Line Counter — virtual line crossing detection and direction classification.

Determines whether a tracked vehicle crosses a configurable line and
classifies the direction as IN (top→bottom) or OUT (bottom→top).
"""

from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np

import config
from utils.helpers import logger, timer


class LineCounter:
    """
    Counts vehicles crossing a virtual line.

    The line is defined by two endpoints. A crossing is registered
    when a tracked object's center moves from one side of the line
    to the other between consecutive frames.

    Usage:
        counter = LineCounter(line_start=(0,360), line_end=(1280,360))
        crossings = counter.process(tracked_objects)
        annotated = counter.draw(frame, tracked_objects, crossings)
    """

    def __init__(
        self,
        line_start: Optional[Tuple[int, int]] = None,
        line_end: Optional[Tuple[int, int]] = None,
    ):
        """
        Initialize the line counter.

        Args:
            line_start: (x, y) of the line start point.
            line_end:   (x, y) of the line end point.
        """
        self.line_start = line_start or config.LINE.start_point
        self.line_end = line_end or config.LINE.end_point

        # Store previous centers for each track_id
        self._prev_centers: Dict[int, Tuple[int, int]] = {}

        # Counters
        self.count_in: int = 0
        self.count_out: int = 0

        # Set of track_ids already counted (prevent double-counting)
        self._counted_ids: set = set()

        # Color and thickness
        self.line_color = config.LINE.color
        self.line_thickness = config.LINE.thickness

        logger.info(
            "LineCounter initialized — line: {} → {}",
            self.line_start,
            self.line_end,
        )

    @staticmethod
    def _point_side_of_line(
        point: Tuple[int, int],
        line_start: Tuple[int, int],
        line_end: Tuple[int, int],
    ) -> float:
        """
        Determine which side of the line a point is on.

        Uses the cross product of the line vector and the vector
        from line_start to the point.

        Returns:
            Positive value if on one side, negative if on the other,
            zero if on the line.
        """
        # Cross product in 2D
        d = (
            (point[0] - line_start[0]) * (line_end[1] - line_start[1])
            - (point[1] - line_start[1]) * (line_end[0] - line_start[0])
        )
        return d

    def _get_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Return the center (cx, cy) of a bounding box."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @timer
    def process(
        self,
        tracked_objects: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Process tracked objects and detect line crossings.

        Args:
            tracked_objects: List of tracked object dicts from VehicleTracker.

        Returns:
            List of crossing event dicts:
                {
                    "track_id":   int,
                    "vehicle_id": int,
                    "vehicle_type": str,
                    "confidence": float,
                    "direction":  "IN" | "OUT",
                }
        """
        crossings: List[Dict[str, Any]] = []

        for obj in tracked_objects:
            track_id = obj["track_id"]
            center = self._get_center(obj["bbox"])

            # Skip if this vehicle was already counted
            if track_id in self._counted_ids:
                # Still update the center for future crossings
                self._prev_centers[track_id] = center
                continue

            # Check if we have a previous center for this track
            if track_id in self._prev_centers:
                prev_center = self._prev_centers[track_id]

                # Determine side of line for previous and current positions
                prev_side = self._point_side_of_line(prev_center, self.line_start, self.line_end)
                curr_side = self._point_side_of_line(center, self.line_start, self.line_end)

                # Crossing detected if sides are different (opposite signs)
                if prev_side * curr_side < 0:
                    # Determine direction
                    # IN: moving from top to bottom (y increases)
                    # OUT: moving from bottom to top (y decreases)
                    if center[1] > prev_center[1]:
                        direction = "IN"
                        self.count_in += 1
                    else:
                        direction = "OUT"
                        self.count_out += 1

                    # Mark as counted
                    self._counted_ids.add(track_id)

                    crossing = {
                        "track_id": track_id,
                        "vehicle_id": track_id,
                        "vehicle_type": obj.get("class_name", "unknown"),
                        "confidence": obj.get("confidence", 0.0),
                        "direction": direction,
                    }
                    crossings.append(crossing)

                    logger.info(
                        "Line crossing: vehicle_id={} type={} dir={} "
                        "({}→{})",
                        track_id,
                        obj.get("class_name", "unknown"),
                        direction,
                        prev_center,
                        center,
                    )

            # Update stored center
            self._prev_centers[track_id] = center

        return crossings

    @timer
    def draw(
        self,
        frame: np.ndarray,
        tracked_objects: List[Dict[str, Any]],
        crossings: List[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """
        Draw the virtual line, bounding boxes, labels, and counter on the frame.

        Args:
            frame:            Current video frame.
            tracked_objects:  List of tracked object dicts.
            crossings:        List of crossing events (optional, for highlighting).

        Returns:
            Annotated frame.
        """
        annotated = frame.copy()
        crossing_ids = {c["track_id"] for c in (crossings or [])}

        # --- Draw virtual line ---
        cv2.line(
            annotated,
            self.line_start,
            self.line_end,
            self.line_color,
            self.line_thickness,
        )

        # Line labels
        cv2.putText(
            annotated,
            "LINE",
            (self.line_start[0] + 10, self.line_start[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            self.line_color,
            2,
        )

        # --- Draw tracked objects ---
        for obj in tracked_objects:
            bbox = obj["bbox"]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            track_id = obj["track_id"]
            class_name = obj.get("class_name", "vehicle")
            confidence = obj.get("confidence", 0.0)

            # Color: highlight recently crossed vehicles
            if track_id in crossing_ids:
                color = (0, 0, 255)  # Red for just-crossed
                thickness = 3
            else:
                color = (255, 200, 0)  # Blue-ish default
                thickness = 2

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label background
            label = f"ID:{track_id} {class_name} {confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - th - 10),
                (x1 + tw + 5, y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        # --- Draw counter overlay ---
        overlay_y = 30
        cv2.putText(
            annotated,
            f"IN: {self.count_in}  OUT: {self.count_out}  TOTAL: {self.count_in + self.count_out}",
            (10, overlay_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        return annotated

    def reset(self) -> None:
        """Reset all counters and tracking state."""
        self._prev_centers.clear()
        self._counted_ids.clear()
        self.count_in = 0
        self.count_out = 0
        logger.info("LineCounter reset.")

    def set_line(
        self,
        start: Tuple[int, int],
        end: Tuple[int, int],
    ) -> None:
        """Update the virtual line coordinates at runtime."""
        self.line_start = start
        self.line_end = end
        logger.info("Line updated: {} → {}", start, end)
