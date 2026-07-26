"""
Vehicle Detector — YOLOv8 inference wrapper.

This module loads a YOLOv8 model and runs inference on frames,
returning only vehicle-class detections (car, bike, bus, truck).
"""

from typing import List, Optional

import cv2
import numpy as np
from pathlib import Path

import config
from utils.helpers import logger, timer


class VehicleDetector:
    """
    Wraps Ultralytics YOLO for vehicle-only detection.

    Usage:
        detector = VehicleDetector(model_name="yolov8n.pt")
        detections = detector.detect(frame)
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        confidence: Optional[float] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the detector.

        Args:
            model_name:  YOLOv8 model file (auto-downloaded if missing).
            confidence:  Minimum confidence threshold.
            device:      Inference device ('cpu', 'cuda', '0').
        """
        self.model_name = model_name or config.DETECTION.model_name
        self.confidence = confidence or config.DETECTION.confidence_threshold
        self.device = device or config.DETECTION.device
        self.vehicle_ids = config.DETECTION.vehicle_class_ids
        self.model = None

        self._load_model()

    def _load_model(self) -> None:
        """Load the YOLOv8 model from Ultralytics."""
        try:
            from ultralytics import YOLO

            model_path = Path(config.PATHS["models"]) / self.model_name
            logger.info("Loading YOLO model: {}", model_path)
            self.model = YOLO(str(model_path))
            logger.info(
                "Model loaded — classes={}, device={}",
                self.vehicle_ids,
                self.device,
            )
        except Exception as e:
            logger.exception("Failed to load YOLO model: {}", e)
            raise

    @timer
    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        Run vehicle detection on a single frame.

        Args:
            frame: BGR image as a NumPy array.

        Returns:
            List of detection dicts:
                {
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": float,
                    "class_id":   int,
                    "class_name": str,
                }
        """
        if self.model is None:
            logger.warning("Model not loaded — returning empty detections.")
            return []

        results = self.model(
            frame,
            conf=self.confidence,
            device=self.device,
            imgsz=config.DETECTION.image_size,
            verbose=False,
        )

        detections: List[dict] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])

                # Only keep vehicle classes
                if cls_id not in self.vehicle_ids:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])

                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": config.DETECTION.class_names.get(cls_id, "unknown"),
                })

        logger.debug("Detected {} vehicle(s) in frame.", len(detections))
        return detections

    @timer
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[dict]]:
        """
        Run detection on a batch of frames.

        Args:
            frames: List of BGR images.

        Returns:
            List of detection lists, one per frame.
        """
        return [self.detect(f) for f in frames]

    def set_confidence(self, value: float) -> None:
        """Update the confidence threshold at runtime."""
        if 0.0 <= value <= 1.0:
            self.confidence = value
            logger.info("Confidence updated → {}", value)
        else:
            logger.warning("Invalid confidence value: {}", value)
