"""
Smart Vehicle Line Crossing Detection & Automatic Recording System
==================================================================

Main entry point.

Usage:
    python app.py                   # run with defaults (webcam)
    python app.py --source video.mp4
    python app.py --source rtsp://...
    python app.py --dashboard       # launch Streamlit dashboard
    python app.py --api             # launch Flask REST API only
"""

import argparse
import sys
import signal
from pathlib import Path

# Ensure the project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from config import print_config as _print_config
from utils.helpers import setup_logging, logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Smart Vehicle Line Crossing Detection System",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=config.VIDEO_SOURCE.default_source,
        help="Video source: webcam index (0), file path, or RTSP URL.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=config.DETECTION.model_name,
        help="YOLOv8 model file name.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=config.DETECTION.confidence_threshold,
        help="Detection confidence threshold (0.0-1.0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=config.DETECTION.device,
        help="Inference device: 'cpu' or 'cuda'.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Streamlit dashboard.",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Launch only the Flask REST API (no detection loop).",
    )
    return parser.parse_args()


def main() -> None:
    """Application entry point."""
    # --- Logging ---
    setup_logging()
    logger.info("=" * 60)
    logger.info("  Smart Vehicle Line Crossing Detection System")
    logger.info("=" * 60)

    # --- CLI args ---
    args = parse_args()

    # Override config from CLI
    config.DETECTION.model_name = args.model
    config.DETECTION.confidence_threshold = args.confidence
    config.DETECTION.device = args.device
    config.VIDEO_SOURCE.default_source = args.source

    _print_config()

    # --- Mode selection ---
    if args.dashboard:
        logger.info("Launching Streamlit dashboard …")
        import subprocess
        dashboard_script = PROJECT_ROOT / "dashboard" / "app.py"
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_script),
            "--server.port", "8501",
        ])
        return

    if args.api:
        logger.info("Launching Flask REST API …")
        from api.routes import create_app
        app = create_app()
        app.run(
            host=config.SERVER.host,
            port=config.SERVER.port,
            debug=config.SERVER.debug,
        )
        return

    # --- Full pipeline mode (detection + API + dashboard) ---
    logger.info("Starting full pipeline (detection + API) …")
    _run_pipeline(args)


def _run_pipeline(args: argparse.Namespace) -> None:
    """
    Run the main detection pipeline in a background thread
    while serving the Flask API on the main thread.
    """
    import threading
    import time
    import cv2

    from detector.vehicle_detector import VehicleDetector
    from tracker.vehicle_tracker import VehicleTracker
    from counter.line_counter import LineCounter
    from recorder.event_recorder import EventRecorder
    from database_manager.db_manager import get_db_manager

    # --- Initialize components ---
    db = get_db_manager()
    detector = VehicleDetector(
        model_name=config.DETECTION.model_name,
        confidence=config.DETECTION.confidence_threshold,
        device=config.DETECTION.device,
    )
    tracker = VehicleTracker()
    counter = LineCounter(
        line_start=config.LINE.start_point,
        line_end=config.LINE.end_point,
    )
    recorder = EventRecorder()

    # --- Pipeline state ---
    running = threading.Event()
    running.set()

    def detection_loop() -> None:
        """Main video processing loop running in a thread."""
        cap = _open_video_source(args.source)
        if cap is None:
            logger.error("Failed to open video source: {}", args.source)
            running.clear()
            return

        logger.info("Video source opened successfully — {}", args.source)

        try:
            while running.is_set():
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Frame read failed. Attempting reconnect …")
                    cap.release()
                    time.sleep(config.VIDEO_SOURCE.reconnect_delay_sec)
                    cap = _open_video_source(args.source)
                    if cap is None:
                        break
                    continue

                # 1. Detect
                detections = detector.detect(frame)

                # 2. Track
                tracks = tracker.update(detections, frame)

                # 3. Count (line crossing)
                crossings = counter.process(tracks)

                # 4. Record events
                for crossing in crossings:
                    event_id = db.insert_event(
                        vehicle_id=crossing["vehicle_id"],
                        vehicle_type=crossing["vehicle_type"],
                        confidence=crossing["confidence"],
                        direction=crossing["direction"],
                    )
                    # Save screenshot
                    img_path = recorder.save_screenshot(frame, event_id)
                    # Save video clip (using buffered frames)
                    vid_path = recorder.save_clip(event_id)
                    # Update DB with file paths
                    db.update_event_paths(
                        event_id,
                        image_path=str(img_path) if img_path else None,
                        video_path=str(vid_path) if vid_path else None,
                    )

                # 5. Draw annotations on frame
                annotated = counter.draw(frame, tracks, crossings)

                # 6. Display (if GUI available)
                cv2.imshow("Vehicle Line Crossing", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

        except Exception as e:
            logger.exception("Pipeline error: {}", e)
        finally:
            running.clear()
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Pipeline stopped.")

    # Start detection thread
    detection_thread = threading.Thread(
        target=detection_loop, daemon=True, name="detection-loop"
    )
    detection_thread.start()

    # Start Flask API on main thread
    from api.routes import create_app
    app = create_app()
    try:
        app.run(
            host=config.SERVER.host,
            port=config.SERVER.port,
            debug=False,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        pass
    finally:
        running.clear()
        detection_thread.join(timeout=5)
        logger.info("Application shutdown complete.")


def _open_video_source(source: str):
    """
    Open a video source and return the cv2.VideoCapture object.
    Handles webcam index, file path, and RTSP URLs.
    """
    import cv2

    # Determine if source is an integer (webcam index)
    try:
        src = int(source)
    except ValueError:
        src = source

    # Set RTSP transport if needed
    if isinstance(src, str) and src.startswith("rtsp://"):
        cv2.setUseOptimized(True)
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        logger.error("Could not open video source: {}", source)
        return None

    # Log source properties
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info("Source properties: {}x{} @ {:.1f} fps", w, h, fps)
    return cap


if __name__ == "__main__":
    main()
