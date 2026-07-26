"""
Flask REST API — route definitions and app factory.

Endpoints:
    GET  /api/events       — list recent vehicle events
    GET  /api/stats        — vehicle count statistics
    POST /api/start        — start the detection pipeline
    POST /api/stop         — stop the detection pipeline
    GET  /api/health       — health check
"""

from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

import config
from database_manager.db_manager import get_db_manager
from utils.helpers import logger


def create_app() -> Flask:
    """Flask application factory."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SERVER.secret_key
    CORS(app)

    db = get_db_manager()

    # --------------------------------------------------
    # Root — list available endpoints
    # --------------------------------------------------
    @app.route("/", methods=["GET"])
    def index():
        """Serve the web dashboard."""
        return render_template("index.html")

    # --------------------------------------------------
    # Health
    # --------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health():
        """Simple health-check endpoint."""
        return jsonify({"status": "ok", "service": "vehicle-line-crossing"}), 200

    # --------------------------------------------------
    # GET /api/events
    # --------------------------------------------------
    @app.route("/api/events", methods=["GET"])
    def get_events():
        """
        Return recent vehicle crossing events.

        Query params:
            limit (int): Max events to return (default 100).
        """
        try:
            limit = request.args.get("limit", 100, type=int)
            events = db.get_all_events(limit=limit)
            return jsonify({"count": len(events), "events": events}), 200
        except Exception as e:
            logger.exception("GET /api/events error")
            return jsonify({"error": str(e)}), 500

    # --------------------------------------------------
    # GET /api/events/<id>
    # --------------------------------------------------
    @app.route("/api/events/<int:event_id>", methods=["GET"])
    def get_event(event_id: int):
        """Return a single event by ID."""
        event = db.get_event_by_id(event_id)
        if not event:
            return jsonify({"error": "Event not found"}), 404
        return jsonify(event), 200

    # --------------------------------------------------
    # GET /api/stats
    # --------------------------------------------------
    @app.route("/api/stats", methods=["GET"])
    def get_stats():
        """Return aggregate vehicle count statistics."""
        try:
            stats = {
                "total_events": db.get_total_count(),
                "by_type": db.get_vehicle_type_counts(),
                "by_direction": db.get_direction_counts(),
                "daily_summary": db.get_daily_summary(days=7),
            }
            return jsonify(stats), 200
        except Exception as e:
            logger.exception("GET /api/stats error")
            return jsonify({"error": str(e)}), 500

    # --------------------------------------------------
    # POST /api/start
    # --------------------------------------------------
    @app.route("/api/start", methods=["POST"])
    def start_pipeline():
        """Start the detection pipeline (placeholder)."""
        logger.info("POST /api/start — pipeline start requested")
        # In Module 1 this is a stub; real implementation in app.py pipeline
        return jsonify({
            "status": "started",
            "message": "Detection pipeline start signal sent.",
        }), 200

    # --------------------------------------------------
    # POST /api/stop
    # --------------------------------------------------
    @app.route("/api/stop", methods=["POST"])
    def stop_pipeline():
        """Stop the detection pipeline (placeholder)."""
        logger.info("POST /api/stop — pipeline stop requested")
        return jsonify({
            "status": "stopped",
            "message": "Detection pipeline stop signal sent.",
        }), 200

    return app
