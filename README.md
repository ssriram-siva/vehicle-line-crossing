# Smart Vehicle Line Crossing Detection & Automatic Recording System

A real-time computer vision application that detects vehicles, tracks them with unique IDs, counts virtual-line crossings (IN/OUT), records screenshots and video clips, stores all events in SQLite, and provides a Streamlit web dashboard plus a Flask REST API.

## Features

- **YOLOv8** real-time vehicle detection (car, bike, bus, truck)
- **ByteTrack** multi-object tracking with persistent IDs
- **Configurable virtual line** with top→bottom / bottom→top counting
- **Automatic recording** — screenshots and 5-second video clips on crossing
- **SQLite database** — full event history with vehicle metadata
- **Streamlit dashboard** — live stats, charts, daily reports
- **Flask REST API** — query events, stats, start/stop pipeline
- **Export** — CSV, Excel, PDF reports

## Quick Start

### 1. Clone & Setup

```bash
cd vehicle-line-crossing
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### 2. Download Model

The YOLOv8 nano model is auto-downloaded on first run.
To use a different model, place it in `models/`.

### 3. Run

```bash
# Full pipeline (detection + API)
python app.py --source 0

# Use a video file
python app.py --source videos/traffic.mp4

# Dashboard only
python app.py --dashboard

# API only
python app.py --api
```

### 4. Dashboard

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501`

### 5. API

```bash
# Health check
curl http://localhost:5000/api/health

# Get events
curl http://localhost:5000/api/events?limit=50

# Get stats
curl http://localhost:5000/api/stats
```

## Project Structure

```
vehicle-line-crossing/
├── app.py                  # Main entry point
├── config.py               # All configuration
├── requirements.txt
├── detector/               # YOLOv8 detection module
├── tracker/                # ByteTrack tracking module
├── counter/                # Virtual line crossing logic
├── recorder/               # Screenshot & video recording
├── database_manager/       # SQLite CRUD operations
├── api/                    # Flask REST API
├── dashboard/              # Streamlit dashboard
├── utils/                  # Shared helper functions
├── tests/                  # Unit tests
├── models/                 # YOLOv8 model files
├── videos/                 # Input video files
├── recordings/             # Saved video clips
├── screenshots/            # Saved screenshots
├── database/               # SQLite database files
├── logs/                   # Application logs
├── static/                 # Web assets
└── templates/              # HTML templates
```

## Configuration

All settings are in `config.py`. Key parameters:

| Setting | Default | Description |
|---------|---------|-------------|
| `model_name` | `yolov8n.pt` | YOLOv8 model file |
| `confidence_threshold` | `0.45` | Min detection confidence |
| `device` | `cpu` | Inference device |
| `start_point / end_point` | `(0,360)-(1280,360)` | Virtual line coordinates |
| `clip_duration_sec` | `5.0` | Video clip length |
| `port` | `5000` | Flask API port |

## Tests

```bash
pytest tests/ -v
```

## License

MIT
