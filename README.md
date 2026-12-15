# HELIOS — Real-Time Industrial Site Safety & PPE Monitor

Edge-oriented computer vision prototype built in Python, OpenCV, Ultralytics YOLOv8, and SQLite for monitoring restricted hazard zones (`RED_ZONE`) and PPE compliance (`PPE_ZONE`: helmet + safety vest) from live cameras or recorded site footage.

## Current Capabilities (v0.1 WIP)
- **Dual Zone Modes (`m` key):** Toggle between `RED_ZONE` (zero-entry restriction) and `PPE_ZONE` (helmet + safety vest verification).
- **Interactive Polygon Geofencing:** Left-click floor/hazard vertices to define a monitored polygon and arm with `SPACE` / `ENTER` (`r` to reset, `f` for fullscreen).
- **Spatial PPE Association:** Matches detected helmet (upper head region) and safety vest (torso region) bounding-box centers against tracked worker boxes.
- **Debounce & Boundary Hysteresis:** Uses a configurable time debounce (`2.0s`) and exit hysteresis margin (`-20px`) to reduce boundary flicker and false alarms.
- **Offline Evidence & SQLite Logging (`database.py`):** Captures `.jpg` snapshots under `incidents/` and logs structured records (`timestamp`, `track_id`, `zone_mode`, `violation_type`, `snapshot_path`, `synced`) to `safety_logs.db` for intermittent or offline site connectivity.

## Known Edge Cases Under Active Tuning
- **Leaning / Occluded Workers:** Angled postures over hoppers or machinery can partially occlude safety vests or shift foot-anchor coordinates near polygon edges.
- **CPU Inference Trade-offs:** Running YOLOv8 tracking on CPU hardware requires balancing resolution, confidence thresholds, and frame rate.

## Tech Stack
- Python, OpenCV (`cv2`), NumPy, Ultralytics YOLOv8 (`ppe_best.pt`), SQLite3, Fedora Linux (PipeWire/PulseAudio alerts).