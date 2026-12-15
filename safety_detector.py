import os
import subprocess
import time
import cv2
import numpy as np
from ultralytics import YOLO
import database

# ==========================================
# 1. CONFIGURATION & MODEL SETUP
# ==========================================
WINDOW_NAME = "HELIOS - Industrial Site Safety & PPE Monitor"
DEBOUNCE_SECONDS = 2.0
HYSTERESIS_EXIT_PX = -20.0
TRACK_GRACE_SECONDS = 1.0
INCIDENT_DIR = "incidents"
VIDEO_DIR = "videos"
os.makedirs(INCIDENT_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

# Initialize local SQLite database
database.init_db()

# Resolve weights path (supports ~/HELIOS/models/ppe_best.pt or ~/HELIOS/ppe_best.pt)
if os.path.exists("models/ppe_best.pt"):
    WEIGHTS_PATH = "models/ppe_best.pt"
elif os.path.exists("ppe_best.pt"):
    WEIGHTS_PATH = "ppe_best.pt"
else:
    raise FileNotFoundError(
        "Model weights 'ppe_best.pt' not found in '~/HELIOS/models/' or '~/HELIOS/'."
    )

print(f"Loading custom PPE model ({WEIGHTS_PATH})...")
model = YOLO(WEIGHTS_PATH)

# Standard 10-class Construction Site Safety mapping fallback when model.names uses '0'..'9'
DEFAULT_PPE_MAP = {
    0: "helmet",       # Hardhat
    5: "person",       # Person
    7: "safety_vest",  # Safety Vest
}

CLASS_MAP = {}
for cls_id, raw_name in model.names.items():
    name = str(raw_name).lower().strip()
    if "no-" in name or "no_" in name or name.startswith("no "):
        continue
    if "person" in name or "worker" in name:
        CLASS_MAP[cls_id] = "person"
    elif "helmet" in name or "hardhat" in name:
        CLASS_MAP[cls_id] = "helmet"
    elif "vest" in name:
        CLASS_MAP[cls_id] = "safety_vest"

if not CLASS_MAP and len(model.names) == 10:
    CLASS_MAP = DEFAULT_PPE_MAP.copy()

print(f"Model classes loaded: {model.names}")
print(f"Active safety mapping: {CLASS_MAP}")

if "person" not in CLASS_MAP.values():
    raise ValueError(
        f"Could not map a 'person' class from {model.names}. "
        "Update CLASS_MAP with the exact class index for 'person'."
    )


def select_video_source():
    """Lists available video files in ~/HELIOS/videos/ and lets you pick one or use webcam."""
    valid_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    video_files = sorted(
        f for f in os.listdir(VIDEO_DIR)
        if os.path.isfile(os.path.join(VIDEO_DIR, f)) and f.lower().endswith(valid_exts)
    )

    if not video_files:
        print("No video files found in 'videos/'. Defaulting to live webcam (0).")
        return 0

    print("\n--- AVAILABLE TEST VIDEOS ---")
    print("  [0] Live Webcam")
    for idx, fname in enumerate(video_files, start=1):
        print(f"  [{idx}] {fname}")

    while True:
        choice = input(f"\nSelect video [0-{len(video_files)}] (default 1): ").strip()
        if choice == "":
            return os.path.join(VIDEO_DIR, video_files[0])
        if choice.isdigit():
            num = int(choice)
            if num == 0:
                return 0
            if 1 <= num <= len(video_files):
                return os.path.join(VIDEO_DIR, video_files[num - 1])
        print("Invalid selection. Enter one of the listed numbers.")


VIDEO_SOURCE = select_video_source()
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

# Only force camera capture dimensions on live webcam streams
if VIDEO_SOURCE == 0:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ==========================================
# 2. WINDOW, CALIBRATION & AUDIO HELPERS
# ==========================================
zone_points = []
zone_locked = False
is_fullscreen = False
zone_mode = "PPE_ZONE"  # Options: "PPE_ZONE" (Helmet + Vest) or "RED_ZONE" (Zero-Entry)


def select_zone_callback(event, x, y, flags, param):
    """Allows clicking points on the live or video feed to define the monitored zone."""
    global zone_points
    if not zone_locked and event == cv2.EVENT_LBUTTONDOWN:
        zone_points.append((x, y))
        print(f"Added zone vertex {len(zone_points)}: ({x}, {y})")


cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)
cv2.setMouseCallback(WINDOW_NAME, select_zone_callback)


def trigger_audio_alarm():
    """Plays a non-blocking alert sound on Fedora Linux."""
    print("\a", end="", flush=True)
    try:
        subprocess.Popen(
            ["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        pass


def check_worker_ppe(person_box, helmet_boxes, vest_boxes):
    """
    Verifies both helmet (in upper 35% head zone) and safety vest (in torso zone).
    Returns (has_helmet: bool, has_vest: bool).
    """
    px1, py1, px2, py2 = person_box
    person_height = py2 - py1
    head_max_y = py1 + (0.35 * person_height)
    torso_min_y = py1 + (0.20 * person_height)
    torso_max_y = py1 + (0.80 * person_height)

    has_helmet = False
    for hx1, hy1, hx2, hy2 in helmet_boxes:
        cx = (hx1 + hx2) / 2.0
        cy = (hy1 + hy2) / 2.0
        if px1 <= cx <= px2 and py1 <= cy <= head_max_y:
            has_helmet = True
            break

    has_vest = False
    for vx1, vy1, vx2, vy2 in vest_boxes:
        cx = (vx1 + vx2) / 2.0
        cy = (vy1 + vy2) / 2.0
        if px1 <= cx <= px2 and torso_min_y <= cy <= torso_max_y:
            has_vest = True
            break

    return has_helmet, has_vest


# ==========================================
# 3. MAIN REAL-TIME MONITORING LOOP
# ==========================================
violation_timers = {}
last_seen_times = {}
logged_incidents = set()
last_alarm_time = 0.0

print("\n--- CONTROLS ---")
print("1. Left-click 4 corners to define the monitored zone.")
print("2. Press 'SPACE' or 'ENTER' to arm the monitor.")
print("3. Press 'm' to toggle Zone Mode: PPE_ZONE (Helmet+Vest) <-> RED_ZONE (No Entry).")
print("4. Press 'r' to reset zone | 'f' for fullscreen | 'q' to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        if isinstance(VIDEO_SOURCE, str):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        break

    # Mirror only live webcam feeds; keep recorded site videos in natural orientation
    if VIDEO_SOURCE == 0:
        frame = cv2.flip(frame, 1)

    clean_frame = frame.copy()
    now = time.time()

    # ------------------------------------------
    # MODE A: SETUP / CALIBRATION PHASE
    # ------------------------------------------
    if not zone_locked:
        cv2.putText(
            frame,
            f"SETUP [{zone_mode}]: Click 4 zone corners -> SPACE to arm | 'm' switch mode",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        for idx, pt in enumerate(zone_points):
            cv2.circle(frame, pt, 7, (0, 255, 255), -1)
            if idx > 0:
                cv2.line(frame, zone_points[idx - 1], pt, (0, 255, 255), 2)
        if len(zone_points) >= 3:
            cv2.line(frame, zone_points[-1], zone_points[0], (0, 255, 255), 1)

    # ------------------------------------------
    # MODE B: ARMED MONITORING PHASE
    # ------------------------------------------
    else:
        danger_polygon = np.array(zone_points, dtype=np.int32)
        zone_color = (0, 0, 255) if zone_mode == "RED_ZONE" else (255, 165, 0)
        zone_title = (
            "RESTRICTED RED ZONE (NO ENTRY)"
            if zone_mode == "RED_ZONE"
            else "CONTROLLED PPE ZONE (HELMET + VEST)"
        )

        overlay = frame.copy()
        cv2.fillPoly(overlay, [danger_polygon], color=zone_color)
        frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
        cv2.polylines(frame, [danger_polygon], isClosed=True, color=zone_color, thickness=2)
        cv2.putText(
            frame,
            zone_title,
            (zone_points[0][0], max(30, zone_points[0][1] - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            zone_color,
            2,
        )

        target_classes = list(CLASS_MAP.keys())
        results = model.track(clean_frame, persist=True, classes=target_classes, conf=0.40, verbose=False)

        system_status = f"[{zone_mode}] SYSTEM ARMED: ALL CLEAR"
        banner_color = (0, 255, 0)
        pending_logs = []

        if results and results[0].boxes is not None:
            all_boxes = results[0].boxes.xyxy.cpu().numpy()
            all_cls = results[0].boxes.cls.int().cpu().tolist()
            all_ids = (
                results[0].boxes.id.int().cpu().tolist()
                if results[0].boxes.id is not None
                else [-1] * len(all_boxes)
            )

            people = []
            helmet_boxes = []
            vest_boxes = []

            for box, cls_id, tid in zip(all_boxes, all_cls, all_ids):
                role = CLASS_MAP.get(cls_id)
                if role == "person" and tid != -1:
                    people.append((box, tid))
                elif role == "helmet":
                    helmet_boxes.append(box)
                    hx1, hy1, hx2, hy2 = map(int, box)
                    cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (255, 255, 0), 1)
                    cv2.putText(
                        frame,
                        "HELMET",
                        (hx1, max(15, hy1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 0),
                        1,
                    )
                elif role == "safety_vest":
                    vest_boxes.append(box)
                    vx1, vy1, vx2, vy2 = map(int, box)
                    cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (255, 200, 0), 1)
                    cv2.putText(
                        frame,
                        "VEST",
                        (vx1, max(15, vy1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 200, 0),
                        1,
                    )

            for box, track_id in people:
                last_seen_times[track_id] = now
                x1, y1, x2, y2 = map(int, box)
                foot_x = int((x1 + x2) / 2)
                foot_y = int(y2)

                signed_dist = cv2.pointPolygonTest(danger_polygon, (foot_x, foot_y), measureDist=True)
                if track_id in violation_timers:
                    inside_zone = signed_dist >= HYSTERESIS_EXIT_PX
                else:
                    inside_zone = signed_dist >= 0

                has_helmet, has_vest = check_worker_ppe(box, helmet_boxes, vest_boxes)

                if not inside_zone:
                    is_violating = False
                    ppe_tag = f"H:{'Y' if has_helmet else 'N'} V:{'Y' if has_vest else 'N'}"
                    safe_label = f"ID {track_id} | OUTSIDE ({ppe_tag})"
                elif zone_mode == "RED_ZONE":
                    is_violating = True
                    violation_reason = "RED_ZONE_INTRUSION"
                else:  # PPE_ZONE
                    if has_helmet and has_vest:
                        is_violating = False
                        safe_label = f"ID {track_id} | PPE VERIFIED"
                    else:
                        is_violating = True
                        if not has_helmet and not has_vest:
                            violation_reason = "NO_HELMET_AND_VEST"
                        elif not has_helmet:
                            violation_reason = "NO_HELMET"
                        else:
                            violation_reason = "NO_VEST"

                if is_violating:
                    if track_id not in violation_timers:
                        violation_timers[track_id] = now

                    elapsed = now - violation_timers[track_id]

                    if elapsed < DEBOUNCE_SECONDS:
                        box_color = (0, 255, 255)
                        label = f"ID {track_id} | {violation_reason} ({elapsed:.1f}s)"
                        if banner_color != (0, 0, 255):
                            system_status = f"[{zone_mode}] WARNING: POTENTIAL VIOLATION"
                            banner_color = (0, 255, 255)
                    else:
                        box_color = (0, 0, 255)
                        label = f"ID {track_id} | VIOLATION: {violation_reason}"
                        system_status = f"[{zone_mode}] CRITICAL ALARM: {violation_reason}!"
                        banner_color = (0, 0, 255)

                        if now - last_alarm_time > 2.0:
                            trigger_audio_alarm()
                            last_alarm_time = now

                        if track_id not in logged_incidents:
                            pending_logs.append((track_id, zone_mode, violation_reason))
                            logged_incidents.add(track_id)
                else:
                    violation_timers.pop(track_id, None)
                    logged_incidents.discard(track_id)
                    box_color = (0, 255, 0)
                    label = safe_label

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(frame, (foot_x, foot_y), radius=7, color=box_color, thickness=-1)
                cv2.line(frame, (foot_x - 12, foot_y), (foot_x + 12, foot_y), box_color, 2)
                cv2.putText(frame, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        for stale_id in list(last_seen_times.keys()):
            if now - last_seen_times[stale_id] > TRACK_GRACE_SECONDS:
                last_seen_times.pop(stale_id, None)
                violation_timers.pop(stale_id, None)
                logged_incidents.discard(stale_id)

        timestamp_hud = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, system_status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, banner_color, 2)
        cv2.putText(
            frame,
            f"{timestamp_hud} | Press 'm' to switch mode",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )

        for offender_id, mode, reason in pending_logs:
            timestamp_str = time.strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(INCIDENT_DIR, f"{reason}_ID{offender_id}_{timestamp_str}.jpg")
            cv2.imwrite(filename, frame)
            database.log_incident(offender_id, mode, reason, filename)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key in (13, 32) and len(zone_points) >= 3:
        zone_locked = True
        print(f"Safety zone armed in {zone_mode} mode!")
    elif key == ord("m"):
        zone_mode = "PPE_ZONE" if zone_mode == "RED_ZONE" else "RED_ZONE"
        violation_timers.clear()
        logged_incidents.clear()
        print(f"Switched zone mode to: {zone_mode}")
    elif key == ord("r"):
        zone_points.clear()
        zone_locked = False
        violation_timers.clear()
        last_seen_times.clear()
        logged_incidents.clear()
        print("Zone reset. Click new corners.")
    elif key == ord("f"):
        is_fullscreen = not is_fullscreen
        prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)

cap.release()
cv2.destroyAllWindows()