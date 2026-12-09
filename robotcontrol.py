import math
import os
import time
import threading
from pathlib import Path

import cv2 as cv
import numpy as np
import requests


try:
    import planner
except ImportError as exc:
    raise ImportError(
        "Could not import the C++ planner module. "
        "Build the C++ project and place the compiled planner module "
        "in this folder or on Python's import path."
    ) from exc


# ============================================================
# CONFIGURATION
# ============================================================

ESP32_URL = os.environ.get(
    "ROBOT_3_URL",
    "http://192.168.137.90"
).rstrip("/")

DEFAULT_ROBOT_ID = 10

# Goal marker whose pose is printed in the terminal
PRINT_GOAL_ID = 7

# Warehouse dimensions in millimetres
MAP_SIZE_MM = [840, 900]

# Physical ArUco marker size
MARKER_SIZE_CM = 6.0

# Camera
CAMERA_INDEX = 0
CALIB_FILE = "camera_calibration.npz"

# Swap the robot's front and back.
# True  = the old BACK of the robot is now its FRONT.
# False = original behaviour.
# This reverses the f/b commands AND turns the measured heading by 180 degrees,
# so path following still drives toward the target.
REVERSE_FRONT = False

# Manual buttons / keys / f-b-l-r console commands. Maps the button pressed
# -> the direction handed to send_motion(). Leave as identity unless the
# motor test (dashboard) proves a pair is wired the other way round; the
# firmware also has LEFT_MOTOR_INVERT / RIGHT_MOTOR_INVERT for that.
MANUAL_DIRECTION_MAP = {
    "f": "f",
    "b": "b",
    "l": "r",       # Left button turns the car left: the firmware's "l"
    "r": "l"        # command turns it right, so the buttons are swapped here
}                   # (goto/push keep using the firmware letters directly)

# Battery: 8.4 V is a full pack = 100 %
BATTERY_FULL_V = 8.4


def battery_percent(volts):
    """Battery charge in percent: 8.4 V (full) = 100 %."""

    return max(0.0, min(100.0, float(volts) / BATTERY_FULL_V * 100.0))

# Movement settings
MOVE_SPEED = 250
TURN_SPEED = 220

FORWARD_BURST_MS = 140
TURN_BURST_MS = 100

# Command used when the angle error is positive.
# If the robot turns AWAY from its target, swap these two values.
TURN_POSITIVE = "l"
TURN_NEGATIVE = "r"

# Path following
WAYPOINT_TOLERANCE_CM = 4.0
FINAL_WAYPOINT_TOLERANCE_CM = 5.0
ANGLE_TOLERANCE_RAD = math.radians(12)
MAX_WAYPOINT_TIME_S = 60.0

# Final approach (stop within 5 mm, centre to centre)
GOAL_CAPTURE_CM = 6.0       # this close to the goal, switch to slow pulses
GOAL_TOLERANCE_CM = 0.5
APPROACH_SPEED = 200        # raise if the motors do not move
APPROACH_PULSE_MS = 50      # lower if the robot overshoots
APPROACH_SETTLE_S = 0.4     # pause so the camera sees the new position
APPROACH_TIMEOUT_S = 45.0

# Pallet pushing
PALLET_IDS = (4, 5)             # marker IDs on the pallets
PALLET_SIZE_CM = 5.0            # 50 mm x 50 mm
ROBOT_HALF_LENGTH_CM = 5.0      # ASSUMED: robot marker centre to its pushing
                                # front edge. Measure it and change this.
STAGE_MARGIN_CM = 4.0           # gap left behind the pallet before pushing
STAGE_TOLERANCE_CM = 1.5
MAP_EDGE_MARGIN_CM = 4.0        # keep the robot this far from the map edge

PUSH_SPEED = 200                # lower = gentler pushing
PUSH_PULSE_MS = 120
PUSH_TURN_PULSE_MS = 70
PUSH_SETTLE_S = 0.35            # pause so the camera sees the new position
PUSH_AIM_AHEAD_CM = 6.0
PUSH_HEADING_TOL_RAD = math.radians(10)
PUSH_MAX_SIDEWAYS_CM = 12.0     # reposition if the robot is further off the push line
PUSH_LOOKAHEAD_CM = 3.0         # push toward the first waypoint further than this
CONTACT_MARGIN_CM = 1.0         # stop the straight run this far short of touching
PUSH_SLOW_ZONE_CM = 8.0         # slow down this far before touching the pallet
PUSH_TOLERANCE_CM = 0.5         # stop when markers are this close
PUSH_STALL_PULSES = 10          # pushes with no progress before giving up
PUSH_LOST_TIMEOUT_S = 4.0
PUSH_TIMEOUT_S = 180.0
PUSH_MAX_REPOSITIONS = 3

# Camera feedback timeout
POSE_TIMEOUT_S = 1.5

# Communication
ACK_TIMEOUT = (1.5, 3.0)
POSE_STREAM_INTERVAL_S = 0.30
MIN_COMMAND_GAP_S = 0.15

UNDISTORT_ALPHA = 0.5


# ============================================================
# SHARED STATE
# ============================================================

stop_event = threading.Event()
navigation_cancel_event = threading.Event()

frame_lock = threading.Lock()
pose_lock = threading.Lock()
request_lock = threading.Lock()
sequence_lock = threading.Lock()
homography_lock = threading.Lock()

world_homography = None
latest_frame = None
detected_markers = {}
latest_robot_poses = {}

sequence_number = 0
continuous_pose_send = True


# ============================================================
# SEQUENCE NUMBER
# ============================================================

def next_sequence():
    global sequence_number

    with sequence_lock:
        sequence_number += 1
        return sequence_number


# ============================================================
# ESP32 COMMUNICATION
# ============================================================

command_lock = threading.Lock()
last_command = None      # last move / motor-test command and its result
last_stop = None         # last stop command and its result

latest_status = None     # last /status JSON from the ESP32
latest_status_time = 0.0
latest_status_error = ""
status_lock = threading.Lock()


def record_command(kind, **info):
    """Remember what was sent and what came back (shown by the decoder)."""

    global last_command, last_stop

    info["kind"] = kind
    info["t"] = time.time()

    with command_lock:
        if kind == "stop":
            last_stop = info
        else:
            last_command = info


def _post_command(payload, kind, label, speed, duration_ms):
    """POST one command to the ESP32 and record the outcome."""

    seq = int(payload["seq"])
    expected_ack = f"ACK:{seq}"
    started = time.time()

    info = {
        "label": label, "seq": seq, "speed": speed,
        "dur_ms": duration_ms, "robot_id": payload.get("id"),
        "ok": False, "http": None, "body": "", "error": "",
        "latency_ms": None
    }

    try:
        with request_lock:
            response = requests.post(
                ESP32_URL + "/",
                data=payload,
                headers={"Connection": "close"},
                timeout=ACK_TIMEOUT
            )

        body = response.text.strip()

        info["http"] = response.status_code
        info["body"] = body
        info["latency_ms"] = int((time.time() - started) * 1000)

        if response.status_code == 200 and body == expected_ack:
            info["ok"] = True
            record_command(kind, **info)
            print(f"[ACK OK] {label} -> {body}")
            time.sleep(MIN_COMMAND_GAP_S)
            return True

        record_command(kind, **info)
        print(
            f"[ACK ERROR] HTTP {response.status_code}, "
            f"received '{body}', expected '{expected_ack}'"
        )
        return False

    except requests.RequestException as exc:
        info["error"] = (
            "timeout" if isinstance(
                exc, (requests.ConnectTimeout, requests.ReadTimeout)
            ) else type(exc).__name__
        )
        record_command(kind, **info)
        print(f"[ESP32 ERROR] {exc}")
        return False


def send_motion(robot_id, direction, speed, duration_ms):
    """
    Send a movement or stop command to the ESP32.

    Expected firmware response:
        ACK:<sequence_number>
    """

    if REVERSE_FRONT and direction in ("f", "b"):
        direction = "b" if direction == "f" else "f"

    seq = next_sequence()

    payload = {
        "id": str(robot_id),
        "dtype": "stop" if direction == "stop" else "move",
        "seq": str(seq)
    }

    if direction != "stop":
        payload["dir"] = direction
        payload["speed"] = int(speed)
        payload["dur_ms"] = int(duration_ms)

    return _post_command(
        payload,
        "stop" if direction == "stop" else "move",
        direction, int(speed), int(duration_ms)
    )


def send_motor_test(robot_id, left, right, duration_ms):
    """Drive the left/right motors separately (-255..255 each)."""

    seq = next_sequence()

    payload = {
        "id": str(robot_id),
        "dtype": "motor",
        "seq": str(seq),
        "l": int(left),
        "r": int(right),
        "dur_ms": int(duration_ms)
    }

    return _post_command(
        payload, "motor", f"motor l={left} r={right}",
        max(abs(int(left)), abs(int(right))), int(duration_ms)
    )


def send_stop(robot_id):
    return send_motion(robot_id, "stop", 0, 0)


def send_pose_to_esp32(pose):
    """
    Send the detected robot pose to the ESP32 /pose endpoint.
    """

    seq = next_sequence()

    expected_ack = f"ACK:POSE:{seq}"

    try:
        with request_lock:
            response = requests.post(
                ESP32_URL + "/pose",
                params={"seq": str(seq)},
                json=pose,
                headers={"Connection": "close"},
                timeout=ACK_TIMEOUT
            )

        body = response.text.strip()

        if response.status_code == 200 and body == expected_ack:
            print(f"[POSE ACK] {body}")
            return True

        print(f"[POSE WARNING] Expected {expected_ack}, got {body}")
        return False

    except requests.RequestException as exc:
        print(f"[POSE ERROR] {exc}")
        return False


def set_esp32_address(text):
    """Change the ESP32 address at runtime (IP or name, e.g. parrot-robot3.local)."""

    global ESP32_URL

    text = text.strip().rstrip("/")

    if not text:
        return False

    if not text.startswith("http"):
        text = "http://" + text

    ESP32_URL = text
    print("[SYSTEM] ESP32 address set to", ESP32_URL)
    return True


def esp32_status():
    """
    Quiet check used by the dashboard. Returns the firmware's /status
    JSON as a dict, or None when the ESP32 cannot be reached. The result
    is also stored for the on-video decoder.
    """

    global latest_status, latest_status_time, latest_status_error

    try:
        response = requests.get(ESP32_URL + "/status", timeout=1.0)

        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")

        data = response.json()

        with status_lock:
            latest_status = data
            latest_status_time = time.time()
            latest_status_error = ""

        return data

    except (requests.RequestException, ValueError) as exc:
        with status_lock:
            latest_status_error = (
                "timeout" if isinstance(
                    exc, (requests.ConnectTimeout, requests.ReadTimeout)
                ) else type(exc).__name__ + ": " + str(exc)[:60]
            )

        return None


def ping_esp32():
    try:
        response = requests.get(
            ESP32_URL + "/",
            timeout=ACK_TIMEOUT
        )

        print("[PING]", response.text)
        return response.status_code == 200

    except requests.RequestException as exc:
        print("[PING ERROR]", exc)
        return False


# ============================================================
# CAMERA CALIBRATION
# ============================================================

def load_camera_calibration():
    candidates = [
        Path.cwd() / CALIB_FILE,
        Path(__file__).resolve().parent / CALIB_FILE
    ]

    for path in candidates:
        if path.exists():
            data = np.load(path, allow_pickle=True)

            print("[CAMERA] Calibration loaded:", path)

            return data["mtx"], data["dist"]

    print(
        "[CAMERA WARNING] Calibration file not found. "
        "Using uncalibrated camera detection."
    )

    return None, None


# ============================================================
# COORDINATE CONVERSION
# ============================================================

def pose_for_planner(pose):
    """
    Convert warehouse pose from cm/degrees to planner mm/radians.
    """

    return [
        float(pose["x"]) * 10.0,
        float(pose["y"]) * 10.0,
        math.radians(float(pose["theta"]))
    ]


# ============================================================
# ARUCO DETECTION
# ============================================================

def detect_markers(frame):
    """
    Detect ArUco markers and transform their image positions
    into warehouse coordinates using the four corner markers.

    Warehouse coordinates:
        Marker 0 (top-left)     = (0, 0)
        Marker 1 (bottom-left)  = (0, map Y size)
        Marker 2 (bottom-right) = (map X size, map Y size)
        Marker 3 (top-right)    = (map X size, 0)

    Returned pose:
        x, y in cm
        theta in degrees
    """

    global world_homography

    markers = {}
    poses = {}

    aruco = cv.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    if hasattr(aruco, "ArucoDetector"):
        parameters = aruco.DetectorParameters()
        detector = aruco.ArucoDetector(dictionary, parameters)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        parameters = aruco.DetectorParameters_create()
        corners, ids, _ = aruco.detectMarkers(
            gray,
            dictionary,
            parameters=parameters
        )

    if ids is None:
        return markers, poses

    image_corners = {}

    for index, marker_id in enumerate(ids.flatten()):
        marker_id = int(marker_id)
        points = corners[index].reshape(4, 2).astype(np.float32)
        center = points.mean(axis=0)

        image_corners[marker_id] = points

        markers[marker_id] = {
            "cx": float(center[0]),
            "cy": float(center[1]),
            "pose": None
        }

    # Recalculate the homography when all corner markers are visible.
    if all(marker_id in image_corners for marker_id in (0, 1, 2, 3)):

        src = np.array(
            [image_corners[i].mean(axis=0) for i in (0, 1, 2, 3)],
            dtype=np.float32
        )

        map_x_cm = MAP_SIZE_MM[0] / 10.0
        map_y_cm = MAP_SIZE_MM[1] / 10.0

        dst = np.array(
            [
                [0.0, 0.0],
                [0.0, map_y_cm],
                [map_x_cm, map_y_cm],
                [map_x_cm, 0.0]
            ],
            dtype=np.float32
        )

        new_homography = cv.getPerspectiveTransform(src, dst)

        with homography_lock:
            world_homography = new_homography

    with homography_lock:
        H = (
            None if world_homography is None
            else world_homography.copy()
        )

    if H is None:
        print(
            "[VISION] Waiting for all four corner markers "
            "(IDs 0, 1, 2, 3) to establish the warehouse map."
        )
        return markers, poses

    for marker_id, points in image_corners.items():

        # Marker centre in warehouse coordinates.
        center = points.mean(axis=0)

        center_world = cv.perspectiveTransform(
            np.array([[center]], dtype=np.float32),
            H
        )[0][0]

        # Heading from the marker's top edge.
        edge_world = cv.perspectiveTransform(
            np.array([[points[0], points[1]]], dtype=np.float32),
            H
        )[0]

        dx = float(edge_world[1][0] - edge_world[0][0])
        dy = float(edge_world[1][1] - edge_world[0][1])

        theta_deg = math.degrees(math.atan2(dy, dx))

        # Only the robot's heading flips; other markers keep theirs.
        if REVERSE_FRONT and marker_id == DEFAULT_ROBOT_ID:
            theta_deg = (theta_deg + 180.0 + 180.0) % 360.0 - 180.0

        pose = {
            "marker_id": marker_id,
            "x": round(float(center_world[0]), 2),
            "y": round(float(center_world[1]), 2),
            "theta": round(theta_deg, 2),
            "timestamp": time.time()
        }

        poses[marker_id] = pose
        markers[marker_id]["pose"] = pose

    return markers, poses


# ============================================================
# CAMERA WORKER (the only code that opens the camera)
# ============================================================

def camera_worker():
    global latest_frame
    global detected_markers

    camera_matrix, distortion = load_camera_calibration()

    camera = cv.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("[ERROR] Could not open camera.")
        stop_event.set()
        return

    new_camera_matrix = None

    try:
        while not stop_event.is_set():

            success, frame = camera.read()

            if not success:
                time.sleep(0.05)
                continue

            height, width = frame.shape[:2]

            if camera_matrix is not None and distortion is not None:

                if new_camera_matrix is None:
                    new_camera_matrix, _ = cv.getOptimalNewCameraMatrix(
                        camera_matrix,
                        distortion,
                        (width, height),
                        UNDISTORT_ALPHA,
                        (width, height)
                    )

                frame = cv.undistort(
                    frame,
                    camera_matrix,
                    distortion,
                    None,
                    new_camera_matrix
                )

            markers, poses = detect_markers(frame)

            with frame_lock:
                latest_frame = frame.copy()
                detected_markers = markers

            if poses:
                with pose_lock:
                    latest_robot_poses.update(poses)

            time.sleep(0.03)

    finally:
        camera.release()


# ============================================================
# POSE ACCESS
# ============================================================

def get_latest_pose(marker_id):
    with pose_lock:
        pose = latest_robot_poses.get(marker_id)

        if pose is None:
            return None

        pose = dict(pose)

    if time.time() - pose["timestamp"] > POSE_TIMEOUT_S:
        return None

    return pose


def controller_get_navigation_data(robot_marker_id=10, goal_marker_id=7):
    """
    Read poses from camera_worker's detections (no camera access here).
    Returns (robot_pose, goal_pose) as [x_mm, y_mm, theta_rad].
    A missing or stale marker gives None.
    """
    robot = get_latest_pose(robot_marker_id)
    goal = get_latest_pose(goal_marker_id)

    robot_pose = None if robot is None else pose_for_planner(robot)
    goal_pose = None if goal is None else pose_for_planner(goal)

    return robot_pose, goal_pose


# ============================================================
# CONTINUOUS POSE TRANSMISSION
# ============================================================

def pose_stream_worker():
    while not stop_event.is_set():

        if continuous_pose_send:

            pose = get_latest_pose(DEFAULT_ROBOT_ID)

            if pose is not None:
                send_pose_to_esp32(pose)

            robot_pose, goal_pose = controller_get_navigation_data(
                DEFAULT_ROBOT_ID,
                PRINT_GOAL_ID
            )

            print(f"Robot pose: {robot_pose}\nGoal pose: {goal_pose}")

        time.sleep(POSE_STREAM_INTERVAL_S)


# ============================================================
# CAMERA OVERLAY (drawn onto frames shown in the dashboard)
# ============================================================

def annotate_frame(frame, markers):
    """Draw marker circles and labels on a copy of the frame."""

    frame = frame.copy()

    for marker_id, info in markers.items():

        x = int(info["cx"])
        y = int(info["cy"])

        color = (0, 255, 0) if marker_id == DEFAULT_ROBOT_ID else (255, 200, 0)

        cv.circle(frame, (x, y), 14, color, 2)

        pose = info["pose"]

        if pose is not None:
            label = f"ID {marker_id} ({pose['x']:.1f}, {pose['y']:.1f}) cm"
        else:
            label = f"ID {marker_id}"

        cv.putText(
            frame, label, (x + 15, y - 10),
            cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
        )

    return frame



# ============================================================
# DECODER: explains on screen why the robot is not moving
# ============================================================

def diagnose(dash_robot_id, busy):
    """
    Combine everything known (ESP32 /status, the last command and its
    reply, battery, camera) into a verdict and a list of findings.

    Returns (verdict_level, verdict_text, findings) where each finding
    is (level, text) and level is "ok", "warn", "err" or "info".
    """

    now = time.time()
    findings = []

    def add(level, text):
        findings.append((level, text))

    with status_lock:
        st = None if latest_status is None else dict(latest_status)
        st_age = now - latest_status_time if latest_status else None
        st_err = latest_status_error

    with command_lock:
        cmd = None if last_command is None else dict(last_command)
        stop = None if last_stop is None else dict(last_stop)

    link_up = st is not None and st_age is not None and st_age < 4.0

    # ---- 1. Network link -------------------------------------------
    if not link_up:
        why = st_err or "no reply"
        add("err", f"ESP32 NOT REACHABLE at {ESP32_URL} ({why}).")
        add("info", "Fix: same Wi-Fi/hotspot as the PC? new IP (see serial "
                    "monitor)? car powered? Windows firewall?")
    else:
        rssi = st.get("rssi")
        add("ok", f"ESP32 online (uptime {st.get('uptime_s', '?')} s, "
                  f"Wi-Fi {rssi} dBm).")

        if isinstance(rssi, (int, float)) and rssi < -78:
            add("warn", "Wi-Fi signal is weak: commands may be dropped or slow.")

    # ---- 2. Robot ID -----------------------------------------------
    if link_up:
        fw_id = st.get("robot_id")

        if dash_robot_id not in (0, fw_id):
            add("err", f"ID MISMATCH: dashboard robot ID {dash_robot_id} but "
                       f"firmware ID {fw_id}. The car ACKs but IGNORES the command.")
        else:
            add("ok", f"Robot ID matches (firmware {fw_id}).")

        if st.get("cmd_ignored", 0):
            add("warn", f"Firmware ignored {st['cmd_ignored']} command(s) "
                        "meant for a different robot ID.")

    # ---- 3. Last command and its reply -----------------------------
    if cmd is None:
        add("info", "No move command sent yet - press Fwd / a wheel button.")
    else:
        ago = now - cmd["t"]
        head = (
            f"Last cmd: {cmd['label']} speed {cmd['speed']} "
            f"{cmd['dur_ms']} ms ({ago:.0f}s ago)"
        )

        if cmd["ok"]:
            add("ok", f"{head} -> ACK in {cmd['latency_ms']} ms.")

            if cmd["latency_ms"] and cmd["latency_ms"] > 800:
                add("warn", "ACK was slow (>0.8 s): poor Wi-Fi or ESP32 busy.")

            if cmd["dur_ms"] < 80 and cmd["kind"] == "move":
                add("warn", f"Burst only {cmd['dur_ms']} ms: too short to see.")
        elif cmd["error"]:
            add("err", f"{head} -> FAILED: {cmd['error']} (no reply from car).")
        else:
            body = cmd["body"] or "(empty)"
            meaning = {
                "ERR:LOW_BATTERY": "low-battery cutoff is blocking motors",
                "ERR:BAD_DIR": "firmware did not understand the direction",
                "ERR:UNKNOWN_DTYPE": "firmware does not know this command type",
            }
            note = next(
                (v for k, v in meaning.items() if body.startswith(k)),
                "unexpected reply"
            )
            add("err", f"{head} -> HTTP {cmd['http']} '{body}': {note}.")

    # ---- 4. Did the firmware actually run it? ----------------------
    if link_up and cmd is not None and cmd["ok"]:
        ls = st.get("last_sequence", -1)

        if ls < cmd["seq"] and now - cmd["t"] > 1.2 \
                and latest_status_time > cmd["t"] + 0.5:
            add("err", f"Firmware never accepted seq {cmd['seq']} "
                       f"(its last accepted is {ls}): command was ignored.")

        drive_age = st.get("drive_age_ms", -1)
        lp, rp = st.get("left_pwm", 0), st.get("right_pwm", 0)

        if drive_age < 0:
            add("err", "Firmware has NEVER driven the motors since boot.")
        else:
            peak = max(abs(lp), abs(rp))

            if peak == 0:
                add("err", "Firmware applied motor PWM 0 / 0: speed was scaled "
                           "to zero (battery cutoff or speed setting).")
            else:
                add("ok", f"Motors last driven: left {lp:+d}, right {rp:+d} "
                          f"PWM ({drive_age / 1000:.1f}s ago).")

                if peak < 100:
                    add("warn", f"PWM {peak} is low: motors may not overcome "
                                "friction. Raise MOVE_SPEED.")

            add("info", f"Speed scale {st.get('speed_scale', 1.0):.2f}x "
                        f"(constant-speed vs battery), moving="
                        f"{st.get('moving')}.")

    # ---- 5. Battery and driver -------------------------------------
    if link_up:
        volts = st.get("battery_v", 0.0)
        pct = battery_percent(volts)

        if st.get("low_battery"):
            add("err", f"LOW-BATTERY CUTOFF active at {volts:.2f} V: motors "
                       "disabled until above 5.3 V.")
        elif volts < 3.0:
            add("warn", "Battery sensor reads ~0 V: divider/battery not "
                        "connected (USB only) - motors have no power.")
        else:
            add("ok", f"Battery {volts:.2f} V ({pct:.0f}%).")

            if pct < 20:
                add("warn", "Battery below 20%: motors may be weak.")

        if st.get("stby") == 0:
            add("err", "Motor driver STBY pin is LOW: TB6612 is in standby "
                       "(cutoff, or GPIO 23 wiring).")
        else:
            add("ok", "Motor driver STBY pin is HIGH (driver enabled).")

        if st.get("cmd_blocked", 0):
            add("warn", f"{st['cmd_blocked']} command(s) were blocked by the "
                        "low-battery cutoff.")

    # ---- 6. PC side ------------------------------------------------
    if busy:
        add("warn", "PC is BUSY with another command (goto/push/move): new "
                    "buttons are refused. Press STOP.")

    if stop is not None and not stop["ok"]:
        add("warn", "Last STOP command failed - car may still be running.")

    robot = get_latest_pose(dash_robot_id)

    if robot is None:
        add("warn", f"Camera: robot marker {dash_robot_id} not visible - "
                    "goto/push cannot run (manual drive still works).")
    else:
        add("ok", f"Camera sees robot at ({robot['x']:.1f}, {robot['y']:.1f}) cm.")

    if world_homography is None:
        add("warn", "Camera: corner markers 0-3 not all seen yet, so there "
                    "is no map for navigation.")

    # ---- Verdict ---------------------------------------------------
    errors = [t for l, t in findings if l == "err"]
    warns = [t for l, t in findings if l == "warn"]

    if errors:
        verdict = ("err", "WHY NOT MOVING: " + errors[0])
    elif cmd is None:
        verdict = ("info", "Waiting for a command. Everything checked so far is OK.")
    elif warns:
        verdict = ("warn", "Possible issue: " + warns[0])
    else:
        verdict = (
            "ok",
            "Commands reach the car and the firmware drives the motors. If "
            "the wheels still do not turn: check motor power (TB6612 VM), "
            "GND, PWMA/PWMB and AIN/BIN wiring."
        )

    return verdict[0], verdict[1], findings


DIAG_COLORS = {                       # BGR
    "ok": (90, 200, 90),
    "warn": (0, 190, 255),
    "err": (70, 70, 255),
    "info": (210, 210, 210)
}


def wrap_text(text, width):
    """Split text into lines of at most `width` characters."""

    words, lines, line = text.split(), [], ""

    for word in words:
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()

    if line:
        lines.append(line)

    return lines or [""]


def draw_diagnostics(frame, verdict, findings):
    """Draw the decoder panel on the (already resized) video frame."""

    height, width = frame.shape[:2]

    scale = 0.45 if width >= 560 else 0.38
    line_h = int(22 * scale / 0.45)
    char_w = 8.2 * scale / 0.45
    max_chars = max(20, int((width - 40) / char_w))

    rows = []                                   # (color, text)

    level, text = verdict
    for i, part in enumerate(wrap_text(text, max_chars - 2)):
        rows.append((DIAG_COLORS[level], ("> " if i == 0 else "  ") + part, True))

    for level, text in findings:
        mark = {"ok": "[ok] ", "warn": "[!] ", "err": "[X] ", "info": "[i] "}[level]
        for i, part in enumerate(wrap_text(text, max_chars - 6)):
            rows.append((DIAG_COLORS[level], (mark if i == 0 else "     ") + part, False))

    # Keep the panel inside the frame.
    max_rows = max(3, (height - 20) // line_h)
    rows = rows[:max_rows]

    panel_h = line_h * len(rows) + 12
    overlay = frame.copy()
    cv.rectangle(overlay, (6, 6), (width - 6, 6 + panel_h), (0, 0, 0), -1)
    cv.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

    y = 6 + line_h
    for color, text, bold in rows:
        cv.putText(
            frame, text, (14, y), cv.FONT_HERSHEY_SIMPLEX,
            scale, color, 2 if bold else 1, cv.LINE_AA
        )
        y += line_h

    return frame


# ============================================================
# NAVIGATION UTILITIES
# ============================================================

def wrap_angle(angle):
    while angle > math.pi:
        angle -= 2 * math.pi

    while angle < -math.pi:
        angle += 2 * math.pi

    return angle


def navigation_cancelled():
    return stop_event.is_set() or navigation_cancel_event.is_set()


# ============================================================
# C++ A* PATH PLANNING
# ============================================================

def generate_cpp_path(robot_id, robot_pose, target_id, target_pose):
    """
    Generate a route using the C++ A* planner.

    Input coordinates: mm
    Returned waypoint coordinates: mm
    Heading: radians
    """

    start = pose_for_planner(robot_pose)
    goal = pose_for_planner(target_pose)

    print("\n========== C++ PLANNER INPUT ==========")
    print("Map:", MAP_SIZE_MM)
    print("Robot:", robot_id, start)
    print("Target:", target_id, goal)

    # Validate coordinates before sending them to C++.
    for label, pose in (("Robot", start), ("Target", goal)):
        if not all(math.isfinite(v) for v in pose):
            raise RuntimeError(f"{label} pose contains invalid coordinates.")

        for axis, name in enumerate(("X", "Y")):
            if not 0 <= pose[axis] <= MAP_SIZE_MM[axis]:
                raise RuntimeError(
                    f"{label} {name} coordinate {pose[axis]:.1f} mm is "
                    f"outside the map (0 to {MAP_SIZE_MM[axis]} mm)."
                )

    # Initialize the planner for one robot.
    planner.Planner_Init(1)

    result = planner.Planner_GeneratePaths(
        [float(MAP_SIZE_MM[0]), float(MAP_SIZE_MM[1])],
        [start],
        [goal]
    )

    if result != 0:
        raise RuntimeError(
            f"C++ path planning failed. Return code: {result}"
        )

    paths = planner.Planner_GetPaths()

    if not paths or not paths[0]:
        raise RuntimeError("C++ planner returned an empty path.")

    path = paths[0]

    print("\n========== C++ A* PATH ==========")

    for index, point in enumerate(path):
        print(index, point)

    return path


# ============================================================
# FOLLOW THE C++ PATH
# ============================================================

def follow_cpp_path(robot_id, path, goal_x, goal_y, set_status):
    """
    Follow C++ A* waypoints using live camera feedback.

    Path format:
        [x_mm, y_mm, theta_rad, time, tag]

    Camera pose:
        x, y in centimetres
        theta in degrees (converted to radians here)

    Returns True when the robot is near the goal (cm), or every
    waypoint was handled.
    """

    try:
        set_status(f"Following A* path with {len(path)} waypoints.")

        for waypoint_index, waypoint in enumerate(path):

            if len(waypoint) < 5:
                print("[NAV] Invalid waypoint:", waypoint)
                continue

            # Planner millimetres to centimetres.
            target_x_cm = float(waypoint[0]) / 10.0
            target_y_cm = float(waypoint[1]) / 10.0

            tolerance = (
                FINAL_WAYPOINT_TOLERANCE_CM
                if waypoint_index == len(path) - 1
                else WAYPOINT_TOLERANCE_CM
            )

            set_status(
                f"Following waypoint {waypoint_index + 1}/{len(path)}"
            )

            waypoint_start_time = time.monotonic()

            print(
                f"\n[NAV] Waypoint {waypoint_index + 1}/{len(path)} "
                f"-> X={target_x_cm:.2f} cm, Y={target_y_cm:.2f} cm"
            )

            while True:

                if navigation_cancelled():
                    set_status("Navigation cancelled.")
                    return False

                if time.monotonic() - waypoint_start_time > MAX_WAYPOINT_TIME_S:
                    set_status(
                        f"Waypoint {waypoint_index + 1} timed out. "
                        "Robot stopped."
                    )
                    return False

                pose = get_latest_pose(robot_id)

                if pose is None:
                    send_stop(robot_id)
                    set_status("Robot pose lost. Waiting for camera...")
                    time.sleep(0.2)
                    continue

                # Near the goal: skip any remaining waypoints.
                goal_distance = math.hypot(
                    goal_x - pose["x"], goal_y - pose["y"]
                )

                if goal_distance <= GOAL_CAPTURE_CM:
                    print(
                        f"[NAV] Near goal ({goal_distance * 10:.1f} mm). "
                        "Starting final approach."
                    )
                    return True

                dx = target_x_cm - pose["x"]
                dy = target_y_cm - pose["y"]
                distance = math.hypot(dx, dy)

                if distance <= tolerance:
                    send_stop(robot_id)

                    print(
                        f"[NAV] Waypoint {waypoint_index + 1} reached. "
                        f"Distance={distance:.2f} cm"
                    )
                    break

                current_theta = math.radians(pose["theta"])
                desired_theta = math.atan2(dy, dx)
                angle_error = wrap_angle(desired_theta - current_theta)

                print(
                    f"[NAV] Robot={robot_id} | "
                    f"Waypoint={waypoint_index + 1}/{len(path)} | "
                    f"Distance={distance:.2f} cm | "
                    f"Current heading={current_theta:.3f} rad | "
                    f"Desired heading={desired_theta:.3f} rad | "
                    f"Error={angle_error:.3f} rad"
                )

                # Turn first, then move forward.
                if abs(angle_error) > ANGLE_TOLERANCE_RAD:
                    direction = (
                        TURN_POSITIVE if angle_error > 0 else TURN_NEGATIVE
                    )
                    ok = send_motion(
                        robot_id, direction, TURN_SPEED, TURN_BURST_MS
                    )
                else:
                    ok = send_motion(
                        robot_id, "f", MOVE_SPEED, FORWARD_BURST_MS
                    )

                if not ok:
                    set_status("ESP32 communication failed. Robot stopped.")
                    return False

                # Give the robot time to move and the camera
                # time to update its position.
                time.sleep(0.15)

        return True

    finally:
        send_stop(robot_id)


# ============================================================
# FINAL APPROACH (within 5 mm)
# ============================================================

def final_approach(robot_id, goal_x, goal_y, set_status):
    """
    Creep until the robot marker centre is within GOAL_TOLERANCE_CM
    of the goal marker centre. Coordinates are in centimetres.
    """

    deadline = time.monotonic() + APPROACH_TIMEOUT_S
    last_move_end = 0.0
    distance = None

    try:
        while time.monotonic() < deadline:

            if navigation_cancelled():
                set_status("Navigation cancelled.")
                return False

            pose = get_latest_pose(robot_id)

            # Only act on a camera reading taken after the last pulse.
            if pose is None or pose["timestamp"] <= last_move_end:
                time.sleep(0.05)
                continue

            dx = goal_x - pose["x"]
            dy = goal_y - pose["y"]
            distance = math.hypot(dx, dy)

            print(f"[APPROACH] Distance={distance * 10:.1f} mm")

            if distance <= GOAL_TOLERANCE_CM:
                set_status(f"Reached goal: {distance * 10:.1f} mm away.")
                return True

            error = wrap_angle(
                math.atan2(dy, dx) - math.radians(pose["theta"])
            )
            move = "f"

            # Goal is behind (overshoot): reverse instead of turning round.
            if abs(error) > math.pi / 2:
                error = wrap_angle(error - math.pi)
                move = "b"

            if abs(error) > ANGLE_TOLERANCE_RAD:
                move = TURN_POSITIVE if error > 0 else TURN_NEGATIVE

            if not send_motion(
                robot_id, move, APPROACH_SPEED, APPROACH_PULSE_MS
            ):
                set_status("ESP32 communication failed. Robot stopped.")
                return False

            time.sleep(APPROACH_PULSE_MS / 1000 + APPROACH_SETTLE_S)
            last_move_end = time.time()

        left = "" if distance is None else f" ({distance * 10:.1f} mm away)"
        set_status(f"Final approach timed out{left}.")
        return False

    finally:
        send_stop(robot_id)


# ============================================================
# PALLET PUSHING
# ============================================================

def segment_distance(px, py, ax, ay, bx, by):
    """Shortest distance from point P to the segment A-B."""

    abx, aby = bx - ax, by - ay
    length2 = abx * abx + aby * aby

    if length2 == 0:
        return math.hypot(px - ax, py - ay)

    t = ((px - ax) * abx + (py - ay) * aby) / length2
    t = max(0.0, min(1.0, t))

    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def inside_map(x_cm, y_cm):
    margin = MAP_EDGE_MARGIN_CM

    return (
        margin <= x_cm <= MAP_SIZE_MM[0] / 10.0 - margin
        and margin <= y_cm <= MAP_SIZE_MM[1] / 10.0 - margin
    )


def plan_staging_route(robot, pallet, goal):
    """
    Route (cm) to the point directly behind the pallet, on the line
    from the target through the pallet. Where the straight line would
    hit the pallet, the robot circles around it instead.

    Returns a list of (x_cm, y_cm, tolerance_cm).
    """

    px, py = pallet
    rx, ry = robot

    dx, dy = goal[0] - px, goal[1] - py
    distance = math.hypot(dx, dy)

    if distance < 1e-6:
        raise RuntimeError("Pallet and target are at the same place.")

    ux, uy = dx / distance, dy / distance

    radius = ROBOT_HALF_LENGTH_CM + PALLET_SIZE_CM / 2.0 + STAGE_MARGIN_CM

    stage = (px - ux * radius, py - uy * radius)

    if not inside_map(*stage):
        raise RuntimeError(
            "The pallet is too close to the map edge for the robot "
            "to get behind it."
        )

    # Straight line is fine if it stays well clear of the pallet.
    if (
        math.hypot(rx - px, ry - py) > radius
        and segment_distance(px, py, rx, ry, stage[0], stage[1])
        >= radius * 0.85
    ):
        return [(stage[0], stage[1], STAGE_TOLERANCE_CM)]

    # Otherwise move onto a circle round the pallet (the stage point
    # is on that circle) and follow it to the stage point.
    robot_angle = math.atan2(ry - py, rx - px)
    stage_angle = math.atan2(-uy, -ux)
    shortest = wrap_angle(stage_angle - robot_angle)
    longest = shortest - math.copysign(2 * math.pi, shortest)

    for sweep in (shortest, longest):
        steps = max(1, math.ceil(abs(sweep) / math.radians(30)))

        points = [
            (
                px + radius * math.cos(robot_angle + sweep * k / steps),
                py + radius * math.sin(robot_angle + sweep * k / steps)
            )
            for k in range(steps + 1)
        ]

        if all(inside_map(x, y) for x, y in points):
            route = [(x, y, WAYPOINT_TOLERANCE_CM) for x, y in points[:-1]]
            route.append((stage[0], stage[1], STAGE_TOLERANCE_CM))
            return route

    raise RuntimeError(
        "Cannot get around the pallet without leaving the map."
    )


def drive_to_point(robot_id, x_cm, y_cm, tolerance_cm, set_status):
    """Turn, then drive (in short bursts) to a point. Centimetres."""

    start = time.monotonic()

    while True:

        if navigation_cancelled():
            set_status("Navigation cancelled.")
            return False

        if time.monotonic() - start > MAX_WAYPOINT_TIME_S:
            set_status("Timed out moving to the pallet. Robot stopped.")
            return False

        pose = get_latest_pose(robot_id)

        if pose is None:
            send_stop(robot_id)
            set_status("Robot pose lost. Waiting for camera...")
            time.sleep(0.2)
            continue

        dx = x_cm - pose["x"]
        dy = y_cm - pose["y"]
        distance = math.hypot(dx, dy)

        if distance <= tolerance_cm:
            send_stop(robot_id)
            return True

        error = wrap_angle(
            math.atan2(dy, dx) - math.radians(pose["theta"])
        )

        if abs(error) > ANGLE_TOLERANCE_RAD:
            direction = TURN_POSITIVE if error > 0 else TURN_NEGATIVE
            ok = send_motion(robot_id, direction, TURN_SPEED, TURN_BURST_MS)
        else:
            ok = send_motion(robot_id, "f", MOVE_SPEED, FORWARD_BURST_MS)

        if not ok:
            set_status("ESP32 communication failed. Robot stopped.")
            return False

        time.sleep(0.15)


def push_pallet(robot_id, pallet_id, waypoints, goal_x, goal_y, set_status):
    """
    Push the pallet along the waypoints (cm) to the goal with the
    robot's front, in slow pulses, until the two marker centres are
    within PUSH_TOLERANCE_CM.

    Returns (result, distance_cm). result is one of:
        done, cancelled, lost, stalled, restage, timeout
    """

    deadline = time.monotonic() + PUSH_TIMEOUT_S
    last_action = 0.0
    best = None
    no_progress = 0
    lost_since = None
    distance = None
    progress = 0

    try:
        while time.monotonic() < deadline:

            if navigation_cancelled():
                return "cancelled", distance

            robot = get_latest_pose(robot_id)
            pallet = get_latest_pose(pallet_id)

            if robot is None or pallet is None:
                if lost_since is None:
                    lost_since = time.monotonic()
                    send_stop(robot_id)
                    set_status("Robot or pallet marker lost. Waiting...")

                if time.monotonic() - lost_since > PUSH_LOST_TIMEOUT_S:
                    return "lost", distance

                time.sleep(0.1)
                continue

            lost_since = None

            # Only act on camera readings taken after the last pulse.
            if min(robot["timestamp"], pallet["timestamp"]) <= last_action:
                time.sleep(0.05)
                continue

            dx = goal_x - pallet["x"]
            dy = goal_y - pallet["y"]
            distance = math.hypot(dx, dy)

            print(f"[PUSH] Pallet to target: {distance * 10:.1f} mm")

            if distance <= PUSH_TOLERANCE_CM:
                return "done", distance

            # Push toward the first waypoint that is still further
            # ahead of the pallet than the lookahead distance.
            while progress < len(waypoints) - 1 and math.hypot(
                waypoints[progress][0] - pallet["x"],
                waypoints[progress][1] - pallet["y"]
            ) <= PUSH_LOOKAHEAD_CM:
                progress += 1

            vx = waypoints[progress][0] - pallet["x"]
            vy = waypoints[progress][1] - pallet["y"]
            length = math.hypot(vx, vy)

            if length < 1e-6:
                vx, vy, length = dx, dy, distance

            ux, uy = vx / length, vy / length

            # Robot position relative to the pallet, split into
            # "along the push line" and "sideways".
            rx = robot["x"] - pallet["x"]
            ry = robot["y"] - pallet["y"]
            along = rx * ux + ry * uy
            sideways = abs(rx * uy - ry * ux)

            if along > 0:
                set_status("Robot is beside or past the pallet. Repositioning.")
                return "restage", distance

            if sideways > PUSH_MAX_SIDEWAYS_CM:
                set_status("Robot drifted off the push line. Repositioning.")
                return "restage", distance

            # Aim at a point on the push line just beyond the pallet.
            # This also steers the robot back onto the line.
            aim_x = pallet["x"] + ux * PUSH_AIM_AHEAD_CM
            aim_y = pallet["y"] + uy * PUSH_AIM_AHEAD_CM

            error = wrap_angle(
                math.atan2(aim_y - robot["y"], aim_x - robot["x"])
                - math.radians(robot["theta"])
            )

            if abs(error) > PUSH_HEADING_TOL_RAD:
                direction = TURN_POSITIVE if error > 0 else TURN_NEGATIVE
                ok = send_motion(
                    robot_id, direction, TURN_SPEED, PUSH_TURN_PULSE_MS
                )
            else:
                ok = send_motion(
                    robot_id, "f", PUSH_SPEED, PUSH_PULSE_MS
                )

                # Progress is only judged on forward pushes.
                if best is None or distance < best - 0.05:
                    best = distance
                    no_progress = 0
                else:
                    no_progress += 1

                if no_progress >= PUSH_STALL_PULSES:
                    return "stalled", distance

            if not ok:
                set_status("ESP32 communication failed. Robot stopped.")
                return "lost", distance

            time.sleep(PUSH_PULSE_MS / 1000.0 + PUSH_SETTLE_S)
            last_action = time.time()

        return "timeout", distance

    finally:
        send_stop(robot_id)


def plan_push_waypoints(pallet, goal):
    """
    Waypoints (cm) for the pallet to travel from where it is to the
    goal, from the C++ planner. Falls back to a straight line.
    """

    try:
        path = generate_cpp_path(
            0,
            {"x": pallet[0], "y": pallet[1], "theta": 0.0},
            0,
            {"x": goal[0], "y": goal[1], "theta": 0.0}
        )

        points = [(float(w[0]) / 10.0, float(w[1]) / 10.0) for w in path]

    except Exception as exc:
        print("[PUSH] Planner not used, going straight:", exc)
        points = []

    if not points:
        points = [goal]

    points.append(goal)

    return points


def approach_pallet(robot_id, pallet_id, set_status):
    """
    Drive in a straight line at the pallet until the robot front is
    nearly touching it. Returns True once there.
    """

    contact = (
        ROBOT_HALF_LENGTH_CM + PALLET_SIZE_CM / 2.0 + CONTACT_MARGIN_CM
    )

    start = time.monotonic()
    last_action = 0.0

    try:
        while True:

            if navigation_cancelled():
                set_status("Navigation cancelled.")
                return False

            if time.monotonic() - start > MAX_WAYPOINT_TIME_S:
                set_status("Timed out driving to the pallet. Robot stopped.")
                return False

            robot = get_latest_pose(robot_id)
            pallet = get_latest_pose(pallet_id)

            if robot is None or pallet is None:
                send_stop(robot_id)
                set_status("Robot or pallet marker lost. Waiting...")
                time.sleep(0.2)
                continue

            if min(robot["timestamp"], pallet["timestamp"]) <= last_action:
                time.sleep(0.03)
                continue

            dx = pallet["x"] - robot["x"]
            dy = pallet["y"] - robot["y"]
            distance = math.hypot(dx, dy)

            if distance <= contact:
                return True

            error = wrap_angle(
                math.atan2(dy, dx) - math.radians(robot["theta"])
            )

            near = distance <= contact + PUSH_SLOW_ZONE_CM

            if abs(error) > ANGLE_TOLERANCE_RAD:
                direction = TURN_POSITIVE if error > 0 else TURN_NEGATIVE
                ok = send_motion(
                    robot_id, direction, TURN_SPEED, TURN_BURST_MS
                )
            elif near:
                ok = send_motion(
                    robot_id, "f", PUSH_SPEED, PUSH_PULSE_MS
                )
            else:
                ok = send_motion(
                    robot_id, "f", MOVE_SPEED, FORWARD_BURST_MS
                )

            if not ok:
                set_status("ESP32 communication failed. Robot stopped.")
                return False

            time.sleep(0.15)
            last_action = time.time()

    finally:
        send_stop(robot_id)


def push_pallet_worker(robot_id, pallet_id, target_id, set_status):
    """
    Go round to the far side of the pallet, line up with the target,
    then push the pallet until its marker is on the target marker.
    """

    if pallet_id not in PALLET_IDS:
        set_status(f"Pallet ID must be one of {list(PALLET_IDS)}.")
        return

    if len({robot_id, pallet_id, target_id}) != 3:
        set_status("Robot, pallet and target IDs must all be different.")
        return

    navigation_cancel_event.clear()

    try:
        robot = get_latest_pose(robot_id)
        pallet = get_latest_pose(pallet_id)
        target = get_latest_pose(target_id)

        for name, marker_id, pose in (
            ("Robot", robot_id, robot),
            ("Pallet", pallet_id, pallet),
            ("Target", target_id, target)
        ):
            if pose is None:
                raise RuntimeError(
                    f"{name} marker {marker_id} is not visible or is stale."
                )

        # Saved now: the pallet will cover the target marker at the end.
        goal_x, goal_y = target["x"], target["y"]

        print("\n========== PUSH COMMAND ==========")
        print(f"Robot {robot_id}, pallet {pallet_id}, target {target_id}")

        for attempt in range(PUSH_MAX_REPOSITIONS + 1):

            robot = get_latest_pose(robot_id)
            pallet = get_latest_pose(pallet_id)

            if robot is None or pallet is None:
                raise RuntimeError("Robot or pallet marker lost.")

            if attempt == 0:
                # Straight line to the pallet.
                set_status("Driving straight to the pallet.")

                if not approach_pallet(robot_id, pallet_id, set_status):
                    return

            else:
                # Retry: go round to the far side first.
                try:
                    route = plan_staging_route(
                        (robot["x"], robot["y"]),
                        (pallet["x"], pallet["y"]),
                        (goal_x, goal_y)
                    )
                except RuntimeError as exc:
                    set_status(
                        f"Stopped {distance * 10:.1f} mm from the target. "
                        f"Cannot reposition: {exc}"
                    )
                    return

                for index, (x, y, tolerance) in enumerate(route):
                    set_status(
                        f"Moving behind the pallet ({index + 1}/{len(route)})"
                    )

                    if not drive_to_point(
                        robot_id, x, y, tolerance, set_status
                    ):
                        return

            pallet = get_latest_pose(pallet_id)

            if pallet is None:
                raise RuntimeError("Pallet marker lost.")

            waypoints = plan_push_waypoints(
                (pallet["x"], pallet["y"]), (goal_x, goal_y)
            )

            set_status(
                f"Pushing the pallet along {len(waypoints)} waypoints."
            )

            result, distance = push_pallet(
                robot_id, pallet_id, waypoints, goal_x, goal_y, set_status
            )

            left = (
                "" if distance is None else f" ({distance * 10:.1f} mm left)"
            )

            if result == "done":
                set_status(
                    f"Pallet delivered: {distance * 10:.1f} mm from target."
                )
                return

            if result == "restage":
                continue

            messages = {
                "cancelled": "Navigation cancelled.",
                "lost": "Lost sight of a marker. Robot stopped.",
                "stalled": "Pallet stopped getting closer" + left + ".",
                "timeout": "Pushing timed out" + left + "."
            }

            set_status(messages.get(result, result))
            return

        set_status("Could not line up with the pallet. Robot stopped.")

    except Exception as exc:
        print("[PUSH ERROR]", exc)
        set_status(f"Push error: {exc}")

    finally:
        send_stop(robot_id)


# ============================================================
# GOTO COMMAND WORKER
# ============================================================

def goto_marker_worker(robot_id, target_id, set_status):
    """
    Plan an A* path to a target marker, follow it, then
    creep to within 5 mm of the marker.
    """

    if robot_id == target_id:
        set_status("Robot ID and target ID cannot be the same.")
        return

    navigation_cancel_event.clear()

    try:
        set_status(
            f"Planning route: robot {robot_id} -> marker {target_id}"
        )

        print("\n========== GOTO COMMAND ==========")
        print(f"Robot ID: {robot_id}")
        print(f"Selected target ID: {target_id}")

        # Read both poses once. The goal is saved here because the
        # robot may cover the goal marker when it arrives.
        robot_pose = get_latest_pose(robot_id)
        target_pose = get_latest_pose(target_id)

        if robot_pose is None:
            raise RuntimeError(
                f"Robot marker {robot_id} is not visible or is stale."
            )

        if target_pose is None:
            raise RuntimeError(
                f"Target marker {target_id} is not visible or is stale."
            )

        path = generate_cpp_path(
            robot_id, robot_pose, target_id, target_pose
        )

        if navigation_cancelled():
            set_status("Navigation cancelled.")
            return

        arrived = follow_cpp_path(
            robot_id,
            path,
            target_pose["x"],
            target_pose["y"],
            set_status
        )

        if arrived:
            final_approach(
                robot_id,
                target_pose["x"],
                target_pose["y"],
                set_status
            )

    except Exception as exc:
        print("[NAVIGATION ERROR]", exc)
        set_status(f"Navigation error: {exc}")

    finally:
        send_stop(robot_id)


# ============================================================
# ENTRY POINT (kept so `python robotcontrol.py` still works)
# ============================================================

if __name__ == "__main__":
    import sys

    # Make dashboard.py's "import robotcontrol" reuse THIS module
    # instead of loading a second copy with separate state.
    sys.modules.setdefault("robotcontrol", sys.modules[__name__])

    import dashboard
    dashboard.main()