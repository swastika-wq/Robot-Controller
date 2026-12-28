import math
import random
import socket
import sys
import time
import threading
from pathlib import Path
from urllib.parse import urlparse

import cv2 as cv
import numpy as np
import requests
import esp32_discovery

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

# One entry per robot. The number is BOTH the firmware ROBOT_ID and the
# ArUco marker on top of that car. IP addresses are found automatically.
ROBOT_IDS = (10, 11, 12)
DEFAULT_ROBOT_ID = ROBOT_IDS[0]

# Starting values for the dashboard table (editable there)
DEFAULT_TARGETS = {10: 7, 11: 8, 12: 9}
DEFAULT_PALLETS = {10: 4, 11: 5, 12: 6}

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

# Robots whose l/r turn commands physically turn the OPPOSITE way to the
# convention below. With the UDP firmware the left/right mapping is fixed
# INSIDE the firmware (MOTORS_SWAPPED), so this should stay EMPTY.
# Test per robot: dashboard "Left wheel" button must spin the car's LEFT
# wheel. If a robot still turns AWAY from its target, flip its
# MOTORS_SWAPPED in the firmware (preferred) or add its id here.
TURN_SWAPPED_ROBOTS = set()

# Manual buttons / keys / f-b-l-r console commands. The firmware now takes
# real wheel speeds: "l" = car turns LEFT (left wheel back, right forward),
# "r" = car turns RIGHT. So this is the identity map.
MANUAL_DIRECTION_MAP = {
    "f": "f",
    "b": "b",
    "l": "l",
    "r": "r"
}

# Battery: 8.4 V is a full pack = 100 %
BATTERY_FULL_V = 8.4
BATTERY_EMPTY_V = 6.2      # firmware cutoff voltage = 0 %


def battery_percent(volts):
    """Battery charge in percent: 6.2 V (cutoff) = 0 %, 8.4 V = 100 %
    (same formula as the firmware's battery_pct)."""

    pct = (float(volts) - BATTERY_EMPTY_V) / (BATTERY_FULL_V - BATTERY_EMPTY_V)
    return max(0.0, min(100.0, pct * 100.0))

# Movement settings
MOVE_SPEED = 250
TURN_SPEED = 220

FORWARD_BURST_MS = 140
TURN_BURST_MS = 100

# Command used when the angle error is positive. The camera heading grows
# CLOCKWISE on screen (image y points down), so a positive error means the
# target is to the robot's RIGHT -> turn right.
# If the robot turns AWAY from its target, swap these two values.
TURN_POSITIVE = "r"
TURN_NEGATIVE = "l"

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
PALLET_IDS = (4, 5, 6)          # marker IDs on the pallets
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

# Robots keep this far apart (marker centre to marker centre) while
# driving automatically. A robot waits if another one is ahead of it.
SAFE_DISTANCE_CM = 15.0
SAFE_CONE_RAD = math.radians(30)    # "ahead" = within this angle

# Two robots that block each other would wait forever. After this long
# the robot with the lower ID drives on carefully; the other one waits
# twice as long before it does the same.
BLOCKED_WAIT_S = 4.0

# Targets of robots started together must be at least this far apart
# (cars are about 10 cm long, so 10 cm is the physical minimum).
TARGET_MIN_GAP_CM = 15.0

# Path planning for several robots started together:
#   False = plan every robot on its own, the others stand still in the
#           planner (same case as a single robot, which works reliably).
#   True  = plan all robots jointly in one C++ call.
JOINT_PLANNING = True
PLANNER_TIMEOUT_S = 15.0            # give up if the C++ planner hangs

# Connection monitoring
STATUS_INTERVAL_S = 1.0
STATUS_TIMEOUT_S = 2.0
STATUS_FAILS = 4                    # missed checks before "disconnected"
SCAN_PAUSE_S = 3.0


# Camera feedback timeout
POSE_TIMEOUT_S = 1.5

# Communication
ACK_TIMEOUT = (1.5, 3.0)            # HTTP only (status / ping / stuck / pose)
POSE_STREAM_INTERVAL_S = 0.30
MIN_COMMAND_GAP_S = 0.15            # pause after each drive burst (camera settle)

# UDP link to the robots (must match the firmware)
UDP_CMD_PORT = 8888                 # PC -> robot : CMD / BURST / CFG / HELLO
UDP_TEL_PORT = 8889                 # robot -> PC : TEL,<id>,<volts>
MAX_BURST_MS = 5000                 # firmware caps bursts at this too
STOP_REPEATS = 2                    # stop packets sent back to back (UDP can drop)
TELEMETRY_FRESH_S = 1.5             # use UDP battery value if newer than this

# Constant-speed compensation is done ON THE ROBOT (it knows its live
# voltage). Python never scales PWM itself. These values are pushed to every
# robot automatically (and re-pushed after a robot reboot).
CONSTANT_SPEED = True
V_REF = 6.6
MIN_PWM = 0                         # motor deadband; 0 = off, try 40-80 if the wheels stall

# The firmware does not use the camera pose, so the HTTP pose stream is OFF
# by default. It only added load to the ESP32's web server.
POSE_STREAM_ENABLED = False

UNDISTORT_ALPHA = 0.5


# ============================================================
# SHARED STATE
# ============================================================

stop_event = threading.Event()
cancel_events = {rid: threading.Event() for rid in ROBOT_IDS}

frame_lock = threading.Lock()
pose_lock = threading.Lock()
request_locks = {rid: threading.Lock() for rid in ROBOT_IDS}
planner_lock = threading.Lock()
sequence_lock = threading.Lock()
homography_lock = threading.Lock()

world_homography = None
latest_frame = None
detected_markers = {}
latest_robot_poses = {}

sequence_number = 0
continuous_pose_send = POSE_STREAM_ENABLED

wait_started = {}        # robot_id -> when it started waiting for another robot
active_robots = set()   # robots currently driving automatically

# Stuck recovery (random walk)
STUCK_WINDOW_S = 10.0            # no progress for this long = stuck
STUCK_PROGRESS_CM = 0.7          # closer than the best distance by this = progress
STUCK_MAX_RECOVERIES = 4         # random walks per waypoint before giving up
RANDOM_WALK_STEPS = 5            # turn + move cycles per random walk
RANDOM_WALK_TURN_BURSTS = (1, 4)  # random number of turn bursts per step
RANDOM_WALK_MOVE_BURSTS = (2, 4)  # random number of move bursts per step
RANDOM_WALK_BACK_PROB = 0.4      # chance a step reverses instead of going forward
STUCK_REPORT_TTL_S = 90.0        # how long the dashboard decoder shows a report
STUCK_SEND_TIMEOUT = (1.0, 2.0)  # connect, read timeout for the /stuck POST

stuck_lock = threading.Lock()
stuck_reports = {}               # robot_id -> {"t", "code", "lines", "text"}
stuck_counts = {}                # robot_id -> number of reports so far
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
last_command = {}        # robot_id -> last move / motor-test command
last_stop = {}           # robot_id -> last stop command

status_lock = threading.Lock()
robot_urls = {}          # robot_id -> "http://ip"   (connected robots only)
latest_status = {}       # robot_id -> (time, /status JSON)
latest_status_error = {} # robot_id -> text
status_fails = {}


def robot_url(robot_id):
    with status_lock:
        return robot_urls.get(robot_id)


def connected_robots():
    with status_lock:
        return sorted(robot_urls)


def register_robot(robot_id, url, status):
    """Called by discovery when a board answers."""

    if robot_id not in ROBOT_IDS:
        print(f"[DISCOVERY] {url} has unknown robot_id {robot_id}.")
        return

    with status_lock:
        old = robot_urls.get(robot_id)

        if old is not None and old != url and not status_fails.get(robot_id):
            print(
                f"[DISCOVERY WARNING] {old} and {url} both use "
                f"robot_id {robot_id}."
            )
            return

        robot_urls[robot_id] = url
        latest_status[robot_id] = (time.time(), status)
        latest_status_error[robot_id] = ""
        status_fails[robot_id] = 0

    print(f"[CONNECTED] Robot {robot_id} at {url}")


def set_esp32_address(robot_id, text):
    """Set one robot's address by hand."""

    text = text.strip().rstrip("/")

    if not text or robot_id not in ROBOT_IDS:
        return False

    if not text.startswith("http"):
        text = "http://" + text

    with status_lock:
        robot_urls[robot_id] = text
        latest_status.pop(robot_id, None)
        status_fails[robot_id] = 0

    return True


def check_robot(robot_id):
    """Read /status once and update the connection state."""

    url = robot_url(robot_id)

    if url is None:
        return None

    data = esp32_discovery.get_status(url, STATUS_TIMEOUT_S)

    with status_lock:
        if robot_urls.get(robot_id) != url:
            return None

        if data is not None and data["robot_id"] == robot_id:
            latest_status[robot_id] = (time.time(), data)
            latest_status_error[robot_id] = ""
            status_fails[robot_id] = 0
            return data

        status_fails[robot_id] = status_fails.get(robot_id, 0) + 1
        latest_status_error[robot_id] = (
            "no reply" if data is None
            else f"that address is robot {data['robot_id']}"
        )

        if data is not None or status_fails[robot_id] >= STATUS_FAILS:
            print(f"[DISCONNECTED] Robot {robot_id} ({url})")
            del robot_urls[robot_id]
            latest_status.pop(robot_id, None)

    return None


def _status_worker(robot_id):
    while not stop_event.is_set():
        if robot_url(robot_id) is not None:
            send_udp(robot_id, "HELLO")     # lets the robot learn our IP
        data = check_robot(robot_id)
        sync_robot_config(robot_id, data)
        time.sleep(STATUS_INTERVAL_S)


def _scan_worker():
    while not stop_event.is_set():

        with status_lock:
            known = set(robot_urls.values())
            complete = len(robot_urls) == len(ROBOT_IDS)

        if not complete:
            esp32_discovery.discover(on_found=register_robot, skip=known)

        stop_event.wait(SCAN_PAUSE_S)


def start_discovery():
    """Find robots in the background and keep watching them."""

    threading.Thread(target=_scan_worker, daemon=True).start()
    threading.Thread(target=telemetry_worker, daemon=True).start()

    for robot_id in ROBOT_IDS:
        threading.Thread(
            target=_status_worker, args=(robot_id,), daemon=True
        ).start()


def record_command(robot_id, kind, **info):
    """Remember what was sent and what came back (shown by the decoder)."""

    info["kind"] = kind
    info["t"] = time.time()

    with command_lock:
        (last_stop if kind == "stop" else last_command)[robot_id] = info


# ------------------------------------------------------------
# UDP transport. Drive commands are fire-and-forget datagrams: no TCP
# handshake, no ACK wait. Safety comes from the firmware: every burst ends
# by itself, and a stop is sent several times.
# ------------------------------------------------------------

_udp_send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_ip_cache = {}                       # host -> (ip, time)
latest_telemetry = {}                # robot_id -> (time, volts)


def robot_ip(robot_id):
    url = robot_url(robot_id)

    if url is None:
        return None

    host = urlparse(url).hostname

    if not host:
        return None

    cached = _ip_cache.get(host)

    if cached and time.time() - cached[1] < 30.0:
        return cached[0]

    try:
        ip = socket.gethostbyname(host)
    except OSError:
        return None

    _ip_cache[host] = (ip, time.time())
    return ip


def send_udp(robot_id, text, repeat=1):
    """Send one text datagram to the robot. True if it left this PC."""

    ip = robot_ip(robot_id)

    if ip is None:
        return False

    data = text.encode("ascii")

    try:
        for i in range(repeat):
            _udp_send_sock.sendto(data, (ip, UDP_CMD_PORT))

            if i + 1 < repeat:
                time.sleep(0.01)

        return True

    except OSError as exc:
        print(f"[UDP ERROR] robot {robot_id}: {exc}")
        return False


def config_packet():
    return f"CFG,{1 if CONSTANT_SPEED else 0},{V_REF:.2f},{int(MIN_PWM)}"


def sync_robot_config(robot_id, status):
    """Push constant-speed settings when the robot's /status disagrees."""

    if not status or status.get("const_speed") is None:
        return

    try:
        differs = (
            bool(status.get("const_speed")) != bool(CONSTANT_SPEED)
            or abs(float(status.get("v_ref", 0.0)) - V_REF) > 0.01
            or int(status.get("min_pwm", 0)) != int(MIN_PWM)
        )
    except (TypeError, ValueError):
        differs = True

    if differs:
        send_udp(robot_id, config_packet())
        print(f"[CONFIG] robot {robot_id}: {config_packet()}")


def set_constant_speed(enabled):
    """Dashboard toggle: switch battery compensation on every robot."""

    global CONSTANT_SPEED
    CONSTANT_SPEED = bool(enabled)

    for rid in connected_robots():
        send_udp(rid, config_packet())


def telemetry_worker():
    """Listen for TEL,<id>,<volts> packets from the robots (5 Hz each)."""

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", UDP_TEL_PORT))
        sock.settimeout(0.5)
    except OSError as exc:
        print(f"[TELEMETRY] cannot listen on UDP {UDP_TEL_PORT}: {exc} "
              "(battery still comes from /status)")
        return

    try:
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                tag, rid, volts = data.decode("ascii", "ignore").strip().split(",")
                rid, volts = int(rid), float(volts)
            except ValueError:
                continue

            if tag == "TEL" and rid in ROBOT_IDS:
                with status_lock:
                    latest_telemetry[rid] = (time.time(), volts)
    finally:
        sock.close()


def merged_status(robot_id):
    """/status dict of a robot, with the battery voltage taken from the
    (faster) UDP telemetry when that is fresh. None if nothing is known."""

    with status_lock:
        entry = latest_status.get(robot_id)
        tel = latest_telemetry.get(robot_id)

    status = dict(entry[1]) if entry else None

    if tel is not None and time.time() - tel[0] < TELEMETRY_FRESH_S:
        if status is None:
            status = {"robot_id": robot_id}

        status["battery_v"] = tel[1]

    return status


def wheels_for(direction, speed):
    """Direction letter -> (left, right) wheel speed, -255..255."""

    s = max(0, min(255, int(speed)))

    return {
        "f": (s, s),
        "b": (-s, -s),
        "l": (-s, s),       # turn left : left wheel back, right forward
        "r": (s, -s),       # turn right: left wheel forward, right back
    }.get(direction)


def _send_burst(robot_id, left, right, duration_ms, label, kind, speed):
    """One timed, un-ramped drive burst: BURST,<l>,<r>,<ms>."""

    duration_ms = max(1, min(int(duration_ms), MAX_BURST_MS))
    seq = next_sequence()
    started = time.time()

    ok = send_udp(robot_id, f"BURST,{int(left)},{int(right)},{duration_ms}")

    info = {
        "label": label, "seq": seq, "speed": int(speed),
        "dur_ms": duration_ms, "ok": ok, "http": None, "body": "",
        "error": "" if ok else "not connected / UDP send failed",
        "latency_ms": int((time.time() - started) * 1000) if ok else None
    }
    record_command(robot_id, kind, **info)

    if not ok:
        print(f"[ESP32 ERROR] Robot {robot_id} is not reachable.")
        return False

    print(f"[UDP] robot {robot_id} {label} L={int(left)} R={int(right)} "
          f"{duration_ms} ms")
    time.sleep(MIN_COMMAND_GAP_S)
    return True


def send_motion(robot_id, direction, speed, duration_ms):
    """
    Send a movement or stop command to the robot (UDP).

        direction: "f", "b", "l" (turn left), "r" (turn right) or "stop"

    Returns True when the datagram was sent. There is no ACK: if the
    packet is lost the robot simply does not move and navigation retries.
    """

    if direction == "stop":
        return send_stop(robot_id)

    if REVERSE_FRONT and direction in ("f", "b"):
        direction = "b" if direction == "f" else "f"

    if robot_id in TURN_SWAPPED_ROBOTS and direction in ("l", "r"):
        direction = "r" if direction == "l" else "l"

    wheels = wheels_for(direction, speed)

    if wheels is None:
        print(f"[ESP32 ERROR] unknown direction '{direction}'")
        return False

    return _send_burst(
        robot_id, wheels[0], wheels[1], duration_ms,
        direction, "move", speed
    )


def send_motor_test(robot_id, left, right, duration_ms):
    """Drive the left/right wheels separately (-255..255 each)."""

    return _send_burst(
        robot_id, left, right, duration_ms,
        f"motor l={left} r={right}", "motor",
        max(abs(int(left)), abs(int(right)))
    )


def send_stop(robot_id):
    """Brake now. Sent twice because UDP can drop a packet."""

    seq = next_sequence()
    ok = send_udp(robot_id, "CMD,0,0", repeat=STOP_REPEATS)

    record_command(
        robot_id, "stop",
        label="stop", seq=seq, speed=0, dur_ms=0, ok=ok, http=None,
        body="", error="" if ok else "not connected / UDP send failed",
        latency_ms=None
    )

    return ok


def send_pose_to_esp32(robot_id, pose):
    """
    Send the detected robot pose to that robot's /pose endpoint.
    """

    url = robot_url(robot_id)

    if url is None:
        return False

    seq = next_sequence()

    try:
        with request_locks[robot_id]:
            response = requests.post(
                url + "/pose",
                params={"seq": str(seq)},
                json=pose,
                headers={"Connection": "close"},
                timeout=ACK_TIMEOUT
            )

        return response.text.strip() == f"ACK:POSE:{seq}"

    except requests.RequestException as exc:
        print(f"[POSE ERROR] robot {robot_id}: {exc}")
        return False


def ping_esp32(robot_id):
    url = robot_url(robot_id)

    if url is None:
        return False

    try:
        response = requests.get(url + "/", timeout=ACK_TIMEOUT)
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


def validate_planner_pose(label, pose):
    """Raise a clear error if a planner pose (mm) is unusable."""

    if not all(math.isfinite(v) for v in pose):
        raise RuntimeError(f"{label} pose contains invalid coordinates.")

    for axis, name in enumerate(("X", "Y")):
        if not 0 <= pose[axis] <= MAP_SIZE_MM[axis]:
            raise RuntimeError(
                f"{label} {name} coordinate {pose[axis]:.1f} mm is "
                f"outside the map (0 to {MAP_SIZE_MM[axis]} mm)."
            )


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
        if REVERSE_FRONT and marker_id in ROBOT_IDS:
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
    sending = {}

    while not stop_event.is_set():

        if continuous_pose_send:
            for robot_id in connected_robots():
                pose = get_latest_pose(robot_id)
                thread = sending.get(robot_id)

                # A slow robot must not delay the others.
                if pose is None or (thread and thread.is_alive()):
                    continue

                sending[robot_id] = threading.Thread(
                    target=send_pose_to_esp32,
                    args=(robot_id, pose),
                    daemon=True
                )
                sending[robot_id].start()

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

        color = (0, 255, 0) if marker_id in ROBOT_IDS else (255, 200, 0)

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
        url = robot_urls.get(dash_robot_id)
        entry = latest_status.get(dash_robot_id)
        st_err = latest_status_error.get(dash_robot_id, "")

    status_time, st = entry if entry else (0.0, None)

    with command_lock:
        cmd = last_command.get(dash_robot_id)
        stop = last_stop.get(dash_robot_id)

    link_up = st is not None and now - status_time < 6.0

    # ---- 1. Network link -------------------------------------------
    if not link_up:
        why = st_err or "no reply"
        where = url or "no address yet"
        add("err", f"Robot {dash_robot_id} NOT REACHABLE: {where} ({why}).")
        add("info", "Fix: same Wi-Fi/hotspot as the PC? new IP (see serial "
                    "monitor)? car powered? Windows firewall?")
    else:
        rssi = st.get("rssi")
        add("ok", f"ESP32 online (uptime {st.get('uptime_s', '?')} s, "
                  f"Wi-Fi {rssi} dBm, fw {st.get('fw', '?')}).")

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
            add("ok", f"{head} -> sent over UDP.")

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
                "ERR:NO_DTYPE": "command had no type field",
                "ERR:NOT_FOUND": "wrong address on the car",
            }
            note = next(
                (v for k, v in meaning.items() if body.startswith(k)),
                "unexpected reply"
            )
            add("err", f"{head} -> HTTP {cmd['http']} '{body}': {note}.")

    # ---- 4. Did the firmware actually run it? ----------------------
    if link_up and cmd is not None and cmd["ok"]:
        if cmd["kind"] in ("move", "motor") and now - cmd["t"] > 2.0 \
                and status_time > cmd["t"] + 1.0 \
                and st.get("udp_cmds", 1) == 0:
            add("err", "Robot has received NO UDP drive packets: Windows "
                       "firewall, wrong IP, or the robot is on another "
                       "network / not running the UDP firmware.")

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
                       "disabled until above 7.0 V.")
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

        # Messages decoded by the robot's own firmware.
        for item in st.get("diag", []):
            level = {
                "E": "err", "W": "warn", "O": "ok", "I": "info"
            }.get(item[:1], "info")
            add(level, "FW: " + item[2:])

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

    with stuck_lock:
        rep = stuck_reports.get(dash_robot_id)
        n_stuck = stuck_counts.get(dash_robot_id, 0)
    if rep is not None and now - rep["t"] < STUCK_REPORT_TTL_S:
        for level, text in rep["lines"]:
            add(level, text)
    if link_up and st.get("stuck_count"):
        add("info", f"Firmware logged {st['stuck_count']} stuck report(s), "
                    f"last: {st.get('last_stuck', '?')} "
                    f"({st.get('stuck_age_ms', 0) / 1000:.0f} s ago).")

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


def navigation_cancelled(robot_id):
    return stop_event.is_set() or cancel_events[robot_id].is_set()


def cancel_navigation(robot_id):
    cancel_events[robot_id].set()


def robot_ahead(robot_id, backwards=False):
    """ID of a robot that is close and in the direction of travel."""

    me = get_latest_pose(robot_id)

    if me is None:
        return None

    heading = math.radians(me["theta"]) + (math.pi if backwards else 0.0)

    for other_id in ROBOT_IDS:
        # Only robots that are actually driving count as "in the way".
        if other_id == robot_id or other_id not in active_robots:
            continue

        other = get_latest_pose(other_id)

        if other is None:
            continue

        dx, dy = other["x"] - me["x"], other["y"] - me["y"]

        if (
            math.hypot(dx, dy) < SAFE_DISTANCE_CM
            and abs(wrap_angle(math.atan2(dy, dx) - heading)) < SAFE_CONE_RAD
        ):
            return other_id

    return None


def guarded_motion(robot_id, direction, speed, duration_ms, set_status):
    """
    send_motion for automatic driving. Returns True (sent), False
    (communication failed) or None (waiting for another robot).

    A robot waits while another one is close ahead of it. If both wait
    for each other, the lower ID drives on after BLOCKED_WAIT_S and the
    higher ID after twice that, so the robots can never deadlock.
    """
    if direction in ("f", "b"):
        other = robot_ahead(robot_id, direction == "b")

        if other is None:
            wait_started.pop(robot_id, None)
        else:
            now = time.monotonic()
            waited = now - wait_started.setdefault(robot_id, now)
            patience = (
                BLOCKED_WAIT_S if robot_id < other else 2 * BLOCKED_WAIT_S
            )

            if waited < patience:
                send_stop(robot_id)
                set_status(f"Waiting: robot {other} is in the way.")
                time.sleep(0.3)
                return None

            set_status(f"Robot {other} still close: driving on carefully.")

    return send_motion(robot_id, direction, speed, duration_ms)


# ============================================================
# C++ A* PATH PLANNING
# ============================================================
MIN_WAYPOINTS = 9

def densify_path(path, min_points=MIN_WAYPOINTS):
    """
    Split the longest segment in half until the path has at least
    min_points waypoints. Points are [x_mm, y_mm, theta, time, tag].
    The last point keeps its tag; inserted points get tag 0.
    """
    path = [list(p) for p in path]

    if len(path) < 2:
        return path

    def seg_len(a, b):
        return math.hypot(b[0] - a[0], b[1] - a[1])

    # A robot that is not moving (start == goal) is left alone.
    if sum(seg_len(path[i], path[i + 1]) for i in range(len(path) - 1)) < 1.0:
        return path

    while len(path) < min_points:
        i = max(range(len(path) - 1), key=lambda k: seg_len(path[k], path[k + 1]))
        a, b = path[i], path[i + 1]

        mid = [
            (a[0] + b[0]) / 2.0,
            (a[1] + b[1]) / 2.0,
            a[2],                       # same heading as the segment start
            (a[3] + b[3]) / 2.0,
            0.0
        ]
        path.insert(i + 1, mid)

    return path


def run_planner(starts, goals, moving=None):
    """
    Plan for one or more robots at once. Returns one path per robot.

    `moving` = how many of the first robots really have to move. The
    remaining ones are standing still (start == goal) and may come back
    with an empty path.

    The C++ call runs in a helper thread so a hung planner is reported
    as an error after PLANNER_TIMEOUT_S instead of freezing the GO.
    """

    if moving is None:
        moving = len(starts)

    if not planner_lock.acquire(timeout=PLANNER_TIMEOUT_S):
        raise RuntimeError(
            "The planner is still busy with an earlier request."
        )

    outcome = {}

    def job():
        try:
            planner.Planner_Init(len(starts))

            result = planner.Planner_GeneratePaths(
                [float(MAP_SIZE_MM[0]), float(MAP_SIZE_MM[1])],
                starts,
                goals
            )

            if result != 0:
                raise RuntimeError(
                    f"C++ path planning failed. Return code: {result}"
                )

            outcome["paths"] = planner.Planner_GetPaths()

        except BaseException as exc:
            outcome["error"] = exc

        finally:
            planner_lock.release()

    thread = threading.Thread(target=job, daemon=True)
    thread.start()
    thread.join(PLANNER_TIMEOUT_S)

    if thread.is_alive():
        raise RuntimeError(
            f"The C++ planner did not answer within {PLANNER_TIMEOUT_S:.0f} s."
        )

    if "error" in outcome:
        error = outcome["error"]

        if isinstance(error, RuntimeError):
            raise error

        raise RuntimeError(f"Planner error: {error}")

    paths = outcome.get("paths")

    if not paths or len(paths) < moving or not all(paths[:moving]):
        raise RuntimeError("C++ planner returned an empty path.")

    return [densify_path(p) for p in paths]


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
    validate_planner_pose("Robot", start)
    validate_planner_pose("Target", goal)

    path = run_planner([start], [goal])[0]

    print("\n========== C++ A* PATH ==========")

    for index, point in enumerate(path):
        print(index, point)

    return path


# ============================================================
# STUCK DETECTION / RANDOM WALK RECOVERY
# ============================================================

def nearest_robot(robot_id):
    """(id, distance_cm) of the closest other robot the camera sees."""

    me = get_latest_pose(robot_id)

    if me is None:
        return None, None

    best_id, best = None, None

    for other_id in ROBOT_IDS:
        if other_id == robot_id:
            continue

        other = get_latest_pose(other_id)

        if other is None:
            continue

        d = math.hypot(other["x"] - me["x"], other["y"] - me["y"])

        if best is None or d < best:
            best_id, best = other_id, d

    return best_id, best


def robot_in_cone(robot_id, backwards=False):
    """
    Like robot_ahead(), but ANY visible robot counts, parked or driving.
    Used by the random walk so it never drives into a parked robot.
    """

    me = get_latest_pose(robot_id)

    if me is None:
        return None

    heading = math.radians(me["theta"]) + (math.pi if backwards else 0.0)

    for other_id in ROBOT_IDS:
        if other_id == robot_id:
            continue

        other = get_latest_pose(other_id)

        if other is None:
            continue

        dx, dy = other["x"] - me["x"], other["y"] - me["y"]

        if (
            math.hypot(dx, dy) < SAFE_DISTANCE_CM
            and abs(wrap_angle(math.atan2(dy, dx) - heading)) < SAFE_CONE_RAD
        ):
            return other_id

    return None


def build_stuck_report(robot_id, wp_index, wp_total, tx, ty, stuck_s,
                       best_dist, stats, attempt, giving_up):
    """
    Decode WHY the robot is stuck from everything we know.
    Returns (code, lines, short_text, fields). lines = [(level, text)]
    with level "ok", "warn", "err" or "info" (same as diagnose()).
    """

    now = time.time()
    lines = []

    def add(level, text):
        lines.append((level, text))

    pose = get_latest_pose(robot_id)

    with status_lock:
        entry = latest_status.get(robot_id)

    with command_lock:
        cmd = last_command.get(robot_id)

    status_time, st = entry if entry else (0.0, None)
    link_up = st is not None and now - status_time < 6.0

    near_id, near_cm = nearest_robot(robot_id)
    ahead = robot_ahead(robot_id, False)       # driving robot holding us
    waited = wait_started.get(robot_id)

    dist = err = None
    near_edge = False

    if pose is not None:
        dist = math.hypot(tx - pose["x"], ty - pose["y"])
        err = wrap_angle(
            math.atan2(ty - pose["y"], tx - pose["x"])
            - math.radians(pose["theta"])
        )
        near_edge = not inside_map(pose["x"], pose["y"])

    peak = None
    drive_age = None

    if link_up:
        peak = max(abs(st.get("left_pwm", 0)), abs(st.get("right_pwm", 0)))
        drive_age = st.get("drive_age_ms", -1)

    sent = stats["turn"] + stats["fwd"]

    # ---- probable cause, most specific first ----------------------
    if pose is None:
        code = "POSE_LOST"
        why = ("the camera lost the robot marker (covered, glare or "
               "outside the view)")
    elif not link_up or (cmd is not None and not cmd["ok"]):
        code = "COMM"
        why = ("commands are not reaching the car (Wi-Fi drop, wrong IP "
               "or HTTP error)")
    elif link_up and (st.get("low_battery") or st.get("stby") == 0):
        code = "POWER"
        why = "low-battery cutoff is active or the motor driver is in standby"
    elif link_up and sent > 0 and (
        drive_age is None or drive_age < 0 or drive_age > 5000
    ):
        code = "FW_NOT_DRIVING"
        why = ("commands are ACKed but the firmware has not driven the "
               "motors recently (ID mismatch, cutoff, ignored sequence)")
    elif ahead is not None or (stats["hold"] > 0 and sent == 0):
        code = "WAITING_FOR_ROBOT"
        why = (f"the collision guard is holding it: robot {ahead} is "
               "close ahead and has not moved away")
    elif near_cm is not None and near_cm < SAFE_DISTANCE_CM:
        code = "ROBOT_NEARBY"
        why = (f"robot {near_id} is only {near_cm:.1f} cm away and is "
               "probably in the way (the guard ignores PARKED robots, so "
               "it keeps pushing against it)")
    elif peak is not None and peak < 100:
        code = "WEAK_MOTORS"
        why = (f"motor PWM is only {peak}: too weak to overcome friction; "
               "raise MOVE_SPEED / TURN_SPEED or charge the battery")
    elif near_edge:
        code = "MAP_EDGE"
        why = "the robot is within the map-edge margin (wall or edge)"
    elif stats["turn"] > 3 * max(1, stats["fwd"]):
        code = "TURN_NO_EFFECT"
        why = ("it keeps turning but the heading never converges: "
               "TURN_POSITIVE/TURN_NEGATIVE swapped, REVERSE_FRONT wrong, "
               "or the marker heading is jittering")
    else:
        code = "NO_FORWARD_PROGRESS"
        why = ("it drives forward but gets no closer: wheels slipping, "
               "pushing against something, or a heading offset")

    add("err" if giving_up else "warn",
        f"STUCK [{code}] robot {robot_id}: {why}.")

    add("info",
        f"Waypoint {wp_index + 1}/{wp_total}; stuck for {stuck_s:.0f} s; "
        f"best distance {best_dist * 10:.0f} mm"
        + ("" if dist is None else f", now {dist * 10:.0f} mm")
        + ("" if err is None else
           f", heading error {math.degrees(err):+.0f} deg") + ".")

    add("info",
        f"Commands in this window: {stats['turn']} turn, "
        f"{stats['fwd']} forward, {stats['hold']} held by the guard"
        + ("" if waited is None else
           f" (waiting {time.monotonic() - waited:.0f} s now)") + ".")

    if near_id is not None:
        add("info", f"Nearest robot: {near_id} at {near_cm:.1f} cm.")

    if cmd is not None:
        add("ok" if cmd["ok"] else "err",
            f"Last command {cmd['label']} {cmd['speed']} "
            f"{cmd['dur_ms']} ms: "
            + (f"ACK in {cmd['latency_ms']} ms."
               if cmd["ok"] else
               f"FAILED ({cmd['error'] or cmd['body'] or 'no reply'})."))

    if link_up:
        add("info",
            f"Firmware: battery {st.get('battery_v', 0):.2f} V, PWM "
            f"L{st.get('left_pwm', 0):+d}/R{st.get('right_pwm', 0):+d}, "
            f"last drive {drive_age / 1000:.1f} s ago, "
            f"Wi-Fi {st.get('rssi')} dBm."
            if drive_age is not None and drive_age >= 0 else
            f"Firmware: battery {st.get('battery_v', 0):.2f} V, "
            "motors never driven since boot.")
    else:
        add("err", "Firmware status unreachable.")

    if giving_up:
        add("err",
            f"Gave up after {STUCK_MAX_RECOVERIES} random walks on this "
            "waypoint. Robot stopped.")
    else:
        add("info",
            f"Random walk {attempt}/{STUCK_MAX_RECOVERIES}, then it "
            "resumes this waypoint.")

    short = (
        f"{code} wp{wp_index + 1}/{wp_total} "
        f"d={-1 if dist is None else int(dist * 10)}mm "
        f"e={0 if err is None else int(math.degrees(err))}deg "
        f"t={int(stuck_s)}s "
        f"near={near_id}@{0 if near_cm is None else int(near_cm * 10)}mm "
        f"try{attempt}"
    )

    fields = {
        "wp": wp_index + 1,
        "wps": wp_total,
        "dist_mm": -1 if dist is None else int(dist * 10),
        "err_deg": 0 if err is None else int(math.degrees(err)),
        "stuck_s": int(stuck_s),
        "near_id": -1 if near_id is None else near_id,
        "near_mm": 0 if near_cm is None else int(near_cm * 10),
        "try": attempt,
    }

    return code, lines, short, fields


def _send_stuck_to_firmware(robot_id, code, text, fields):
    """POST the short report to the robot's /stuck endpoint (non-fatal)."""

    url = robot_url(robot_id)

    if url is None:
        return

    seq = next_sequence()

    payload = {
        "id": str(robot_id),
        "seq": str(seq),
        "code": code,
        "text": text.replace('"', "'").replace("\\", "/")[:96],
    }
    payload.update({k: str(v) for k, v in fields.items()})

    try:
        with request_locks[robot_id]:
            response = requests.post(
                url + "/stuck",
                data=payload,
                headers={"Connection": "close"},
                timeout=STUCK_SEND_TIMEOUT
            )

        body = response.text.strip()

        if body == f"ACK:STUCK:{seq}":
            print(f"[STUCK] Robot {robot_id}: firmware logged the report.")
        else:
            print(f"[STUCK] Robot {robot_id}: firmware replied '{body}' "
                  "(is the /stuck handler flashed?)")

    except requests.RequestException as exc:
        print(f"[STUCK] Robot {robot_id}: could not send the report: {exc}")


def report_stuck(robot_id, wp_index, wp_total, tx, ty, stuck_s,
                 best_dist, stats, attempt, giving_up):
    """Decode, print, store and send a stuck report. Returns (code, short)."""

    code, lines, short, fields = build_stuck_report(
        robot_id, wp_index, wp_total, tx, ty, stuck_s,
        best_dist, stats, attempt, giving_up
    )

    print("\n========== STUCK REPORT ==========")

    for level, text in lines:
        print(f"[{level.upper():4}] {text}")

    print("==================================\n")

    with stuck_lock:
        stuck_reports[robot_id] = {
            "t": time.time(), "code": code, "lines": lines, "text": short
        }
        stuck_counts[robot_id] = stuck_counts.get(robot_id, 0) + 1

    threading.Thread(
        target=_send_stuck_to_firmware,
        args=(robot_id, code, short, fields),
        daemon=True
    ).start()

    return code, short


def random_walk(robot_id, set_status):
    """
    Wiggle free: a few random turn + move steps. Never drives toward a
    robot (parked or not) or out of the map. Returns False if cancelled
    or the ESP32 stopped answering, True when finished.
    """

    set_status("Stuck: taking a random walk to get free...")
    print(f"[STUCK] Robot {robot_id}: random walk, {RANDOM_WALK_STEPS} steps")

    centre_x = MAP_SIZE_MM[0] / 20.0
    centre_y = MAP_SIZE_MM[1] / 20.0

    def burst(direction, speed, ms):
        ok = send_motion(robot_id, direction, speed, ms)
        time.sleep(ms / 1000.0 + 0.15)    # let the camera see the result
        return ok

    try:
        for _ in range(RANDOM_WALK_STEPS):

            if navigation_cancelled(robot_id):
                return False

            pose = get_latest_pose(robot_id)

            if pose is None:
                send_stop(robot_id)
                time.sleep(0.3)
                continue

            # Too close to the edge: head for the middle of the map.
            if not inside_map(pose["x"], pose["y"]):
                err = wrap_angle(
                    math.atan2(centre_y - pose["y"], centre_x - pose["x"])
                    - math.radians(pose["theta"])
                )

                if abs(err) > ANGLE_TOLERANCE_RAD:
                    ok = burst(
                        TURN_POSITIVE if err > 0 else TURN_NEGATIVE,
                        TURN_SPEED, TURN_BURST_MS
                    )
                else:
                    ok = burst("f", MOVE_SPEED, FORWARD_BURST_MS)

                if ok is False:
                    return False

                continue

            # 1. random turn
            turn = random.choice((TURN_POSITIVE, TURN_NEGATIVE))

            for _ in range(random.randint(*RANDOM_WALK_TURN_BURSTS)):
                if navigation_cancelled(robot_id):
                    return False

                if burst(turn, TURN_SPEED, TURN_BURST_MS) is False:
                    return False

            # 2. random move, only where no robot is in the way
            front_free = robot_in_cone(robot_id, False) is None
            back_free = robot_in_cone(robot_id, True) is None

            if back_free and (
                random.random() < RANDOM_WALK_BACK_PROB or not front_free
            ):
                move = "b"
            elif front_free:
                move = "f"
            else:
                continue                      # boxed in: turn again

            for _ in range(random.randint(*RANDOM_WALK_MOVE_BURSTS)):
                if navigation_cancelled(robot_id):
                    return False

                if burst(move, MOVE_SPEED, FORWARD_BURST_MS) is False:
                    return False

                pose = get_latest_pose(robot_id)

                if pose is not None and not inside_map(pose["x"], pose["y"]):
                    break

        return True

    finally:
        send_stop(robot_id)


# ============================================================
# FOLLOW THE C++ PATH (with stuck recovery)
# ============================================================

def follow_cpp_path(robot_id, path, goal_x, goal_y, set_status):
    """
    Follow C++ A* waypoints using live camera feedback.

    Path format:
        [x_mm, y_mm, theta_rad, time, tag]

    A robot that makes no progress toward a waypoint (not the last one)
    for STUCK_WINDOW_S reports why, takes a random walk and retries.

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

            is_last = waypoint_index == len(path) - 1

            tolerance = (
                FINAL_WAYPOINT_TOLERANCE_CM if is_last
                else WAYPOINT_TOLERANCE_CM
            )

            set_status(
                f"Following waypoint {waypoint_index + 1}/{len(path)}"
            )

            waypoint_start_time = time.monotonic()

            # Stuck detection state (the last waypoint is excluded: the
            # final approach handles it).
            stuck_best = None
            stuck_since = time.monotonic()
            recoveries = 0
            stats = {"turn": 0, "fwd": 0, "hold": 0}

            print(
                f"\n[NAV] Waypoint {waypoint_index + 1}/{len(path)} "
                f"-> X={target_x_cm:.2f} cm, Y={target_y_cm:.2f} cm"
            )

            while True:

                if navigation_cancelled(robot_id):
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
                    stuck_since = time.monotonic()   # camera loss is not "stuck"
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

                # ---- stuck detection (not on the last waypoint) ----
                if not is_last:
                    now_m = time.monotonic()

                    if (
                        stuck_best is None
                        or distance < stuck_best - STUCK_PROGRESS_CM
                    ):
                        stuck_best = distance
                        stuck_since = now_m
                        stats = {"turn": 0, "fwd": 0, "hold": 0}

                    elif now_m - stuck_since > STUCK_WINDOW_S:
                        recoveries += 1
                        giving_up = recoveries > STUCK_MAX_RECOVERIES

                        code, short = report_stuck(
                            robot_id, waypoint_index, len(path),
                            target_x_cm, target_y_cm,
                            now_m - stuck_since, stuck_best, stats,
                            recoveries, giving_up
                        )

                        if giving_up:
                            set_status(
                                f"Waypoint {waypoint_index + 1} stuck "
                                f"[{code}] after {STUCK_MAX_RECOVERIES} "
                                "random walks. Robot stopped."
                            )
                            return False

                        set_status(
                            f"Stuck [{code}] at waypoint "
                            f"{waypoint_index + 1}/{len(path)}: random walk "
                            f"{recoveries}/{STUCK_MAX_RECOVERIES}."
                        )

                        send_stop(robot_id)

                        if not random_walk(robot_id, set_status):
                            set_status("Random walk aborted. Robot stopped.")
                            return False

                        stuck_best = None
                        stuck_since = time.monotonic()
                        waypoint_start_time = time.monotonic()
                        stats = {"turn": 0, "fwd": 0, "hold": 0}
                        continue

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
                    kind = "turn"
                    ok = guarded_motion(
                        robot_id, direction, TURN_SPEED, TURN_BURST_MS,
                        set_status
                    )
                else:
                    kind = "fwd"
                    ok = guarded_motion(
                        robot_id, "f", MOVE_SPEED, FORWARD_BURST_MS,
                        set_status
                    )

                if ok is None:
                    stats["hold"] += 1        # waiting for another robot
                else:
                    stats[kind] += 1

                if ok is False:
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

            if navigation_cancelled(robot_id):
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

            if guarded_motion(
                robot_id, move, APPROACH_SPEED, APPROACH_PULSE_MS, set_status
            ) is False:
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

        if navigation_cancelled(robot_id):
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
            ok = guarded_motion(
                robot_id, direction, TURN_SPEED, TURN_BURST_MS, set_status
            )
        else:
            ok = guarded_motion(
                robot_id, "f", MOVE_SPEED, FORWARD_BURST_MS, set_status
            )

        if ok is False:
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

            if navigation_cancelled(robot_id):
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
                ok = guarded_motion(
                    robot_id, "f", PUSH_SPEED, PUSH_PULSE_MS, set_status
                )

                # Waiting for another robot is not a stall.
                if ok is None:
                    continue

                # Progress is only judged on forward pushes.
                if best is None or distance < best - 0.05:
                    best = distance
                    no_progress = 0
                else:
                    no_progress += 1

                if no_progress >= PUSH_STALL_PULSES:
                    return "stalled", distance

            if ok is False:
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

            if navigation_cancelled(robot_id):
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
                ok = guarded_motion(
                    robot_id, direction, TURN_SPEED, TURN_BURST_MS, set_status
                )
            elif near:
                ok = guarded_motion(
                    robot_id, "f", PUSH_SPEED, PUSH_PULSE_MS, set_status
                )
            else:
                ok = guarded_motion(
                    robot_id, "f", MOVE_SPEED, FORWARD_BURST_MS, set_status
                )

            if ok is False:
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
    active_robots.add(robot_id)
    if pallet_id not in PALLET_IDS:
        set_status(f"Pallet ID must be one of {list(PALLET_IDS)}.")
        return

    if len({robot_id, pallet_id, target_id}) != 3:
        set_status("Robot, pallet and target IDs must all be different.")
        return

    distance = None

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
                    left = (
                        "" if distance is None
                        else f"Stopped {distance * 10:.1f} mm from the "
                             "target. "
                    )
                    set_status(f"{left}Cannot reposition: {exc}")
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
        active_robots.discard(robot_id)


# ============================================================
# GOTO COMMAND WORKER
# ============================================================

def goto_marker_worker(robot_id, target_pose, path, set_status):
    """
    Follow a planned path to the target, then creep to within 5 mm.
    """
    active_robots.add(robot_id)
  
    try:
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
        active_robots.discard(robot_id)
        


def prepare_goto(assignments):
    """
    Check the targets and plan every route.

    assignments: {robot_id: target_marker_id}
    Returns {robot_id: (target_pose, path)}. Raises RuntimeError.

    With JOINT_PLANNING off (default) each robot is planned on its own
    while all other robots are fixed obstacles at their current spot.
    This is exactly the case that works for a single robot, so ticking
    several robots behaves the same way.
    """

    robots, targets = {}, {}

    for robot_id, target_id in assignments.items():
        if target_id in ROBOT_IDS:
            raise RuntimeError("A robot cannot be used as a target.")

        # Read once: the robot may cover the marker when it arrives.
        robots[robot_id] = get_latest_pose(robot_id)
        targets[robot_id] = get_latest_pose(target_id)

        if robots[robot_id] is None:
            raise RuntimeError(f"Robot marker {robot_id} is not visible.")

        if targets[robot_id] is None:
            raise RuntimeError(f"Target marker {target_id} is not visible.")

        validate_planner_pose(
            f"Robot {robot_id}", pose_for_planner(robots[robot_id])
        )
        validate_planner_pose(
            f"Target {target_id}", pose_for_planner(targets[robot_id])
        )

    ids = list(assignments)

    for index, first in enumerate(ids):
        for second in ids[index + 1:]:
            gap = math.hypot(
                targets[first]["x"] - targets[second]["x"],
                targets[first]["y"] - targets[second]["y"]
            )

            if gap < TARGET_MIN_GAP_CM:
                raise RuntimeError(
                    f"Targets of robots {first} and {second} are only "
                    f"{gap:.0f} cm apart (need {TARGET_MIN_GAP_CM:.0f} cm)."
                )

    paths = None

    # ---- Optional: plan all robots jointly -----------------------
    if JOINT_PLANNING and len(ids) > 1:
        starts = [pose_for_planner(robots[rid]) for rid in ids]
        goals = [pose_for_planner(targets[rid]) for rid in ids]

        # Robots that are not moving are given to the planner too.
        for other_id in ROBOT_IDS:
            pose = (
                None if other_id in assignments
                else get_latest_pose(other_id)
            )

            if pose is not None:
                starts.append(pose_for_planner(pose))
                goals.append(pose_for_planner(pose))

        try:
            paths = run_planner(starts, goals, moving=len(ids))[:len(ids)]

        except Exception as exc:
            print("[PLANNER] Joint planning failed, planning one by one:", exc)
            paths = None

    # ---- Default: one robot at a time, the others stand still ----
    if paths is None:
        paths = []

        for index, rid in enumerate(ids):

            # Robots planned earlier will be parked at their TARGET;
            # all others are stationary where they are now.
            others = []
            for other_id in ROBOT_IDS:
                if other_id == rid:
                    continue
                if other_id in ids[:index]:
                    pose = targets[other_id]
                else:
                    pose = robots.get(other_id) or get_latest_pose(other_id)
                if pose is not None:
                    others.append(pose_for_planner(pose))

            mine_start = pose_for_planner(robots[rid])
            mine_goal = pose_for_planner(targets[rid])

            try:
                # Parked robots FIRST so the C++ planner sees them as
                # obstacles; the moving robot is planned last.
                path = run_planner(
                    others + [mine_start], others + [mine_goal], moving=0
                )[-1]
                if not path:
                    raise RuntimeError("empty path")

            except Exception as exc:
                print(f"[PLANNER] Robot {rid}: avoiding parked robots "
                      f"failed ({exc}); planning without them.")
                try:
                    path = run_planner(
                        [mine_start] + others, [mine_goal] + others, moving=1
                    )[0]
                except Exception as exc2:
                    raise RuntimeError(
                        f"Planning failed for robot {rid}: {exc2}"
                    )

            print(f"[PLANNER] Robot {rid}: {len(path)} waypoints")
            paths.append(path)

    return {
        rid: (targets[rid], path) for rid, path in zip(ids, paths)
    }


def check_push(assignments):
    """
    assignments: {robot_id: (pallet_id, target_id)}
    Two robots may not share a pallet or a target.
    """

    pallets = [pallet for pallet, _ in assignments.values()]
    targets = [target for _, target in assignments.values()]

    if len(set(pallets)) != len(pallets):
        raise RuntimeError("Each robot needs a different pallet.")

    if len(set(targets)) != len(targets):
        raise RuntimeError("Each robot needs a different target.")


# ============================================================
# ENTRY POINT (kept so `python robotcontrol.py` still works)
# ============================================================

if __name__ == "__main__":

    # Make dashboard.py's "import robotcontrol" reuse THIS module
    # instead of loading a second copy with separate state.
    sys.modules.setdefault("robotcontrol", sys.modules[__name__])

    import dashboard
    dashboard.main()