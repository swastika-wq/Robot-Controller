import math
import os
import time
import threading
from pathlib import Path
import tkinter as tk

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
    "http://192.168.137.192"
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

# Movement settings
MOVE_SPEED = 200
TURN_SPEED = 220

FORWARD_BURST_MS = 200
TURN_BURST_MS = 200

# Command used when the angle error is positive.
# If the robot turns AWAY from its target, swap these two values.
TURN_POSITIVE = "l"
TURN_NEGATIVE = "r"

# Path following
WAYPOINT_TOLERANCE_CM = 3.0
FINAL_WAYPOINT_TOLERANCE_CM = 2.0
ANGLE_TOLERANCE_RAD = math.radians(15)
MAX_WAYPOINT_TIME_S = 20.0

# Final approach (stop within 5 mm, centre to centre)
GOAL_CAPTURE_CM = 6.0       # this close to the goal, switch to slow pulses
GOAL_TOLERANCE_CM = 0.5
APPROACH_SPEED = 180        # raise if the motors do not move
APPROACH_PULSE_MS = 30     # lower if the robot overshoots
APPROACH_SETTLE_S = 0.9     # pause so the camera sees the new position
APPROACH_TIMEOUT_S = 45.0

# Camera feedback timeout
POSE_TIMEOUT_S = 1.0

# Communication
ACK_TIMEOUT = (1.5, 3.0)
POSE_STREAM_INTERVAL_S = 0.30
MIN_COMMAND_GAP_S = 0.15

UNDISTORT_ALPHA = 0.3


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

def send_motion(robot_id, direction, speed, duration_ms):
    """
    Send a movement or stop command to the ESP32.

    Expected firmware response:
        ACK:<sequence_number>
    """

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

    expected_ack = f"ACK:{seq}"

    try:
        with request_lock:
            response = requests.post(
                ESP32_URL + "/",
                data=payload,
                headers={"Connection": "close"},
                timeout=ACK_TIMEOUT
            )

        body = response.text.strip()

        if response.status_code == 200 and body == expected_ack:
            print(f"[ACK OK] {direction} -> {body}")
            time.sleep(MIN_COMMAND_GAP_S)
            return True

        print(
            f"[ACK ERROR] HTTP {response.status_code}, "
            f"received '{body}', expected '{expected_ack}'"
        )
        return False

    except requests.RequestException as exc:
        print(f"[ESP32 ERROR] {exc}")
        return False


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

        pose = {
            "marker_id": marker_id,
            "x": round(float(center_world[0]), 2),
            "y": round(float(center_world[1]), 2),
            "theta": round(math.degrees(math.atan2(dy, dx)), 2),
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
# CAMERA DISPLAY
# ============================================================

def camera_display_worker():
    window_name = "Warehouse Robot Camera"

    while not stop_event.is_set():

        with frame_lock:
            frame = (
                None if latest_frame is None
                else latest_frame.copy()
            )

            markers = dict(detected_markers)

        if frame is not None:

            for marker_id, info in markers.items():

                x = int(info["cx"])
                y = int(info["cy"])

                if marker_id == DEFAULT_ROBOT_ID:
                    color = (0, 255, 0)
                else:
                    color = (255, 200, 0)

                cv.circle(frame, (x, y), 14, color, 2)

                pose = info["pose"]

                if pose is not None:
                    label = (
                        f"ID {marker_id} "
                        f"({pose['x']:.1f}, {pose['y']:.1f}) cm"
                    )
                else:
                    label = f"ID {marker_id}"

                cv.putText(
                    frame,
                    label,
                    (x + 15, y - 10),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

            cv.imshow(window_name, frame)

        if cv.waitKey(20) & 0xFF == ord("q"):
            stop_event.set()
            break

    cv.destroyAllWindows()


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
# TKINTER CONTROL WINDOW
# ============================================================

def open_control_window():

    root = tk.Tk()

    root.title("Multi-Robot Warehouse Controller")
    root.geometry("550x430")
    root.resizable(False, False)

    status_var = tk.StringVar(
        value="Ready. Enter: goto <target_marker_id>"
    )

    robot_id_var = tk.StringVar(value=str(DEFAULT_ROBOT_ID))

    busy = {"value": False}

    def get_robot_id():
        try:
            return int(robot_id_var.get())
        except ValueError:
            return DEFAULT_ROBOT_ID

    def set_status(message):
        print(f"[STATUS] {message}")

        try:
            root.after(0, lambda: status_var.set(message))
        except (tk.TclError, RuntimeError):
            pass

    # --------------------------------------------------------
    # Run commands in background threads
    # --------------------------------------------------------

    def run_background(function):

        if busy["value"]:
            set_status("Another command is running.")
            return

        busy["value"] = True

        def worker():
            try:
                function()
            finally:
                busy["value"] = False

        threading.Thread(target=worker, daemon=True).start()

    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------

    tk.Label(
        root,
        text="Multi-Robot Warehouse Controller",
        font=("Segoe UI", 15, "bold")
    ).pack(pady=10)

    id_frame = tk.Frame(root)
    id_frame.pack(pady=5)

    tk.Label(id_frame, text="Robot Marker ID:").pack(side=tk.LEFT, padx=5)

    tk.Entry(
        id_frame,
        textvariable=robot_id_var,
        width=8,
        font=("Consolas", 12)
    ).pack(side=tk.LEFT)

    tk.Label(
        root,
        text=(
            "Commands:\n"
            "goto 7  = Navigate to marker 7 using C++ A*\n"
            "f       = Forward\n"
            "b       = Backward\n"
            "l       = Turn left\n"
            "r       = Turn right\n"
            "x       = Stop robot\n"
            "ping    = Test ESP32 connection\n"
            "q       = Exit"
        ),
        justify=tk.LEFT,
        font=("Consolas", 10)
    ).pack(pady=8)

    command_entry = tk.Entry(root, width=32, font=("Consolas", 13))
    command_entry.pack(pady=5)
    command_entry.focus_set()

    # --------------------------------------------------------
    # Submit command
    # --------------------------------------------------------

    def submit_command(event=None):

        raw = command_entry.get().strip().lower()
        command_entry.delete(0, tk.END)

        if not raw:
            return

        parts = raw.split()
        command = parts[0]
        robot_id = get_robot_id()

        if command in ("q", "quit", "exit"):
            close_window()
            return

        if command == "goto":

            if len(parts) != 2:
                set_status("Usage: goto <target_marker_id>")
                return

            try:
                target_id = int(parts[1])
            except ValueError:
                set_status("Target ID must be an integer.")
                return

            if busy["value"]:
                set_status("Robot is busy. Send x first.")
                return

            run_background(
                lambda: goto_marker_worker(robot_id, target_id, set_status)
            )
            return

        if command in ("stop", "x"):

            navigation_cancel_event.set()

            # Always send stop at once, even if a command is running.
            threading.Thread(
                target=send_stop,
                args=(robot_id,),
                daemon=True
            ).start()

            set_status("Stop command sent.")
            return

        if command == "ping":

            run_background(
                lambda: set_status(
                    "ESP32 reachable."
                    if ping_esp32()
                    else "ESP32 ping failed."
                )
            )
            return

        if command in ("f", "b", "l", "r"):

            duration = 0.4

            if len(parts) >= 2:
                try:
                    duration = float(parts[1])
                except ValueError:
                    set_status("Duration must be a number.")
                    return

            if busy["value"]:
                set_status("Robot is busy. Send x first.")
                return

            def manual_move():
                ok = send_motion(
                    robot_id,
                    command,
                    MOVE_SPEED,
                    int(duration * 1000)
                )

                set_status(
                    "Movement command acknowledged."
                    if ok
                    else "Movement command failed."
                )

            run_background(manual_move)
            return

        set_status(
            "Unknown command. Try: goto 7, f, b, l, r, x, ping, q"
        )

    command_entry.bind("<Return>", submit_command)

    tk.Button(
        root,
        text="Send Command",
        width=18,
        command=submit_command
    ).pack(pady=5)

    tk.Label(
        root,
        textvariable=status_var,
        wraplength=510,
        justify=tk.CENTER,
        fg="#1f5aa6",
        font=("Segoe UI", 9)
    ).pack(pady=10)

    # --------------------------------------------------------
    # Close window
    # --------------------------------------------------------

    def close_window():

        global continuous_pose_send

        navigation_cancel_event.set()
        stop_event.set()
        continuous_pose_send = False

        try:
            send_stop(get_robot_id())
        except Exception:
            pass

        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)

    root.mainloop()


# ============================================================
# MAIN
# ============================================================

def main():

    global continuous_pose_send

    print("======================================")
    print(" MULTI-ROBOT WAREHOUSE CONTROLLER")
    print("======================================")

    print("[SYSTEM] Robot ID:", DEFAULT_ROBOT_ID)
    print("[SYSTEM] ESP32:", ESP32_URL)
    print("[SYSTEM] Map:", MAP_SIZE_MM)

    threads = [
        threading.Thread(target=worker, daemon=True)
        for worker in (
            camera_worker,
            camera_display_worker,
            pose_stream_worker
        )
    ]

    for thread in threads:
        thread.start()

    try:
        open_control_window()

    finally:

        navigation_cancel_event.set()
        continuous_pose_send = False
        stop_event.set()

        try:
            send_stop(DEFAULT_ROBOT_ID)
        except Exception:
            pass

        for thread in threads:
            thread.join(timeout=2)

        cv.destroyAllWindows()

        print("[SYSTEM] Controller closed.")


if __name__ == "__main__":
    main()
