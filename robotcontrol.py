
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
    "http://192.168.137.100"
).rstrip("/")

DEFAULT_ROBOT_ID = 10

# Warehouse dimensions in millimetres
MAP_SIZE_MM = [840, 900]

# Physical ArUco marker size
MARKER_SIZE_CM = 6.0

# Camera
CAMERA_INDEX = 0
CALIB_FILE = "camera_calibration.npz"

# Coordinate conversion settings.
#
# IMPORTANT:
# Adjust these after checking your camera/world coordinate frame.
# The planner expects positive coordinates measured from the
# warehouse map origin.
#
# World X = camera X + offset
# World Y = camera Y * sign + offset
#
MAP_X_OFFSET_CM = 0.0
MAP_Y_OFFSET_CM = 0.0
MAP_Y_SIGN = 1.0

# Movement settings
MOVE_SPEED = 250
TURN_SPEED = 220

FORWARD_BURST_MS = 140
TURN_BURST_MS = 100

WAYPOINT_TOLERANCE_CM = 3.0
ANGLE_TOLERANCE_RAD = 0.20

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
world_homography = None
homography_lock = threading.Lock()
latest_frame = None
detected_markers = {}
latest_robot_poses = {}

sequence_number = 0
continuous_pose_send = True

navigation_active = False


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
    return send_motion(
        robot_id,
        "stop",
        0,
        0
    )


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

def camera_to_world(x_cm, y_cm, theta_deg):
    """
    Convert camera-relative coordinates into warehouse coordinates.

    The offsets and Y sign must be calibrated for your arena.
    """

    world_x = x_cm + MAP_X_OFFSET_CM

    world_y = (
        y_cm * MAP_Y_SIGN
        + MAP_Y_OFFSET_CM
    )

    world_theta = math.radians(theta_deg)

    if MAP_Y_SIGN < 0:
        world_theta = -world_theta

    return world_x, world_y, world_theta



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


def detect_markers(frame, camera_matrix=None, distortion=None):
    """
    Detect ArUco markers and transform their image positions
    into warehouse coordinates using the four corner markers.

    Warehouse coordinates:
        Top-left     = (0, 0)
        Bottom-left  = (0, map width)
        Bottom-right = (map length, map width)
        Top-right    = (map length, 0)

    Returned pose:
        x, y in cm
        theta in degrees
    """

    global world_homography

    markers = {}
    poses = {}

    aruco = cv.aruco
    dictionary = aruco.getPredefinedDictionary(
        aruco.DICT_4X4_50
    )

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

    image_centres = {}

    for index, marker_id in enumerate(ids.flatten()):
        marker_id = int(marker_id)
        image_points = corners[index].reshape(4, 2).astype(np.float32)

        center = image_points.mean(axis=0)

        image_centres[marker_id] = center

        markers[marker_id] = {
            "cx": float(center[0]),
            "cy": float(center[1]),
            "yaw_rad": math.atan2(
                image_points[1][1] - image_points[0][1],
                image_points[1][0] - image_points[0][0]
            ),
            "pose": None
        }

    # Calculate a new homography when all four corner markers are visible.
    required_corners = [0, 1, 2, 3]

    if all(marker_id in image_centres for marker_id in required_corners):

        src = np.array(
            [
                image_centres[0],  # Top-left
                image_centres[1],  # Bottom-left
                image_centres[2],  # Bottom-right
                image_centres[3]   # Top-right
            ],
            dtype=np.float32
        )

        map_length_cm = MAP_SIZE_MM[0] / 10.0
        map_width_cm = MAP_SIZE_MM[1] / 10.0

        dst = np.array(
            [
                [0.0, 0.0],
                [0.0, map_width_cm],
                [map_length_cm, map_width_cm],
                [map_length_cm, 0.0]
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

    # Transform all detected marker positions into warehouse coordinates.
    for index, marker_id in enumerate(ids.flatten()):

        marker_id = int(marker_id)

        image_points = corners[index].reshape(4, 2).astype(np.float32)

        center = image_points.mean(axis=0)

        # Transform marker centre.
        center_input = np.array(
            [[center]],
            dtype=np.float32
        )

        center_world = cv.perspectiveTransform(
            center_input,
            H
        )[0][0]

        world_x = float(center_world[0])
        world_y = float(center_world[1])

        # Transform a point along the marker's top edge to estimate heading.
        direction_points = np.array(
            [[
                image_points[0],
                image_points[1]
            ]],
            dtype=np.float32
        )

        direction_world = cv.perspectiveTransform(
            direction_points,
            H
        )[0]

        dx = float(direction_world[1][0] - direction_world[0][0])
        dy = float(direction_world[1][1] - direction_world[0][1])

        theta_deg = math.degrees(math.atan2(dy, dx))

        pose = {
            "marker_id": marker_id,
            "x": round(world_x, 2),
            "y": round(world_y, 2),
            "theta": round(theta_deg, 2),
            "timestamp": time.time()
        }

        poses[marker_id] = pose
        markers[marker_id]["pose"] = pose

    return markers, poses



# ============================================================
# CAMERA WORKER
# ============================================================

def camera_worker():
    global latest_frame
    global detected_markers
    global latest_robot_poses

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
                    new_camera_matrix, _ = (
                        cv.getOptimalNewCameraMatrix(
                            camera_matrix,
                            distortion,
                            (width, height),
                            UNDISTORT_ALPHA,
                            (width, height)
                        )
                    )

                frame = cv.undistort(
                    frame,
                    camera_matrix,
                    distortion,
                    None,
                    new_camera_matrix
                )

            markers, poses = detect_markers(
                frame,
                camera_matrix,
                distortion
            )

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
# GET LATEST ROBOT POSE
# ============================================================

def get_latest_pose(marker_id):
    with pose_lock:
        pose = latest_robot_poses.get(marker_id)

        if pose is None:
            return None

        pose = dict(pose)

    age = time.time() - pose["timestamp"]

    if age > POSE_TIMEOUT_S:
        return None

    return pose


# ============================================================
# CONTINUOUS POSE TRANSMISSION
# ============================================================

def pose_stream_worker():
    while not stop_event.is_set():

        if continuous_pose_send:

            pose = get_latest_pose(DEFAULT_ROBOT_ID)

            if pose is not None:
                send_pose_to_esp32(pose)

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

                cv.circle(
                    frame,
                    (x, y),
                    14,
                    color,
                    2
                )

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

            cv.imshow(
                window_name,
                frame
            )

        if cv.waitKey(20) & 0xFF == ord("q"):
            stop_event.set()
            break

    cv.destroyAllWindows()


# ============================================================
# ANGLE UTILITIES
# ============================================================

def wrap_angle(angle):
    while angle > math.pi:
        angle -= 2 * math.pi

    while angle < -math.pi:
        angle += 2 * math.pi

    return angle


# ============================================================
# C++ A* PATH PLANNING
# ============================================================


def generate_cpp_path(robot_id, target_id):
    """
    Generate a route using the C++ A* planner.

    Input coordinates: mm
    Returned waypoint coordinates: mm
    Heading: radians
    """

    robot_pose = get_latest_pose(robot_id)
    target_pose = get_latest_pose(target_id)

    if robot_pose is None:
        raise RuntimeError(
            f"Robot marker {robot_id} is not visible or its pose is stale."
        )

    if target_pose is None:
        raise RuntimeError(
            f"Target marker {target_id} is not visible or its pose is stale."
        )

    start = pose_for_planner(robot_pose)
    goal = pose_for_planner(target_pose)

    print("\n========== C++ PLANNER INPUT ==========")
    print("Map:", MAP_SIZE_MM)
    print("Robot:", robot_id, start)
    print("Target:", target_id, goal)

    # Validate coordinates before sending them to C++.
    for label, pose in (("Robot", start), ("Target", goal)):
        if not all(math.isfinite(float(v)) for v in pose):
            raise RuntimeError(
                f"{label} pose contains invalid coordinates."
            )

        if not (0 <= pose[0] <= MAP_SIZE_MM[0]):
            raise RuntimeError(
                f"{label} X coordinate {pose[0]:.1f} mm is outside "
                f"the map (0 to {MAP_SIZE_MM[0]} mm)."
            )

        if not (0 <= pose[1] <= MAP_SIZE_MM[1]):
            raise RuntimeError(
                f"{label} Y coordinate {pose[1]:.1f} mm is outside "
                f"the map (0 to {MAP_SIZE_MM[1]} mm)."
            )

    # Initialize the planner for one robot.
    planner.Planner_Init(1)

    map_size = [
        float(MAP_SIZE_MM[0]),
        float(MAP_SIZE_MM[1])
    ]

    robot_poses = [[
        float(start[0]),
        float(start[1]),
        float(start[2])
    ]]

    goal_poses = [[
        float(goal[0]),
        float(goal[1]),
        float(goal[2])
    ]]

    print("\n========== PLANNER ARGUMENTS ==========")
    print("Map size:", map_size)
    print("Robot poses:", robot_poses)
    print("Goal poses:", goal_poses)

    # Call the NEW three-argument C++ binding.
    result = planner.Planner_GeneratePaths(
        map_size,
        robot_poses,
        goal_poses
    )

    # The current C++ binding returns an integer status.
    if result != 0:
        raise RuntimeError(
            f"C++ path planning failed. Return code: {result}"
        )

    # Retrieve generated paths from C++.
    paths = planner.Planner_GetPaths()

    if not paths or not paths[0]:
        raise RuntimeError(
            "C++ planner returned an empty path."
        )

    path = paths[0]

    print("\n========== C++ A* PATH ==========")

    for index, point in enumerate(path):
        print(index, point)

    return path




# ============================================================
# FOLLOW THE C++ PATH
# ============================================================

def follow_cpp_path(robot_id, path, set_status):
    """
    Follows the C++ A* path using camera feedback.

    Each path point contains:
        [x_mm, y_mm, theta_rad, time, tag]

    The ESP32 receives short forward/turn commands.
    The camera provides updated position feedback.
    """

    global navigation_active

    navigation_active = True

    try:

        for waypoint_index, waypoint in enumerate(path):

            if stop_event.is_set():
                break

            if navigation_cancel_event.is_set():
                break

            if len(waypoint) < 5:
                continue

            target_x_cm = float(waypoint[0]) / 10.0
            target_y_cm = float(waypoint[1]) / 10.0

            set_status(
                f"Following waypoint {waypoint_index + 1}/{len(path)}"
            )

            while not stop_event.is_set():

                if navigation_cancel_event.is_set():
                    send_stop(robot_id)
                    set_status("Navigation cancelled.")
                    return

                current_pose = get_latest_pose(robot_id)

                if current_pose is None:
                    send_stop(robot_id)
                    set_status(
                        "Robot pose lost. Waiting for camera..."
                    )
                    time.sleep(0.2)
                    continue

                current_x = current_pose["x"]
                current_y = current_pose["y"]

                current_theta = math.radians(
                    current_pose["theta"]
                )

                dx = target_x_cm - current_x
                dy = target_y_cm - current_y

                distance = math.hypot(dx, dy)

                # This waypoint has been reached.
                if distance <= WAYPOINT_TOLERANCE_CM:
                    break

                desired_theta = math.atan2(dy, dx)

                angle_error = wrap_angle(
                    desired_theta - current_theta
                )

                # Turn toward the waypoint first.
                if abs(angle_error) > ANGLE_TOLERANCE_RAD:

                    direction = (
                        "l" if angle_error > 0 else "r"
                    )

                    ok = send_motion(
                        robot_id,
                        direction,
                        TURN_SPEED,
                        TURN_BURST_MS
                    )

                else:

                    # Move forward in a short burst.
                    ok = send_motion(
                        robot_id,
                        "f",
                        MOVE_SPEED,
                        FORWARD_BURST_MS
                    )

                if not ok:
                    send_stop(robot_id)

                    set_status(
                        "Movement failed: ESP32 did not ACK. "
                        "Navigation stopped."
                    )
                    return

                time.sleep(0.05)

        send_stop(robot_id)

        if navigation_cancel_event.is_set():
            set_status("Navigation cancelled.")
        else:
            set_status("Destination reached. Robot stopped.")

    finally:
        navigation_active = False


# ============================================================
# GOTO COMMAND WORKER
# ============================================================

def goto_marker_worker(robot_id, target_id, set_status):

    if robot_id == target_id:
        set_status("Robot ID and target ID cannot be the same.")
        return

    navigation_cancel_event.clear()

    try:

        set_status(
            f"Planning route: robot {robot_id} -> marker {target_id}"
        )

        # 1. Get route from C++ A* planner.
        path = generate_cpp_path(
            robot_id,
            target_id
        )

        if navigation_cancel_event.is_set():
            return

        # 2. Follow returned C++ waypoints.
        follow_cpp_path(
            robot_id,
            path,
            set_status
        )

    except Exception as exc:

        print("[NAVIGATION ERROR]", exc)

        send_stop(robot_id)

        set_status(
            f"Navigation error: {exc}"
        )


# ============================================================
# TKINTER CONTROL WINDOW
# ============================================================

def open_control_window():

    root = tk.Tk()

    root.title("Multi-Robot Warehouse Controller")
    root.geometry("550x330")
    root.resizable(False, False)

    status_var = tk.StringVar(
        value="Ready. Enter: goto <target_marker_id>"
    )

    robot_id_var = tk.StringVar(
        value=str(DEFAULT_ROBOT_ID)
    )

    busy = {"value": False}

    def get_robot_id():
        try:
            return int(robot_id_var.get())
        except ValueError:
            return DEFAULT_ROBOT_ID

    def set_status(message):
        try:
            root.after(
                0,
                lambda: status_var.set(message)
            )
        except tk.TclError:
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

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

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

    tk.Label(
        id_frame,
        text="Robot Marker ID:"
    ).pack(side=tk.LEFT, padx=5)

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
            "goto 2  = Navigate to marker 2 using C++ A*\n"
            "f      = Forward\n"
            "b      = Backward\n"
            "l      = Turn left\n"
            "r      = Turn right\n"
            "stop   = Stop robot\n"
            "ping   = Test ESP32 connection\n"
            "q      = Exit"
        ),
        justify=tk.LEFT,
        font=("Consolas", 10)
    ).pack(pady=8)

    command_entry = tk.Entry(
        root,
        width=32,
        font=("Consolas", 13)
    )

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

            navigation_cancel_event.set()

            def start_navigation():
                # Wait briefly for the previous navigation thread to
                # observe cancellation before starting another.
                time.sleep(0.1)

                goto_marker_worker(
                    robot_id,
                    target_id,
                    set_status
                )

            run_background(start_navigation)
            return

        if command in ("stop", "x"):

            navigation_cancel_event.set()

            run_background(
                lambda: (
                    send_stop(robot_id),
                    set_status("Stop command sent.")
                )
            )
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

            navigation_cancel_event.set()

            duration = 0.4

            if len(parts) >= 2:
                try:
                    duration = float(parts[1])
                except ValueError:
                    set_status("Duration must be a number.")
                    return

            duration_ms = int(duration * 1000)

            def manual_move():
                ok = send_motion(
                    robot_id,
                    command,
                    MOVE_SPEED,
                    duration_ms
                )

                set_status(
                    "Movement command acknowledged."
                    if ok
                    else "Movement command failed."
                )

            run_background(manual_move)
            return

        set_status(
            "Unknown command. Try: goto 2, f, b, l, r, stop, ping, q"
        )

    command_entry.bind(
        "<Return>",
        submit_command
    )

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

    root.protocol(
        "WM_DELETE_WINDOW",
        close_window
    )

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

    # Initialize one-robot planner.
    # Planner_GeneratePaths will also initialize it before each
    # individual navigation request.
    planner.Planner_Init(1)

    camera_thread = threading.Thread(
        target=camera_worker,
        daemon=True
    )

    display_thread = threading.Thread(
        target=camera_display_worker,
        daemon=True
    )

    pose_thread = threading.Thread(
        target=pose_stream_worker,
        daemon=True
    )

    camera_thread.start()
    display_thread.start()
    pose_thread.start()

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

        camera_thread.join(timeout=2)
        display_thread.join(timeout=2)
        pose_thread.join(timeout=2)

        cv.destroyAllWindows()

        print("[SYSTEM] Controller closed.")


if __name__ == "__main__":
    main()