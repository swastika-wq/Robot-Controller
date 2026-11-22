import math
import os
import threading
import time
import tkinter as tk
import cv2 as cv
import requests

DEFAULT_URL = "http://192.168.137.221"
DEFAULT_ROBOT_ID = 10
MOVE_SPEED = 250
DEFAULT_DUR_S = 0.6
MIN_REQUEST_GAP_S = 0.35   # Anti-spam delay between requests
ACK_TIMEOUT = (1.5, 3.0)   # (connect timeout, read timeout)
STOP_RADIUS_PX = 65.0
ANGLE_TOL_RAD = 0.35

_stop_event = threading.Event()
_nav_cancel_event = threading.Event()
_ack_gate = threading.Lock()      # Ensures one ACK-confirmed request at a time
_seq_lock = threading.Lock()
_frame_lock = threading.Lock()

_seq_counter = 0
_last_req_finished_t = 0.0
_latest_frame = None
_detected_markers = {}


def get_robot_url() -> str:
    return os.environ.get("ROBOT_3_URL", DEFAULT_URL).rstrip("/")


def _next_seq() -> int:
    global _seq_counter
    with _seq_lock:
        _seq_counter += 1
        return _seq_counter


def _diagnose_failure(url: str, reason: str) -> str:
    r_low = reason.lower()
    if "connecttimeout" in r_low or "timed out" in r_low:
        hint = "Timeout: ESP32 unreachable, asleep, reconnecting to 'Niroj', or IP changed from 192.168.137.39."
    elif "refused" in r_low or "reset" in r_low or "10061" in r_low or "10054" in r_low:
        hint = "Connection reset/refused: ESP32 server busy/restarting or motor power spike reset the ESP32."
    elif "missing_ack" in r_low or "ignored_id" in r_low:
        hint = "No ACK match: Check ESP32 ROBOT_ID (10) / ROBOT_HW_NUM (3) and ensure esp32_tb6612_ack.ino is flashed."
    else:
        hint = "Network/HTTP error: Check 'Niroj' Wi-Fi link, IP address, and ESP32 Serial Monitor."
    msg = f"[ACK FAIL] {url} -> {reason}\n  Likely cause: {hint}"
    print(msg)
    return hint


def send_and_wait_ack(url: str, payload: dict, tag: str) -> tuple[bool, str]:
    """
    Send a single command, wait for explicit ACK:<seq> from ESP32,
    and enforce MIN_REQUEST_GAP_S to prevent request spamming.
    """
    global _last_req_finished_t

    with _ack_gate:
        # Enforce anti-spam delay after previous request
        elapsed = time.time() - _last_req_finished_t
        if elapsed < MIN_REQUEST_GAP_S:
            time.sleep(MIN_REQUEST_GAP_S - elapsed)

        seq = _next_seq()
        req_payload = dict(payload)
        req_payload["seq"] = str(seq)
        expected_ack = f"ACK:{seq}"

        try:
            resp = requests.post(
                url + "/",
                data=req_payload,
                headers={"Connection": "close"},
                timeout=ACK_TIMEOUT,
            )
            body = (resp.text or "").strip()
            _last_req_finished_t = time.time()

            if resp.status_code == 200 and body == expected_ack:
                print(f"[ACK OK #{seq}] {tag} -> {body}")
                return True, body

            reason = f"HTTP {resp.status_code}, body='{body}' (expected '{expected_ack}') [MISSING_ACK]"
            hint = _diagnose_failure(url, reason)
            return False, hint

        except requests.RequestException as exc:
            _last_req_finished_t = time.time()
            hint = _diagnose_failure(url, str(exc))
            return False, hint


def ping_and_wait_ack(url: str) -> tuple[bool, str]:
    with _ack_gate:
        elapsed = time.time() - _last_req_finished_t
        if elapsed < MIN_REQUEST_GAP_S:
            time.sleep(MIN_REQUEST_GAP_S - elapsed)
        try:
            resp = requests.get(
                url + "/",
                headers={"Connection": "close"},
                timeout=ACK_TIMEOUT,
            )
            body = (resp.text or "").strip()
            _last_req_finished_t = time.time()
            if resp.status_code == 200 and body.startswith("ACK:PING"):
                print(f"[PING ACK] {body}")
                return True, body
            return False, _diagnose_failure(url, f"HTTP {resp.status_code}, body='{body}' [MISSING_ACK]")
        except requests.RequestException as exc:
            _last_req_finished_t = time.time()
            return False, _diagnose_failure(url, str(exc))


def _detect_aruco_centers(frame):
    found = {}
    aruco_mod = getattr(cv, "aruco", None)
    if aruco_mod is None:
        return found

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    dictionary = aruco_mod.getPredefinedDictionary(aruco_mod.DICT_4X4_50)

    if hasattr(aruco_mod, "ArucoDetector"):
        params = aruco_mod.DetectorParameters()
        detector = aruco_mod.ArucoDetector(dictionary, params)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        params = aruco_mod.DetectorParameters_create()
        corners, ids, _ = aruco_mod.detectMarkers(gray, dictionary, parameters=params)

    if ids is not None and len(ids) > 0:
        for idx, marker_id in enumerate(ids.flatten()):
            pts = corners[idx][0]
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
            dx = float(pts[1][0] - pts[0][0])
            dy = float(pts[1][1] - pts[0][1])
            yaw = math.atan2(dy, dx)
            found[int(marker_id)] = (cx, cy, yaw)

    return found


def _wrap_angle(rad: float) -> float:
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


def _camera_worker(cam_index: int = 0):
    global _latest_frame, _detected_markers
    cap = cv.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERR] Could not open camera index {cam_index}")
        _stop_event.set()
        return

    try:
        while not _stop_event.is_set():
            ok, frame = cap.read()
            if ok and frame is not None:
                markers = _detect_aruco_centers(frame)
                with _frame_lock:
                    _latest_frame = frame
                    _detected_markers = markers
            time.sleep(0.03)
    finally:
        cap.release()


def _stream_window_worker(get_active_robot_id):
    win_name = "Live Camera Stream (ACK Mode)"
    while not _stop_event.is_set():
        with _frame_lock:
            frame = None if _latest_frame is None else _latest_frame.copy()
            markers = dict(_detected_markers)

        robot_id = get_active_robot_id()

        if frame is not None:
            for mid, (cx, cy, _) in markers.items():
                color = (0, 255, 0) if mid == robot_id else (255, 200, 0)
                cv.circle(frame, (int(cx), int(cy)), 14, color, 2)
                cv.putText(
                    frame,
                    f"ID {mid}",
                    (int(cx) + 16, int(cy) - 6),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )

            cv.putText(
                frame,
                f"Active ID: {robot_id} | Seen IDs: {sorted(markers.keys())} | Gap: {MIN_REQUEST_GAP_S}s",
                (15, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv.imshow(win_name, frame)

        if cv.waitKey(20) & 0xFF == ord("q"):
            _stop_event.set()
            break

    cv.destroyAllWindows()


def _goto_marker_worker(url: str, robot_id: int, target_id: int, set_status):
    """
    Waits for explicit ACK after every command before sending the next step.
    Stops immediately if ACK fails so we never spam a dead/unreachable robot.
    """
    _nav_cancel_event.clear()
    deadline = time.time() + 30.0
    set_status(f"Going ID {robot_id} -> ID {target_id} (ACK-gated)...")

    while not _stop_event.is_set() and not _nav_cancel_event.is_set() and time.time() < deadline:
        with _frame_lock:
            markers = dict(_detected_markers)

        if robot_id in markers and target_id in markers:
            rx, ry, rth = markers[robot_id]
            tx, ty, _ = markers[target_id]
            dist = math.hypot(tx - rx, ty - ry)

            if dist <= STOP_RADIUS_PX:
                ok, info = send_and_wait_ack(url, {"id": str(robot_id), "dtype": "stop"}, f"STOP@ID{target_id}")
                set_status(f"Arrived ID {target_id} ({dist:.0f}px) | {info}")
                return

            desired_th = math.atan2(ty - ry, tx - rx)
            err = _wrap_angle(desired_th - rth)
            if abs(err) > ANGLE_TOL_RAD:
                turn_dir = "l" if err > 0 else "r"
                payload = {"id": str(robot_id), "dtype": "move", "dir": turn_dir, "speed": 220, "dur_ms": 180}
                ok, info = send_and_wait_ack(url, payload, f"TURN {turn_dir}")
                if not ok:
                    set_status(f"ABORTED (No ACK): {info}")
                    return
                set_status(f"ACK OK | Turn {turn_dir} (err={math.degrees(err):.0f} deg)")
            else:
                payload = {"id": str(robot_id), "dtype": "move", "dir": "f", "speed": MOVE_SPEED, "dur_ms": 180}
                ok, info = send_and_wait_ack(url, payload, "FWD")
                if not ok:
                    set_status(f"ABORTED (No ACK): {info}")
                    return
                set_status(f"ACK OK | FWD (dist={dist:.0f}px)")
        else:
            send_and_wait_ack(url, {"id": str(robot_id), "dtype": "stop"}, "WAIT_STOP")
            set_status(f"Waiting for ID {robot_id} & ID {target_id} in camera...")
            time.sleep(0.4)

        time.sleep(0.1)

    send_and_wait_ack(url, {"id": str(robot_id), "dtype": "stop"}, "NAV_END_STOP")
    set_status("Navigation finished -> STOPPED")


def open_typer_box(robot_url: str):
    root = tk.Tk()
    root.title("Robot ACK Command Box")
    root.geometry("500x255")
    root.resizable(False, False)

    status_var = tk.StringVar(value=f"Target: {robot_url} | Waiting for ACK before next cmd")
    active_id_box = {"id": DEFAULT_ROBOT_ID}
    busy_state = {"busy": False}

    def get_active_id() -> int:
        try:
            return int(id_entry.get().strip())
        except Exception:
            return active_id_box["id"]

    def set_status(msg: str):
        root.after(0, lambda m=msg: status_var.set(m))

    def execute_guarded(fn, label: str):
        if busy_state["busy"]:
            set_status("Hold on: waiting for previous ESP32 ACK...")
            return
        busy_state["busy"] = True
        set_status(f"Sending {label}... waiting for ACK")

        def _worker():
            try:
                ok, info = fn()
                if ok:
                    set_status(f"CONFIRMED ({info}): {label}")
                else:
                    set_status(f"NO ACK: {info}")
            finally:
                root.after(0, lambda: busy_state.__setitem__("busy", False))

        threading.Thread(target=_worker, daemon=True).start()

    top_row = tk.Frame(root, pady=6)
    top_row.pack()
    tk.Label(top_row, text="Robot ID:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 4))
    id_entry = tk.Entry(top_row, font=("Consolas", 11), width=6)
    id_entry.insert(0, str(DEFAULT_ROBOT_ID))
    id_entry.pack(side=tk.LEFT)

    tk.Label(
        root,
        text="Commands: f, r, l, b, x (optional sec: 'f 0.7'), 'goto 2', or 'ping'\nWaits for ESP32 ACK and pauses between requests to prevent spam",
        font=("Segoe UI", 9),
    ).pack()

    cmd_entry = tk.Entry(root, font=("Consolas", 13), width=30)
    cmd_entry.pack(pady=6)
    cmd_entry.focus_set()

    def submit_command(event=None):
        raw = cmd_entry.get().strip().lower()
        cmd_entry.delete(0, tk.END)
        if not raw:
            return

        rid = get_active_id()
        active_id_box["id"] = rid
        parts = raw.split()
        cmd = parts[0]

        if cmd in ("q", "quit", "exit"):
            close_all()
            return

        if cmd == "ping":
            _nav_cancel_event.set()
            execute_guarded(lambda: ping_and_wait_ack(robot_url), "PING")
            return

        if cmd == "goto" and len(parts) >= 2:
            try:
                target_id = int(parts[1])
            except ValueError:
                set_status("Invalid target ID after goto (example: goto 2)")
                return
            _nav_cancel_event.set()
            threading.Thread(
                target=_goto_marker_worker,
                args=(robot_url, rid, target_id, set_status),
                daemon=True,
            ).start()
            return

        _nav_cancel_event.set()
        dur_s = float(parts[1]) if len(parts) > 1 else DEFAULT_DUR_S

        if cmd in ("x", "stop"):
            execute_guarded(
                lambda r=rid: send_and_wait_ack(robot_url, {"id": str(r), "dtype": "stop"}, f"ID {r} STOP"),
                f"ID {rid} STOP",
            )
        elif cmd in ("f", "r", "l", "b"):
            payload = {
                "id": str(rid),
                "dtype": "move",
                "dir": cmd,
                "speed": MOVE_SPEED,
                "dur_ms": int(dur_s * 1000),
            }
            execute_guarded(
                lambda r=rid, p=payload, c=cmd, d=dur_s: send_and_wait_ack(robot_url, p, f"ID {r} {c.upper()} {d:.2f}s"),
                f"ID {rid} {cmd.upper()} ({dur_s:.2f}s)",
            )
        else:
            set_status("Unknown command. Use: f, r, l, b, x, goto <id>, ping, or q")

    cmd_entry.bind("<Return>", submit_command)

    tk.Button(root, text="Send (Wait ACK)", width=15, command=submit_command).pack(pady=4)
    tk.Label(root, textvariable=status_var, font=("Segoe UI", 9), fg="#1f5aa6", wraplength=470, justify=tk.CENTER).pack()

    def close_all():
        _nav_cancel_event.set()
        _stop_event.set()
        try:
            send_and_wait_ack(robot_url, {"id": str(get_active_id()), "dtype": "stop"}, "EXIT_STOP")
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_all)

    def watch_stop():
        if _stop_event.is_set():
            try:
                root.destroy()
            except tk.TclError:
                pass
            return
        root.after(100, watch_stop)

    root.after(100, watch_stop)
    root.mainloop()
    return get_active_id


def main():
    robot_url = get_robot_url()
    active_id_getter = lambda: DEFAULT_ROBOT_ID

    t_cam = threading.Thread(target=_camera_worker, args=(0,), daemon=True)
    t_win = threading.Thread(target=_stream_window_worker, args=(lambda: active_id_getter(),), daemon=True)
    t_cam.start()
    t_win.start()

    try:
        active_id_getter = open_typer_box(robot_url)
    finally:
        _nav_cancel_event.set()
        _stop_event.set()
        try:
            send_and_wait_ack(robot_url, {"id": str(DEFAULT_ROBOT_ID), "dtype": "stop"}, "FINAL_STOP")
        except Exception:
            pass
        t_cam.join(timeout=1.0)
        t_win.join(timeout=1.0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()