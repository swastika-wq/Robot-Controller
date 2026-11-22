import contextlib
import io
import os
import threading
import time
import cv2 as cv
import requests
import constants
import cv_main


_http_session = requests.Session()
_stop_event = threading.Event()
_vision_lock = threading.Lock()

_latest_frame = None
_latest_poses = {}
_latest_ids = []


def _clamp_pwm(val: int) -> int:
    return max(55, min(125, int(round(val))))


def _send_pwm(url: str, left_pwm: int, right_pwm: int, timeout_s: float = 1.5) -> bool:
    s1 = _clamp_pwm(left_pwm)
    s2 = _clamp_pwm(right_pwm)
    try:
        resp = _http_session.post(
            url,
            data={"dtype": "speed", "servo1": s1, "servo2": s2},
            timeout=(0.6, timeout_s),
        )
        return resp.status_code == 200
    except requests.RequestException as exc:
        print(f"\n[NET ERR] Failed sending PWM ({s1}, {s2}) to {url}: {type(exc).__name__}")
        return False


def _send_magnet(url: str, power: int, timeout_s: float = 1.5) -> bool:
    try:
        resp = _http_session.post(
            url,
            data={"dtype": "pallet", "power": 1 if power else 0},
            timeout=(0.6, timeout_s),
        )
        return resp.status_code == 200
    except requests.RequestException as exc:
        print(f"\n[NET ERR] Failed sending magnet={power} to {url}: {type(exc).__name__}")
        return False


def _vision_worker(cv_sys: cv_main.CV):
    """Continuously maintains the flattened vision field without flooding stdout."""
    global _latest_frame, _latest_poses, _latest_ids

    while not _stop_event.is_set():
        try:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink):
                cv_sys.cv_runLocalizer()
                poses, ids = cv_sys.cv_GetRobotPositions()

            frame = None
            if getattr(cv_sys, "latestSandboxImage", None) is not None:
                frame = cv_sys.latestSandboxImage.copy()

            with _vision_lock:
                _latest_ids = list(ids) if ids is not None else []
                _latest_poses = dict(zip(_latest_ids, poses)) if poses is not None else {}
                if frame is not None:
                    _latest_frame = frame
        except Exception as exc:
            print(f"\n[CV WARN] Vision loop tick issue: {exc}")

        time.sleep(0.05)


def _preview_worker(robot_fid: int):
    """Displays the live flattened vision field without blocking terminal input."""
    win_name = "Manual Control - Vision Field"
    while not _stop_event.is_set():
        with _vision_lock:
            frame = None if _latest_frame is None else _latest_frame.copy()
            poses = dict(_latest_poses)
            ids = list(_latest_ids)

        if frame is not None:
            hud = f"Detected IDs: {ids}"
            if robot_fid in poses:
                rx, ry, rth = poses[robot_fid]
                hud += f" | Robot {robot_fid}: ({rx:.0f}, {ry:.0f}, {rth:.2f} rad)"
                cv.circle(frame, (int(rx), int(ry)), 18, (0, 255, 0), 3)

            cv.putText(
                frame,
                hud,
                (20, 35),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv.imshow(win_name, cv.resize(frame, (960, 720)))

        if cv.waitKey(20) & 0xFF == ord("q"):
            _stop_event.set()
            break

    cv.destroyAllWindows()


def _run_timed_motion(url: str, left_pwm: int, right_pwm: int, duration_s: float):
    ok = _send_pwm(url, left_pwm, right_pwm)
    if not ok:
        return
    if duration_s > 0:
        end_t = time.time() + duration_s
        while time.time() < end_t and not _stop_event.is_set():
            _send_pwm(url, left_pwm, right_pwm)
            time.sleep(0.25)
        _send_pwm(url, 90, 90)


def main():
    constants.validate_fiducial_config()
    if os.environ.get("ROBOT_ENABLE_MOTORS", "0") != "1":
        raise RuntimeError("Set $env:ROBOT_ENABLE_MOTORS = '1' before running.")

    robot_fid = constants.ROBOT_FIDUCIALS[0]
    hw_num = constants.ROBOT_HARDWARE_NUMBERS[0]
    url = constants.get_robot_base_url(hw_num)

    print(f"Initializing vision field for Marker {robot_fid} (HW #{hw_num}) -> {url}")
    cv_sys = cv_main.CV()
    with contextlib.redirect_stdout(io.StringIO()):
        cv_sys.cv_InitComputerVision()

    t_vis = threading.Thread(target=_vision_worker, args=(cv_sys,), daemon=True)
    t_prev = threading.Thread(target=_preview_worker, args=(robot_fid,), daemon=True)
    t_vis.start()
    t_prev.start()

    print("\n--- Manual Terminal Controls ---")
    print("  w [sec]           : Forward (default 0.6s)")
    print("  s [sec]           : Backward (default 0.6s)")
    print("  a [sec]           : Turn left (default 0.4s)")
    print("  d [sec]           : Turn right (default 0.4s)")
    print("  pwm <L> <R> [sec] : Raw servo PWM (90=stop, e.g. pwm 105 75 0.6)")
    print("  mag on | mag off  : Electromagnet on/off")
    print("  x / stop          : Stop wheels immediately (90, 90)")
    print("  pos               : Show latest vision pose for tracked robot")
    print("  q                 : Stop and quit\n")

    FWD_LEFT, FWD_RIGHT = 104, 76
    REV_LEFT, REV_RIGHT = 76, 104
    TURN_L_LEFT, TURN_L_RIGHT = 78, 78
    TURN_R_LEFT, TURN_R_RIGHT = 102, 102

    try:
        while not _stop_event.is_set():
            try:
                raw = input("cmd> ").strip().lower()
            except EOFError:
                break

            if not raw:
                continue

            parts = raw.split()
            cmd = parts[0]

            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("x", "stop"):
                _send_pwm(url, 90, 90)
                print("Stopped (90, 90).")
            elif cmd == "w":
                dur = float(parts[1]) if len(parts) > 1 else 0.6
                _run_timed_motion(url, FWD_LEFT, FWD_RIGHT, dur)
                print("Forward complete.")
            elif cmd == "s":
                dur = float(parts[1]) if len(parts) > 1 else 0.6
                _run_timed_motion(url, REV_LEFT, REV_RIGHT, dur)
                print("Backward complete.")
            elif cmd == "a":
                dur = float(parts[1]) if len(parts) > 1 else 0.4
                _run_timed_motion(url, TURN_L_LEFT, TURN_L_RIGHT, dur)
                print("Turn left complete.")
            elif cmd == "d":
                dur = float(parts[1]) if len(parts) > 1 else 0.4
                _run_timed_motion(url, TURN_R_LEFT, TURN_R_RIGHT, dur)
                print("Turn right complete.")
            elif cmd == "pwm" and len(parts) >= 3:
                lp = int(parts[1])
                rp = int(parts[2])
                dur = float(parts[3]) if len(parts) > 3 else 0.0
                _run_timed_motion(url, lp, rp, dur)
                print(f"Sent PWM ({_clamp_pwm(lp)}, {_clamp_pwm(rp)}).")
            elif cmd == "mag" and len(parts) >= 2:
                if parts[1] in ("on", "1", "enable"):
                    _send_magnet(url, 1)
                    print("Magnet ON.")
                elif parts[1] in ("off", "0", "disable"):
                    _send_magnet(url, 0)
                    print("Magnet OFF.")
                else:
                    print("Usage: mag on | mag off")
            elif cmd == "pos":
                with _vision_lock:
                    ids_copy = list(_latest_ids)
                    pose = _latest_poses.get(robot_fid)
                print(f"Detected IDs: {ids_copy} | Robot {robot_fid} pose: {pose}")
            else:
                print("Unknown command. Type w, s, a, d, pwm <L> <R> [sec], mag on/off, x, pos, or q.")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        _stop_event.set()
        try:
            _send_pwm(url, 90, 90)
            _send_magnet(url, 0)
        except Exception:
            pass
        t_vis.join(timeout=1.0)
        t_prev.join(timeout=1.0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()