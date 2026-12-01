from pathlib import Path
import time
import cv2 as cv
import numpy as np

# ==============================================================================
# REAL-WORLD MEASUREMENTS REQUIRED (UPDATE THESE TO MATCH YOUR PHYSICAL SETUP)
# ==============================================================================
# 1. Physical side length of each printed ArUco marker (in mm).
#    Required so pose estimation and world coordinates have true physical scale.
MARKER_SIZE_MM = 75.0

# 2. Optional marker ID to treat as the reference marker for the robot.
#    Set to None to use the first detected marker in the frame.
ROBOT_REFERENCE_MARKER_ID = None

# 3. Rigid transform from the ArUco marker frame (M) to the Robot frame (R):
#    p_R = R_MR @ p_M + t_MR
#    Update R_MARKER_TO_ROBOT and t_MARKER_TO_ROBOT_MM (in mm) if the marker
#    is offset from the robot's origin/axes.
R_MARKER_TO_ROBOT = np.eye(3, dtype=np.float64)
t_MARKER_TO_ROBOT_MM = np.zeros((3, 1), dtype=np.float64)

# 4. Known planar Z height (in mm) for transforming 2D image points onto a
#    world plane (e.g., tabletop Z = 0.0 mm).
DEFAULT_DETECTION_Z_MM = 0.0

# 5. Undistortion crop balance alpha in [0.0, 1.0]:
#    0.0 = crops out black borders; 1.0 = preserves full sensor FOV.
UNDISTORT_ALPHA = 0.5

# ArUco dictionary and camera index
ARUCO_DICT_TYPE = cv.aruco.DICT_4X4_50
CAMERA_INDEX = 0
# ==============================================================================


def load_calibration(filename="camera_calibration.npz"):
    """Loads camera matrix and distortion coefficients from working or script dir."""
    candidates = [
        Path.cwd() / filename,
        Path(__file__).resolve().parent / filename,
    ]
    for path in candidates:
        if path.exists():
            data = np.load(path, allow_pickle=True)
            return data["mtx"], data["dist"], path
    raise FileNotFoundError(
        f"Could not find '{filename}' in working directory or script directory."
    )


def build_aruco_detector(dict_type):
    """Creates ArUco detector compatible with modern and legacy OpenCV builds."""
    dictionary = cv.aruco.getPredefinedDictionary(dict_type)
    params = cv.aruco.DetectorParameters()
    if hasattr(cv.aruco, "ArucoDetector"):
        return cv.aruco.ArucoDetector(dictionary, params), dictionary, params, True
    return None, dictionary, params, False


def detect_markers(gray, detector_bundle):
    detector, dictionary, params, use_new_api = detector_bundle
    if use_new_api:
        return detector.detectMarkers(gray)
    return cv.aruco.detectMarkers(gray, dictionary, parameters=params)


def estimate_marker_poses(corners, marker_size_mm, mtx, dist):
    """Estimates 6-DoF pose (rvec, tvec, R_cm, T_cm) for each detected marker."""
    half = marker_size_mm / 2.0
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )

    poses = {}
    if corners is None or len(corners) == 0:
        return poses

    for idx, c in enumerate(corners):
        img_pts = c.reshape(4, 2).astype(np.float32)
        ok, rvec, tvec = cv.solvePnP(obj_pts, img_pts, mtx, dist)
        if not ok:
            continue
        R_cm, _ = cv.Rodrigues(rvec)
        T_cm = np.eye(4, dtype=np.float64)
        T_cm[:3, :3] = R_cm
        T_cm[:3, 3] = tvec.reshape(3)
        poses[idx] = (rvec, tvec, R_cm, T_cm)
    return poses


def rotation_matrix_to_theta_deg(R):
    """Extracts planar heading / yaw angle (theta) in degrees from a 3x3 rotation matrix."""
    yaw_rad = np.arctan2(R[1, 0], R[0, 0])
    return float(np.degrees(yaw_rad))


def build_robot_pose(
    marker_id: int,
    t_vec_mm,
    R_mat,
    corners_px=None,
    frame_shape=None,
    timestamp=None,
) -> dict:
    """
    Generates the robot pose dictionary from measured translation (mm) and rotation.

    Parameters:
    - marker_id: int ID of the detected ArUco marker
    - t_vec_mm: 3-element translation vector in millimeters
    - R_mat: 3x3 rotation matrix representing orientation
    - corners_px: optional (4, 2) marker corners in pixels to estimate detection confidence
    - frame_shape: optional (h, w) tuple used with corners_px for confidence heuristic
    - timestamp: optional numeric timestamp (defaults to current epoch time)
    """
    t = np.asarray(t_vec_mm, dtype=np.float64).reshape(3)
    R = np.asarray(R_mat, dtype=np.float64).reshape(3, 3)

    x_cm = float(t[0] / 10.0)
    y_cm = float(t[1] / 10.0)
    theta_deg = rotation_matrix_to_theta_deg(R)

    confidence = 1.0
    if corners_px is not None and frame_shape is not None:
        h, w = frame_shape[:2]
        pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
        # Penalize slightly if any corner is very close to the image border
        margin_px = min(
            np.min(pts[:, 0]),
            np.min(pts[:, 1]),
            (w - 1) - np.max(pts[:, 0]),
            (h - 1) - np.max(pts[:, 1]),
        )
        if margin_px < 15.0:
            confidence = max(0.5, round(float(margin_px / 15.0) * 0.5 + 0.5, 2))

    robot_pose = {
        "marker_id": int(marker_id),
        "x": round(x_cm, 2),          # cm
        "y": round(y_cm, 2),          # cm
        "theta": round(theta_deg, 2), # degrees
        "confidence": float(confidence),
        "timestamp": time.time() if timestamp is None else timestamp,
    }
    return robot_pose


def pixel_to_world_on_plane(pt_px, new_mtx, T_cam_to_world, z_world_mm=0.0):
    """Transforms a 2D undistorted pixel (u, v) into 3D world coords (mm) at plane Z = z_world_mm."""
    u, v = float(pt_px[0]), float(pt_px[1])
    fx, fy = new_mtx[0, 0], new_mtx[1, 1]
    cx, cy = new_mtx[0, 2], new_mtx[1, 2]

    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    R_cw = T_cam_to_world[:3, :3]
    t_cw = T_cam_to_world[:3, 3]

    ray_world = R_cw @ ray_cam
    if abs(ray_world[2]) < 1e-8:
        return None

    s = (z_world_mm - t_cw[2]) / ray_world[2]
    if s <= 0:
        return None

    return t_cw + s * ray_world


def edge_curvature_metric(corners_raw, corners_undist):
    """Returns (mean_corner_shift_px, max_edge_bow_px) for straight-edge checking."""
    raw = corners_raw.reshape(4, 2).astype(np.float64)
    und = corners_undist.reshape(4, 2).astype(np.float64)
    shift_px = float(np.mean(np.linalg.norm(und - raw, axis=1)))

    max_bow = 0.0
    for i in range(4):
        a = und[i]
        b = und[(i + 1) % 4]
        mid = 0.5 * (a + b)
        ab = b - a
        norm_ab = np.linalg.norm(ab)
        if norm_ab > 1e-6:
            perp = abs(np.cross(ab, mid - a)) / norm_ab
            max_bow = max(max_bow, float(perp))
    return shift_px, max_bow


def draw_black_marker_label(vis, center_px, text):
    """Draws marker ID / info text in black with a light backing box for readability."""
    tx = int(center_px[0]) - 70
    ty = max(22, int(center_px[1]) - 14)
    (tw, th), baseline = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    cv.rectangle(
        vis,
        (tx - 3, ty - th - 4),
        (tx + tw + 3, ty + baseline + 2),
        (240, 240, 240),
        -1,
    )
    cv.putText(
        vis,
        text,
        (tx, ty),
        cv.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 0),  # Pure black text
        2,
    )


def main():
    mtx, dist, calib_path = load_calibration("camera_calibration.npz")
    print(f"Loaded calibration from: {calib_path}")

    cap = cv.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")

    cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

    detector_bundle = build_aruco_detector(ARUCO_DICT_TYPE)

    T_marker_to_robot = np.eye(4, dtype=np.float64)
    T_marker_to_robot[:3, :3] = R_MARKER_TO_ROBOT
    T_marker_to_robot[:3, 3] = t_MARKER_TO_ROBOT_MM.reshape(3)

    print("Controls: [Q] Quit | [P] Print robot_pose dict & world coordinates")

    while True:
        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            continue

        h, w = raw_frame.shape[:2]

        # 1. Undistort frame and check ROI / black border ratio
        new_mtx, valid_roi = cv.getOptimalNewCameraMatrix(
            mtx, dist, (w, h), UNDISTORT_ALPHA, (w, h)
        )
        undist_frame = cv.undistort(raw_frame, mtx, dist, None, new_mtx)

        gray_und = cv.cvtColor(undist_frame, cv.COLOR_BGR2GRAY)
        black_ratio = (np.sum(gray_und == 0) / (w * h)) * 100.0
        roi_x, roi_y, roi_w, roi_h = valid_roi
        roi_area_pct = ((roi_w * roi_h) / max(w * h, 1)) * 100.0

        # 2. Detect ArUco markers
        gray_raw = cv.cvtColor(raw_frame, cv.COLOR_BGR2GRAY)
        corners_und, ids_und, _ = detect_markers(gray_und, detector_bundle)
        corners_raw, ids_raw, _ = detect_markers(gray_raw, detector_bundle)

        vis = undist_frame.copy()
        cv.rectangle(vis, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)

        current_robot_pose = None
        sample_world_coords = []

        if ids_und is not None and len(ids_und) > 0:
            cv.aruco.drawDetectedMarkers(vis, corners_und, ids_und)
            marker_poses = estimate_marker_poses(corners_und, MARKER_SIZE_MM, mtx, dist)

            ids_flat = ids_und.flatten()
            ref_idx = 0
            if ROBOT_REFERENCE_MARKER_ID is not None:
                matches = np.where(ids_flat == ROBOT_REFERENCE_MARKER_ID)[0]
                if len(matches) > 0:
                    ref_idx = int(matches[0])

            for idx, marker_id in enumerate(ids_flat):
                mid_int = int(marker_id)
                c_und = corners_und[idx].reshape(4, 2)
                center_px = np.mean(c_und, axis=0)

                shift_str = ""
                if ids_raw is not None:
                    raw_matches = np.where(ids_raw.flatten() == mid_int)[0]
                    if len(raw_matches) > 0:
                        c_raw = corners_raw[int(raw_matches[0])].reshape(4, 2)
                        shift_px, bow_px = edge_curvature_metric(c_raw, c_und)
                        shift_str = f" | bow:{bow_px:.2f}px"

                if idx in marker_poses:
                    rvec, tvec, R_cm, T_cm = marker_poses[idx]
                    cv.drawFrameAxes(vis, new_mtx, dist, rvec, tvec, MARKER_SIZE_MM * 0.6)

                    T_mc = np.linalg.inv(T_cm)
                    world_pt = pixel_to_world_on_plane(
                        center_px, new_mtx, T_mc, z_world_mm=DEFAULT_DETECTION_Z_MM
                    )
                    if world_pt is not None:
                        sample_world_coords.append((mid_int, center_px, world_pt))

                    # Draw ID & world coordinate label in black
                    label = (
                        f"ID:{mid_int} ({world_pt[0]/10:.1f},{world_pt[1]/10:.1f})cm{shift_str}"
                        if world_pt is not None
                        else f"ID:{mid_int}{shift_str}"
                    )
                    draw_black_marker_label(vis, center_px, label)

                    if idx == ref_idx:
                        T_cam_to_robot = T_cm @ T_marker_to_robot
                        current_robot_pose = build_robot_pose(
                            marker_id=mid_int,
                            t_vec_mm=T_cam_to_robot[:3, 3],
                            R_mat=T_cam_to_robot[:3, :3],
                            corners_px=c_und,
                            frame_shape=(h, w),
                        )

        # Top HUD
        cv.rectangle(vis, (0, 0), (w, 88), (20, 20, 20), -1)
        hud1 = (
            f"ValidROI={roi_area_pct:.1f}% | BlackBorder={black_ratio:.2f}% "
            f"(alpha={UNDISTORT_ALPHA}) | Markers={0 if ids_und is None else len(ids_und)}"
        )
        cv.putText(vis, hud1, (14, 26), cv.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 150), 2)

        if current_robot_pose is not None:
            pose_line = (
                f"Pose -> id:{current_robot_pose['marker_id']} "
                f"x:{current_robot_pose['x']}cm y:{current_robot_pose['y']}cm "
                f"theta:{current_robot_pose['theta']}deg conf:{current_robot_pose['confidence']}"
            )
        else:
            pose_line = "Pose -> No marker detected"

        cv.putText(vis, pose_line, (14, 54), cv.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
        cv.putText(
            vis,
            "[P] Print robot_pose dict & world coords | [Q] Quit",
            (14, 78),
            cv.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
        )

        cv.imshow("Calibration, ArUco & Robot Pose Validation", vis)
        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("p"):
            print("\n--- Validation Snapshot ---")
            print(f"Valid ROI: {roi_area_pct:.1f}% | Black border: {black_ratio:.2f}%")
            print("robot_pose =", current_robot_pose)
            for mid, px, wpt in sample_world_coords:
                print(
                    f"  Marker {mid}: px=({px[0]:.1f}, {px[1]:.1f}) -> "
                    f"World=({wpt[0]/10:.2f}, {wpt[1]/10:.2f}, {wpt[2]/10:.2f}) cm"
                )

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()