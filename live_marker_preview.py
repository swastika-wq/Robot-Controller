import os
import cv2 as cv
from cv_fiducial import CV_Fiducial

# Uses ROBOT_CAMERA_INDEX if set in PowerShell, otherwise defaults to 1
camera_index = int(os.environ.get("ROBOT_CAMERA_INDEX", "0"))

cap = cv.VideoCapture(camera_index, cv.CAP_DSHOW)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {camera_index}. Try index 0 or 1.")

detector = CV_Fiducial()._build_aruco_detector()
print("Press 'q' in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    corners, ids, rejected = detector.detectMarkers(frame)

    # Draw green boxes and ID numbers on valid markers
    if ids is not None and len(ids) > 0:
        cv.aruco.drawDetectedMarkers(frame, corners, ids)
        detected_list = sorted(int(i) for i in ids.flatten())
        status_text = f"Detected IDs ({len(detected_list)}): {detected_list}"
        color = (0, 255, 0)
    else:
        status_text = "Detected IDs (0): None"
        color = (0, 0, 255)

    # Draw faint red boxes on shapes that almost looked like markers (helps spot glare/border issues)
    if rejected is not None and len(rejected) > 0:
        cv.aruco.drawDetectedMarkers(frame, rejected, borderColor=(0, 0, 255))

    # Resize preview window so 1080p fits comfortably on a laptop screen
    preview = cv.resize(frame, (1280, 720))
    cv.putText(preview, status_text, (20, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv.imshow("Live ArUco Marker Detection", preview)

    if cv.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv.destroyAllWindows()