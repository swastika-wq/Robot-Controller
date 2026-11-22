import cv2
import os

# Create a folder for generated markers
os.makedirs("aruco_markers", exist_ok=True)

# Use the SAME dictionary as cv_fiducial.py
aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

# Four example marker IDs
marker_ids = [0, 1, 2, 3,4,5,6,7,8,9,10,11,12]

for marker_id in marker_ids:

    # Generate marker image
    marker = cv2.aruco.generateImageMarker(
        aruco_dict,
        marker_id,
        800
    )

    # Save marker
    filename = f"aruco_markers/marker_{marker_id}.png"

    cv2.imwrite(filename, marker)

    print("Created:", filename)

print("All markers generated!")