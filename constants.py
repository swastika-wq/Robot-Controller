import time
import os
import numpy as np


'''
Computer Vision Constants
'''
CV_DEBUG = False
CV_USE_CAMERA = True

# visualizer constants
CV_VISUALIZE_PATH = False
CV_VISUALIZE_ACTUAL_PATH = False

CV_LOCALIZE_ROBOTS_FIDUCIALS = True

# Fiducial IDs are configurable from PowerShell so the software can match the
# markers physically printed and attached to your field, pallets, goals, and robots.
def _read_int_list(env_name, default):
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return list(default)
    return [int(value.strip()) for value in raw.split(",") if value.strip()]
CORNER_FIDUCIALS = _read_int_list("ROBOT_CORNER_FIDUCIALS", [0, 1, 2, 3])
# These defaults must match constants.hh (OBJECT_IDS, ROBOT_IDS, GOAL_IDS).
PALLET_FIDUCIALS = _read_int_list("ROBOT_PALLET_FIDUCIALS", [4, 5, 6])
ROBOT_FIDUCIALS = _read_int_list("ROBOT_FIDUCIALS", [10, 11, 12])
GOAL_FIDUCIALS = _read_int_list("ROBOT_GOAL_FIDUCIALS", [7, 8, 9])

# Index-aligned with ROBOT_FIDUCIALS: marker ID -> firmware hardware number.
# One entry per robot above (robot 12 -> hardware number 5 is an assumption:
# change it to the number printed on that car).
ROBOT_HARDWARE_NUMBERS = _read_int_list("ROBOT_HARDWARE_NUMBERS", [3, 4, 5])

WEBCAM_ID = int(os.environ.get("ROBOT_CAMERA_INDEX", "0")) # Override per Windows camera device

# Robot firmware HTTP endpoints mapped directly to hardware numbers
DEFAULT_ROBOT_URLS = {
    3: "http://172.30.31.120",
    # 4: "http://172.30.31.152",
}
ROBOT_BASE_URL_TEMPLATE = os.environ.get(
    "ROBOT_BASE_URL_TEMPLATE",
    "http://parrot-robot{hardware_number}.local"
)
ROBOT_REQUEST_TIMEOUT_S = float(os.environ.get("ROBOT_REQUEST_TIMEOUT_S", "0.5"))

def get_robot_base_url(hardware_number):
    """Resolve an individual robot URL, allowing arbitrary DHCP/static IPs."""
    per_robot_url = os.environ.get(f"ROBOT_{hardware_number}_URL")
    if per_robot_url:
        return per_robot_url.rstrip("/")
    if hardware_number in DEFAULT_ROBOT_URLS:
        return DEFAULT_ROBOT_URLS[hardware_number].rstrip("/")
    return ROBOT_BASE_URL_TEMPLATE.format(hardware_number=hardware_number).rstrip("/")

def validate_fiducial_config():
    """Fail early when marker IDs are missing or assigned to multiple roles."""
    if len(CORNER_FIDUCIALS) != 4:
        raise ValueError(
            "CORNER_FIDUCIALS must contain all four sandbox corner IDs; "
            f"configured: {CORNER_FIDUCIALS}"
        )
    groups = {
        "corner": set(CORNER_FIDUCIALS),
        "pallet": set(PALLET_FIDUCIALS),
        "robot": set(ROBOT_FIDUCIALS),
        "goal": set(GOAL_FIDUCIALS),
    }
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = groups[first] & groups[second]
            if overlap:
                raise ValueError(
                    f"Fiducial IDs {sorted(overlap)} are assigned to both {first} and {second}. "
                    "Each physical marker must have exactly one role."
                )
    if len(ROBOT_FIDUCIALS) != len(ROBOT_HARDWARE_NUMBERS):
        raise ValueError(
            "ROBOT_HARDWARE_NUMBERS must contain one entry for each ROBOT_FIDUCIALS entry."
        )
# WEBCAM_ID = 1 # Prithu

CV_VIZ_SCALE = 0.35

BACKUP_TIME = 15 # seconds

path = os.getcwd()
CV_DEBUG_IMAGE_PATH = path + "/computerVisionFragments/field1080p.jpg"

# lookup table for visualizer colors
CV_COLOR_LOOKUP = [(165, 165, 110),
                    (82, 107, 253),
                    (103, 191, 150)]

# The physical real world width of the fiducial markers in mm.
FIDUCIAL_WIDTH_MM = float(os.environ.get("ROBOT_FIDUCIAL_WIDTH_MM", "50")) # physical marker width

CV_SANDBOX_IMAGE_BUFFER_PERCENT = 0.1 # How much extra to scale the image by when cropping the sandbox
CV_SANDBOX_HEIGHT = 840 # mm
CV_SANDBOX_WIDTH = 900# mm

CAMERA_MATRIX = np.array([[2.03722817e+03, 0.00000000e+00, 1.50860597e+03], \
    [0.00000000e+00, 2.03842706e+03, 2.00969117e+03], \
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
DISTORTION_COEFFICIENTS = np.array([[ 1.13393179e-01, -2.99566559e-01, -1.80836671e-05, -7.23427956e-05, 2.41628393e-01]])

CV_PALLET_CENTER_OFFSET = 60 # mm or pixels
CV_GOAL_CENTER_OFFSET = 50

CV_PALLET_OFFSET = 30 # offset to give the planner for pickup controller

if CV_LOCALIZE_ROBOTS_FIDUCIALS == False:

    CV_LEDS_PER_ROBOT = 5

    CV_LED_MIN_CIRCLE = 4
    CV_LED_MAX_CIRCLE = 10
    CV_CIRCLE_PARAM1 = 50
    CV_CIRCLE_PARAM2 = 5
    CV_PIXEL_DISTANCE_BETWEEN_LEDS = 20
    CV_CIRCLE_MASK_MULTIPLIER = 1.2

    # Note this is HSV, not RGB
    CV_ROBOT_VARIENCE_LOWER_BOUND = (0, 50, 150)
    CV_ROBOT_VARIENCE_UPPER_BOUND = (255, 255, 255)

    CV_MIN_LED_AREA = 30
    CV_MAX_LED_AREA = 90

def debugPrint(debugMsg):
    if CV_DEBUG:
        print(debugMsg)

def blockingError(errorMsg):
    while(True):
        print(errorMsg)
        time.sleep(1)


'''
Controls Constants
'''
wheel_base = float(os.environ.get("ROBOT_WHEEL_BASE_MM", "95"))
half_wheel_base = wheel_base / 2.0
wheel_radius = float(os.environ.get("ROBOT_WHEEL_RADIUS_MM", "20"))
tangent_curviness = 1.25 # multiplier for curviness of the spline interpolation
maxRobotSpeed = 100 #mm/s
CONTROLS_DEBUG = False
CONTROLS_STATE_DRIVING_TO_GOAL = 0
CONTROLS_STATE_DRIVING_TO_PALLET = 1
CONTROLS_MAX_PWM_OFFSET = 40
CONTROLS_MAX_PWM = 90 + CONTROLS_MAX_PWM_OFFSET
CONTROLS_MIN_PWM = 90 - CONTROLS_MAX_PWM_OFFSET


CONTROLS_ROBOT_PID_KPx = 1
CONTROLS_ROBOT_PID_KIx = 0.0
CONTROLS_ROBOT_PID_KDx = 0.8
CONTROLS_ROBOT_PID_KPy = 0.04
CONTROLS_ROBOT_PID_KIy = 0.0
CONTROLS_ROBOT_PID_KDy = 0.01
CONTROLS_ROBOT_PID_KPtheta = 0.5
CONTROLS_ROBOT_PID_KItheta = 0.0
CONTROLS_ROBOT_PID_KDtheta = 0.2

CONTROLS_PICKUP_ROBOT_PID_KPx = 0.8
CONTROLS_PICKUP_ROBOT_PID_KIx = 0.0
CONTROLS_PICKUP_ROBOT_PID_KDx = 0.6
CONTROLS_PICKUP_ROBOT_PID_KPy = 0.04
CONTROLS_PICKUP_ROBOT_PID_KIy = 0.0
CONTROLS_PICKUP_ROBOT_PID_KDy = 0.018
CONTROLS_PICKUP_ROBOT_PID_KPtheta = 0.5
CONTROLS_PICKUP_ROBOT_PID_KItheta = 0.0
CONTROLS_PICKUP_ROBOT_PID_KDtheta = 0.22



CONTROLS_STATE_DRIVING_TO_PALLET = 0
CONTROLS_STATE_DRIVING_TO_GOAL = 1