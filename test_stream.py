import time
import math
from cv_main import controller_demo_cv

robot_id_to_test = 1  # Test ID 0 first, then ID 2

print(f"Tracking Robot ID {robot_id_to_test} (Press Ctrl+C to stop)...")

try:
    while True:
        x, y, theta = controller_demo_cv(robot_index=robot_id_to_test)

        if x is not None:
            degrees = math.degrees(theta)
            print(f"[FOUND] X: {x:6.1f} | Y: {y:6.1f} | Theta: {theta:5.2f} rad ({degrees:6.1f}°)")
        else:
            print("[LOST] Marker not detected in frame")

        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nTest stopped.")