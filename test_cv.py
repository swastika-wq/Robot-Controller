import time
import math
from cv_main import controller_demo_cv, stopCamera

print("Starting camera test...")

try:
    while True:

        robot_x, robot_y, robot_theta = controller_demo_cv(robot_index=0)

        if robot_x is not None:

            print(
                f"Robot detected: "
                f"X={robot_x:.2f}, "
                f"Y={robot_y:.2f}, "
                f"Theta={math.degrees(robot_theta):.2f} degrees"
            )

        else:
            print("Robot not detected!")

        time.sleep(0.1)

except KeyboardInterrupt:
    print("Camera test stopped.")