# Repair and validation notes

## Passed in the available test environment

- Python syntax compilation for the application and fragment scripts.
- Imports of `constants`, `mainHelper`, `controller_main`, `cv_fiducial`, `cv_main`, and `mainProgram`.
- Verified importing `mainProgram` does not start the camera.
- Verified the replacement first- and second-derivative calculations against `x^2`.
- Verified PWM neutral handling and clamping in `mainHelper`.
- C++14 syntax compilation of `motion_planner.cc`, `node.cc`, `planner.cc`, and `task_planner.cc`.
- Compiled and ran `tests/planner_smoke.cpp`; the original planner generated a 91-waypoint pickup/drop-off path.
- Tested ArUco detection and sandbox warping on `computerVisionFragments/field1080p.jpg` using corner IDs 1, 4, 7, and 10; the image produced a 1650 x 2200 sandbox image.

## Not yet verified

- The MSVC/Windows pybind11 extension build. The available environment did not have pybind11 installed and could not access package repositories; use `build_windows.ps1` on the target Windows machine.
- Live camera capture and camera calibration on the target Windows machine.
- Robot Wi-Fi reachability, firmware version, motor direction, speed calibration, and electromagnet operation on physical hardware.

## Configuration blocker to resolve before camera/hardware tests

The uploaded `constants.py` currently has only two `CORNER_FIDUCIALS` (`[0, 2]`) even though the homography needs all four perimeter markers. It also assigns fiducial ID `3` to both `ROBOT_FIDUCIALS` and `GOAL_FIDUCIALS`. The program now rejects this configuration rather than hanging or treating the robot marker as its own destination. See `WINDOWS_SETUP.md` for the original PARROT reference marker IDs and PowerShell overrides.

Motor output is opt-in via `ROBOT_ENABLE_MOTORS=1`; keep it disabled until the marker configuration, camera, robot address, and emergency stop have been verified.
