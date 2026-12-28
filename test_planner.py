
import sys
from pathlib import Path

# Import the freshly compiled Release module.
BUILD_DIR = Path(__file__).resolve().parent / "build" / "Release"
sys.path.insert(0, str(BUILD_DIR))

import planner

print("\n========== PYTHON-C++ INTEGRATION TEST ==========")
print("Loaded module:", planner.__file__)

# Initialize one robot.
planner.Planner_Init(1)

# Warehouse dimensions in mm.
map_size = [900, 840]

# Robot starting position in mm.
robot_poses = [
    [200, 200, 0.0]
]

# Goal marker centre and desired final heading in mm/radians.
goal_poses = [
    [700, 600, 0.0]
]

# Generate path.
result = planner.Planner_GeneratePaths(
    map_size,
    robot_poses,
    goal_poses
)

print("\nPlanning result:", result)

# Retrieve generated paths.
paths = planner.Planner_GetPaths()

print("\n========== PATH VERIFICATION ==========")

assert result == 0, "Path planning returned failure"
assert len(paths) == 1, "Expected exactly one robot path"
assert len(paths[0]) > 0, "Generated path is empty"

print("Number of robots:", len(paths))
print("Number of waypoints:", len(paths[0]))
print("Starting waypoint:", paths[0][0])
print("Final waypoint:", paths[0][-1])

# Verify starting position.
start_x = paths[0][0][0]
start_y = paths[0][0][1]

assert abs(start_x - 200) <= 1, "Starting X coordinate is incorrect"
assert abs(start_y - 200) <= 1, "Starting Y coordinate is incorrect"

# Goal marker is at (700, 600).
# Robot stops 55 mm behind the marker for heading 0.
expected_x = 645
expected_y = 600

final_x = paths[0][-1][0]
final_y = paths[0][-1][1]

assert abs(final_x - expected_x) <= 1, (
    f"Final X incorrect: expected {expected_x}, got {final_x}"
)

assert abs(final_y - expected_y) <= 1, (
    f"Final Y incorrect: expected {expected_y}, got {final_y}"
)

# Verify destination tag.
assert paths[0][-1][4] == 2, "Final waypoint is missing destination tag"

print("\nExpected final position:", [expected_x, expected_y])
print("Actual final position:", [final_x, final_y])

print("\nPYTHON-C++ INTEGRATION TEST PASSED")
