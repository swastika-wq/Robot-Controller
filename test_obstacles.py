
import sys
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parent / "build" / "Release"
sys.path.insert(0, str(BUILD_DIR))

import planner

# Warehouse: 900 mm x 840 mm.
# Resolution: 10 mm per cell.
map_size = [900, 840]

map_x = map_size[0] // 10
map_y = map_size[1] // 10

# occupancy_grid[x][y]
# 0 = free space
# 1 = obstacle
occupancy_grid = [
    [0 for _ in range(map_y)]
    for _ in range(map_x)
]

# Create a vertical wall at X = 40 cm.
# The wall reaches the bottom boundary, forcing
# the robot to navigate around its upper end.
for y in range(0, 48):
    occupancy_grid[40][y] = 1

robot_poses = [
    [200, 200, 0.0]
]

# Goal marker centre is at (700, 600) mm.
# With heading 0, the robot should stop at (645, 600).
goal_poses = [
    [700, 600, 0.0]
]

planner.Planner_Init(1)

result = planner.Planner_GeneratePaths(
    map_size,
    occupancy_grid,
    robot_poses,
    goal_poses
)

if result != 0:
    raise RuntimeError("Obstacle-avoidance planning failed.")

paths = planner.Planner_GetPaths()

assert len(paths) == 1, "Expected one robot path."
assert len(paths[0]) > 0, "Generated path is empty."

path = paths[0]

start = path[0]
final = path[-1]

print("\n========== OBSTACLE TEST ==========")
print("Start:", start[:2])
print("Final:", final[:2])
print("Waypoint count:", len(path))

# Confirm that the path goes around the wall.
maximum_y = max(point[1] for point in path)

print("Maximum path Y:", maximum_y, "mm")

assert maximum_y > 500, (
    "The path did not appear to navigate around the wall."
)

# Confirm the expected stopping position.
assert abs(final[0] - 645.0) < 1.0, (
    f"Unexpected final X: {final[0]}"
)

assert abs(final[1] - 600.0) < 1.0, (
    f"Unexpected final Y: {final[1]}"
)

assert final[4] == 2, "Final waypoint should have destination tag 2."

print("\nOBSTACLE-AVOIDANCE TEST PASSED")
