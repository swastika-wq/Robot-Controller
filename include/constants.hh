#ifndef CONSTANTS_HH
#define CONSTANTS_HH

// ============================================================
// Single source of truth for the geometry shared by the C++ planner AND
// the Python controller. robotcontrol.py reads these values through the
// compiled "planner" module (planner.ROBOT_LENGTH_CM, planner.WAREHOUSE_X_CM,
// ...), so change them HERE and rebuild; do not duplicate them in Python.
//
// Frame: origin = corner marker 0 (top-left), X grows to the right,
// Y grows downward (image convention). Headings are radians, measured
// clockwise on screen (atan2(dy, dx) in this y-down frame).
// All lengths are centimetres unless the name says otherwise.
// ============================================================

// Mathematical constants
constexpr double PI_VALUE = 3.14159265358979323846;

// Warehouse size (cm)
constexpr double WAREHOUSE_SIZE_X = 90.0;   // left -> right
constexpr double WAREHOUSE_SIZE_Y = 84.0;   // top -> bottom

// Older names, kept so existing code still compiles.
// NOTE: WIDTH is the X size and LENGTH is the Y size.
constexpr double WAREHOUSE_WIDTH = WAREHOUSE_SIZE_X;
constexpr double WAREHOUSE_LENGTH = WAREHOUSE_SIZE_Y;

// Grid resolution (cm). Cell (i, j) is CENTRED on (i * CELL_SIZE, j * CELL_SIZE),
// so a warehouse of 90 cm needs 91 cells (cells 0 and 90 are half outside).
constexpr double CELL_SIZE = 1.0;

constexpr int GRID_SIZE_X = static_cast<int>(WAREHOUSE_SIZE_X / CELL_SIZE + 0.5) + 1;
constexpr int GRID_SIZE_Y = static_cast<int>(WAREHOUSE_SIZE_Y / CELL_SIZE + 0.5) + 1;

// Robot dimensions (cm)
constexpr double ROBOT_LENGTH = 11.0;
constexpr double ROBOT_WIDTH = 11.0;

constexpr double ROBOT_HALF_LENGTH = ROBOT_LENGTH / 2.0;
constexpr double ROBOT_HALF_WIDTH = ROBOT_WIDTH / 2.0;

// Object / pallet dimensions (cm). 50 mm x 50 mm (matches the Python side).
constexpr double OBJECT_LENGTH = 5.0;
constexpr double OBJECT_WIDTH = 5.0;

constexpr double OBJECT_HALF_LENGTH = OBJECT_LENGTH / 2.0;
constexpr double OBJECT_HALF_WIDTH = OBJECT_WIDTH / 2.0;

// Small clearance added around the robot footprint when it is checked
// against the occupancy grid (cm).
constexpr double PUSHING_CLEARANCE = 0.5;

// Extra separation required between two robots in the space-time check.
// Robots are only compared at A* node times (one cell apart), so between two
// nodes their separation can shrink by up to ~1.5 cells. This margin keeps the
// plan collision free in continuous time too.
constexpr double DYNAMIC_SAFETY_MARGIN = 1 * CELL_SIZE;

// Two robots conflict when their centres are closer than this along BOTH axes.
constexpr double ROBOT_SEPARATION_X = ROBOT_LENGTH + DYNAMIC_SAFETY_MARGIN;
constexpr double ROBOT_SEPARATION_Y = ROBOT_WIDTH + DYNAMIC_SAFETY_MARGIN;

// Goal marker dimensions (cm)
constexpr double GOAL_MARKER_SIZE = 3.5;

// ArUco corner IDs
constexpr int CORNER_ID_TOP_LEFT = 0;
constexpr int CORNER_ID_BOTTOM_LEFT = 1;
constexpr int CORNER_ID_BOTTOM_RIGHT = 2;
constexpr int CORNER_ID_TOP_RIGHT = 3;

// Robot, goal and object marker IDs
constexpr int NUM_ROBOTS = 3;
constexpr int NUM_GOALS = 3;
constexpr int NUM_OBJECTS = 3;

constexpr int ROBOT_IDS[NUM_ROBOTS] = {10, 11, 12};
constexpr int GOAL_IDS[NUM_GOALS] = {7, 8, 9};
constexpr int OBJECT_IDS[NUM_OBJECTS] = {4, 5, 6};

// Robot starting positions (cm)
constexpr double ROBOT_10_X = 5.5;
constexpr double ROBOT_10_Y = 12.5;

constexpr double ROBOT_11_X = 5.5;
constexpr double ROBOT_11_Y = 27.5;

constexpr double ROBOT_12_X = 5.5;
constexpr double ROBOT_12_Y = 42.5;

// Goal marker centres (cm).
// WARNING: these markers are only 7.5 cm apart, but two robots must stop at
// least ROBOT_SEPARATION_X / ROBOT_SEPARATION_Y (12.5 cm) apart along one
// axis. One robot can go to any of them; all three robots cannot be sent to
// goals 7/8/9 at the same time unless the markers are moved further apart.
constexpr double GOAL_7_X = 88.25;
constexpr double GOAL_7_Y = 75.25;

constexpr double GOAL_8_X = 88.25;
constexpr double GOAL_8_Y = 67.75;

constexpr double GOAL_9_X = 88.25;
constexpr double GOAL_9_Y = 60.25;

// Obstacles (cm): centres and side length of the (square) obstacle.
// TODO: measure the real obstacle size and set OBSTACLE_SIZE. 1 cm is only
// a placeholder (a single grid cell).
constexpr int NUM_OBSTACLES = 2;

constexpr double OBSTACLE_1_X = 30.0;
constexpr double OBSTACLE_1_Y = 54.0;

constexpr double OBSTACLE_2_X = 60.0;
constexpr double OBSTACLE_2_Y = 30.0;

constexpr double OBSTACLE_SIZE = 1.0;

// A* settings
constexpr double G_VALUE_WEIGHT = 1.0;
constexpr double H_VALUE_WEIGHT = 1.0;

// Movement costs (in cells)
constexpr double STRAIGHT_COST = 1.0;
constexpr double DIAGONAL_COST = 1.4142135623730951;

// Time model used for the space-time collision check: the planner assumes
// every robot needs TIME_PER_CELL seconds to cross one cell (= 0.5 s per cm,
// i.e. 2 cm/s) and that all robots start at t = 0. robotcontrol.py paces the
// robots to this schedule (FOLLOW_PLANNED_SCHEDULE).
constexpr double TIME_PER_CELL = 0.5;
constexpr double SECONDS_PER_CM = TIME_PER_CELL / CELL_SIZE;

// Wall-clock limit (seconds) for ONE robot's A* search.
constexpr double MAX_SEARCH_TIME = 10.0;

// Task assignment: true = nearest free robot per object, false = first free
// object per robot.
constexpr bool USE_HEURISTIC = true;

#endif