
#ifndef CONSTANTS_HH
#define CONSTANTS_HH

// Mathematical constants
constexpr double PI_VALUE = 3.14159265358979323846;

// Warehouse dimensions (cm)
constexpr double WAREHOUSE_WIDTH = 90.0;
constexpr double WAREHOUSE_LENGTH = 84.0;

// Grid resolution (cm)
constexpr double CELL_SIZE = 1.0;

// Robot dimensions (cm)
constexpr double ROBOT_LENGTH = 11.0;
constexpr double ROBOT_WIDTH = 11.0;

constexpr double ROBOT_HALF_LENGTH = ROBOT_LENGTH / 2.0;
constexpr double ROBOT_HALF_WIDTH = ROBOT_WIDTH / 2.0;

// Object dimensions (cm)
constexpr double OBJECT_LENGTH = 3.0;
constexpr double OBJECT_WIDTH = 3.0;

constexpr double OBJECT_HALF_LENGTH = OBJECT_LENGTH / 2.0;
constexpr double OBJECT_HALF_WIDTH = OBJECT_WIDTH / 2.0;

// Small clearance used in geometric planning (cm)
constexpr double PUSHING_CLEARANCE = 0.5;

// Goal marker dimensions (cm)
constexpr double GOAL_MARKER_SIZE = 3.5;

// ArUco corner IDs
constexpr int CORNER_ID_TOP_LEFT = 0;
constexpr int CORNER_ID_BOTTOM_LEFT = 1;
constexpr int CORNER_ID_BOTTOM_RIGHT = 2;
constexpr int CORNER_ID_TOP_RIGHT = 3;

// Robot and goal marker IDs
constexpr int NUM_ROBOTS = 3;
constexpr int NUM_GOALS = 3;

constexpr int ROBOT_IDS[NUM_ROBOTS] = {10, 11, 12};
constexpr int GOAL_IDS[NUM_GOALS] = {7, 8, 9};

// Object marker IDs are not assigned yet.
// Set these to the actual IDs printed on your objects.

// Robot starting positions (cm)
constexpr double ROBOT_10_X = 5.5;
constexpr double ROBOT_10_Y = 12.5;

constexpr double ROBOT_11_X = 5.5;
constexpr double ROBOT_11_Y = 27.5;

constexpr double ROBOT_12_X = 5.5;
constexpr double ROBOT_12_Y = 42.5;

// Goal marker centres (cm)
constexpr double GOAL_7_X = 88.25;
constexpr double GOAL_7_Y = 75.25;

constexpr double GOAL_8_X = 88.25;
constexpr double GOAL_8_Y = 67.75;

constexpr double GOAL_9_X = 88.25;
constexpr double GOAL_9_Y = 60.25;

// Obstacles (cm)
constexpr int NUM_OBSTACLES = 2;

constexpr double OBSTACLE_1_X = 30.0;
constexpr double OBSTACLE_1_Y = 54.0;

constexpr double OBSTACLE_2_X = 60.0;
constexpr double OBSTACLE_2_Y = 30.0;

// A* settings
#ifdef G_VALUE_WEIGHT
#undef G_VALUE_WEIGHT
#endif
constexpr double G_VALUE_WEIGHT = 1.0;

#ifdef H_VALUE_WEIGHT
#undef H_VALUE_WEIGHT
#endif
constexpr double H_VALUE_WEIGHT = 1.0;

constexpr double STRAIGHT_COST = 1.41421356237;
constexpr double DIAGONAL_COST = 1.3;

constexpr double TIME_PER_CELL = 0.5;
constexpr double MAX_SEARCH_TIME = 10.0;

// Task assignment
#ifdef USE_HEURISTIC
#undef USE_HEURISTIC
#endif
constexpr bool USE_HEURISTIC = true;

#endif
