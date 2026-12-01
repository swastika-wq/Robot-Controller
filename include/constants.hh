#ifndef CONSTANTS_HH
#define CONSTANTS_HH

constexpr double PI_VALUE = 3.14159265358979323846;

// The planner uses centimetres internally.
// Keep a safety margin around the robot.
constexpr int ROBOT_FOOTPRINT_RADIUS = 6;

// A* settings
constexpr double STRAIGHT_COST = 1.0;
constexpr double DIAGONAL_COST = 1.41421356237;
constexpr double TIME_PER_CELL = 0.5;
constexpr double MAX_SEARCH_TIME = 10.0;

#endif