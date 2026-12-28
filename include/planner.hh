#ifndef PLANNER_HH
#define PLANNER_HH

#include <vector>
#include "motion_planner.hh"

class Planner
{
public:
    explicit Planner(int num_robots);
    ~Planner() = default;

    // Set the warehouse occupancy grid.
    void set_map(const std::vector<std::vector<int>>& map);

    // Set the current pose of each robot.
    // Format: [x_cm, y_cm, theta_rad]
    void set_robot_poses(
        const std::vector<std::vector<double>>& robot_poses
    );

    // Set one assigned destination for each robot.
    // Format: [x_cm, y_cm, theta_rad]
    void set_goal_poses(
        const std::vector<std::vector<double>>& goal_poses
    );

    // Optional, one flag per robot (default: all true).
    //   true  : the goal pose is a marker; the robot stops one half-length
    //           in front of it (see compute_stop_position()).
    //   false : the goal pose is the exact point the robot centre must reach
    //           (a robot that stays where it is, a pallet, ...).
    void set_stop_short(const std::vector<bool>& stop_short);

    // Generate paths using the motion planners.
    // Robots are planned in index order: a robot avoids every robot with a
    // LOWER index, so list parked/stationary robots first.
    int plan();

    // Return all generated paths.
    // Format: [robot][waypoint][x_mm, y_mm, theta_rad, time_s, tag]
    // (internally the planner works in centimetres; x and y are converted
    // to millimetres here).
    std::vector<std::vector<std::vector<double>>> get_paths() const;

    void print_paths() const;

private:
    int num_robots;

    std::vector<std::vector<int>> map;

    std::vector<std::vector<double>> robot_poses;
    std::vector<std::vector<double>> goal_poses;

    std::vector<bool> stop_short;

    // Internal paths, centimetres.
    std::vector<std::vector<std::vector<double>>> paths;

    std::vector<MotionPlanner> motion_planners;
};

#endif
