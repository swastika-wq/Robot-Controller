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

    // Generate paths using the motion planners.
    int plan();

    // Return all generated paths.
    // Format: [robot][waypoint][x, y, theta, time, tag]
    std::vector<std::vector<std::vector<double>>> get_paths() const;

    void print_paths() const;

private:
    int num_robots;

    std::vector<std::vector<int>> map;

    std::vector<std::vector<double>> robot_poses;
    std::vector<std::vector<double>> goal_poses;

    std::vector<std::vector<std::vector<double>>> paths;

    std::vector<MotionPlanner> motion_planners;
};

#endif
