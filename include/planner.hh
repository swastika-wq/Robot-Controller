#ifndef PLANNER_HH
#define PLANNER_HH

#include <vector>
#include "motion_planner.hh"

class Planner
{
public:
    explicit Planner(int num_robots);
    ~Planner() = default;

    void set_map(const std::vector<std::vector<int>>& map);

    void set_robot_poses(
        const std::vector<std::vector<double>>& robot_poses);

    void set_goal_poses(
        const std::vector<std::vector<double>>& goal_poses);

    int plan();

    std::vector<std::vector<std::vector<double>>> get_paths() const;

    void print_paths() const;

private:
    int num_robots;

    std::vector<std::vector<int>> map;

    // Coordinates stored internally in centimetres.
    std::vector<std::vector<double>> robot_poses;
    std::vector<std::vector<double>> goal_poses;

    // Each robot's path:
    // [x_cm, y_cm, theta_rad, time, tag]
    std::vector<std::vector<std::vector<double>>> paths;

    std::vector<MotionPlanner> motion_planners;
};

#endif