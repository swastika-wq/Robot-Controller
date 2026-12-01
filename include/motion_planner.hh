#ifndef MOTION_PLANNER_HH
#define MOTION_PLANNER_HH

#include <vector>

class MotionPlanner
{
public:
    explicit MotionPlanner(int robot_index);
    ~MotionPlanner() = default;

    void set_start(const std::vector<double>& start);
    void set_goal(const std::vector<double>& goal);
    void set_map(const std::vector<std::vector<int>>& map);

    void set_robot_paths(
        const std::vector<std::vector<std::vector<double>>>& robot_paths);

    int plan();

    std::vector<std::vector<double>> get_path() const;
    void print_path() const;

    int robot_index;

private:
    std::vector<std::vector<int>> map;

    // [x_cm, y_cm, theta_rad]
    std::vector<double> start;
    std::vector<double> goal;

    // Each point: [x_cm, y_cm, theta_rad, time, tag]
    // tag: 0 = normal waypoint, 2 = destination
    std::vector<std::vector<double>> path;

    // Previously planned paths of other robots.
    std::vector<std::vector<std::vector<double>>> paths;

    bool is_in_collision(
        int x,
        int y,
        double time,
        bool check_dynamic = true) const;
};

#endif