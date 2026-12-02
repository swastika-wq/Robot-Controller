
#ifndef MOTION_PLANNER_HH
#define MOTION_PLANNER_HH

#include <vector>

class MotionPlanner
{
public:
    // Create a planner for a specific robot.
    explicit MotionPlanner(int robot_index);

    ~MotionPlanner() = default;

    // Set the robot's starting position: [x_cm, y_cm, theta_rad].
    void set_start(const std::vector<double>& start);

    // Set the destination: [x_cm, y_cm, theta_rad].
    void set_goal(const std::vector<double>& goal);

    // Set the warehouse occupancy grid.
    // map[x][y]: 0 = free, 1 = obstacle.
    void set_map(const std::vector<std::vector<int>>& map);

    // Set the previously planned paths of other robots.
    // Each waypoint: [x_cm, y_cm, theta_rad, time, tag].
    void set_robot_paths(
        const std::vector<std::vector<std::vector<double>>>& robot_paths
    );

    // Run A* path planning.
    // Returns 0 on success and -1 on failure.
    int plan();

    // Return the generated path.
    std::vector<std::vector<double>> get_path() const;

    // Print the generated path in the terminal.
    void print_path() const;

    // Robot identifier/index.
    int robot_index;

private:
    // Warehouse occupancy grid.
    std::vector<std::vector<int>> map;

    // Starting and destination poses.
    // Format: [x_cm, y_cm, theta_rad].
    std::vector<double> start;
    std::vector<double> goal;

    // Generated path.
    // Each waypoint: [x_cm, y_cm, theta_rad, time, tag].
    // tag: 0 = normal waypoint, 2 = destination.
    std::vector<std::vector<double>> path;

    // Previously planned paths of other robots.
    std::vector<std::vector<std::vector<double>>> paths;

    // Check for collisions with warehouse boundaries,
    // static obstacles, and optionally other robots.
    bool is_in_collision(
    double x,
    double y,
    double time,
    bool check_dynamic = true
) const;
};

#endif
