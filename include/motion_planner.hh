#ifndef MOTION_PLANNER_HH
#define MOTION_PLANNER_HH

#include <vector>

// Where the robot CENTRE must stop for a goal marker at (goal_x, goal_y)
// with heading goal_theta (cm, radians): one robot half-length in front of
// the marker, measured along the heading (projected for a square robot).
// This is the single implementation used by the planner AND exposed to
// Python (planner.stop_position) so both sides agree.
void compute_stop_position(
    double goal_x,
    double goal_y,
    double goal_theta,
    double &stop_x,
    double &stop_y
);

class MotionPlanner
{
public:
    explicit MotionPlanner(int robot_index);
    ~MotionPlanner() = default;

    void set_start(const std::vector<double>& start);
    void set_goal(const std::vector<double>& goal);

    // true  (default): the goal is a marker; stop one half-length short of it.
    // false          : the goal is the exact point the robot centre must
    //                  reach (parked robots, pallets, ...).
    void set_stop_short(bool stop_short);

    void set_map(const std::vector<std::vector<int>>& map);

    void set_robot_paths(
        const std::vector<std::vector<std::vector<double>>>& robot_paths
    );

    int plan();

    std::vector<std::vector<double>> get_path() const;
    void print_path() const;

    int robot_index;

private:
    std::vector<std::vector<int>> map;

    std::vector<double> start;
    std::vector<double> goal;
    bool stop_short;

    std::vector<std::vector<double>> path;

    std::vector<std::vector<std::vector<double>>> paths;

    // Warehouse boundary + occupancy grid.
    bool static_collision(double x, double y) const;

    // Other robots' planned positions at the given time.
    bool dynamic_conflict(double x, double y, double time) const;

    // A robot that has arrived stays put forever: make sure no other planned
    // robot drives through that spot after the arrival time.
    bool final_pose_conflicts(double x, double y, double arrival_time) const;

    bool is_in_collision(
        double x,
        double y,
        double time,
        bool check_dynamic = true
    ) const;
};

#endif
