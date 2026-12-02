
#ifndef TASK_PLANNER_HH
#define TASK_PLANNER_HH

#include <vector>

class TaskPlanner
{
public:
    explicit TaskPlanner(int num_robots);
    ~TaskPlanner() = default;

    void assign_pallets_to_robots(
        const std::vector<std::vector<double>>& robot_poses,
        const std::vector<std::vector<double>>& object_and_goal_poses
    );

    std::vector<int> assign_pallets_to_robots_simple(
        const std::vector<std::vector<double>>& robot_poses,
        const std::vector<std::vector<double>>& object_and_goal_poses
    );

    std::vector<int> assign_pallets_to_robots_heuristic(
        const std::vector<std::vector<double>>& robot_poses,
        const std::vector<std::vector<double>>& object_and_goal_poses
    );

    void mark_object_delivered(int object_id);

    void unassign_pallet_from_robot(int robot_id);

    std::vector<int> get_task_assignments() const;

private:
    int num_robots;

    // Only objects confirmed as delivered belong here.
    std::vector<int> delivered_objects;

    // Object index assigned to each robot; -1 means unassigned.
    std::vector<int> task_assignments;
};

#endif
