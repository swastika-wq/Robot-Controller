#ifndef TASK_PLANNER_HH
#define TASK_PLANNER_HH

// NOTE: G_VALUE_WEIGHT, H_VALUE_WEIGHT and USE_HEURISTIC are constexpr
// constants in constants.hh. Do not #define them anywhere (a macro of the
// same name turns the constants.hh declarations into
// "constexpr double 1.0 = 1.0;").

#include <vector>

class TaskPlanner
{
public:
    explicit TaskPlanner(int num_robots);
    ~TaskPlanner() = default;

    /**
     * @brief Chooses the simple or heuristic assignment depending on
     *        USE_HEURISTIC (constants.hh) and stores the result.
     *
     * Robots that already have a task keep it; only free robots receive a
     * new object. Objects that are delivered or already assigned are skipped.
     */
    void assign_pallets_to_robots(
        const std::vector<std::vector<double>> &robot_poses,
        const std::vector<std::vector<double>> &object_and_goal_poses);

    /**
     * @brief Simple assignment: first free object for each free robot.
     * @return A list of object indices for each robot. -1 if no task assigned.
     */
    std::vector<int> assign_pallets_to_robots_simple(
        const std::vector<std::vector<double>> &robot_poses,
        const std::vector<std::vector<double>> &object_and_goal_poses);

    /**
     * @brief Euclidean-distance assignment: for each free object (in index
     *        order) the nearest free robot.
     * @return A list of object indices for each robot. -1 if no task assigned.
     */
    std::vector<int> assign_pallets_to_robots_heuristic(
        const std::vector<std::vector<double>> &robot_poses,
        const std::vector<std::vector<double>> &object_and_goal_poses);

    void mark_object_delivered(int object_id);

    void unassign_pallet_from_robot(int robot_id);

    std::vector<int> get_task_assignments() const;

private:
    int num_robots;

    // Objects already delivered to their goal.
    std::vector<int> delivered_objects;

    // Object index assigned to each robot (-1 = none).
    std::vector<int> task_assignments;
};

// Parameter format used by the assign_* functions:
//   robot_poses[i]            = [x, y, ...]   one entry per robot
//   object_and_goal_poses[j]  = [x, y, ...]   one entry per object; ONLY the
//                                             first two values (the object's
//                                             position) are used, any goal
//                                             data after them is ignored.
// Units only have to be the same for both lists.

#endif // TASK_PLANNER_HH