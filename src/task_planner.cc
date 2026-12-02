
#include "task_planner.hh"
#include "constants.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>

TaskPlanner::TaskPlanner(int num_robots)
    : num_robots(num_robots),
      task_assignments(num_robots, -1)
{
    if (num_robots <= 0) {
        throw std::invalid_argument(
            "Number of robots must be greater than zero."
        );
    }
}

std::vector<int> TaskPlanner::assign_pallets_to_robots_simple(
    const std::vector<std::vector<double>>& robot_poses,
    const std::vector<std::vector<double>>& object_and_goal_poses)
{
    if (static_cast<int>(robot_poses.size()) != num_robots) {
        throw std::invalid_argument("Incorrect number of robot poses.");
    }

    std::vector<int> assignments(num_robots, -1);

    std::vector<bool> robot_assigned(num_robots, false);
    std::vector<bool> object_assigned(object_and_goal_poses.size(), false);

    for (int i = 0; i < num_robots; ++i) {
        for (size_t j = 0; j < object_and_goal_poses.size(); ++j) {

            if (object_assigned[j]) {
                continue;
            }

            if (std::find(
                delivered_objects.begin(),
                delivered_objects.end(),
                static_cast<int>(j)
            ) != delivered_objects.end()) {
                continue;
            }

            bool already_assigned = false;

            for (int assigned : task_assignments) {
                if (assigned == static_cast<int>(j)) {
                    already_assigned = true;
                    break;
                }
            }

            if (!already_assigned) {
                assignments[i] = static_cast<int>(j);
                object_assigned[j] = true;
                robot_assigned[i] = true;
                break;
            }
        }
    }

    return assignments;
}

std::vector<int> TaskPlanner::assign_pallets_to_robots_heuristic(
    const std::vector<std::vector<double>>& robot_poses,
    const std::vector<std::vector<double>>& object_and_goal_poses)
{
    if (static_cast<int>(robot_poses.size()) != num_robots) {
        throw std::invalid_argument("Incorrect number of robot poses.");
    }

    std::vector<int> assignments(num_robots, -1);
    std::vector<bool> robot_assigned(num_robots, false);
    std::vector<bool> object_assigned(object_and_goal_poses.size(), false);

    // Assign the nearest available robot to each available object.
    for (size_t object = 0;
         object < object_and_goal_poses.size();
         ++object) {

        if (std::find(
            delivered_objects.begin(),
            delivered_objects.end(),
            static_cast<int>(object)
        ) != delivered_objects.end()) {
            continue;
        }

        bool already_assigned = false;

        for (int assigned : task_assignments) {
            if (assigned == static_cast<int>(object)) {
                already_assigned = true;
                break;
            }
        }

        if (already_assigned) {
            continue;
        }

        double shortest_distance =
            std::numeric_limits<double>::max();

        int closest_robot = -1;

        for (int robot = 0; robot < num_robots; ++robot) {

            if (robot_assigned[robot]) {
                continue;
            }

            double dx =
                object_and_goal_poses[object][0] -
                robot_poses[robot][0];

            double dy =
                object_and_goal_poses[object][1] -
                robot_poses[robot][1];

            double distance = std::sqrt(dx * dx + dy * dy);

            if (distance < shortest_distance) {
                shortest_distance = distance;
                closest_robot = robot;
            }
        }

        if (closest_robot != -1) {
            assignments[closest_robot] = static_cast<int>(object);
            robot_assigned[closest_robot] = true;
            object_assigned[object] = true;
        }
    }

    return assignments;
}

void TaskPlanner::assign_pallets_to_robots(
    const std::vector<std::vector<double>>& robot_poses,
    const std::vector<std::vector<double>>& object_and_goal_poses)
{
    if (USE_HEURISTIC) {
        task_assignments =
            assign_pallets_to_robots_heuristic(
                robot_poses,
                object_and_goal_poses
            );
    }
    else {
        task_assignments =
            assign_pallets_to_robots_simple(
                robot_poses,
                object_and_goal_poses
            );
    }
}

void TaskPlanner::mark_object_delivered(int object_id)
{
    if (object_id < 0) {
        throw std::invalid_argument("Invalid object ID.");
    }

    if (std::find(
        delivered_objects.begin(),
        delivered_objects.end(),
        object_id
    ) == delivered_objects.end()) {
        delivered_objects.push_back(object_id);
    }

    for (int robot = 0; robot < num_robots; ++robot) {
        if (task_assignments[robot] == object_id) {
            task_assignments[robot] = -1;
        }
    }
}

void TaskPlanner::unassign_pallet_from_robot(int robot_id)
{
    if (robot_id < 0 || robot_id >= num_robots) {
        throw std::out_of_range("Invalid robot index.");
    }

    task_assignments[robot_id] = -1;
}

std::vector<int> TaskPlanner::get_task_assignments() const
{
    return task_assignments;
}
