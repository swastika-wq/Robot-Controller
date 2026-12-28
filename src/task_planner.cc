#include "task_planner.hh"
#include "constants.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>

namespace
{
    // Validates the robot count before anything is allocated from it.
    int validated_robot_count(int num_robots)
    {
        if (num_robots <= 0)
        {
            throw std::invalid_argument(
                "Number of robots must be greater than zero.");
        }

        return num_robots;
    }

    void check_inputs(
        int num_robots,
        const std::vector<std::vector<double>> &robot_poses,
        const std::vector<std::vector<double>> &objects)
    {
        if (static_cast<int>(robot_poses.size()) != num_robots)
        {
            throw std::invalid_argument("Incorrect number of robot poses.");
        }

        for (const auto &pose : robot_poses)
        {
            if (pose.size() < 2)
            {
                throw std::invalid_argument(
                    "Each robot pose needs at least [x, y].");
            }
        }

        for (const auto &object : objects)
        {
            if (object.size() < 2)
            {
                throw std::invalid_argument(
                    "Each object pose needs at least [x, y].");
            }
        }
    }
}

TaskPlanner::TaskPlanner(int num_robots)
    : num_robots(validated_robot_count(num_robots)),
      task_assignments(validated_robot_count(num_robots), -1)
{
}

std::vector<int> TaskPlanner::assign_pallets_to_robots_simple(
    const std::vector<std::vector<double>> &robot_poses,
    const std::vector<std::vector<double>> &object_and_goal_poses)
{
    check_inputs(num_robots, robot_poses, object_and_goal_poses);

    // Robots that are busy keep their task.
    std::vector<int> assignments = task_assignments;

    // Objects that cannot be handed out: delivered or already assigned.
    std::vector<bool> object_taken(object_and_goal_poses.size(), false);

    for (int delivered : delivered_objects)
    {
        if (delivered >= 0 &&
            delivered < static_cast<int>(object_taken.size()))
        {
            object_taken[delivered] = true;
        }
    }

    for (int assigned : assignments)
    {
        if (assigned >= 0 &&
            assigned < static_cast<int>(object_taken.size()))
        {
            object_taken[assigned] = true;
        }
    }

    for (int robot = 0; robot < num_robots; ++robot)
    {

        if (assignments[robot] != -1)
        {
            continue;
        }

        for (size_t object = 0; object < object_taken.size(); ++object)
        {
            if (!object_taken[object])
            {
                assignments[robot] = static_cast<int>(object);
                object_taken[object] = true;
                break;
            }
        }
    }

    return assignments;
}

std::vector<int> TaskPlanner::assign_pallets_to_robots_heuristic(
    const std::vector<std::vector<double>> &robot_poses,
    const std::vector<std::vector<double>> &object_and_goal_poses)
{
    check_inputs(num_robots, robot_poses, object_and_goal_poses);

    // Robots that are busy keep their task and are not offered a new one.
    std::vector<int> assignments = task_assignments;

    std::vector<bool> object_taken(object_and_goal_poses.size(), false);

    for (int delivered : delivered_objects)
    {
        if (delivered >= 0 &&
            delivered < static_cast<int>(object_taken.size()))
        {
            object_taken[delivered] = true;
        }
    }

    for (int assigned : assignments)
    {
        if (assigned >= 0 &&
            assigned < static_cast<int>(object_taken.size()))
        {
            object_taken[assigned] = true;
        }
    }

    // Assign the nearest free robot to each free object.
    for (size_t object = 0;
         object < object_and_goal_poses.size();
         ++object)
    {

        if (object_taken[object])
        {
            continue;
        }

        double shortest_distance =
            std::numeric_limits<double>::max();

        int closest_robot = -1;

        for (int robot = 0; robot < num_robots; ++robot)
        {

            if (assignments[robot] != -1)
            {
                continue;
            }

            const double dx =
                object_and_goal_poses[object][0] -
                robot_poses[robot][0];

            const double dy =
                object_and_goal_poses[object][1] -
                robot_poses[robot][1];

            const double distance = std::sqrt(dx * dx + dy * dy);

            if (distance < shortest_distance)
            {
                shortest_distance = distance;
                closest_robot = robot;
            }
        }

        if (closest_robot != -1)
        {
            assignments[closest_robot] = static_cast<int>(object);
            object_taken[object] = true;
        }
    }

    return assignments;
}

void TaskPlanner::assign_pallets_to_robots(
    const std::vector<std::vector<double>> &robot_poses,
    const std::vector<std::vector<double>> &object_and_goal_poses)
{
    if (USE_HEURISTIC)
    {
        task_assignments =
            assign_pallets_to_robots_heuristic(
                robot_poses,
                object_and_goal_poses);
    }
    else
    {
        task_assignments =
            assign_pallets_to_robots_simple(
                robot_poses,
                object_and_goal_poses);
    }
}

void TaskPlanner::mark_object_delivered(int object_id)
{
    if (object_id < 0)
    {
        throw std::invalid_argument("Invalid object ID.");
    }

    if (std::find(
            delivered_objects.begin(),
            delivered_objects.end(),
            object_id) == delivered_objects.end())
    {
        delivered_objects.push_back(object_id);
    }

    for (int robot = 0; robot < num_robots; ++robot)
    {
        if (task_assignments[robot] == object_id)
        {
            task_assignments[robot] = -1;
        }
    }
}

void TaskPlanner::unassign_pallet_from_robot(int robot_id)
{
    if (robot_id < 0 || robot_id >= num_robots)
    {
        throw std::out_of_range("Invalid robot index.");
    }

    task_assignments[robot_id] = -1;
}

std::vector<int> TaskPlanner::get_task_assignments() const
{
    return task_assignments;
}