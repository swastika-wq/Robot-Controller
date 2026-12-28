#include "planner.hh"

#include <iostream>
#include <stdexcept>
#include <cmath>

Planner::Planner(int num_robots)
    : num_robots(num_robots)
{
    if (num_robots <= 0)
    {
        throw std::invalid_argument(
            "Number of robots must be positive.");
    }

    motion_planners.reserve(num_robots);

    for (int i = 0; i < num_robots; ++i)
    {
        motion_planners.emplace_back(i);
    }

    paths.resize(num_robots);
    stop_short.assign(num_robots, true);
}

void Planner::set_map(
    const std::vector<std::vector<int>> &map)
{
    if (map.empty() || map[0].empty())
    {
        throw std::invalid_argument(
            "Map cannot be empty.");
    }

    this->map = map;

    for (auto &motion_planner : motion_planners)
    {
        motion_planner.set_map(map);
    }
}

void Planner::set_robot_poses(
    const std::vector<std::vector<double>> &robot_poses)
{
    if (robot_poses.size() != static_cast<size_t>(num_robots))
    {
        throw std::invalid_argument(
            "Robot pose count does not match.");
    }

    this->robot_poses.clear();

    for (const auto &pose : robot_poses)
    {

        if (pose.size() != 3)
        {
            throw std::invalid_argument(
                "Each robot pose must be [x_cm,y_cm,theta].");
        }

        for (double value : pose)
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "Robot pose contains an invalid value.");
            }
        }

        // Coordinates are ALREADY in centimetres.
        // main.cc performs the mm-to-cm conversion.
        this->robot_poses.push_back({pose[0],
                                     pose[1],
                                     pose[2]});
    }
}

void Planner::set_goal_poses(
    const std::vector<std::vector<double>> &goal_poses)
{
    if (goal_poses.size() != static_cast<size_t>(num_robots))
    {
        throw std::invalid_argument(
            "Goal pose count does not match.");
    }

    this->goal_poses.clear();

    for (const auto &pose : goal_poses)
    {

        if (pose.size() != 3)
        {
            throw std::invalid_argument(
                "Each goal pose must be [x_cm,y_cm,theta].");
        }

        for (double value : pose)
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "Goal pose contains an invalid value.");
            }
        }

        // Coordinates are ALREADY in centimetres.
        this->goal_poses.push_back({pose[0],
                                    pose[1],
                                    pose[2]});
    }
}

void Planner::set_stop_short(
    const std::vector<bool> &stop_short)
{
    if (stop_short.empty())
    {
        this->stop_short.assign(num_robots, true);
        return;
    }

    if (stop_short.size() != static_cast<size_t>(num_robots))
    {
        throw std::invalid_argument(
            "stop_short must be empty or contain one flag per robot.");
    }

    this->stop_short = stop_short;
}

int Planner::plan()
{
    if (map.empty() ||
        robot_poses.size() != static_cast<size_t>(num_robots) ||
        goal_poses.size() != static_cast<size_t>(num_robots))
    {

        std::cerr
            << "Planner inputs are incomplete."
            << std::endl;

        return -1;
    }

    paths.assign(num_robots, {});

    std::cout << "\n========== ROBOT PATH PLANNING ==========\n";

    for (int i = 0; i < num_robots; ++i)
    {

        std::cout << "\nPlanning for robot " << i << std::endl;

        std::cout
            << "Start (cm): "
            << robot_poses[i][0] << ", "
            << robot_poses[i][1] << ", "
            << robot_poses[i][2]
            << std::endl;

        std::cout
            << "Goal (cm): "
            << goal_poses[i][0] << ", "
            << goal_poses[i][1] << ", "
            << goal_poses[i][2]
            << std::endl;

        motion_planners[i].set_map(map);

        motion_planners[i].set_start(
            robot_poses[i]);

        motion_planners[i].set_goal(
            goal_poses[i]);

        motion_planners[i].set_stop_short(
            stop_short[i]);

        // Previously generated robot paths are provided
        // for collision checking.
        motion_planners[i].set_robot_paths(paths);

        int result = motion_planners[i].plan();

        if (result != 0)
        {
            std::cerr
                << "Planning failed for robot "
                << i
                << ". Status: "
                << result
                << std::endl;

            return -1;
        }

        paths[i] = motion_planners[i].get_path();

        if (paths[i].empty())
        {
            std::cerr
                << "Generated path is empty for robot "
                << i
                << std::endl;

            return -1;
        }

        std::cout
            << "Path generated successfully for robot "
            << i
            << ". Waypoints: "
            << paths[i].size()
            << std::endl;
    }

    return 0;
}

std::vector<std::vector<std::vector<double>>>
Planner::get_paths() const
{
    // Internal coordinates are centimetres.
    // Python receives millimetres.
    auto output = paths;

    for (auto &robot_path : output)
    {
        for (auto &point : robot_path)
        {

            if (point.size() >= 2)
            {
                point[0] *= 10.0;
                point[1] *= 10.0;
            }
        }
    }

    return output;
}

void Planner::print_paths() const
{
    for (size_t robot = 0; robot < paths.size(); ++robot)
    {

        std::cout
            << "\nRobot "
            << robot + 1
            << " path:\n";

        for (const auto &point : paths[robot])
        {

            if (point.size() < 5)
            {
                continue;
            }

            std::cout
                << "X: " << point[0] * 10.0 << " mm, "
                << "Y: " << point[1] * 10.0 << " mm, "
                << "Theta: " << point[2] << ", "
                << "Time: " << point[3] << ", "
                << "Tag: " << point[4]
                << '\n';
        }
    }
}