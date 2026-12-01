#include "planner.hh"

#include <iostream>
#include <stdexcept>
#include <cmath>

Planner::Planner(int num_robots)
    : num_robots(num_robots)
{
    if (num_robots <= 0)
        throw std::invalid_argument("Number of robots must be positive.");

    motion_planners.reserve(num_robots);

    for (int i = 0; i < num_robots; ++i)
        motion_planners.emplace_back(i);

    paths.resize(num_robots);
}

void Planner::set_map(const std::vector<std::vector<int>>& map)
{
    if (map.empty() || map[0].empty())
        throw std::invalid_argument("Map cannot be empty.");

    this->map = map;

    for (auto& motion_planner : motion_planners)
        motion_planner.set_map(map);
}

void Planner::set_robot_poses(
    const std::vector<std::vector<double>>& robot_poses)
{
    if (robot_poses.size() != static_cast<size_t>(num_robots))
        throw std::invalid_argument("Robot pose count does not match.");

    this->robot_poses.clear();

    for (const auto& pose : robot_poses)
    {
        if (pose.size() != 3)
            throw std::invalid_argument("Each robot pose must be [x,y,theta].");

        // Input is millimetres; internal planner coordinates are centimetres.
        this->robot_poses.push_back(
        {
            pose[0] / 10.0,
            pose[1] / 10.0,
            pose[2]
        });
    }
}

void Planner::set_goal_poses(
    const std::vector<std::vector<double>>& goal_poses)
{
    if (goal_poses.size() != static_cast<size_t>(num_robots))
        throw std::invalid_argument("Goal pose count does not match.");

    this->goal_poses.clear();

    for (const auto& pose : goal_poses)
    {
        if (pose.size() != 3)
            throw std::invalid_argument("Each goal pose must be [x,y,theta].");

        // Input is millimetres; internal planner coordinates are centimetres.
        this->goal_poses.push_back(
        {
            pose[0] / 10.0,
            pose[1] / 10.0,
            pose[2]
        });
    }
}

int Planner::plan()
{
    if (map.empty() || robot_poses.size() != static_cast<size_t>(num_robots) ||
        goal_poses.size() != static_cast<size_t>(num_robots))
    {
        std::cerr << "Planner inputs are incomplete.\n";
        return -1;
    }

    paths.assign(num_robots, {});

    // Plan robots one by one. Each later robot checks the paths
    // already generated for the earlier robots.
    for (int i = 0; i < num_robots; ++i)
    {
        motion_planners[i].set_map(map);
        motion_planners[i].set_start(robot_poses[i]);
        motion_planners[i].set_goal(goal_poses[i]);
        motion_planners[i].set_robot_paths(paths);

        if (motion_planners[i].plan() != 0)
        {
            std::cerr << "Planning failed for robot " << i << ".\n";
            return -1;
        }

        paths[i] = motion_planners[i].get_path();
    }

    return 0;
}

std::vector<std::vector<std::vector<double>>> Planner::get_paths() const
{
    // Convert centimetres back to millimetres for Python.
    auto output = paths;

    for (auto& robot_path : output)
    {
        for (auto& point : robot_path)
        {
            point[0] *= 10.0;
            point[1] *= 10.0;
        }
    }

    return output;
}

void Planner::print_paths() const
{
    for (size_t robot = 0; robot < paths.size(); ++robot)
    {
        std::cout << "\nRobot " << robot + 1 << ":\n";

        for (const auto& point : paths[robot])
        {
            std::cout
                << "X: " << point[0] * 10.0 << " mm, "
                << "Y: " << point[1] * 10.0 << " mm, "
                << "Theta: " << point[2] << ", "
                << "Time: " << point[3] << ", "
                << "Tag: " << point[4] << '\n';
        }
    }
}