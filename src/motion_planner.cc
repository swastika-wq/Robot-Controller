#include "motion_planner.hh"
#include "constants.hh"

#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace
{
    struct SearchNode
    {
        int x;
        int y;
        double g;
        double f;
        int parent;

        SearchNode(int px, int py, double pg, double pf, int pp)
            : x(px), y(py), g(pg), f(pf), parent(pp)
        {
        }
    };

    struct CompareNode
    {
        bool operator()(const SearchNode& a, const SearchNode& b) const
        {
            return a.f > b.f;
        }
    };

    double heuristic(int x1, int y1, int x2, int y2)
    {
        // Octile distance for an 8-direction grid.
        const int dx = std::abs(x2 - x1);
        const int dy = std::abs(y2 - y1);

        const int diagonal = std::min(dx, dy);
        const int straight = std::max(dx, dy) - diagonal;

        return diagonal * DIAGONAL_COST + straight * STRAIGHT_COST;
    }

    double normalize_angle(double angle)
    {
        while (angle < 0.0)
            angle += 2.0 * PI_VALUE;

        while (angle >= 2.0 * PI_VALUE)
            angle -= 2.0 * PI_VALUE;

        return angle;
    }
}

MotionPlanner::MotionPlanner(int robot_index)
    : robot_index(robot_index)
{
}

void MotionPlanner::set_start(const std::vector<double>& start)
{
    if (start.size() != 3)
        throw std::invalid_argument("Start pose must be [x, y, theta].");

    this->start = start;
    this->start[2] = normalize_angle(this->start[2]);
}

void MotionPlanner::set_goal(const std::vector<double>& goal)
{
    if (goal.size() != 3)
        throw std::invalid_argument("Goal pose must be [x, y, theta].");

    this->goal = goal;
    this->goal[2] = normalize_angle(this->goal[2]);
}

void MotionPlanner::set_map(const std::vector<std::vector<int>>& map)
{
    this->map = map;
}

void MotionPlanner::set_robot_paths(
    const std::vector<std::vector<std::vector<double>>>& robot_paths)
{
    this->paths = robot_paths;
}

std::vector<std::vector<double>> MotionPlanner::get_path() const
{
    return path;
}

void MotionPlanner::print_path() const
{
    for (const auto& point : path)
    {
        std::cout
            << "X: " << point[0]
            << " cm, Y: " << point[1]
            << " cm, Theta: " << point[2]
            << ", Time: " << point[3]
            << ", Tag: " << point[4]
            << '\n';
    }
}

bool MotionPlanner::is_in_collision(
    int x,
    int y,
    double time,
    bool check_dynamic) const
{
    if (map.empty() || map[0].empty())
        return true;

    const int radius = ROBOT_FOOTPRINT_RADIUS;

    // Check the robot footprint against the map boundary
    // and static obstacles.
    for (int dx = -radius; dx <= radius; ++dx)
    {
        for (int dy = -radius; dy <= radius; ++dy)
        {
            // Circular approximation of the robot footprint.
            if (dx * dx + dy * dy > radius * radius)
                continue;

            const int cell_x = x + dx;
            const int cell_y = y + dy;

            if (cell_x < 0 || cell_y < 0 ||
                cell_x >= static_cast<int>(map.size()) ||
                cell_y >= static_cast<int>(map[0].size()))
            {
                return true;
            }

            if (map[cell_x][cell_y] == 1)
                return true;
        }
    }

    if (!check_dynamic)
        return false;

    // Check against previously planned robot paths.
    for (size_t r = 0; r < paths.size(); ++r)
    {
        if (static_cast<int>(r) == robot_index)
            continue;

        const auto& other_path = paths[r];

        for (const auto& other : other_path)
        {
            if (other.size() < 5)
                continue;

            const bool time_overlap =
                std::fabs(time - other[3]) <= 1.0 ||
                other[4] == 2.0;

            if (!time_overlap)
                continue;

            const double dx = x - other[0];
            const double dy = y - other[1];

            const double minimum_distance =
                2.0 * ROBOT_FOOTPRINT_RADIUS;

            if (dx * dx + dy * dy <
                minimum_distance * minimum_distance)
            {
                return true;
            }
        }
    }

    return false;
}

int MotionPlanner::plan()
{
    path.clear();

    if (start.size() != 3 || goal.size() != 3)
    {
        std::cerr << "Start or goal pose has not been set.\n";
        return -1;
    }

    if (map.empty() || map[0].empty())
    {
        std::cerr << "Map has not been set.\n";
        return -1;
    }

    const int width = static_cast<int>(map.size());
    const int height = static_cast<int>(map[0].size());

    const int start_x = static_cast<int>(std::lround(start[0]));
    const int start_y = static_cast<int>(std::lround(start[1]));

    const int goal_x = static_cast<int>(std::lround(goal[0]));
    const int goal_y = static_cast<int>(std::lround(goal[1]));

    if (start_x < 0 || start_y < 0 ||
        start_x >= width || start_y >= height ||
        goal_x < 0 || goal_y < 0 ||
        goal_x >= width || goal_y >= height)
    {
        std::cerr << "Start or goal is outside the map.\n";
        return -1;
    }

    if (is_in_collision(start_x, start_y, 0.0, false))
    {
        std::cerr << "Robot start position is in collision.\n";
        return -1;
    }

    if (is_in_collision(goal_x, goal_y, 0.0, false))
    {
        std::cerr << "Goal position is in collision.\n";
        return -1;
    }

    const auto begin = std::chrono::steady_clock::now();

    const int total_cells = width * height;

    const double INF = std::numeric_limits<double>::infinity();

    std::vector<double> g_score(total_cells, INF);
    std::vector<int> parent(total_cells, -1);
    std::vector<bool> closed(total_cells, false);

    auto index = [height](int x, int y)
    {
        return x * height + y;
    };

    std::priority_queue<
        SearchNode,
        std::vector<SearchNode>,
        CompareNode
    > open_list;

    const int start_index = index(start_x, start_y);
    const int goal_index = index(goal_x, goal_y);

    g_score[start_index] = 0.0;

    open_list.push(
        SearchNode(
            start_x,
            start_y,
            0.0,
            heuristic(start_x, start_y, goal_x, goal_y),
            -1
        )
    );

    const int directions[8][2] =
    {
        { 1,  0},
        { 1,  1},
        { 0,  1},
        {-1,  1},
        {-1,  0},
        {-1, -1},
        { 0, -1},
        { 1, -1}
    };

    bool found = false;

    while (!open_list.empty())
    {
        const auto elapsed =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - begin
            ).count();

        if (elapsed > MAX_SEARCH_TIME)
        {
            std::cerr << "A* search time limit exceeded.\n";
            return -1;
        }

        SearchNode current = open_list.top();
        open_list.pop();

        const int current_index =
            index(current.x, current.y);

        if (closed[current_index])
            continue;

        closed[current_index] = true;

        if (current_index == goal_index)
        {
            found = true;
            break;
        }

        for (const auto& direction : directions)
        {
            const int nx = current.x + direction[0];
            const int ny = current.y + direction[1];

            if (nx < 0 || ny < 0 || nx >= width || ny >= height)
                continue;

            const int next_index = index(nx, ny);

            if (closed[next_index])
                continue;

            const double movement_cost =
                (direction[0] != 0 && direction[1] != 0)
                ? DIAGONAL_COST
                : STRAIGHT_COST;

            const double tentative_g =
                current.g + movement_cost;

            const double estimated_time =
                tentative_g * TIME_PER_CELL;

            if (is_in_collision(nx, ny, estimated_time, true))
                continue;

            if (tentative_g < g_score[next_index])
            {
                g_score[next_index] = tentative_g;
                parent[next_index] = current_index;

                const double f =
                    tentative_g +
                    heuristic(nx, ny, goal_x, goal_y);

                open_list.push(
                    SearchNode(
                        nx,
                        ny,
                        tentative_g,
                        f,
                        current_index
                    )
                );
            }
        }
    }

    if (!found)
    {
        std::cerr << "No path found to the requested goal.\n";
        return -1;
    }

    // Reconstruct the path using parent indices.
    std::vector<std::pair<int, int>> reverse_path;

    int current = goal_index;

    while (current != -1)
    {
        const int x = current / height;
        const int y = current % height;

        reverse_path.push_back({x, y});
        current = parent[current];
    }

    std::reverse(reverse_path.begin(), reverse_path.end());

    // Keep only the start, direction changes and final point.
    // This reduces the number of waypoints sent to the ESP32.
    std::vector<std::pair<int, int>> waypoints;

    if (!reverse_path.empty())
        waypoints.push_back(reverse_path.front());

    for (size_t i = 1; i + 1 < reverse_path.size(); ++i)
    {
        const int dx1 =
            reverse_path[i].first - reverse_path[i - 1].first;

        const int dy1 =
            reverse_path[i].second - reverse_path[i - 1].second;

        const int dx2 =
            reverse_path[i + 1].first - reverse_path[i].first;

        const int dy2 =
            reverse_path[i + 1].second - reverse_path[i].second;

        if (dx1 != dx2 || dy1 != dy2)
            waypoints.push_back(reverse_path[i]);
    }

    if (reverse_path.size() > 1)
        waypoints.push_back(reverse_path.back());

    // Convert waypoints into:
    // [x_cm, y_cm, theta_rad, time, tag]
    double elapsed_time = 0.0;

    for (size_t i = 0; i < waypoints.size(); ++i)
    {
        const int x = waypoints[i].first;
        const int y = waypoints[i].second;

        double theta = goal[2];

        if (i + 1 < waypoints.size())
        {
            const int dx = waypoints[i + 1].first - x;
            const int dy = waypoints[i + 1].second - y;

            theta = std::atan2(
                static_cast<double>(dy),
                static_cast<double>(dx)
            );
        }
        else if (i > 0)
        {
            const int dx = x - waypoints[i - 1].first;
            const int dy = y - waypoints[i - 1].second;

            theta = std::atan2(
                static_cast<double>(dy),
                static_cast<double>(dx)
            );
        }

        if (i > 0)
        {
            const int dx = x - waypoints[i - 1].first;
            const int dy = y - waypoints[i - 1].second;

            elapsed_time +=
                std::sqrt(
                    static_cast<double>(dx * dx + dy * dy)
                ) * TIME_PER_CELL;
        }

        const double tag =
            (i == waypoints.size() - 1) ? 2.0 : 0.0;

        path.push_back(
        {
            static_cast<double>(x),
            static_cast<double>(y),
            normalize_angle(theta),
            elapsed_time,
            tag
        });
    }

    // Keep the exact requested final heading.
    if (!path.empty())
    {
        path.back()[2] = goal[2];
        path.back()[4] = 2.0;
    }

    std::cout
        << "Robot " << robot_index
        << ": A* generated "
        << path.size()
        << " waypoints.\n";

    return 0;
}