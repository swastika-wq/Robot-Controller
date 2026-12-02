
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
#include <utility>

namespace
{
    struct SearchNode
    {
        int x;
        int y;
        double g;
        double f;

        SearchNode(int px, int py, double pg, double pf)
            : x(px), y(py), g(pg), f(pf)
        {
        }
    };

    struct CompareNode
    {
        bool operator()(const SearchNode& a,
                        const SearchNode& b) const
        {
            return a.f > b.f;
        }
    };

    // Octile distance for an 8-direction grid.
    double heuristic(int x1, int y1, int x2, int y2)
    {
        const int dx = std::abs(x2 - x1);
        const int dy = std::abs(y2 - y1);

        const int diagonal = std::min(dx, dy);
        const int straight = std::max(dx, dy) - diagonal;

        return diagonal * DIAGONAL_COST +
               straight * STRAIGHT_COST;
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


// Constructor
MotionPlanner::MotionPlanner(int robot_index)
    : robot_index(robot_index)
{
}


// Set starting position
void MotionPlanner::set_start(const std::vector<double>& start)
{
    if (start.size() != 3)
    {
        throw std::invalid_argument(
            "Start pose must be [x, y, theta]."
        );
    }

    this->start = start;
    this->start[2] = normalize_angle(this->start[2]);
}


// Set destination
void MotionPlanner::set_goal(const std::vector<double>& goal)
{
    if (goal.size() != 3)
    {
        throw std::invalid_argument(
            "Goal pose must be [x, y, theta]."
        );
    }

    this->goal = goal;
    this->goal[2] = normalize_angle(this->goal[2]);
}


// Set warehouse map
void MotionPlanner::set_map(
    const std::vector<std::vector<int>>& map)
{
    this->map = map;
}


// Set other robots' planned paths
void MotionPlanner::set_robot_paths(
    const std::vector<std::vector<std::vector<double>>>& robot_paths)
{
    this->paths = robot_paths;
}


// Return generated path
std::vector<std::vector<double>> MotionPlanner::get_path() const
{
    return path;
}


// Print generated path
void MotionPlanner::print_path() const
{
    if (path.empty())
    {
        std::cout << "No path available.\n";
        return;
    }

    std::cout << "\nRobot " << robot_index << " path:\n";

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


// Check robot collision
bool MotionPlanner::is_in_collision(
    double x,
    double y,
    double time,
    bool check_dynamic) const
{
    if (map.empty() || map[0].empty())
        return true;

    const int width = static_cast<int>(map.size());
    const int height = static_cast<int>(map[0].size());

    // Check the actual warehouse boundaries.
    // The robot centre must remain far enough inside
    // the warehouse for its complete footprint to fit.

    if (x - ROBOT_HALF_LENGTH < 0.0 ||
        x + ROBOT_HALF_LENGTH > WAREHOUSE_WIDTH ||
        y - ROBOT_HALF_WIDTH < 0.0 ||
        y + ROBOT_HALF_WIDTH > WAREHOUSE_LENGTH)
    {
        return true;
    }

    // Find every map cell whose area overlaps the robot.
    // Map cells are 1 cm in size and indexed as map[x][y].

    const int min_x = static_cast<int>(
        std::ceil(x - ROBOT_HALF_LENGTH - 0.5)
    );

    const int max_x = static_cast<int>(
        std::floor(x + ROBOT_HALF_LENGTH + 0.5)
    );

    const int min_y = static_cast<int>(
        std::ceil(y - ROBOT_HALF_WIDTH - 0.5)
    );

    const int max_y = static_cast<int>(
        std::floor(y + ROBOT_HALF_WIDTH + 0.5)
    );

    // Check the complete robot footprint against static obstacles.
    for (int cell_x = min_x; cell_x <= max_x; ++cell_x)
    {
        for (int cell_y = min_y; cell_y <= max_y; ++cell_y)
        {
            if (cell_x < 0 || cell_y < 0 ||
                cell_x >= width || cell_y >= height)
            {
                return true;
            }

            // 0 = free cell
            // 1 = obstacle
            if (map[cell_x][cell_y] == 1)
                return true;
        }
    }

    if (!check_dynamic)
        return false;

    // Check previously planned paths of other robots.
    // robot_index must be 0, 1, or 2 (not ArUco IDs 10, 11, 12).

    for (std::size_t r = 0; r < paths.size(); ++r)
    {
        if (static_cast<int>(r) == robot_index)
            continue;

        const auto& other_path = paths[r];

        for (const auto& other : other_path)
        {
            if (other.size() < 5)
                continue;

            // Compare positions that are close in time.
            const bool time_overlap =
                std::fabs(time - other[3]) <= TIME_PER_CELL ||
                (other[4] == 2.0 && time >= other[3]);

            if (!time_overlap)
                continue;

            const double dx = std::fabs(x - other[0]);
            const double dy = std::fabs(y - other[1]);

            // Two axis-aligned 11 cm x 11 cm robots
            // must not overlap.
            if (dx <= ROBOT_LENGTH &&
                dy <= ROBOT_WIDTH)
            {
                return true;
            }
        }
    }

    return false;
}


// A* path planning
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

    // Check that every map column has the same height.
    for (const auto& column : map)
    {
        if (static_cast<int>(column.size()) != height)
        {
            std::cerr << "Map has inconsistent dimensions.\n";
            return -1;
        }
    }

    // Convert world coordinates to nearest grid coordinates.
    const int start_x = static_cast<int>(std::lround(start[0]));
    const int start_y = static_cast<int>(std::lround(start[1]));

    const int goal_x = static_cast<int>(std::lround(goal[0]));
    const int goal_y = static_cast<int>(std::lround(goal[1]));

    // Check grid coordinates are inside the map.
    if (start_x < 0 || start_y < 0 ||
        start_x >= width || start_y >= height ||
        goal_x < 0 || goal_y < 0 ||
        goal_x >= width || goal_y >= height)
    {
        std::cerr << "Start or goal is outside the map.\n";
        return -1;
    }

    // Check the exact physical start position.
    if (is_in_collision(start[0], start[1], 0.0, false))
    {
        std::cerr << "Robot start position is in collision.\n";
        return -1;
    }

    // Check the exact physical goal position.
    if (is_in_collision(goal[0], goal[1], 0.0, false))
    {
        std::cerr << "Goal position is in collision.\n";
        return -1;
    }

    // Also check the rounded grid positions used by A*.
    if (is_in_collision(start_x, start_y, 0.0, false))
    {
        std::cerr << "Rounded start grid position is in collision.\n";
        return -1;
    }

    if (is_in_collision(goal_x, goal_y, 0.0, false))
    {
        std::cerr << "Rounded goal grid position is in collision.\n";
        return -1;
    }

    const auto begin = std::chrono::steady_clock::now();

    const int total_cells = width * height;

    const double INF =
        std::numeric_limits<double>::infinity();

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

    const double initial_h =
        heuristic(start_x, start_y, goal_x, goal_y);

    open_list.push(
        SearchNode(
            start_x,
            start_y,
            0.0,
            G_VALUE_WEIGHT * 0.0 +
            H_VALUE_WEIGHT * initial_h
        )
    );

    // Eight possible movement directions.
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

            if (nx < 0 || ny < 0 ||
                nx >= width || ny >= height)
            {
                continue;
            }

            const int next_index = index(nx, ny);

            if (closed[next_index])
                continue;

            const bool diagonal =
                direction[0] != 0 && direction[1] != 0;

            const double movement_cost = diagonal
                ? DIAGONAL_COST
                : STRAIGHT_COST;

            const double tentative_g =
                current.g + movement_cost;

            const double estimated_time =
                tentative_g * TIME_PER_CELL;

            // Check the destination cell.
            if (is_in_collision(
                    nx, ny, estimated_time, true))
            {
                continue;
            }

            // Prevent diagonal movement through obstacle corners.
            if (diagonal)
            {
                if (is_in_collision(
                        current.x + direction[0],
                        current.y,
                        estimated_time,
                        true))
                {
                    continue;
                }

                if (is_in_collision(
                        current.x,
                        current.y + direction[1],
                        estimated_time,
                        true))
                {
                    continue;
                }
            }

            if (tentative_g < g_score[next_index])
            {
                g_score[next_index] = tentative_g;
                parent[next_index] = current_index;

                const double h =
                    heuristic(nx, ny, goal_x, goal_y);

                const double f =
                    G_VALUE_WEIGHT * tentative_g +
                    H_VALUE_WEIGHT * h;

                open_list.push(
                    SearchNode(
                        nx,
                        ny,
                        tentative_g,
                        f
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

    // Reconstruct the complete path.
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

    // Keep start, direction changes, and destination.
    std::vector<std::pair<int, int>> waypoints;

    if (!reverse_path.empty())
        waypoints.push_back(reverse_path.front());

    for (std::size_t i = 1; i + 1 < reverse_path.size(); ++i)
    {
        const int dx1 =
            reverse_path[i].first -
            reverse_path[i - 1].first;

        const int dy1 =
            reverse_path[i].second -
            reverse_path[i - 1].second;

        const int dx2 =
            reverse_path[i + 1].first -
            reverse_path[i].first;

        const int dy2 =
            reverse_path[i + 1].second -
            reverse_path[i].second;

        if (dx1 != dx2 || dy1 != dy2)
            waypoints.push_back(reverse_path[i]);
    }

    if (reverse_path.size() > 1)
        waypoints.push_back(reverse_path.back());

    // Convert waypoints into:
    // [x_cm, y_cm, theta_rad, time, tag]
    double elapsed_time = 0.0;

    for (std::size_t i = 0; i < waypoints.size(); ++i)
    {
        double x = static_cast<double>(waypoints[i].first);
        double y = static_cast<double>(waypoints[i].second);

        // Preserve the exact requested start and goal coordinates.
        if (i == 0)
        {
            x = start[0];
            y = start[1];
        }

        if (i == waypoints.size() - 1)
        {
            x = goal[0];
            y = goal[1];
        }

        double theta = goal[2];

        if (i + 1 < waypoints.size())
        {
            const double next_x =
                static_cast<double>(waypoints[i + 1].first);

            const double next_y =
                static_cast<double>(waypoints[i + 1].second);

            const double dx = next_x - waypoints[i].first;
            const double dy = next_y - waypoints[i].second;

            theta = std::atan2(dy, dx);
        }
        else if (i > 0)
        {
            const double dx = x - path.back()[0];
            const double dy = y - path.back()[1];

            theta = std::atan2(dy, dx);
        }

        if (i > 0)
        {
            const double dx = x - path.back()[0];
            const double dy = y - path.back()[1];

            elapsed_time +=
                std::sqrt(dx * dx + dy * dy) * TIME_PER_CELL;
        }

        const double tag =
            (i == waypoints.size() - 1) ? 2.0 : 0.0;

        path.push_back(
        {
            x,
            y,
            normalize_angle(theta),
            elapsed_time,
            tag
        });
    }

    // Preserve the exact requested final heading.
    if (!path.empty())
    {
        path.back()[2] = goal[2];
        path.back()[4] = 2.0;
    }

    std::cout
        << "\nRobot " << robot_index
        << ": A* generated "
        << path.size()
        << " waypoints successfully.\n";

    return 0;
}
