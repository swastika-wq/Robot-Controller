#include "motion_planner.hh"
#include "constants.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

namespace
{
    constexpr double EPSILON = 1e-9;

    // Sampling step (s) when checking a parked robot against the remaining
    // motion of the other robots.
    constexpr double FINAL_CHECK_STEP_S = 0.25;

    // A start pose this far (cm) outside the allowed region is nudged inside
    // instead of being rejected (camera noise on a robot that starts with its
    // edge exactly on the wall).
    constexpr double START_BOUNDARY_TOLERANCE = 2.0;

    struct SearchNode
    {
        int x;
        int y;

        double g;
        double f;
    };

    struct CompareNodes
    {
        bool operator()(
            const SearchNode &a,
            const SearchNode &b) const
        {
            return a.f > b.f;
        }
    };

    const int DIRECTIONS[8][2] =
        {
            {1, 0},
            {-1, 0},
            {0, 1},
            {0, -1},

            {1, 1},
            {1, -1},
            {-1, 1},
            {-1, -1}};

    double normalize_angle(double angle)
    {
        angle = std::fmod(angle, 2.0 * PI_VALUE);

        if (angle < 0.0)
            angle += 2.0 * PI_VALUE;

        return angle;
    }

    double heuristic(int x1, int y1, int x2, int y2)
    {
        const double dx = std::abs(x2 - x1);
        const double dy = std::abs(y2 - y1);

        // Octile distance for eight-direction movement.
        const double diagonal = std::min(dx, dy);
        const double straight = std::max(dx, dy) - diagonal;

        return diagonal * DIAGONAL_COST + straight * STRAIGHT_COST;
    }

    double distance_between(
        double x1,
        double y1,
        double x2,
        double y2)
    {
        return std::hypot(x2 - x1, y2 - y1);
    }

    bool valid_pose(const std::vector<double> &pose)
    {
        if (pose.size() != 3)
            return false;

        for (double value : pose)
        {
            if (!std::isfinite(value))
                return false;
        }

        return true;
    }

    // Position of a planned path ([x, y, theta, time, tag] waypoints) at a
    // given time. Before the first waypoint the robot is at its start, after
    // the last one it stays at its destination.
    void position_at(
        const std::vector<std::vector<double>> &other_path,
        double time,
        double &x,
        double &y)
    {
        x = other_path.front()[0];
        y = other_path.front()[1];

        if (time <= other_path.front()[3])
            return;

        if (time >= other_path.back()[3])
        {
            x = other_path.back()[0];
            y = other_path.back()[1];
            return;
        }

        for (std::size_t i = 0; i + 1 < other_path.size(); ++i)
        {
            const auto &a = other_path[i];
            const auto &b = other_path[i + 1];

            if (a.size() < 5 || b.size() < 5)
                continue;

            if (time >= a[3] && time <= b[3])
            {
                const double duration = b[3] - a[3];

                if (duration <= EPSILON)
                {
                    x = b[0];
                    y = b[1];
                }
                else
                {
                    const double ratio = (time - a[3]) / duration;

                    x = a[0] + ratio * (b[0] - a[0]);
                    y = a[1] + ratio * (b[1] - a[1]);
                }

                return;
            }
        }
    }

    // Nearest grid cell whose centre is a valid robot position. Plain
    // rounding is not enough next to a wall: the rounded cell can be a few
    // millimetres outside the allowed region although the exact pose is fine.
    template <typename CollisionFn>
    bool nearest_free_cell(
        double x,
        double y,
        CollisionFn collides,
        int &cell_x,
        int &cell_y)
    {
        const int fx = static_cast<int>(std::floor(x / CELL_SIZE));
        const int fy = static_cast<int>(std::floor(y / CELL_SIZE));

        double best = std::numeric_limits<double>::infinity();
        bool found = false;

        for (int cx = fx - 1; cx <= fx + 2; ++cx)
        {
            for (int cy = fy - 1; cy <= fy + 2; ++cy)
            {
                if (collides(cx * CELL_SIZE, cy * CELL_SIZE))
                    continue;

                const double d = distance_between(
                    x, y, cx * CELL_SIZE, cy * CELL_SIZE);

                if (d < best)
                {
                    best = d;
                    cell_x = cx;
                    cell_y = cy;
                    found = true;
                }
            }
        }

        return found;
    }
}

// ------------------------------------------------------------
// Goal marker -> robot stopping position
// ------------------------------------------------------------

void compute_stop_position(
    double goal_x,
    double goal_y,
    double goal_theta,
    double &stop_x,
    double &stop_y)
{
    // The robot stops one half-length in front of the marker. For a square
    // robot the half-length projected on its heading is
    //     half_length * (|cos(theta)| + |sin(theta)|)
    // so the robot centre is never placed on the marker centre and the
    // footprint never crosses the marker.
    const double offset =
        ROBOT_HALF_LENGTH *
        (std::abs(std::cos(goal_theta)) +
         std::abs(std::sin(goal_theta)));

    stop_x = goal_x - offset * std::cos(goal_theta);
    stop_y = goal_y - offset * std::sin(goal_theta);
}

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

MotionPlanner::MotionPlanner(int robot_index)
    : robot_index(robot_index),
      stop_short(true)
{
}

// ------------------------------------------------------------
// Input setters
// ------------------------------------------------------------

void MotionPlanner::set_start(
    const std::vector<double> &start)
{
    if (!valid_pose(start))
        throw std::invalid_argument(
            "Start pose must contain three finite values.");

    this->start = start;
    this->start[2] = normalize_angle(this->start[2]);
}

void MotionPlanner::set_goal(
    const std::vector<double> &goal)
{
    if (!valid_pose(goal))
        throw std::invalid_argument(
            "Goal pose must contain three finite values.");

    this->goal = goal;
    this->goal[2] = normalize_angle(this->goal[2]);
}

void MotionPlanner::set_stop_short(bool stop_short)
{
    this->stop_short = stop_short;
}

void MotionPlanner::set_map(
    const std::vector<std::vector<int>> &map)
{
    this->map = map;
}

void MotionPlanner::set_robot_paths(
    const std::vector<std::vector<std::vector<double>>> &robot_paths)
{
    this->paths = robot_paths;
}

// ------------------------------------------------------------
// Collision detection
//
// Map format:
// map[x][y]   (cell (i, j) is centred on (i, j) cells)
//
// 0 = free
// 1 = obstacle
//
// Coordinates are in centimetres.
// ------------------------------------------------------------

bool MotionPlanner::static_collision(double x, double y) const
{
    if (map.empty() || map[0].empty())
        return true;

    const int map_width = static_cast<int>(map.size());
    const int map_height = static_cast<int>(map[0].size());

    // Warehouse boundaries: the whole footprint must be inside.
    if (x - ROBOT_HALF_LENGTH < -EPSILON ||
        x + ROBOT_HALF_LENGTH > WAREHOUSE_SIZE_X + EPSILON ||
        y - ROBOT_HALF_WIDTH < -EPSILON ||
        y + ROBOT_HALF_WIDTH > WAREHOUSE_SIZE_Y + EPSILON)
    {
        return true;
    }

    // Every grid cell touched by the footprint (plus a small clearance).
    // Cell c covers [c - 0.5, c + 0.5] * CELL_SIZE.
    const double reach_x = ROBOT_HALF_LENGTH + PUSHING_CLEARANCE;
    const double reach_y = ROBOT_HALF_WIDTH + PUSHING_CLEARANCE;

    const int min_x = static_cast<int>(
        std::floor((x - reach_x) / CELL_SIZE + 0.5 + EPSILON));

    const int max_x = static_cast<int>(
        std::ceil((x + reach_x) / CELL_SIZE - 0.5 - EPSILON));

    const int min_y = static_cast<int>(
        std::floor((y - reach_y) / CELL_SIZE + 0.5 + EPSILON));

    const int max_y = static_cast<int>(
        std::ceil((y + reach_y) / CELL_SIZE - 0.5 - EPSILON));

    for (int cx = min_x; cx <= max_x; ++cx)
    {
        for (int cy = min_y; cy <= max_y; ++cy)
        {
            if (cx < 0 || cx >= map_width ||
                cy < 0 || cy >= map_height)
            {
                return true;
            }

            if (map[cx][cy] != 0)
                return true;
        }
    }

    return false;
}

// Dynamic collision with previously planned robots.
//
// Path waypoint format: [x_cm, y_cm, theta_rad, time, tag]
// Two axis-aligned square footprints overlap when the centre separation is
// smaller than ROBOT_SEPARATION_X *and* ROBOT_SEPARATION_Y (the robot size
// plus DYNAMIC_SAFETY_MARGIN).
bool MotionPlanner::dynamic_conflict(
    double x,
    double y,
    double time) const
{
    for (std::size_t r = 0; r < paths.size(); ++r)
    {
        if (static_cast<int>(r) == robot_index)
            continue;

        const auto &other_path = paths[r];

        if (other_path.empty())
            continue;

        double other_x = 0.0;
        double other_y = 0.0;

        position_at(other_path, time, other_x, other_y);

        if (std::abs(x - other_x) < ROBOT_SEPARATION_X - EPSILON &&
            std::abs(y - other_y) < ROBOT_SEPARATION_Y - EPSILON)
        {
            return true;
        }
    }

    return false;
}

bool MotionPlanner::final_pose_conflicts(
    double x,
    double y,
    double arrival_time) const
{
    double last_time = arrival_time;

    for (std::size_t r = 0; r < paths.size(); ++r)
    {
        if (static_cast<int>(r) == robot_index || paths[r].empty())
            continue;

        last_time = std::max(last_time, paths[r].back()[3]);
    }

    for (double t = arrival_time; t < last_time; t += FINAL_CHECK_STEP_S)
    {
        if (dynamic_conflict(x, y, t))
            return true;
    }

    return dynamic_conflict(x, y, last_time);
}

bool MotionPlanner::is_in_collision(
    double x,
    double y,
    double time,
    bool check_dynamic) const
{
    if (static_collision(x, y))
        return true;

    if (!check_dynamic)
        return false;

    return dynamic_conflict(x, y, time);
}

// ------------------------------------------------------------
// A* path planning
// ------------------------------------------------------------

int MotionPlanner::plan()
{
    path.clear();

    if (!valid_pose(start) || !valid_pose(goal))
    {
        std::cerr << "Invalid start or goal pose.\n";
        return -1;
    }

    if (map.empty() || map[0].empty())
    {
        std::cerr << "Map is empty.\n";
        return -1;
    }

    const int map_width = static_cast<int>(map.size());
    const int map_height = static_cast<int>(map[0].size());

    // Validate map dimensions.
    for (const auto &column : map)
    {
        if (static_cast<int>(column.size()) != map_height)
        {
            std::cerr << "Map is not rectangular.\n";
            return -1;
        }
    }

    // --------------------------------------------------------
    // Robot stopping position.
    //
    // Marker goals (stop_short): the goal pose is
    // [marker_x, marker_y, robot_final_heading] and the robot stops one
    // half-length in front of the marker (see compute_stop_position).
    // Exact goals: the robot centre goes to the goal point itself.
    // --------------------------------------------------------

    const double goal_theta = normalize_angle(goal[2]);

    double target_x = goal[0];
    double target_y = goal[1];

    if (stop_short)
    {
        compute_stop_position(
            goal[0], goal[1], goal_theta, target_x, target_y);
    }

    // --------------------------------------------------------
    // Start pose: a robot that starts with its edge on the wall can be
    // measured a few millimetres outside the allowed region. Nudge it in.
    // --------------------------------------------------------

    double start_cm_x = start[0];
    double start_cm_y = start[1];

    {
        const double lo_x = ROBOT_HALF_LENGTH;
        const double hi_x = WAREHOUSE_SIZE_X - ROBOT_HALF_LENGTH;
        const double lo_y = ROBOT_HALF_WIDTH;
        const double hi_y = WAREHOUSE_SIZE_Y - ROBOT_HALF_WIDTH;

        const double nx = std::min(std::max(start_cm_x, lo_x), hi_x);
        const double ny = std::min(std::max(start_cm_y, lo_y), hi_y);

        if (std::abs(nx - start_cm_x) <= START_BOUNDARY_TOLERANCE &&
            std::abs(ny - start_cm_y) <= START_BOUNDARY_TOLERANCE &&
            (nx != start_cm_x || ny != start_cm_y))
        {
            std::cout << "Robot " << robot_index
                      << ": start moved "
                      << distance_between(start_cm_x, start_cm_y, nx, ny)
                      << " cm inside the warehouse boundary.\n";

            start_cm_x = nx;
            start_cm_y = ny;
        }
    }

    // Check exact start and target positions.
    if (static_collision(start_cm_x, start_cm_y))
    {
        std::cerr << "Robot starting position is in collision.\n";
        return -1;
    }

    if (static_collision(target_x, target_y))
    {
        std::cerr << "Robot stopping position is in collision.\n";
        return -1;
    }

    // Grid cells: the nearest cell whose centre is a valid robot position.
    auto collides = [this](double x, double y)
    {
        return static_collision(x, y);
    };

    int start_x = 0;
    int start_y = 0;
    int goal_x = 0;
    int goal_y = 0;

    if (!nearest_free_cell(start_cm_x, start_cm_y, collides, start_x, start_y))
    {
        std::cerr << "Start grid cell is in collision.\n";
        return -1;
    }

    if (!nearest_free_cell(target_x, target_y, collides, goal_x, goal_y))
    {
        std::cerr << "Goal grid cell is in collision.\n";
        return -1;
    }

    if (start_x < 0 || start_x >= map_width ||
        start_y < 0 || start_y >= map_height ||
        goal_x < 0 || goal_x >= map_width ||
        goal_y < 0 || goal_y >= map_height)
    {
        std::cerr << "Start or goal is outside the map.\n";
        return -1;
    }

    // --------------------------------------------------------
    // A* initialization
    // --------------------------------------------------------

    const int total_cells = map_width * map_height;

    const double INF =
        std::numeric_limits<double>::infinity();

    std::vector<double> g_score(total_cells, INF);

    std::vector<int> parent(total_cells, -1);

    std::vector<bool> closed(total_cells, false);

    auto index = [map_height](int x, int y)
    {
        return x * map_height + y;
    };

    const int start_index = index(start_x, start_y);
    const int goal_index = index(goal_x, goal_y);

    // Time model: identical to the one used for the waypoint timestamps
    // below, including the first step from the exact start to its cell.
    const double start_offset_time =
        distance_between(
            start_cm_x, start_cm_y,
            start_x * CELL_SIZE, start_y * CELL_SIZE) *
        SECONDS_PER_CM;

    auto node_time = [start_offset_time](double g)
    {
        return start_offset_time + g * CELL_SIZE * SECONDS_PER_CM;
    };

    std::priority_queue<
        SearchNode,
        std::vector<SearchNode>,
        CompareNodes>
        open_set;

    g_score[start_index] = 0.0;

    open_set.push(
        {start_x,
         start_y,
         0.0,
         H_VALUE_WEIGHT * heuristic(
                              start_x,
                              start_y,
                              goal_x,
                              goal_y)});

    bool found = false;
    bool timed_out = false;

    const auto search_began = std::chrono::steady_clock::now();
    unsigned long expansions = 0;

    // --------------------------------------------------------
    // A* search
    // --------------------------------------------------------

    while (!open_set.empty())
    {
        if ((++expansions & 0x1FF) == 0)
        {
            const double elapsed =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - search_began)
                    .count();

            if (elapsed > MAX_SEARCH_TIME)
            {
                timed_out = true;
                break;
            }
        }

        const SearchNode current = open_set.top();
        open_set.pop();

        const int current_index =
            index(current.x, current.y);

        if (closed[current_index])
            continue;

        closed[current_index] = true;

        if (current_index == goal_index)
        {
            // Arrival time at the exact stopping position, then make sure
            // nobody drives through it after we have parked there.
            const double arrival =
                node_time(current.g) +
                distance_between(
                    goal_x * CELL_SIZE, goal_y * CELL_SIZE,
                    target_x, target_y) *
                    SECONDS_PER_CM;

            if (!final_pose_conflicts(target_x, target_y, arrival))
            {
                found = true;
                break;
            }

            continue;
        }

        for (const auto &direction : DIRECTIONS)
        {
            const int dx = direction[0];
            const int dy = direction[1];

            const int next_x = current.x + dx;
            const int next_y = current.y + dy;

            if (next_x < 0 || next_x >= map_width ||
                next_y < 0 || next_y >= map_height)
            {
                continue;
            }

            const int next_index =
                index(next_x, next_y);

            if (closed[next_index])
                continue;

            const bool diagonal = (dx != 0 && dy != 0);

            // Prevent diagonal corner cutting.
            //
            // A robot cannot pass diagonally between two
            // blocked neighbouring cells.
            if (diagonal)
            {
                if (static_collision(
                        current.x * CELL_SIZE,
                        (current.y + dy) * CELL_SIZE))
                {
                    continue;
                }

                if (static_collision(
                        (current.x + dx) * CELL_SIZE,
                        current.y * CELL_SIZE))
                {
                    continue;
                }
            }

            const double movement_cost =
                diagonal ? DIAGONAL_COST : STRAIGHT_COST;

            const double tentative_g =
                current.g + movement_cost;

            if (is_in_collision(
                    next_x * CELL_SIZE,
                    next_y * CELL_SIZE,
                    node_time(tentative_g),
                    true))
            {
                continue;
            }

            if (tentative_g + EPSILON <
                g_score[next_index])
            {
                g_score[next_index] = tentative_g;
                parent[next_index] = current_index;

                const double h = heuristic(
                    next_x,
                    next_y,
                    goal_x,
                    goal_y);

                const double f =
                    G_VALUE_WEIGHT * tentative_g +
                    H_VALUE_WEIGHT * h;

                open_set.push(
                    {next_x,
                     next_y,
                     tentative_g,
                     f});
            }
        }
    }

    if (!found)
    {
        if (timed_out)
        {
            std::cerr << "A* search for robot " << robot_index
                      << " stopped after " << MAX_SEARCH_TIME
                      << " s.\n";
        }
        else
        {
            std::cerr << "No collision-free path found for robot "
                      << robot_index << ".\n";
        }

        return -1;
    }

    // --------------------------------------------------------
    // Reconstruct path
    // --------------------------------------------------------

    std::vector<std::pair<int, int>> grid_path;

    int current = goal_index;

    while (current != -1)
    {
        const int x = current / map_height;
        const int y = current % map_height;

        grid_path.push_back({x, y});

        if (current == start_index)
            break;

        current = parent[current];
    }

    if (grid_path.empty() ||
        grid_path.back().first != start_x ||
        grid_path.back().second != start_y)
    {
        std::cerr << "Path reconstruction failed.\n";
        return -1;
    }

    std::reverse(grid_path.begin(), grid_path.end());

    // --------------------------------------------------------
    // Convert the grid path to continuous waypoints.
    // Keep turns and endpoints, but remove intermediate cells that lie
    // on the same straight segment. Collision checking has already been
    // performed for every grid cell during A*; retaining every cell here
    // only makes the controller stop/re-check unnecessarily often.
    // Waypoint format: [x_cm, y_cm, theta_rad, time, tag]
    // --------------------------------------------------------

    std::vector<std::pair<double, double>> positions;

    positions.push_back({start_cm_x, start_cm_y});

    // Start cell == goal cell: go straight from the exact start to the
    // exact target (a parked robot ends up with a single waypoint).
    if (grid_path.size() > 1)
    {
        for (const auto &cell : grid_path)
        {
            const double x = cell.first * CELL_SIZE;
            const double y = cell.second * CELL_SIZE;

            const auto &previous = positions.back();

            if (distance_between(
                    previous.first,
                    previous.second,
                    x,
                    y) > EPSILON)
            {
                positions.push_back({x, y});
            }
        }
    }

    // Replace the rounded grid endpoint with the exact
    // calculated robot stopping position.
    if (distance_between(
            positions.back().first,
            positions.back().second,
            target_x,
            target_y) > EPSILON)
    {
        positions.push_back({target_x, target_y});
    }

    // Compress consecutive collinear points. Only points strictly between
    // the endpoints of a straight run are removed; corners are preserved.
    // This does not change the geometric route or its obstacle validation.
    if (positions.size() > 2)
    {
        std::vector<std::pair<double, double>> compressed;
        compressed.reserve(positions.size());
        compressed.push_back(positions.front());

        for (std::size_t i = 1; i + 1 < positions.size(); ++i)
        {
            const auto &a = compressed.back();
            const auto &b = positions[i];
            const auto &c = positions[i + 1];

            const double abx = b.first - a.first;
            const double aby = b.second - a.second;
            const double bcx = c.first - b.first;
            const double bcy = c.second - b.second;
            const double cross = abx * bcy - aby * bcx;
            const double dot = abx * bcx + aby * bcy;

            // Keep a point if direction changes or the segments reverse.
            if (std::abs(cross) > EPSILON || dot <= 0.0)
                compressed.push_back(b);
        }

        compressed.push_back(positions.back());
        positions.swap(compressed);
    }

    // --------------------------------------------------------
    // Generate headings and timestamps.
    // --------------------------------------------------------

    double elapsed_time = 0.0;

    for (std::size_t i = 0; i < positions.size(); ++i)
    {
        double heading = goal_theta;

        if (i + 1 < positions.size())
        {
            const double dx =
                positions[i + 1].first - positions[i].first;

            const double dy =
                positions[i + 1].second - positions[i].second;

            if (std::hypot(dx, dy) > EPSILON)
                heading = normalize_angle(std::atan2(dy, dx));
        }

        if (i > 0)
        {
            const double distance = distance_between(
                positions[i - 1].first,
                positions[i - 1].second,
                positions[i].first,
                positions[i].second);

            elapsed_time += distance * SECONDS_PER_CM;
        }

        const double tag =
            (i == positions.size() - 1) ? 2.0 : 0.0;

        path.push_back(
            {positions[i].first,
             positions[i].second,
             heading,
             elapsed_time,
             tag});
    }

    // Ensure the final heading is exactly the requested
    // goal orientation.
    path.back()[2] = goal_theta;
    path.back()[4] = 2.0;

    std::cout << "Robot " << robot_index
              << ": A* generated "
              << path.size()
              << " waypoints successfully.\n";

    return 0;
}

// ------------------------------------------------------------
// Get path
// ------------------------------------------------------------

std::vector<std::vector<double>>
MotionPlanner::get_path() const
{
    return path;
}

// ------------------------------------------------------------
// Print path
// ------------------------------------------------------------

void MotionPlanner::print_path() const
{
    std::cout << "\nRobot " << robot_index
              << " path:\n";

    for (const auto &waypoint : path)
    {
        if (waypoint.size() < 5)
            continue;

        std::cout
            << "X: " << waypoint[0]
            << " cm, Y: " << waypoint[1]
            << " cm, Theta: " << waypoint[2]
            << ", Time: " << waypoint[3]
            << ", Tag: " << waypoint[4]
            << '\n';
    }
}