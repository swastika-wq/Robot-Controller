#include <iostream>
#include <vector>
#include <memory>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <string>

#include "planner.hh"
#include "motion_planner.hh"
#include "constants.hh"
#include "warehouse_map.hh"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// Bump this when the Python-visible API changes. robotcontrol.py refuses to
// run against an older compiled module.
constexpr int PLANNER_API_VERSION = 2;

// One grid cell in millimetres (derived from constants.hh).
constexpr double CELL_SIZE_MM = CELL_SIZE * 10.0;

static std::unique_ptr<Planner> planner;
static int planner_robot_count = 0;

using Paths = std::vector<std::vector<std::vector<double>>>;

// --------------------------------------------------
// Validate a robot or goal pose
// Format: [x_mm, y_mm, theta_rad]
// --------------------------------------------------
void validate_pose(
    const std::vector<double> &pose,
    const std::string &name)
{
    if (pose.size() != 3)
    {
        throw std::invalid_argument(
            name + " must contain exactly 3 values: [x, y, theta]");
    }

    for (double value : pose)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                name + " contains an invalid number");
        }
    }
}

// --------------------------------------------------
// Number of grid cells needed for a map side.
//
// Cells are centred on integer cell coordinates, so a side of N cells
// needs N + 1 cells (90 cm -> 91 cells covering 0 .. 90 cm).
// --------------------------------------------------
static int grid_cells_for(double size_mm)
{
    return static_cast<int>(std::lround(size_mm / CELL_SIZE_MM)) + 1;
}

// Checks that a map side (mm) is positive, finite and a multiple of one cell.
static void validate_map_side(double size_mm, const std::string &axis)
{
    if (!std::isfinite(size_mm) || size_mm <= 0)
    {
        throw std::invalid_argument(
            "Map dimensions must be positive and finite.");
    }

    if (std::fmod(size_mm, CELL_SIZE_MM) != 0)
    {
        throw std::invalid_argument(
            "Map " + axis + " size must be a multiple of " +
            std::to_string(static_cast<int>(CELL_SIZE_MM)) + " mm.");
    }
}

// --------------------------------------------------
// Generate an empty map
// 0 = free, 1 = obstacle
// map_x_mm is the X size (left -> right), map_y_mm the Y size (top -> bottom)
// --------------------------------------------------
std::vector<std::vector<int>> generate_map(
    double map_x_mm,
    double map_y_mm)
{
    validate_map_side(map_x_mm, "X");
    validate_map_side(map_y_mm, "Y");

    return std::vector<std::vector<int>>(
        grid_cells_for(map_x_mm),
        std::vector<int>(grid_cells_for(map_y_mm), 0));
}

// --------------------------------------------------
// Validate occupancy grid
//
// Grid convention:
// occupancy_grid[x][y]
//
// Expected dimensions (see grid_cells_for):
// X size / 10 + 1 columns
// Y size / 10 + 1 rows per column
//
// 0 = free space
// 1 = obstacle
// --------------------------------------------------
void validate_occupancy_grid(
    const std::vector<std::vector<int>> &occupancy_grid,
    int expected_x,
    int expected_y)
{
    if (static_cast<int>(occupancy_grid.size()) != expected_x)
    {
        throw std::invalid_argument(
            "Occupancy grid X dimension is " +
            std::to_string(occupancy_grid.size()) +
            " but map_size needs " + std::to_string(expected_x) +
            " (size / 10 + 1).");
    }

    for (int x = 0; x < expected_x; ++x)
    {
        if (static_cast<int>(occupancy_grid[x].size()) != expected_y)
        {
            throw std::invalid_argument(
                "Occupancy grid Y dimension is " +
                std::to_string(occupancy_grid[x].size()) +
                " but map_size needs " + std::to_string(expected_y) +
                " (size / 10 + 1), at X index " +
                std::to_string(x) + ".");
        }

        for (int y = 0; y < expected_y; ++y)
        {
            if (occupancy_grid[x][y] != 0 &&
                occupancy_grid[x][y] != 1)
            {
                throw std::invalid_argument(
                    "Occupancy grid values must be either 0 or 1.");
            }
        }
    }
}

// --------------------------------------------------
// Position of a path (mm) at a given time. Before the first waypoint the
// robot is at its start, after the last one it stays at its destination.
// Same rule the planner uses.
// --------------------------------------------------
static void path_position_at(
    const std::vector<std::vector<double>> &path,
    double time,
    double &x,
    double &y)
{
    x = path.front()[0];
    y = path.front()[1];

    if (time <= path.front()[3])
    {
        return;
    }

    if (time >= path.back()[3])
    {
        x = path.back()[0];
        y = path.back()[1];
        return;
    }

    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const auto &a = path[i];
        const auto &b = path[i + 1];

        if (time >= a[3] && time <= b[3])
        {
            const double duration = b[3] - a[3];
            const double ratio =
                duration > 1e-9 ? (time - a[3]) / duration : 1.0;

            x = a[0] + ratio * (b[0] - a[0]);
            y = a[1] + ratio * (b[1] - a[1]);
            return;
        }
    }
}

// --------------------------------------------------
// Verify paths of multiple robots
//
// Paths are in MILLIMETRES (as returned by Planner::get_paths()), so the
// robot size is converted from cm. The rule is the one the planner uses:
// two axis-aligned robot squares overlap when their centres are closer than
// the robot size along BOTH axes. Robots are compared at the same moments in
// time (linear interpolation between waypoints), every 0.1 s.
// --------------------------------------------------
bool verify_paths(const Paths &paths)
{
    const double min_dx_mm = ROBOT_LENGTH * 10.0;
    const double min_dy_mm = ROBOT_WIDTH * 10.0;

    // Numerical slack: 0.1 mm.
    const double slack_mm = 0.1;
    const double time_step = 0.1;

    double end_time = 0.0;

    for (const auto &path : paths)
    {
        if (!path.empty() && path.back().size() >= 5)
        {
            end_time = std::max(end_time, path.back()[3]);
        }
    }

    for (double t = 0.0; t <= end_time + time_step; t += time_step)
    {
        for (size_t i = 0; i < paths.size(); ++i)
        {
            if (paths[i].empty())
            {
                continue;
            }

            double xi = 0.0, yi = 0.0;
            path_position_at(paths[i], t, xi, yi);

            for (size_t j = i + 1; j < paths.size(); ++j)
            {
                if (paths[j].empty())
                {
                    continue;
                }

                double xj = 0.0, yj = 0.0;
                path_position_at(paths[j], t, xj, yj);

                if (std::fabs(xi - xj) < min_dx_mm - slack_mm &&
                    std::fabs(yi - yj) < min_dy_mm - slack_mm)
                {
                    std::cerr
                        << "WARNING: robots " << i << " and " << j
                        << " overlap at t = " << t << " s (centres "
                        << std::fabs(xi - xj) << " mm / "
                        << std::fabs(yi - yj) << " mm apart)."
                        << std::endl;
                    return false;
                }
            }
        }
    }

    return true;
}

// --------------------------------------------------
// Print generated paths
// Coordinates returned by Planner are in mm.
// --------------------------------------------------
void print_paths(const Paths &paths)
{
    for (size_t i = 0; i < paths.size(); ++i)
    {
        std::cout << "\nRobot " << i << " path:\n";

        for (const auto &point : paths[i])
        {
            if (point.size() < 5)
            {
                continue;
            }

            std::cout
                << "x: " << point[0]
                << " mm, y: " << point[1]
                << " mm, theta: " << point[2]
                << " rad, time: " << point[3]
                << ", tag: " << point[4]
                << std::endl;
        }
    }
}

// --------------------------------------------------
// Test planner with the three robots from constants.hh
//
// Every robot drives straight to the right: same Y as its start, exact goal
// point (no marker offset). Uses the default map, so the obstacles are
// included.
// --------------------------------------------------
int run_planner_test()
{
    std::cout << "\nRunning planner test...\n";

    try
    {
        const double starts_cm[NUM_ROBOTS][2] = {
            {ROBOT_10_X, ROBOT_10_Y},
            {ROBOT_11_X, ROBOT_11_Y},
            {ROBOT_12_X, ROBOT_12_Y}};

        // Goals 74 cm to the right of the start line (beyond the obstacle at
        // x = 60 cm, so the planner has to route around it).
        const double goal_x_cm = 74.0;

        std::vector<std::vector<double>> robot_poses_cm;
        std::vector<std::vector<double>> goal_poses_cm;

        for (int i = 0; i < NUM_ROBOTS; ++i)
        {
            robot_poses_cm.push_back(
                {starts_cm[i][0], starts_cm[i][1], 0.0});

            goal_poses_cm.push_back(
                {goal_x_cm, starts_cm[i][1], 0.0});
        }

        Planner test_planner(NUM_ROBOTS);

        // The planner itself works in centimetres.
        test_planner.set_map(create_warehouse_map());
        test_planner.set_robot_poses(robot_poses_cm);
        test_planner.set_goal_poses(goal_poses_cm);
        test_planner.set_stop_short({false, false, false});

        const int result = test_planner.plan();

        if (result != 0)
        {
            std::cerr << "Planner test failed.\n";
            return -1;
        }

        const auto paths = test_planner.get_paths();

        print_paths(paths);

        if (!verify_paths(paths))
        {
            std::cerr
                << "Warning: possible robot path collision detected."
                << std::endl;
            return -1;
        }

        std::cout << "\nPlanner test completed.\n";
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr
            << "Planner test error: "
            << e.what()
            << std::endl;
        return -1;
    }
}

// --------------------------------------------------
// Initialize planner
// --------------------------------------------------
void Planner_Init(int num_robots)
{
    if (num_robots <= 0)
    {
        throw std::invalid_argument(
            "Number of robots must be greater than zero.");
    }

    planner.reset();
    planner = std::make_unique<Planner>(num_robots);
    planner_robot_count = num_robots;

    std::cout
        << "Planner initialized for "
        << num_robots
        << " robot(s)."
        << std::endl;
}

// --------------------------------------------------
// Default warehouse map (static obstacles from constants.hh)
// Returned as grid[x][y], 0 = free, 1 = obstacle.
// --------------------------------------------------
std::vector<std::vector<int>> Planner_GetDefaultMap()
{
    return create_warehouse_map();
}

// --------------------------------------------------
// Robot stopping position for a goal marker (mm, rad) -> [x_mm, y_mm].
// Same function the planner uses.
// --------------------------------------------------
std::vector<double> Planner_StopPosition(
    double goal_x_mm,
    double goal_y_mm,
    double goal_theta)
{
    double stop_x_cm = 0.0;
    double stop_y_cm = 0.0;

    compute_stop_position(
        goal_x_mm / 10.0,
        goal_y_mm / 10.0,
        goal_theta,
        stop_x_cm,
        stop_y_cm);

    return {stop_x_cm * 10.0, stop_y_cm * 10.0};
}

// --------------------------------------------------
// Generate paths using a supplied occupancy grid
//
// Inputs:
// map_size = [X_mm, Y_mm]
//
// occupancy_grid[x][y]:
//     0 = free
//     1 = obstacle
//     (X_mm / 10 + 1) x (Y_mm / 10 + 1) cells, see Planner_GetDefaultMap()
//
// robot_poses = [[x_mm, y_mm, theta_rad], ...]
// goal_poses  = [[x_mm, y_mm, theta_rad], ...]
// stop_short  = optional list with one bool per robot (default: all true)
//     true  : goal pose is a MARKER, the robot stops one half-length short
//     false : goal pose is the exact point the robot centre must reach
//
// All positions are in mm.
// Angles are in radians.
// Robots are planned in list order; a robot avoids all robots before it,
// so put parked robots first.
// --------------------------------------------------
int Planner_GeneratePaths(
    std::vector<double> map_size,
    std::vector<std::vector<int>> occupancy_grid,
    std::vector<std::vector<double>> robot_poses,
    std::vector<std::vector<double>> goal_poses,
    std::vector<bool> stop_short)
{
    if (!planner)
    {
        throw std::runtime_error(
            "Planner is not initialized. Call Planner_Init() first.");
    }

    try
    {
        // 1. Validate map dimensions.
        if (map_size.size() != 2)
        {
            throw std::invalid_argument(
                "map_size must contain [X_mm, Y_mm].");
        }

        const double size_x_mm = map_size[0];
        const double size_y_mm = map_size[1];

        validate_map_side(size_x_mm, "X");
        validate_map_side(size_y_mm, "Y");

        if (std::fabs(size_x_mm - WAREHOUSE_SIZE_X * 10.0) > 1e-6 ||
            std::fabs(size_y_mm - WAREHOUSE_SIZE_Y * 10.0) > 1e-6)
        {
            throw std::invalid_argument(
                "map_size does not match the warehouse compiled into the "
                "planner (" +
                std::to_string(WAREHOUSE_SIZE_X * 10.0) +
                " x " + std::to_string(WAREHOUSE_SIZE_Y * 10.0) +
                " mm). Edit constants.hh and rebuild.");
        }

        // 2. Validate the supplied occupancy grid.
        validate_occupancy_grid(
            occupancy_grid,
            grid_cells_for(size_x_mm),
            grid_cells_for(size_y_mm));

        // 3. Validate robot and goal counts.
        if (robot_poses.size() !=
            static_cast<size_t>(planner_robot_count))
        {
            throw std::invalid_argument(
                "Robot pose count does not match Planner_Init().");
        }

        if (goal_poses.size() != robot_poses.size())
        {
            throw std::invalid_argument(
                "Each robot must have exactly one goal pose.");
        }

        if (robot_poses.empty())
        {
            throw std::invalid_argument(
                "At least one robot is required.");
        }

        if (!stop_short.empty() &&
            stop_short.size() != robot_poses.size())
        {
            throw std::invalid_argument(
                "stop_short must be empty or have one flag per robot.");
        }

        // 4. Validate poses and convert mm to cm.
        std::vector<std::vector<double>> robots_cm;
        std::vector<std::vector<double>> goals_cm;

        for (size_t i = 0; i < robot_poses.size(); ++i)
        {
            validate_pose(
                robot_poses[i],
                "Robot pose " + std::to_string(i));

            validate_pose(
                goal_poses[i],
                "Goal pose " + std::to_string(i));

            if (robot_poses[i][0] < 0 ||
                robot_poses[i][0] > size_x_mm ||
                robot_poses[i][1] < 0 ||
                robot_poses[i][1] > size_y_mm)
            {
                throw std::invalid_argument(
                    "Robot " + std::to_string(i) +
                    " is outside the warehouse map.");
            }

            if (goal_poses[i][0] < 0 ||
                goal_poses[i][0] > size_x_mm ||
                goal_poses[i][1] < 0 ||
                goal_poses[i][1] > size_y_mm)
            {
                throw std::invalid_argument(
                    "Goal " + std::to_string(i) +
                    " is outside the warehouse map.");
            }

            robots_cm.push_back({robot_poses[i][0] / 10.0,
                                 robot_poses[i][1] / 10.0,
                                 robot_poses[i][2]});

            goals_cm.push_back({goal_poses[i][0] / 10.0,
                                goal_poses[i][1] / 10.0,
                                goal_poses[i][2]});
        }

        // 5. Set the actual supplied map.
        planner->set_map(occupancy_grid);

        planner->set_robot_poses(robots_cm);
        planner->set_goal_poses(goals_cm);
        planner->set_stop_short(stop_short);

        std::cout << "\n========== PATH PLANNING ==========\n";
        std::cout << "Robots: " << robot_poses.size() << "\n";
        std::cout << "Map (X x Y): "
                  << size_x_mm << " x "
                  << size_y_mm << " mm\n";

        // 6. Run A* planning.
        const int result = planner->plan();

        if (result != 0)
        {
            std::cerr
                << "Path planning failed. Status: "
                << result << std::endl;
            return -1;
        }

        // 7. Retrieve paths.
        const auto paths = planner->get_paths();

        if (paths.size() != robot_poses.size())
        {
            std::cerr
                << "Unexpected number of generated paths."
                << std::endl;
            return -1;
        }

        for (size_t i = 0; i < paths.size(); ++i)
        {
            if (paths[i].empty())
            {
                std::cerr
                    << "Empty path for robot "
                    << i << std::endl;
                return -1;
            }
        }

        // 8. Print and check paths.
        print_paths(paths);

        if (!verify_paths(paths))
        {
            std::cerr
                << "Warning: Possible collision detected."
                << std::endl;
            return -1;
        }

        std::cout
            << "\nPath generation successful."
            << std::endl;

        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr
            << "Planner error: "
            << e.what()
            << std::endl;
        return -1;
    }
}

// --------------------------------------------------
// Backward-compatible 3-argument version.
// Creates an EMPTY map (no obstacles), as the old API did. New code should
// pass Planner_GetDefaultMap() to the 4/5-argument version instead.
// --------------------------------------------------
int Planner_GeneratePaths(
    std::vector<double> map_size,
    std::vector<std::vector<double>> robot_poses,
    std::vector<std::vector<double>> goal_poses)
{
    if (map_size.size() != 2)
    {
        throw std::invalid_argument(
            "map_size must contain [X_mm, Y_mm].");
    }

    auto empty_map = generate_map(
        map_size[0],
        map_size[1]);

    return Planner_GeneratePaths(
        map_size,
        empty_map,
        robot_poses,
        goal_poses,
        std::vector<bool>());
}

// --------------------------------------------------
// Retrieve generated paths
// Coordinates are returned in millimetres.
// --------------------------------------------------
Paths Planner_GetPaths()
{
    if (!planner)
    {
        throw std::runtime_error(
            "Planner is not initialized. Call Planner_Init() first.");
    }

    return planner->get_paths();
}

// --------------------------------------------------
// Python bindings
// --------------------------------------------------
template <size_t N>
static py::tuple int_tuple(const int (&values)[N])
{
    py::tuple result(N);

    for (size_t i = 0; i < N; ++i)
    {
        result[i] = py::int_(values[i]);
    }

    return result;
}

PYBIND11_MODULE(planner, m)
{
    m.doc() = "Multi-robot warehouse motion planning module";

    m.def(
        "Planner_Init",
        &Planner_Init,
        py::arg("num_robots"),
        "Initialize the planner with the number of robots.");

    // Occupancy grid supplied by Python.
    m.def(
        "Planner_GeneratePaths",
        static_cast<int (*)(
            std::vector<double>,
            std::vector<std::vector<int>>,
            std::vector<std::vector<double>>,
            std::vector<std::vector<double>>,
            std::vector<bool>)>(&Planner_GeneratePaths),
        py::arg("map_size"),
        py::arg("occupancy_grid"),
        py::arg("robot_poses"),
        py::arg("goal_poses"),
        py::arg("stop_short") = std::vector<bool>(),
        "Generate paths using a supplied occupancy grid. stop_short: one "
        "bool per robot (default all True); True = goal is a marker and the "
        "robot stops one half-length short, False = exact goal point.");

    // Old API: empty map.
    m.def(
        "Planner_GeneratePaths",
        static_cast<int (*)(
            std::vector<double>,
            std::vector<std::vector<double>>,
            std::vector<std::vector<double>>)>(&Planner_GeneratePaths),
        py::arg("map_size"),
        py::arg("robot_poses"),
        py::arg("goal_poses"),
        "Generate paths using an empty occupancy grid (no obstacles).");

    m.def(
        "Planner_GetDefaultMap",
        &Planner_GetDefaultMap,
        "Warehouse occupancy grid with the static obstacles of constants.hh.");

    m.def(
        "stop_position",
        &Planner_StopPosition,
        py::arg("goal_x_mm"),
        py::arg("goal_y_mm"),
        py::arg("goal_theta"),
        "Where the robot centre stops for a goal marker: [x_mm, y_mm].");

    m.def(
        "run_planner_test",
        &run_planner_test,
        "Run a three-robot planner test.");

    m.def(
        "Planner_GetPaths",
        &Planner_GetPaths,
        "Retrieve generated robot paths in millimetres.");

    // ----- Constants shared with Python (single source: constants.hh) -----
    m.attr("PLANNER_API_VERSION") = PLANNER_API_VERSION;

    m.attr("WAREHOUSE_X_CM") = WAREHOUSE_SIZE_X;
    m.attr("WAREHOUSE_Y_CM") = WAREHOUSE_SIZE_Y;
    m.attr("GRID_SIZE_X") = GRID_SIZE_X;
    m.attr("GRID_SIZE_Y") = GRID_SIZE_Y;
    m.attr("CELL_SIZE_CM") = CELL_SIZE;

    m.attr("ROBOT_LENGTH_CM") = ROBOT_LENGTH;
    m.attr("ROBOT_WIDTH_CM") = ROBOT_WIDTH;
    m.attr("ROBOT_HALF_LENGTH_CM") = ROBOT_HALF_LENGTH;
    m.attr("ROBOT_HALF_WIDTH_CM") = ROBOT_HALF_WIDTH;
    m.attr("ROBOT_SEPARATION_X_CM") = ROBOT_SEPARATION_X;
    m.attr("ROBOT_SEPARATION_Y_CM") = ROBOT_SEPARATION_Y;

    m.attr("OBJECT_SIZE_CM") = OBJECT_LENGTH;
    m.attr("GOAL_MARKER_SIZE_CM") = GOAL_MARKER_SIZE;
    m.attr("SECONDS_PER_CM") = SECONDS_PER_CM;
    m.attr("MAX_SEARCH_TIME_S") = MAX_SEARCH_TIME;

    m.attr("ROBOT_IDS") = int_tuple(ROBOT_IDS);
    m.attr("GOAL_IDS") = int_tuple(GOAL_IDS);
    m.attr("OBJECT_IDS") = int_tuple(OBJECT_IDS);
    m.attr("CORNER_IDS") = py::make_tuple(
        CORNER_ID_TOP_LEFT,
        CORNER_ID_BOTTOM_LEFT,
        CORNER_ID_BOTTOM_RIGHT,
        CORNER_ID_TOP_RIGHT);
}