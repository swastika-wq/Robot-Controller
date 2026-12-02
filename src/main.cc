
#include <iostream>
#include <vector>
#include <memory>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <string>

#include "planner.hh"
#include "constants.hh"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// Map resolution: 10 mm per cell
constexpr int CELL_SIZE_MM = 10;

// Global planner instance
static std::unique_ptr<Planner> planner;
static int planner_robot_count = 0;


// --------------------------------------------------
// Validate a robot or goal pose
// Pose format: [x_mm, y_mm, theta_rad]
// --------------------------------------------------
void validate_pose(
    const std::vector<double>& pose,
    const std::string& name
) {
    if (pose.size() != 3) {
        throw std::invalid_argument(
            name + " must contain exactly 3 values: [x, y, theta]"
        );
    }

    for (double value : pose) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                name + " contains an invalid number"
            );
        }
    }
}


// --------------------------------------------------
// Generate an empty map
// 0 = free space
// 1 = obstacle
//
// Map dimensions are provided in millimeters.
// --------------------------------------------------
std::vector<std::vector<int>> generate_map(
    double map_length_mm,
    double map_width_mm
) {
    if (map_length_mm <= 0 || map_width_mm <= 0) {
        throw std::invalid_argument(
            "Map dimensions must be positive"
        );
    }

    if (
        std::fmod(map_length_mm, CELL_SIZE_MM) != 0 ||
        std::fmod(map_width_mm, CELL_SIZE_MM) != 0
    ) {
        throw std::invalid_argument(
            "Map dimensions must be multiples of 10 mm"
        );
    }

    int map_x = static_cast<int>(
        map_length_mm / CELL_SIZE_MM
    );

    int map_y = static_cast<int>(
        map_width_mm / CELL_SIZE_MM
    );

    // Initially, the entire map is free space.
    std::vector<std::vector<int>> map(
        map_x,
        std::vector<int>(map_y, 0)
    );

    return map;
}


// --------------------------------------------------
// Verify paths of multiple robots
//
// Checks whether two robots come too close to each
// other at approximately the same time.
//
// Path format:
// [x_mm, y_mm, theta_rad, time, tag]
//
// tag:
// 0 = normal movement
// 2 = destination
// --------------------------------------------------

bool verify_paths(
    const std::vector<std::vector<std::vector<double>>>& paths
) {
    // Paths are in centimetres internally.
    const double minimum_distance = ROBOT_WIDTH;
    const double time_tolerance = 5.0;

    for (size_t i = 0; i < paths.size(); ++i) {
        for (size_t j = i + 1; j < paths.size(); ++j) {
            for (const auto& a : paths[i]) {
                for (const auto& b : paths[j]) {
                    if (a.size() < 5 || b.size() < 5) {
                        continue;
                    }

                    if (std::fabs(a[3] - b[3]) > time_tolerance) {
                        continue;
                    }

                    const double dx = a[0] - b[0];
                    const double dy = a[1] - b[1];

                    if (std::hypot(dx, dy) < minimum_distance) {
                        std::cerr
                            << "WARNING: Possible collision between robot "
                            << i << " and robot " << j << std::endl;
                        return false;
                    }
                }
            }
        }
    }

    return true;
}



// --------------------------------------------------
// Print planned paths
// --------------------------------------------------
void print_paths(
    const std::vector<std::vector<std::vector<double>>>& paths
) {
    for (size_t i = 0; i < paths.size(); i++) {

        std::cout << "\nRobot " << i << " path:\n";

        for (const auto& point : paths[i]) {

            if (point.size() < 5) {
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
// Test planner with 3 robots
// --------------------------------------------------
int run_planner_test() {

     std::cout << "\nRunning planner test...\n";

    try {

        double map_length = 840;  // 84 cm
        double map_width = 600;   // 60 cm

        std::vector<std::vector<double>> robot_poses = {
            {100, 100, 0},
            {100, 300, 0},
            {100, 500, 0}
        };

        std::vector<std::vector<double>> goal_poses = {
            {740, 100, 0},
            {740, 300, 0},
            {740, 500, 0}
        };

        Planner test_planner(3);

        auto map = generate_map(
            map_length,
            map_width
        );

        test_planner.set_map(map);
        test_planner.set_robot_poses(robot_poses);
        test_planner.set_goal_poses(goal_poses);

        int result = test_planner.plan();

        if (result != 0) {
            std::cerr << "Planner test failed.\n";
            return -1;
        }

        auto paths = test_planner.get_paths();

        print_paths(paths);

        if (!verify_paths(paths)) {
            std::cerr
                << "Warning: possible robot path collision detected."
                << std::endl;
        }

        std::cout << "\nPlanner test completed.\n";

        return 0;
    }
    catch (const std::exception& e) {

        std::cerr
            << "Planner test error: "
            << e.what()
            << std::endl;

        return -1;
    }
}


// --------------------------------------------------
// Initialize planner
//
// Example:
// Planner_Init(1)  -> one robot
// Planner_Init(3)  -> three robots
// --------------------------------------------------
void Planner_Init(int num_robots) {

    if (num_robots <= 0) {
        throw std::invalid_argument(
            "Number of robots must be greater than zero"
        );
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
// Generate paths
//
// Inputs:
// map_size   = [map_length_mm, map_width_mm]
//
// robot_poses = [
//     [robot1_x, robot1_y, robot1_theta],
//     [robot2_x, robot2_y, robot2_theta]
// ]
//
// goal_poses = [
//     [goal1_x, goal1_y, goal1_theta],
//     [goal2_x, goal2_y, goal2_theta]
// ]
//
// All positions are in mm.
// All angles are in radians.
// --------------------------------------------------

int Planner_GeneratePaths(
    std::vector<double> map_size,
    std::vector<std::vector<double>> robot_poses,
    std::vector<std::vector<double>> goal_poses
) {
    if (!planner) {
        throw std::runtime_error(
            "Planner is not initialized. Call Planner_Init() first."
        );
    }

    try {
        // 1. Validate map dimensions
        if (map_size.size() != 2) {
            throw std::invalid_argument(
                "map_size must contain [length_mm, width_mm]"
            );
        }

        const double length_mm = map_size[0];
        const double width_mm = map_size[1];

        if (!std::isfinite(length_mm) ||
            !std::isfinite(width_mm) ||
            length_mm <= 0 ||
            width_mm <= 0) {
            throw std::invalid_argument(
                "Map dimensions must be positive and finite."
            );
        }

        if (std::fmod(length_mm, CELL_SIZE_MM) != 0 ||
            std::fmod(width_mm, CELL_SIZE_MM) != 0) {
            throw std::invalid_argument(
                "Map dimensions must be multiples of 10 mm."
            );
        }

        // 2. Validate number of robots and goals
        if (robot_poses.size() !=
            static_cast<size_t>(planner_robot_count)) {
            throw std::invalid_argument(
                "Robot pose count does not match Planner_Init()."
            );
        }

        if (goal_poses.size() != robot_poses.size()) {
            throw std::invalid_argument(
                "Each robot must have exactly one goal pose."
            );
        }

        if (robot_poses.empty()) {
            throw std::invalid_argument(
                "At least one robot is required."
            );
        }

        // 3. Convert millimetres to centimetres.
        // The MotionPlanner uses 1 cm grid cells.
        std::vector<std::vector<double>> robots_cm;
        std::vector<std::vector<double>> goals_cm;

        for (size_t i = 0; i < robot_poses.size(); ++i) {

            validate_pose(
                robot_poses[i],
                "Robot pose " + std::to_string(i)
            );

            validate_pose(
                goal_poses[i],
                "Goal pose " + std::to_string(i)
            );

            // Check whether positions are inside the map.
            if (robot_poses[i][0] < 0 ||
                robot_poses[i][0] > length_mm ||
                robot_poses[i][1] < 0 ||
                robot_poses[i][1] > width_mm) {
                throw std::invalid_argument(
                    "Robot " + std::to_string(i) +
                    " is outside the warehouse map."
                );
            }

            if (goal_poses[i][0] < 0 ||
                goal_poses[i][0] > length_mm ||
                goal_poses[i][1] < 0 ||
                goal_poses[i][1] > width_mm) {
                throw std::invalid_argument(
                    "Goal " + std::to_string(i) +
                    " is outside the warehouse map."
                );
            }

            robots_cm.push_back({
                robot_poses[i][0] / 10.0,
                robot_poses[i][1] / 10.0,
                robot_poses[i][2]
            });

            goals_cm.push_back({
                goal_poses[i][0] / 10.0,
                goal_poses[i][1] / 10.0,
                goal_poses[i][2]
            });
        }

        // 4. Generate empty warehouse map.
        // Map dimensions are converted to centimetre cells.
        auto map = generate_map(
            length_mm,
            width_mm
        );

        // 5. Set planner inputs.
        planner->set_map(map);

        planner->set_robot_poses(
            robots_cm
        );

        planner->set_goal_poses(
            goals_cm
        );

        std::cout << "\n========== PATH PLANNING ==========\n";
        std::cout << "Robots: " << robot_poses.size() << "\n";
        std::cout << "Map: " << length_mm
                  << " x " << width_mm << " mm\n";

        // 6. Execute A* path planning.
        const int result = planner->plan();

        if (result != 0) {
            std::cerr
                << "Path planning failed. Status: "
                << result << std::endl;

            return -1;
        }

        // 7. Retrieve generated paths.
        const auto paths = planner->get_paths();

        if (paths.size() != robot_poses.size()) {
            std::cerr
                << "Unexpected number of generated paths."
                << std::endl;

            return -1;
        }

        for (size_t i = 0; i < paths.size(); ++i) {
            if (paths[i].empty()) {
                std::cerr
                    << "Empty path for robot "
                    << i << std::endl;

                return -1;
            }
        }

        // 8. Display paths.
        print_paths(paths);

        // 9. Verify possible collisions.
        if (!verify_paths(paths)) {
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
    catch (const std::exception& e) {
        std::cerr
            << "Planner error: "
            << e.what()
            << std::endl;

        return -1;
    }
}


// ==================================================
// RETRIEVE GENERATED PATHS FOR PYTHON
// Internal path coordinates: centimetres
// Returned path coordinates: millimetres
// ==================================================

std::vector<std::vector<std::vector<double>>> Planner_GetPaths()
{
    if (!planner) {
        throw std::runtime_error(
            "Planner is not initialized. Call Planner_Init() first."
        );
    }

    return planner->get_paths();
}



// --------------------------------------------------
PYBIND11_MODULE(planner, m) {

    m.doc() =
        "Multi-robot warehouse motion planning module";

    m.def(
        "Planner_Init",
        &Planner_Init,
        py::arg("num_robots"),
        "Initialize the planner with the number of robots"
    );

// Three-argument version: no pallet poses supplied
    // ============================================================
// PYTHON BINDINGS: SUPPORT 3 OR 4 ARGUMENTS
// ============================================================

    m.def(
        "Planner_GeneratePaths",
        &Planner_GeneratePaths,
        py::arg("map_size"),
        py::arg("robot_poses"),
        py::arg("goal_poses"),
        "Generate paths from robot poses to assigned goal poses"
    );
    m.def(
        "run_planner_test",
        &run_planner_test,
        "Run a three-robot planner test"
    );

    m.def(
        "Planner_GetPaths",
        &Planner_GetPaths,
        "Retrieve generated robot paths in millimetres"
    );
}

