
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
    const double minimum_distance =
        2.0 * ROBOT_FOOTPRINT_RADIUS * CELL_SIZE_MM;

    const double time_tolerance = 5.0;

    for (size_t i = 0; i < paths.size(); i++) {
        for (size_t j = i + 1; j < paths.size(); j++) {

            for (const auto& point_a : paths[i]) {
                for (const auto& point_b : paths[j]) {

                    if (point_a.size() < 5 || point_b.size() < 5) {
                        continue;
                    }

                    double time_a = point_a[3];
                    double time_b = point_b[3];

                    if (
                        std::fabs(time_a - time_b) >
                        time_tolerance
                    ) {
                        continue;
                    }

                    double dx = point_a[0] - point_b[0];
                    double dy = point_a[1] - point_b[1];

                    double distance = std::sqrt(
                        dx * dx + dy * dy
                    );

                    if (distance < minimum_distance) {
                        std::cerr
                            << "WARNING: Possible collision between robot "
                            << i << " and robot " << j
                            << std::endl;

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

        double map_length = 1840;
        double map_width = 1500;

        std::vector<std::vector<double>> robot_poses = {
            {100, 100, 0},
            {100, 500, 0},
            {100, 900, 0}
        };

        std::vector<std::vector<double>> goal_poses = {
            {1500, 100, 0},
            {1500, 500, 0},
            {1500, 900, 0}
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

        // Validate map dimensions
        if (map_size.size() != 2) {
            throw std::invalid_argument(
                "map_size must contain [length, width]"
            );
        }

        double map_length_mm = map_size[0];
        double map_width_mm = map_size[1];

        // Validate number of robot poses
        if (
            static_cast<int>(robot_poses.size()) !=
            planner_robot_count
        ) {
            throw std::invalid_argument(
                "Number of robot poses must match Planner_Init()"
            );
        }

        // Every robot must have one goal.
        if (goal_poses.size() != robot_poses.size()) {
            throw std::invalid_argument(
                "Each robot must have exactly one goal pose"
            );
        }

        if (goal_poses.empty()) {
            throw std::invalid_argument(
                "At least one goal pose is required"
            );
        }

        // Validate individual poses
        for (size_t i = 0; i < robot_poses.size(); i++) {

            validate_pose(
                robot_poses[i],
                "Robot pose " + std::to_string(i)
            );

            validate_pose(
                goal_poses[i],
                "Goal pose " + std::to_string(i)
            );
        }

        // Create empty map
        auto map = generate_map(
            map_length_mm,
            map_width_mm
        );

        // Set planner inputs
        planner->set_map(map);

        planner->set_robot_poses(
            robot_poses
        );

        planner->set_goal_poses(
            goal_poses
        );

        std::cout << "\nGenerating robot paths...\n";

        // Run path planning
        int result = planner->plan();

        if (result != 0) {
            std::cerr
                << "Path planning failed."
                << std::endl;

            return -1;
        }

        // Retrieve paths
        auto paths = planner->get_paths();

        // Display paths
        print_paths(paths);

        // Check possible collisions
        if (!verify_paths(paths)) {
            std::cerr
                << "Warning: possible collision detected between robots."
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


// --------------------------------------------------
// Python bindings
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

    m.def(
        "Planner_GeneratePaths",
        &Planner_GeneratePaths,
        py::arg("map_size"),
        py::arg("robot_poses"),
        py::arg("goal_poses"),
        "Generate paths from robot poses to goal poses"
    );

    m.def(
        "run_planner_test",
        &run_planner_test,
        "Run a three-robot planner test"
    );
}
