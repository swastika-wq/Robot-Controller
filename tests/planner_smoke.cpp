#include "planner.hh"

#include <iostream>
#include <vector>

int main()
{
    // Warehouse: 90 cm x 84 cm, with 1 cm grid cells.
    const std::vector<std::vector<int>> map(
        90, std::vector<int>(84, 0)
    );

    Planner planner(1);

    planner.set_map(map);

    // Coordinates are in centimetres.
    planner.set_robot_poses({
        {20.0, 20.0, 0.0}
    });

    planner.set_goal_poses({
        {70.0, 60.0, 0.0}
    });

    const int result = planner.plan();
    const auto paths = planner.get_paths();

    if (result != 0 || paths.size() != 1 || paths.front().empty()) {
        std::cerr << "Planner smoke test failed: no usable path was generated.\n";
        return 1;
    }

    std::cout << "Planner smoke test passed; waypoints="
              << paths.front().size() << '\n';

    return 0;
}
