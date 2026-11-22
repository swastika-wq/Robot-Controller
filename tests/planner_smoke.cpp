#include "planner.hh"

#include <iostream>
#include <vector>

int main()
{
    // Units passed into Planner are millimetres; the planner discretizes at 10 mm/cell.
    const std::vector<std::vector<int>> map(200, std::vector<int>(150, 0));

    Planner planner(1);
    planner.set_map(map);
    planner.set_robot_poses({{500, 500, 0}});
    planner.set_pallet_and_goal_poses({{1000, 1000, 0, 1500, 1000, 0}});

    const int result = planner.plan();
    const auto paths = planner.get_paths();

    if (result != 0 || paths.size() != 1 || paths.front().empty()) {
        std::cerr << "Planner smoke test failed: no usable path was generated.\n";
        return 1;
    }

    std::cout << "Planner smoke test passed; waypoints=" << paths.front().size() << '\n';
    return 0;
}
