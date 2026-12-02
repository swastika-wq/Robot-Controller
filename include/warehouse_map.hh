
#ifndef WAREHOUSE_MAP_HH
#define WAREHOUSE_MAP_HH

#include <vector>
#include "constants.hh"

// Creates the warehouse occupancy grid.
// map[x][y]: 0 = free, 1 = obstacle.
//
// The grid includes coordinates from:
// X = 0 to 90
// Y = 0 to 84

inline std::vector<std::vector<int>> create_warehouse_map()
{
    const int width =
        static_cast<int>(WAREHOUSE_WIDTH) + 1;

    const int height =
        static_cast<int>(WAREHOUSE_LENGTH) + 1;

    // Initially, every cell is free.
    std::vector<std::vector<int>> map(
        width,
        std::vector<int>(height, 0)
    );

    // Mark obstacle 1.
    map[
        static_cast<int>(OBSTACLE_1_X)
    ][
        static_cast<int>(OBSTACLE_1_Y)
    ] = 1;

    // Mark obstacle 2.
    map[
        static_cast<int>(OBSTACLE_2_X)
    ][
        static_cast<int>(OBSTACLE_2_Y)
    ] = 1;

    return map;
}

#endif
