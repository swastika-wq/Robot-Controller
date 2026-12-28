#ifndef WAREHOUSE_MAP_HH
#define WAREHOUSE_MAP_HH

#include <algorithm>
#include <cmath>
#include <vector>
#include "constants.hh"

// Creates the warehouse occupancy grid.
// map[x][y]: 0 = free, 1 = obstacle.
//
// The grid has GRID_SIZE_X x GRID_SIZE_Y cells (91 x 85 for a 90 x 84 cm
// warehouse). Cell (i, j) is centred on (i, j) cm, so it covers the whole
// range X = 0..90 and Y = 0..84. This is the same grid that
// Planner_GetDefaultMap() hands to Python and that
// Planner_GeneratePaths() expects.

namespace warehouse_map_detail
{
    // Marks every cell that the square obstacle (centre cx, cy, side `size`)
    // overlaps.
    inline void mark_obstacle(
        std::vector<std::vector<int>> &map,
        double cx,
        double cy,
        double size)
    {
        const double half = size / 2.0;
        const double eps = 1e-9;

        const int x0 = static_cast<int>(
            std::floor((cx - half) / CELL_SIZE + 0.5 + eps));
        const int x1 = static_cast<int>(
            std::ceil((cx + half) / CELL_SIZE - 0.5 - eps));
        const int y0 = static_cast<int>(
            std::floor((cy - half) / CELL_SIZE + 0.5 + eps));
        const int y1 = static_cast<int>(
            std::ceil((cy + half) / CELL_SIZE - 0.5 - eps));

        for (int x = std::max(x0, 0); x <= std::min(x1, GRID_SIZE_X - 1); ++x)
        {
            for (int y = std::max(y0, 0); y <= std::min(y1, GRID_SIZE_Y - 1); ++y)
            {
                map[x][y] = 1;
            }
        }
    }
}

inline std::vector<std::vector<int>> create_warehouse_map()
{
    // Initially, every cell is free.
    std::vector<std::vector<int>> map(
        GRID_SIZE_X,
        std::vector<int>(GRID_SIZE_Y, 0));

    warehouse_map_detail::mark_obstacle(
        map, OBSTACLE_1_X, OBSTACLE_1_Y, OBSTACLE_SIZE);

    warehouse_map_detail::mark_obstacle(
        map, OBSTACLE_2_X, OBSTACLE_2_Y, OBSTACLE_SIZE);

    return map;
}

#endif