#ifndef NODE_HH
#define NODE_HH

// NOTE: G_VALUE_WEIGHT, H_VALUE_WEIGHT and USE_HEURISTIC are constexpr
// constants in constants.hh. Do not #define them here or anywhere else (a
// macro of the same name silently replaces the constant, and a different
// default here would change USE_HEURISTIC behind your back).
//
// This Node class is a stand-alone A* node. The current MotionPlanner uses
// its own lightweight SearchNode, so nothing includes this header at the
// moment; it is kept consistent so it can be used again.

#include <cmath>
#include <cstddef>
#include <functional>

#include "constants.hh"

class Node
{
public:
    int x;
    int y;
    double theta;
    double time;
    double g_value;
    double h_value;
    Node *parent;

    Node(int x, int y, double theta, double time, double g_value, double h_value, Node *parent);
    ~Node();
};

/**
 * @brief Sorts the nodes by f-value for use in the priority queue
 *
 * NOTE The weights are G_VALUE_WEIGHT / H_VALUE_WEIGHT (constants.hh); change
 * them there if you want weighted A*.
 */
struct OpenListNodeComparator
{
    bool operator()(const Node *n1, const Node *n2) const
    {
        return G_VALUE_WEIGHT * n1->g_value + H_VALUE_WEIGHT * n1->h_value >
               G_VALUE_WEIGHT * n2->g_value + H_VALUE_WEIGHT * n2->h_value;
    }
};

namespace node_detail
{
    // theta and time are doubles: compare/hash them at 1 ms / 1 mrad
    // resolution so equal nodes always hash equally.
    inline long long quantize(double value)
    {
        return std::llround(value * 1000.0);
    }
}

/**
 * @brief Equality predicate for nodes in an unordered_set (the "closed list")
 *
 */
struct ClosedListNodeComparator
{
    bool operator()(const Node *n1, const Node *n2) const
    {
        // true if both nodes have the same x, y, theta, and time
        return n1->x == n2->x &&
               n1->y == n2->y &&
               node_detail::quantize(n1->theta) == node_detail::quantize(n2->theta) &&
               node_detail::quantize(n1->time) == node_detail::quantize(n2->time);
    }
};

/**
 * @brief Used to store all of the nodes in the closed list set and allow for O(1) lookup
 *
 */
struct NodeHasher
{
    size_t operator()(const Node *n) const
    {
        // Combine the same quantised fields that the equality uses.
        size_t seed = std::hash<int>{}(n->x);

        auto combine = [&seed](size_t value)
        {
            seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        };

        combine(std::hash<int>{}(n->y));
        combine(std::hash<long long>{}(node_detail::quantize(n->theta)));
        combine(std::hash<long long>{}(node_detail::quantize(n->time)));

        return seed;
    }
};

#endif /* NODE_HH */