
#ifndef NODE_HH
#define NODE_HH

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

    Node(
        int x,
        int y,
        double theta,
        double time,
        double g_value,
        double h_value,
        Node *parent
    );

    ~Node();
};

/**
 * @brief Sorts nodes by their A* f-value.
 */
struct OpenListNodeComparator
{
    bool operator()(const Node *n1, const Node *n2) const
    {
        double f1 =
            G_VALUE_WEIGHT * n1->g_value +
            H_VALUE_WEIGHT * n1->h_value;

        double f2 =
            G_VALUE_WEIGHT * n2->g_value +
            H_VALUE_WEIGHT * n2->h_value;

        return f1 > f2;
    }
};

/**
 * @brief Checks whether two nodes represent the same state.
 * Used as an equality predicate for hash-based containers.
 */
struct ClosedListNodeComparator
{
    bool operator()(const Node *n1, const Node *n2) const
    {
        return
            n1->x == n2->x &&
            n1->y == n2->y &&
            n1->theta == n2->theta &&
            n1->time == n2->time;
    }
};

/**
 * @brief Generates a hash for a Node.
 */
struct NodeHasher
{
    std::size_t operator()(const Node *n) const
    {
        std::size_t seed = 0;

        auto combine = [&seed](std::size_t value)
        {
            seed ^= value + 0x9e3779b9
                    + (seed << 6)
                    + (seed >> 2);
        };

        combine(std::hash<int>{}(n->x));
        combine(std::hash<int>{}(n->y));
        combine(std::hash<double>{}(n->theta));
        combine(std::hash<double>{}(n->time));

        return seed;
    }
};

#endif // NODE_HH
