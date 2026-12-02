
#include "node.hh"

Node::Node(
    int x,
    int y,
    double theta,
    double time,
    double g_value,
    double h_value,
    Node *parent
)
    : x(x),
      y(y),
      theta(theta),
      time(time),
      g_value(g_value),
      h_value(h_value),
      parent(parent)
{
}

Node::~Node() = default;
