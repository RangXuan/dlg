#include "../include/single_agent_replanner.hpp"

#include <algorithm>
#include <queue>

namespace {

constexpr std::size_t kInitialWsppNodePoolSize = 20000;

}  // namespace

SingleAgentReplanner::SingleAgentReplanner(
    const Instance *_ins, DistTable *_D, CollisionTable *_ct,
    const int _window, const float _collision_cost,
    const float _collision_cost_order, const int seed)
    : ins(_ins),
      D(_D),
      ct(_ct),
      window(_window),
      collision_cost(_collision_cost),
      collision_cost_order(_collision_cost_order),
      mt(seed),
      node_storage(),
      closed(window, std::vector<WSPPNode *>(ins->G->size(), nullptr)),
      touched_closed(),
      node_index(0)
{
  node_storage.reserve(kInitialWsppNodePoolSize);
  for (std::size_t i = 0; i < kInitialWsppNodePoolSize; ++i) {
    node_storage.emplace_back(std::make_unique<WSPPNode>());
  }
}

SingleAgentReplanner::~SingleAgentReplanner() = default;

void SingleAgentReplanner::resetRandomSeed(const int seed) { mt.seed(seed); }

void SingleAgentReplanner::resetSearch()
{
  for (const auto &[time, vertex] : touched_closed) {
    closed[time][vertex] = nullptr;
  }
  touched_closed.clear();
  node_index = 0;
}

WSPPNode *SingleAgentReplanner::allocateNode(const int agent, Vertex *where,
                                             WSPPNode *parent)
{
  if (node_index == node_storage.size()) {
    node_storage.emplace_back(std::make_unique<WSPPNode>());
  }
  auto *node = node_storage[node_index++].get();
  node->when = parent == nullptr ? 0 : parent->when + 1;
  node->where = where;
  node->parent = parent;
  node->g = parent == nullptr ? 0.0f : parent->g + 1.0f;
  if (parent != nullptr) {
    const auto collision =
        ct->getCollisionCost(parent->where, where, parent->when);
    if (collision >= 1) {
      node->g += collision_cost + collision * collision_cost_order;
    }
  }
  node->h = D->get(agent, where);
  node->f = node->g + node->h;
  return node;
}

void SingleAgentReplanner::fillWaitPath(Path &path, Vertex *vertex) const
{
  path.assign(window, vertex);
}

float SingleAgentReplanner::run(const int agent, const Config &Q_from,
                                Path &out_path, const bool deterministic)
{
  resetSearch();
  if (out_path.size() != static_cast<std::size_t>(window)) {
    out_path.assign(window, nullptr);
  }
  if (Q_from[agent] == ins->goals[agent]) {
    fillWaitPath(out_path, Q_from[agent]);
    return 0.0f;
  }

  const auto compare = [](const WSPPNode *a, const WSPPNode *b) {
    if (a->f != b->f) return a->f > b->f;
    if (a->g != b->g) return a->g < b->g;
    return false;
  };
  std::priority_queue<WSPPNode *, std::vector<WSPPNode *>, decltype(compare)>
      open(compare);
  open.push(allocateNode(agent, Q_from[agent], nullptr));

  WSPPNode *solution = nullptr;
  while (!open.empty()) {
    auto *node = open.top();
    open.pop();
    if (closed[node->when][node->where->id] != nullptr) continue;
    closed[node->when][node->where->id] = node;
    touched_closed.emplace_back(node->when, node->where->id);

    if (node->where == ins->goals[agent] || node->when == window - 1) {
      solution = node;
      break;
    }

    auto actions = node->where->actions;
    if (!deterministic) std::shuffle(actions.begin(), actions.end(), mt);
    for (auto *next : actions) {
      const auto time = node->when + 1;
      if (closed[time][next->id] != nullptr) continue;
      open.push(allocateNode(agent, next, node));
    }
  }

  if (solution == nullptr) {
    fillWaitPath(out_path, Q_from[agent]);
    resetSearch();
    return 0.0f;
  }

  float total_collision_cost = 0.0f;
  for (auto *node = solution; node != nullptr; node = node->parent) {
    out_path[node->when] = node->where;
    if (node->parent != nullptr) {
      const auto collision = ct->getCollisionCost(
          node->parent->where, node->where, node->parent->when);
      if (collision >= 1) {
        total_collision_cost +=
            collision_cost + collision * collision_cost_order;
      }
    }
  }
  if (solution->where == ins->goals[agent]) {
    for (int t = solution->when + 1; t < window; ++t) {
      out_path[t] = ins->goals[agent];
    }
  }
  resetSearch();
  return total_collision_cost;
}
