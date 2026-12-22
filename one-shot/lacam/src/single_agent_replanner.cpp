#include "../include/single_agent_replanner.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>

#include "../include/local_guide.hpp"

static constexpr int kWsppNodePoolSize = 20000;

SingleAgentReplanner::SingleAgentReplanner(const Instance* _ins, DistTable* _D,
                                           CollisionTable* _global_ct,
                                           const int _window,
                                           const float _collision_cost_weight,
                                           const int seed)
    : ins(_ins),
      D(_D),
      global_ct(_global_ct),
      window(_window),
      collision_cost_weight(_collision_cost_weight),
      mt(std::mt19937(seed)),
      tie_dist(0.0f, 1.0f),
      wspp_node_storage(std::make_unique<WSPPNode[]>(kWsppNodePoolSize)),
      wspp_nodes(),
      open_nodes(),
      closed(window, std::vector<WSPPNode*>(ins->G->size(), nullptr)),
      wspp_node_idx(0),
      touched_closed()
{
  wspp_nodes.reserve(kWsppNodePoolSize);
  open_nodes.reserve(kWsppNodePoolSize);
  for (auto k = 0; k < kWsppNodePoolSize; ++k) {
    wspp_nodes.emplace_back(&wspp_node_storage[k]);
  }
}

SingleAgentReplanner::~SingleAgentReplanner() = default;

void SingleAgentReplanner::resetRandomSeed(const int seed)
{
  mt.seed(seed);
  tie_dist.reset();
}

void SingleAgentReplanner::reset_search()
{
  clearTouchedClosed();
  wspp_node_idx = 0;
}

WSPPNode* SingleAgentReplanner::allocateNode(const int who, Vertex* where,
                                             WSPPNode* parent,
                                             CollisionTable* ct)
{
  if (wspp_node_idx >= kWsppNodePoolSize) {
    std::cerr << "WARNING: wspp_node_idx overflow (idx=" << wspp_node_idx
              << ", pool_size=" << kWsppNodePoolSize << "). Terminating."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  auto n = wspp_nodes[wspp_node_idx];
  n->when = (parent == nullptr) ? 0 : parent->when + 1;
  n->where = where;
  n->parent = parent;

  auto collision = 0;
  if (parent != nullptr) {
    // The caller removes this agent's old path before replanning, so the
    // collision table cannot contain `who` during this search.
    collision = ct->getCollisionCost(parent->where, where, parent->when, -1);
  }

  const auto parent_g1 = (parent == nullptr) ? 0.0f : std::get<0>(parent->g);
  const auto parent_g2 = (parent == nullptr) ? 0 : std::get<1>(parent->g);
  const auto g1 = parent_g1 + 1.0f + collision_cost_weight * (collision > 0);
  const auto g2 = parent_g2 + collision;
  n->g = std::make_tuple(g1, g2);
  n->f = std::make_tuple(g1 + D->get(who, where), g2, tie_dist(mt));
  wspp_node_idx += 1;
  return n;
}

bool SingleAgentReplanner::isClosed(const int t, const int vid) const
{
  return closed[t][vid] != nullptr;
}

void SingleAgentReplanner::markClosed(WSPPNode* n)
{
  closed[n->when][n->where->id] = n;
  touched_closed.emplace_back(n->when, n->where->id);
}

void SingleAgentReplanner::clearTouchedClosed()
{
  for (auto&& st : touched_closed) closed[st.first][st.second] = nullptr;
  touched_closed.clear();
}

void SingleAgentReplanner::fillWaitPath(Path& path, Vertex* v) const
{
  for (auto t = 0; t < window; ++t) path[t] = v;
}

void SingleAgentReplanner::finalizeSolutionPath(Path& path, WSPPNode* goal,
                                                Vertex* goal_vertex) const
{
  auto n = goal;
  while (n != nullptr) {
    path[n->when] = n->where;
    n = n->parent;
  }
  if (goal->where == goal_vertex) {
    for (auto t = goal->when + 1; t < window; ++t) {
      path[t] = goal->where;
    }
  }
}

void SingleAgentReplanner::run(const int i, const Config& Q_from,
                               Path& out_path, CollisionTable* ct)
{
  auto* collision_table = (ct != nullptr) ? ct : global_ct;
  reset_search();
  if (Q_from[i] == ins->goals[i]) {
    fillWaitPath(out_path, Q_from[i]);
    return;
  }

  const auto cmp = [](WSPPNode* a, WSPPNode* b) { return a->f > b->f; };
  open_nodes.clear();
  open_nodes.push_back(
      allocateNode(i, Q_from[i], nullptr, collision_table));
  std::push_heap(open_nodes.begin(), open_nodes.end(), cmp);

  while (!open_nodes.empty()) {
    std::pop_heap(open_nodes.begin(), open_nodes.end(), cmp);
    auto n = open_nodes.back();
    open_nodes.pop_back();

    if (isClosed(n->when, n->where->id)) continue;
    markClosed(n);

    if (n->where == ins->goals[i] || n->when == window - 1) {
      finalizeSolutionPath(out_path, n, ins->goals[i]);
      break;
    }

    auto&& C = n->where->actions;
    for (auto&& v : C) {
      const auto t = n->when + 1;
      if (isClosed(t, v->id)) continue;
      open_nodes.push_back(allocateNode(i, v, n, collision_table));
      std::push_heap(open_nodes.begin(), open_nodes.end(), cmp);
    }
  }

  if (out_path[0] == nullptr) {
    std::cout << "Not Supposed Error" << std::endl;
    fillWaitPath(out_path, Q_from[i]);
  }

  clearTouchedClosed();
}

void SingleAgentReplanner::print() const
{
  std::cout << "=== SingleAgentReplanner ===\n"
            << "agents: " << ins->N << '\n'
            << "vertices: " << ins->G->size() << '\n'
            << "window: " << window << '\n'
            << "collision_cost_weight: " << collision_cost_weight << '\n'
            << "global_collision_table: " << global_ct << '\n'
            << "node_pool: " << wspp_node_idx << '/' << wspp_nodes.size() << '\n'
            << "touched_closed: " << touched_closed.size() << '\n';

  auto closed_count = 0;
  for (const auto& nodes_at_time : closed) {
    for (const auto* node : nodes_at_time) {
      if (node != nullptr) ++closed_count;
    }
  }
  std::cout << "currently_closed: " << closed_count << '\n';

  for (auto idx = 0; idx < wspp_node_idx; ++idx) {
    const auto* n = wspp_nodes[idx];
    const auto parent_id =
        (n->parent == nullptr || n->parent->where == nullptr)
            ? -1
            : n->parent->where->id;
    std::cout << "node[" << idx << "]: t=" << n->when
              << ", vertex=" << (n->where == nullptr ? -1 : n->where->id)
              << ", g=(" << std::get<0>(n->g) << ", "
              << std::get<1>(n->g) << ")"
              << ", f=(" << std::get<0>(n->f) << ", "
              << std::get<1>(n->f) << ", " << std::get<2>(n->f) << ")"
              << ", parent_vertex=" << parent_id << '\n';
  }

  std::cout << "============================" << std::endl;
}
