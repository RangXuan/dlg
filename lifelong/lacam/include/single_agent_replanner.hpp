#pragma once

#include <memory>
#include <random>
#include <utility>

#include "collision_table.hpp"
#include "dist_table.hpp"
#include "instance.hpp"

struct WSPPNode {
  int when = 0;
  Vertex *where = nullptr;
  float g = 0.0f;
  int h = 0;
  float f = 0.0f;
  WSPPNode *parent = nullptr;
};

struct SingleAgentReplanner {
  SingleAgentReplanner(const Instance *ins, DistTable *D, CollisionTable *ct,
                       int window, float collision_cost,
                       float collision_cost_order, int seed);
  ~SingleAgentReplanner();

  void resetRandomSeed(int seed);
  float run(int agent, const Config &Q_from, Path &out_path,
            bool deterministic);

private:
  const Instance *ins;
  DistTable *D;
  CollisionTable *ct;
  const int window;
  const float collision_cost;
  const float collision_cost_order;
  std::mt19937 mt;
  std::vector<std::unique_ptr<WSPPNode>> node_storage;
  std::vector<std::vector<WSPPNode *>> closed;
  std::vector<std::pair<int, int>> touched_closed;
  std::size_t node_index;

  void resetSearch();
  WSPPNode *allocateNode(int agent, Vertex *where, WSPPNode *parent);
  void fillWaitPath(Path &path, Vertex *vertex) const;
};
