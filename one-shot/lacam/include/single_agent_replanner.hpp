#pragma once

#include <memory>
#include <random>

#include "collision_table.hpp"
#include "dist_table.hpp"
#include "instance.hpp"

struct WSPPNode;

struct SingleAgentReplanner {
  const Instance* ins;
  DistTable* D;
  CollisionTable* global_ct;
  const int window;
  float collision_cost_weight;
  std::mt19937 mt;
  std::uniform_real_distribution<float> tie_dist;
  std::unique_ptr<WSPPNode[]> wspp_node_storage;
  std::vector<WSPPNode*> wspp_nodes;
  std::vector<WSPPNode*> open_nodes;
  std::vector<std::vector<WSPPNode*>> closed;
  int wspp_node_idx;
  std::vector<std::pair<int, int>> touched_closed;

  SingleAgentReplanner(const Instance* _ins, DistTable* _D,
                       CollisionTable* _global_ct, int _window,
                       float _collision_cost_weight, int seed);
  ~SingleAgentReplanner();

  void resetRandomSeed(int seed);
  void run(int i, const Config& Q_from, Path& out_path,
           CollisionTable* ct = nullptr);
  void print() const;

private:
  void reset_search();
  WSPPNode* allocateNode(int who, Vertex* where, WSPPNode* parent,
                         CollisionTable* ct);
  bool isClosed(int t, int vid) const;
  void markClosed(WSPPNode* n);
  void clearTouchedClosed();
  void fillWaitPath(Path& path, Vertex* v) const;
  void finalizeSolutionPath(Path& path, WSPPNode* goal,
                            Vertex* goal_vertex) const;
};
