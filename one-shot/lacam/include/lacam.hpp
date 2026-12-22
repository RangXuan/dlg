/*
 * Implementation of LaCAM*
 *
 * references:
 * LaCAM: Search-Based Algorithm for Quick Multi-Agent Pathfinding.
 * Keisuke Okumura.
 * Proc. AAAI Conf. on Artificial Intelligence (AAAI). 2023.
 *
 * Improving LaCAM for Scalable Eventually Optimal Multi-Agent Pathfinding.
 * Keisuke Okumura.
 * Proc. Int. Joint Conf. on Artificial Intelligence (IJCAI). 2023.
 *
 * Engineering LaCAM*: Towards Real-Time, Large-Scale, and Near-Optimal
 * Multi-Agent Pathfinding. Keisuke Okumura. Proc. Int. Conf. on Autonomous
 * Agents and Multiagent Systems. 2024.
 */
#pragma once

#include "dist_table.hpp"
#include "graph.hpp"
#include "instance.hpp"
#include "local_guide.hpp"
#include "pibt.hpp"
#include "utils.hpp"

// low-level search node
struct LNode {
  std::vector<int> who;
  Vertices where;
  const int depth;
  LNode();
  LNode(LNode *parent, int i, Vertex *v);  // who and where
  ~LNode();
};

using HNodePriority = std::tuple<int, int, float>;

// high-level search node
struct HNode {
  const Config Q;
  HNode *parent;
  const int depth;
  int g;

  std::vector<HNodePriority> priorities;
  std::vector<int> order;
  std::queue<LNode *> search_tree;

  std::vector<Path> local_guide_paths;
  AgentGroups local_guide_groups;
  VoronoiSites local_guide_voronoi_sites;

  HNode(Config _C, DistTable *D, HNode *_parent = nullptr);
  ~HNode();
};
using HNodes = std::vector<HNode *>;

struct ConfigurationProfile {
  std::size_t attempt_index;
  int high_level_depth;
  int low_level_depth;
  bool distributed;
  double initialization_time_ms;
  double lg_rebuild_wall_time_ms;
  double lg_other_time_ms;
  double lg_total_time_ms;
  double lg_to_pibt_time_ms;
  double pibt_time_ms;
  double attempt_total_time_ms;
  std::size_t group_count;
  std::size_t nonempty_group_count;
  std::size_t worker_count;
  bool pibt_success;
};

struct LaCAM {
  const Instance *ins;
  DistTable *D;
  const Deadline *deadline;
  const int seed;
  std::mt19937 MT;
  const int verbose;

  // solver utils
  PIBT pibt;
  LocalGuide local_guide;
  int loop_cnt;
  std::vector<ConfigurationProfile> configuration_profiles;

  // Hyperparameters
  static bool ANYTIME;
  static bool PROFILE_CONFIGURATION;

  LaCAM(const Instance *_ins, DistTable *_D, int _verbose = 0,
        const Deadline *_deadline = nullptr, int _seed = 0);
  ~LaCAM();
  Solution solve();
  bool set_new_config(HNode *S, LNode *M, Config &Q_to,
                      double q_to_initialization_time_ms = 0.0);
  bool write_configuration_profiles(const std::string &filename) const;

  // utilities
  template <typename... Body>
  void solver_info(const int level, Body &&...body)
  {
    if (verbose < level) return;
    std::cout << "elapsed:" << std::setw(6) << elapsed_ms(deadline) << "ms"
              << "  loop_cnt:" << std::setw(8) << loop_cnt << "\t";
    info(level, verbose, (body)...);
  }
};
