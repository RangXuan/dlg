/*
 * windowed soft prioritized planning
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "collision_table.hpp"
#include "dist_table.hpp"
#include "graph.hpp"
#include "instance.hpp"
#include "utils.hpp"

using LocalHeuristic = int;
using AgentGroups = std::vector<std::vector<int>>;
using AgentGroupsHistory = std::vector<AgentGroups>;
using AgentGroupSizes = std::vector<std::size_t>;
using AgentGroupSizesHistory = std::vector<AgentGroupSizes>;

enum class LocalGuideGrouping {
  VORONOI,
  GRID_2X2,
  GRID_4X4,
  GRID_8X8,
};

enum class LocalGuideLloydCentroid {
  AGENT_DENSITY,
  REGION_AREA,
};

struct VoronoiSiteSnapshot {
  std::size_t group_index;
  int vertex_index;
  int x;
  int y;
};
using VoronoiSites = std::vector<VoronoiSiteSnapshot>;
using VoronoiSitesHistory = std::vector<VoronoiSites>;

struct VoronoiOwnerSnapshot {
  int vertex_index;
  int x;
  int y;
  int group_index;
};
using VoronoiOwners = std::vector<VoronoiOwnerSnapshot>;
using VoronoiOwnersHistory = std::vector<VoronoiOwners>;

struct SingleAgentReplanner;
struct GroupReplanContext;
struct GroupWorkerPool;
struct IndependentGroupCollisionBase;

struct LocalGuide {
  const Instance *ins;
  const int base_seed;
  std::mt19937 MT;
  const int N;
  const int V_size;
  DistTable *D;

  CollisionTable global_ct;
  CollisionTableSnapshot collision_snapshot;
  std::vector<bool> global_ct_active;
  std::unique_ptr<SingleAgentReplanner> sequential_replanner;
  std::vector<std::unique_ptr<GroupReplanContext>> group_replan_contexts;
  std::unique_ptr<IndependentGroupCollisionBase>
      independent_group_collision_base;
  std::unique_ptr<GroupWorkerPool> group_worker_pool;
  std::size_t effective_parallel_workers;

  std::vector<Path> guide_paths;
  std::vector<std::vector<Path>> guide_paths_history;
  AgentGroups current_groups;
  AgentGroupsHistory guide_groups_history;
  AgentGroupSizesHistory group_sizes_history;
  Vertices voronoi_sites;
  std::vector<int> voronoi_owner;
  VoronoiSitesHistory voronoi_sites_history;
  std::size_t construct_count;

  Config Q_to;

  double grouping_time_ms;
  double collision_snapshot_build_time_ms;
  double collision_table_setup_time_ms;
  double replanner_run_time_ms;
  double group_processing_time_ms;

  static bool ON;
  static bool DETERMINISTIC;
  static bool CLEAR_GOAL_FIRST;
  static bool PARALLEL_STALE_REBUILD;
  static bool SEQUENTIAL_PROFILING;
  static bool INTERGROUP_REFINEMENT_SYNC;
  static int PARALLEL_WORKERS;
  static LocalGuideGrouping GROUPING;
  static int GROUPING_LOOKAHEAD;
  static int VORONOI_GROUPS;
  static int LLOYD_ITERATIONS;
  static LocalGuideLloydCentroid LLOYD_CENTROID;
  static int WINDOW;
  static int NUM_REFINE;
  static float COLLISION_COST;
  static float COLLISION_COST_ORDER;
  static bool SAVE;
  static bool SAVE_GROUPS;
  static bool SAVE_GROUP_SIZES;
  static bool SAVE_VORONOI_SITES;
  static bool SAVE_VORONOI_OWNERS;
  static bool DEBUG_VORONOI_SITES;

  LocalGuide(const Instance *_ins, DistTable *_D, int seed = 0);
  ~LocalGuide();

  AgentGroups build_static_voronoi_groups(const Config &Q_from,
                                          const Graph &map, int group_count,
                                          int lloyd_iterations);
  AgentGroups build_grid_groups(const Config &Q_from, const Graph &map,
                                int divisions) const;
  // Partitions use current positions; membership uses LG lookahead positions.
  AgentGroups build_configured_groups(const Config &Q_from, const Graph &map);
  Config get_grouping_positions(const Config &current_positions) const;

  void construct(const Config &Q_from, const std::vector<int> &order);
  LocalHeuristic get(int i, Vertex *v);

  void clear_history();
  const std::vector<Path> &get_paths_at_step(int step) const;
  int get_history_size() const;
  const AgentGroups &get_groups_at_step(int step) const;
  int get_groups_history_size() const;
  const AgentGroupSizes &get_group_sizes_at_construct(
      std::size_t construct_index) const;
  std::size_t get_group_sizes_history_size() const;
  const VoronoiSites &get_voronoi_sites_at_step(int step) const;
  int get_voronoi_sites_history_size() const;
  VoronoiOwners get_voronoi_owners_at_step(int step) const;

  void set_guide_paths(const std::vector<Path> &paths);
  std::vector<Path> get_current_guide_paths() const;
  AgentGroups get_current_groups() const;
  VoronoiSites get_current_voronoi_sites() const;
  VoronoiOwners get_current_voronoi_owners() const;
  void reconstruct_solution_paths(
      const std::vector<std::vector<Path>> &solution_paths);
  void reconstruct_solution_groups(const AgentGroupsHistory &solution_groups);
  void reconstruct_solution_voronoi_sites(
      const VoronoiSitesHistory &solution_sites);

  void set_static_voronoi_partition(const Vertices &sites,
                                    const std::vector<int> &owner);
  const Vertices &get_static_voronoi_sites() const;
  const std::vector<int> &get_static_voronoi_owner() const;

  double get_grouping_time_ms() const;
  double get_collision_snapshot_build_time_ms() const;
  double get_collision_table_setup_time_ms() const;
  double get_replanner_run_time_ms() const;
  double get_group_processing_time_ms() const;
  std::size_t get_effective_parallel_workers() const;

private:
  void update_static_voronoi_partition(const Config &current_positions,
                                       const Graph &map, int group_count,
                                       int lloyd_iterations);
  void prepare_parallel_replanners(const AgentGroups &groups);
  void construct_parallel_round(const Config &Q_from, const AgentGroups &groups,
                                const std::vector<std::uint8_t> &is_at_goal,
                                int round);
};
