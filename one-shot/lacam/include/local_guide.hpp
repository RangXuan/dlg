/*
 * windowed soft PP
 */

#pragma once
#include <memory>

#include "collision_table.hpp"
#include "dist_table.hpp"
#include "graph.hpp"
#include "instance.hpp"
#include "utils.hpp"

using WSPPGValue =
    std::tuple<float, int>;  // (step+collision_cost, collision_count)
using WSPPFValue = std::tuple<float, int, float>;  // (step+collision_cost+h,
                                                   // collision_count, tie)

// windowed soft prioritized planning
struct WSPPNode {
  int when;
  Vertex* where;
  WSPPGValue g;
  WSPPFValue f;
  WSPPNode* parent;

  WSPPNode(int _when = 0, Vertex* _where = nullptr,
           WSPPGValue _g = WSPPGValue(0.0f, 0),
           WSPPFValue _f = WSPPFValue(0.0f, 0, 0.0f),
           WSPPNode* _parent = nullptr)
      : when(_when), where(_where), g(_g), f(_f), parent(_parent)
  {
  }
  ~WSPPNode(){};
};
using WSPPNodes = std::vector<WSPPNode*>;

using LocalHeuristic = int;
using AgentGroups = std::vector<std::vector<int>>;
using AgentGroupsHistory = std::vector<AgentGroups>;
using AgentGroupSizes = std::vector<std::size_t>;
using AgentGroupSizesHistory = std::vector<AgentGroupSizes>;

enum class LocalGuideGrouping {
  DYNAMIC_VORONOI,
  VORONOI,
  EUCLIDEAN_VORONOI,
  ADVERSARIAL,
  RANDOM,
  GRID_2X2,
  GRID_4X4,
  GRID_8X8,
};

const char* local_guide_grouping_name(LocalGuideGrouping grouping);
bool is_voronoi_grouping(LocalGuideGrouping grouping);
bool is_grid_grouping(LocalGuideGrouping grouping);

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
using PartitionOwnerSnapshot = VoronoiOwnerSnapshot;
using PartitionOwners = VoronoiOwners;

// Per-construction wall-clock timings used to compare centralized and grouped
// Local Guide rebuilds. The rebuild interval is the centralized agent loop or
// the grouped worker-pool dispatch-to-barrier interval, respectively.
struct LocalGuideConstructProfile {
  double initialization_time_ms = 0.0;
  double rebuild_wall_time_ms = 0.0;
  double total_time_ms = 0.0;
  std::size_t group_count = 0;
  std::size_t nonempty_group_count = 0;
  std::size_t worker_count = 0;
};

// Define window size update determination types
enum class WindowUpdateType {
  ACCESS_COUNT,  // Access count based
  OCCUPANCY,     // Occupancy rate based
  COLLISION      // Collision amount based
};

struct SingleAgentReplanner;
struct GroupReplanContext;
struct GroupWorkerPool;
struct IndependentGroupCollisionBase;

struct LocalGuide {
  const Instance* ins;
  const int base_seed;
  std::mt19937 MT;

  // solver utils
  const int N;  // number of agents
  const int V_size;
  DistTable* D;

  // specific to solver
  CollisionTable global_ct;
  CollisionTableSnapshot collision_snapshot;
  std::vector<bool> global_ct_active;
  std::vector<std::unique_ptr<SingleAgentReplanner>> replanners;
  std::vector<std::unique_ptr<GroupReplanContext>> group_replan_contexts;
  std::unique_ptr<IndependentGroupCollisionBase>
      independent_group_collision_base;
  std::unique_ptr<GroupWorkerPool> group_worker_pool;
  std::size_t effective_parallel_workers;
  std::vector<Path> guide_paths;
  Vertices voronoi_sites;
  std::vector<int> voronoi_owner;
  bool voronoi_owner_is_euclidean;
  bool voronoi_partition_is_static;
  std::size_t voronoi_build_count;

  // Save reference trajectory history
  std::vector<std::vector<Path>> guide_paths_history;
  AgentGroups current_groups;
  AgentGroupsHistory guide_groups_history;
  AgentGroupSizesHistory group_sizes_history;
  VoronoiSitesHistory voronoi_sites_history;

  // Cumulative profiling for the grouped local-guide rebuild path.
  double collision_table_initialization_time_ms;
  double collision_snapshot_build_time_ms;
  std::size_t replanner_setup_count;
  double stale_paths_copy_time_ms;
  double random_seed_setup_time_ms;
  double local_ct_clear_time_ms;
  double replanner_run_time_ms;
  double local_ct_enroll_time_ms;
  std::size_t local_ct_enroll_count;
  double group_processing_time_ms;

  Config Q_to;

  // hyper parameters
  static bool ON;
  static bool PARALLEL_STALE_REBUILD;
  static bool SEQUENTIAL_PROFILING;
  static bool INTERGROUP_REFINEMENT_SYNC;
  // Zero selects one worker per group.
  static int PARALLEL_WORKERS;
  static int REFINE_ROUNDS;
  static LocalGuideGrouping GROUPING;
  static int GROUPING_LOOKAHEAD;
  static int VORONOI_GROUPS;
  static int ADVERSARIAL_GROUPS;
  static int RANDOM_GROUPS;
  static int LLOYD_ITERATIONS;
  static LocalGuideLloydCentroid LLOYD_CENTROID;
  static int WINDOW;
  static float COLLISION_COST;      // Collision cost
  static bool SAVE;                 // save guidance information for visualizer
  static bool SAVE_GROUPS;          // save local-guide cluster information
  static bool SAVE_GROUP_SIZES;     // save group sizes for every construction
  static bool SAVE_VORONOI_SITES;   // save Voronoi site information
  static bool SAVE_VORONOI_OWNERS;  // save each vertex's Voronoi group
  static bool SAVE_PARTITION_OWNERS;  // save each vertex's partition group
  static bool DEBUG_VORONOI_SITES;    // print each Lloyd site's transition

  LocalGuide(const Instance* _ins, DistTable* _D, int seed = 0);
  ~LocalGuide();

  AgentGroups build_grid_2x2_groups(const Config& Q_from, const Graph& map);
  AgentGroups build_grid_4x4_groups(const Config& Q_from, const Graph& map);
  AgentGroups build_grid_8x8_groups(const Config& Q_from, const Graph& map);
  AgentGroups build_voronoi_groups(const Config& Q_from, const Graph& map,
                                   int group_count, int lloyd_iterations);
  AgentGroups build_static_voronoi_groups(const Config& Q_from,
                                          const Graph& map, int group_count,
                                          int lloyd_iterations);
  AgentGroups build_euclidean_voronoi_groups(const Config& Q_from,
                                             const Graph& map, int group_count,
                                             int lloyd_iterations);
  AgentGroups build_adversarial_groups(const Config& Q_from,
                                       int group_count) const;
  AgentGroups build_random_groups(const Config& Q_from, int group_count) const;
  // Partitions use current positions; membership uses LG lookahead positions.
  AgentGroups build_configured_groups(const Config& Q_from, const Graph& map);
  Config get_grouping_positions(const Config& current_positions) const;

  void construct(const Config& Q_from,
                 LocalGuideConstructProfile* profile = nullptr);
  LocalHeuristic get(const int i, Vertex* v);

  // History-related methods
  void clear_history();
  const std::vector<Path>& get_paths_at_step(int step) const;
  int get_history_size() const;
  const AgentGroups& get_groups_at_step(int step) const;
  int get_groups_history_size() const;
  const AgentGroupSizes& get_group_sizes_at_construct(
      std::size_t construct_index) const;
  std::size_t get_group_sizes_history_size() const;
  const VoronoiSites& get_voronoi_sites_at_step(int step) const;
  int get_voronoi_sites_history_size() const;
  VoronoiOwners get_voronoi_owners_at_step(int step) const;
  PartitionOwners get_partition_owners_at_step(int step) const;
  int get_partition_owners_history_size() const;
  bool partition_is_static() const;
  double get_collision_table_initialization_time_ms() const;
  double get_collision_snapshot_build_time_ms() const;
  std::size_t get_replanner_setup_count() const;
  double get_stale_paths_copy_time_ms() const;
  double get_random_seed_setup_time_ms() const;
  double get_local_ct_clear_time_ms() const;
  double get_replanner_run_time_ms() const;
  double get_local_ct_enroll_time_ms() const;
  std::size_t get_local_ct_enroll_count() const;
  double get_group_processing_time_ms() const;
  std::size_t get_effective_parallel_workers() const;

  // Methods for cooperation with HNode
  void set_guide_paths(const std::vector<Path>& paths);
  std::vector<Path> get_current_guide_paths() const;
  AgentGroups get_current_groups() const;
  VoronoiSites get_current_voronoi_sites() const;
  void reconstruct_solution_paths(
      const std::vector<std::vector<Path>>& solution_paths);
  void reconstruct_solution_groups(const AgentGroupsHistory& solution_groups);
  void reconstruct_solution_voronoi_sites(
      const VoronoiSitesHistory& solution_sites);

private:
  void prepare_parallel_replanners(const AgentGroups& groups);
  void construct_parallel_round(const Config& Q_from, const AgentGroups& groups,
                                int round, bool& grouped_snapshot_cleared,
                                LocalGuideConstructProfile* profile);
};
