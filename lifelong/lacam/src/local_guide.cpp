#include "../include/local_guide.hpp"

#include <cstdint>
#include <stdexcept>

#include "../include/local_guide_parallel.hpp"

bool LocalGuide::ON = true;
bool LocalGuide::DETERMINISTIC = false;
bool LocalGuide::CLEAR_GOAL_FIRST = false;
bool LocalGuide::PARALLEL_STALE_REBUILD = false;
bool LocalGuide::SEQUENTIAL_PROFILING = false;
bool LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
int LocalGuide::PARALLEL_WORKERS = 0;
LocalGuideGrouping LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
int LocalGuide::GROUPING_LOOKAHEAD = 0;
int LocalGuide::VORONOI_GROUPS = 32;
int LocalGuide::LLOYD_ITERATIONS = 3;
LocalGuideLloydCentroid LocalGuide::LLOYD_CENTROID =
    LocalGuideLloydCentroid::REGION_AREA;
int LocalGuide::WINDOW = 10;
int LocalGuide::NUM_REFINE = 2;
float LocalGuide::COLLISION_COST = 3.0f;
float LocalGuide::COLLISION_COST_ORDER = 1e-7f;
bool LocalGuide::SAVE = false;
bool LocalGuide::SAVE_GROUPS = false;
bool LocalGuide::SAVE_GROUP_SIZES = false;
bool LocalGuide::SAVE_VORONOI_SITES = false;
bool LocalGuide::SAVE_VORONOI_OWNERS = false;
bool LocalGuide::DEBUG_VORONOI_SITES = false;

LocalGuide::LocalGuide(const Instance *_ins, DistTable *_D, const int seed)
    : ins(_ins),
      base_seed(seed),
      MT(seed),
      N(ins->N),
      V_size(ins->G->size()),
      D(_D),
      global_ct(ins, true),
      collision_snapshot(ins),
      global_ct_active(N, false),
      sequential_replanner(std::make_unique<SingleAgentReplanner>(
          ins, D, &global_ct, WINDOW, COLLISION_COST, COLLISION_COST_ORDER,
          seed)),
      group_replan_contexts(),
      independent_group_collision_base(
          std::make_unique<IndependentGroupCollisionBase>(ins)),
      group_worker_pool(),
      effective_parallel_workers(SEQUENTIAL_PROFILING ? 1 : 0),
      guide_paths(N, Path(WINDOW, nullptr)),
      guide_paths_history(),
      current_groups(),
      guide_groups_history(),
      group_sizes_history(),
      voronoi_sites(),
      voronoi_owner(),
      voronoi_sites_history(),
      construct_count(0),
      Q_to(N, nullptr),
      grouping_time_ms(0.0),
      collision_snapshot_build_time_ms(0.0),
      collision_table_setup_time_ms(0.0),
      replanner_run_time_ms(0.0),
      group_processing_time_ms(0.0)
{
  clear_history();
}

LocalGuide::~LocalGuide() = default;

void LocalGuide::construct(const Config &Q_from, const std::vector<int> &order)
{
  if (!ON || NUM_REFINE < 0) return;
  if (Q_from.size() != static_cast<std::size_t>(N) ||
      order.size() != static_cast<std::size_t>(N)) {
    throw std::invalid_argument("LocalGuide construct input size mismatch");
  }

  std::vector<uint8_t> is_at_goal(N, 0);
  if (CLEAR_GOAL_FIRST) {
    for (int agent = 0; agent < N; ++agent) {
      is_at_goal[agent] = Q_from[agent] != nullptr &&
                          ins->goals[agent] != nullptr &&
                          Q_from[agent]->id == ins->goals[agent]->id;
    }
  }

  // Reuse a one-step-progressed path exactly as the previous implementation.
  for (int agent = 0; agent < N; ++agent) {
    Q_to[agent] = nullptr;
    if (guide_paths[agent].size() <= 1) continue;
    if (Q_from[agent] != guide_paths[agent][1]) continue;
    for (int t = 0; t < WINDOW - 1; ++t) {
      guide_paths[agent][t] = guide_paths[agent][t + 1];
    }
    global_ct.enrollPath(agent, guide_paths[agent]);
    global_ct_active[agent] =
        !guide_paths[agent].empty() && guide_paths[agent].front() != nullptr;
  }

  AgentGroups groups;
  if (PARALLEL_STALE_REBUILD) {
    const auto grouping_start = Time::now();
    groups = build_configured_groups(Q_from, *ins->G);

    // Preserve LLLG's dynamic H->order inside every group.
    std::vector<int> membership(N, -1);
    for (std::size_t group = 0; group < groups.size(); ++group) {
      for (const auto agent : groups[group]) membership[agent] = group;
      groups[group].clear();
    }
    for (const auto agent : order) {
      if (agent < 0 || agent >= N || membership[agent] < 0) {
        throw std::invalid_argument("invalid H->order for grouped LocalGuide");
      }
      groups[membership[agent]].push_back(agent);
    }
    grouping_time_ms +=
        std::chrono::duration<double, std::milli>(Time::now() - grouping_start)
            .count();
  } else {
    groups = AgentGroups{order};
  }
  current_groups = groups;
  if (SAVE_GROUP_SIZES) {
    AgentGroupSizes sizes;
    sizes.reserve(groups.size());
    for (const auto &group : groups) sizes.push_back(group.size());
    group_sizes_history.push_back(std::move(sizes));
  }

  if (PARALLEL_STALE_REBUILD) {
    prepare_parallel_replanners(groups);
  }

  const auto rounds = NUM_REFINE == 0 ? 1 : NUM_REFINE;
  for (int round = 0; round < rounds; ++round) {
    if (CLEAR_GOAL_FIRST) {
      for (int agent = 0; agent < N; ++agent) {
        if (is_at_goal[agent] && global_ct_active[agent]) {
          global_ct.clearPath(agent, guide_paths[agent]);
          global_ct_active[agent] = false;
        }
      }
    }

    if (!PARALLEL_STALE_REBUILD) {
      for (const auto agent : order) {
        if (CLEAR_GOAL_FIRST && is_at_goal[agent]) continue;
        if (NUM_REFINE == 0 &&
            guide_paths[agent][0] != guide_paths[agent].back()) {
          continue;
        }
        if (global_ct_active[agent]) {
          global_ct.clearPath(agent, guide_paths[agent]);
          global_ct_active[agent] = false;
        }
        sequential_replanner->run(agent, Q_from, guide_paths[agent],
                                  DETERMINISTIC);
        global_ct.enrollPath(agent, guide_paths[agent]);
        global_ct_active[agent] = true;
      }
    } else {
      construct_parallel_round(Q_from, groups, is_at_goal, round);
    }

    // Preserve LLLG's global goal-last phase after all non-goal groups join.
    if (CLEAR_GOAL_FIRST) {
      for (int agent = 0; agent < N; ++agent) {
        if (!is_at_goal[agent]) continue;
        sequential_replanner->run(agent, Q_from, guide_paths[agent],
                                  DETERMINISTIC);
        global_ct.enrollPath(agent, guide_paths[agent]);
        global_ct_active[agent] = true;
      }
    }
  }

  for (int agent = 0; agent < N; ++agent) {
    Q_to[agent] = guide_paths[agent][1];
    if (global_ct_active[agent]) {
      global_ct.clearPath(agent, guide_paths[agent]);
      global_ct_active[agent] = false;
    }
  }
  ++construct_count;
}

LocalHeuristic LocalGuide::get(const int i, Vertex *v)
{
  if (!ON || NUM_REFINE < 0 || Q_to[i] == nullptr) return D->get(i, v);
  if (v == Q_to[i]) return 0;
  return D->get(i, v) + 1;
}

void LocalGuide::clear_history()
{
  guide_paths_history.clear();
  guide_groups_history.clear();
  group_sizes_history.clear();
  voronoi_sites_history.clear();
}

const std::vector<Path> &LocalGuide::get_paths_at_step(const int step) const
{
  if (step < 0 || step >= static_cast<int>(guide_paths_history.size())) {
    throw std::out_of_range("invalid LocalGuide history step");
  }
  return guide_paths_history[step];
}

int LocalGuide::get_history_size() const { return guide_paths_history.size(); }

const AgentGroups &LocalGuide::get_groups_at_step(const int step) const
{
  if (step < 0 || step >= static_cast<int>(guide_groups_history.size())) {
    throw std::out_of_range("invalid LocalGuide group history step");
  }
  return guide_groups_history[step];
}

int LocalGuide::get_groups_history_size() const
{
  return guide_groups_history.size();
}

const AgentGroupSizes &LocalGuide::get_group_sizes_at_construct(
    const std::size_t index) const
{
  if (index >= group_sizes_history.size()) {
    throw std::out_of_range("invalid LocalGuide group-size history index");
  }
  return group_sizes_history[index];
}

std::size_t LocalGuide::get_group_sizes_history_size() const
{
  return group_sizes_history.size();
}

const VoronoiSites &LocalGuide::get_voronoi_sites_at_step(const int step) const
{
  if (step < 0 || step >= static_cast<int>(voronoi_sites_history.size())) {
    throw std::out_of_range("invalid LocalGuide Voronoi history step");
  }
  return voronoi_sites_history[step];
}

int LocalGuide::get_voronoi_sites_history_size() const
{
  return voronoi_sites_history.size();
}

void LocalGuide::set_guide_paths(const std::vector<Path> &paths)
{
  if (paths.size() != static_cast<std::size_t>(N)) {
    throw std::invalid_argument("LocalGuide seed path count mismatch");
  }
  guide_paths = paths;
  for (auto &path : guide_paths) path.resize(WINDOW, nullptr);
}

std::vector<Path> LocalGuide::get_current_guide_paths() const
{
  return guide_paths;
}

void LocalGuide::reconstruct_solution_paths(
    const std::vector<std::vector<Path>> &solution_paths)
{
  guide_paths_history = solution_paths;
}

void LocalGuide::reconstruct_solution_groups(
    const AgentGroupsHistory &solution_groups)
{
  guide_groups_history = solution_groups;
}

void LocalGuide::reconstruct_solution_voronoi_sites(
    const VoronoiSitesHistory &solution_sites)
{
  voronoi_sites_history = solution_sites;
}
