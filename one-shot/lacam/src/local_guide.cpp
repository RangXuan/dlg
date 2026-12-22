#include "../include/local_guide.hpp"

#include <iostream>
#include <stdexcept>

#include "../include/local_guide_parallel.hpp"

// Definition of static member variables
bool LocalGuide::ON = true;
bool LocalGuide::PARALLEL_STALE_REBUILD = false;
bool LocalGuide::SEQUENTIAL_PROFILING = false;
bool LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
int LocalGuide::PARALLEL_WORKERS = 0;
int LocalGuide::REFINE_ROUNDS = 2;
LocalGuideGrouping LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
int LocalGuide::GROUPING_LOOKAHEAD = 0;
int LocalGuide::VORONOI_GROUPS = 32;
int LocalGuide::ADVERSARIAL_GROUPS = 4;
int LocalGuide::RANDOM_GROUPS = 4;
int LocalGuide::LLOYD_ITERATIONS = 3;
LocalGuideLloydCentroid LocalGuide::LLOYD_CENTROID =
    LocalGuideLloydCentroid::REGION_AREA;
int LocalGuide::WINDOW = 10;
float LocalGuide::COLLISION_COST = 3.0f;
bool LocalGuide::SAVE = false;
bool LocalGuide::SAVE_GROUPS = false;
bool LocalGuide::SAVE_GROUP_SIZES = false;
bool LocalGuide::SAVE_VORONOI_SITES = false;
bool LocalGuide::SAVE_VORONOI_OWNERS = false;
bool LocalGuide::SAVE_PARTITION_OWNERS = false;
bool LocalGuide::DEBUG_VORONOI_SITES = false;

LocalGuide::LocalGuide(const Instance* _ins, DistTable* _D, int seed)
    : ins(_ins),
      base_seed(seed),
      MT(std::mt19937(seed)),
      N(ins->N),
      V_size(ins->G->size()),
      D(_D),
      global_ct(ins),
      collision_snapshot(ins),
      global_ct_active(N, false),
      replanners(),
      group_replan_contexts(),
      independent_group_collision_base(),
      group_worker_pool(),
      effective_parallel_workers(SEQUENTIAL_PROFILING ? 1 : 0),
      guide_paths(N, Path(WINDOW, nullptr)),
      voronoi_sites(),
      voronoi_owner(),
      voronoi_owner_is_euclidean(false),
      voronoi_partition_is_static(false),
      voronoi_build_count(0),
      guide_paths_history(),
      current_groups(),
      guide_groups_history(),
      group_sizes_history(),
      voronoi_sites_history(),
      collision_table_initialization_time_ms(0.0),
      collision_snapshot_build_time_ms(0.0),
      replanner_setup_count(0),
      stale_paths_copy_time_ms(0.0),
      random_seed_setup_time_ms(0.0),
      local_ct_clear_time_ms(0.0),
      replanner_run_time_ms(0.0),
      local_ct_enroll_time_ms(0.0),
      local_ct_enroll_count(0),
      group_processing_time_ms(0.0),
      Q_to(N, nullptr)
{
  clear_history();

  if (PARALLEL_STALE_REBUILD && !INTERGROUP_REFINEMENT_SYNC) {
    independent_group_collision_base =
        std::make_unique<IndependentGroupCollisionBase>(ins);
  }

  if (!PARALLEL_STALE_REBUILD) {
    replanners.emplace_back(std::make_unique<SingleAgentReplanner>(
        ins, D, &global_ct, WINDOW, COLLISION_COST, base_seed));
  }
}

LocalGuide::~LocalGuide() = default;

void LocalGuide::clear_history()
{
  guide_paths_history.clear();
  guide_groups_history.clear();
  group_sizes_history.clear();
  voronoi_sites_history.clear();
}

const std::vector<Path>& LocalGuide::get_paths_at_step(int step) const
{
  if (step < 0 || static_cast<size_t>(step) >= guide_paths_history.size()) {
    throw std::out_of_range("Invalid step number");
  }
  return guide_paths_history[step];
}

int LocalGuide::get_history_size() const { return guide_paths_history.size(); }

const AgentGroups& LocalGuide::get_groups_at_step(int step) const
{
  if (step < 0 || static_cast<size_t>(step) >= guide_groups_history.size()) {
    throw std::out_of_range("Invalid group step number");
  }
  return guide_groups_history[step];
}

int LocalGuide::get_groups_history_size() const
{
  return guide_groups_history.size();
}

const AgentGroupSizes& LocalGuide::get_group_sizes_at_construct(
    const std::size_t construct_index) const
{
  if (construct_index >= group_sizes_history.size()) {
    throw std::out_of_range("Invalid group-size construction index");
  }
  return group_sizes_history[construct_index];
}

std::size_t LocalGuide::get_group_sizes_history_size() const
{
  return group_sizes_history.size();
}

const VoronoiSites& LocalGuide::get_voronoi_sites_at_step(int step) const
{
  if (step < 0 || static_cast<size_t>(step) >= voronoi_sites_history.size()) {
    throw std::out_of_range("Invalid Voronoi-site step number");
  }
  return voronoi_sites_history[step];
}

int LocalGuide::get_voronoi_sites_history_size() const
{
  return voronoi_sites_history.size();
}

void LocalGuide::construct(const Config& Q_from,
                           LocalGuideConstructProfile* profile)
{
  if (profile != nullptr) *profile = LocalGuideConstructProfile{};
  if (!ON) return;

  const auto construct_start =
      profile != nullptr ? Time::now() : Time::time_point{};
  const auto initialization_start = construct_start;

  // Flow:
  // 1) Prepare tiny local helpers for path updates.
  // 2) Build/update each guide path with space-time A* in fixed agent order.
  // 3) Write one-step guidance (Q_to) from guide_paths.
  // 4) Clear temporary collision-table registrations.

  // Step 1: Reuse one-step-progressed guide paths before rebuilding.
  for (auto i = 0; i < N; ++i) {
    Q_to[i] = nullptr;
    if (guide_paths[i].size() <= 1) continue;
    if (Q_from[i] != guide_paths[i][1]) continue;
    for (auto t = 0; t < WINDOW - 1; ++t) {
      guide_paths[i][t] = guide_paths[i][t + 1];
    }
    global_ct.enrollPath(i, guide_paths[i]);
    global_ct_active[i] =
        !guide_paths[i].empty() && guide_paths[i].front() != nullptr;
  }

  AgentGroups groups;
  if (PARALLEL_STALE_REBUILD) {
    groups = build_configured_groups(Q_from, *ins->G);
    current_groups = groups;
    if (SAVE_GROUP_SIZES) {
      AgentGroupSizes group_sizes;
      group_sizes.reserve(groups.size());
      for (const auto& group : groups) group_sizes.push_back(group.size());
      group_sizes_history.push_back(std::move(group_sizes));
    }

    prepare_parallel_replanners(groups);
  } else {
    // Centralized Local Guide treats all agents as a single group. Materialize
    // its membership only when requested because it is copied into search
    // nodes for reconstruction of the final-solution history.
    if (SAVE_GROUPS) {
      current_groups.clear();
      current_groups.resize(1);
      current_groups.front().reserve(N);
      for (int agent = 0; agent < N; ++agent) {
        current_groups.front().push_back(agent);
      }
    }
    if (SAVE_GROUP_SIZES) {
      group_sizes_history.push_back(
          AgentGroupSizes{static_cast<std::size_t>(N)});
    }
  }

  if (profile != nullptr) {
    profile->initialization_time_ms = std::chrono::duration<double, std::milli>(
                                          Time::now() - initialization_start)
                                          .count();
    if (PARALLEL_STALE_REBUILD) {
      profile->group_count = groups.size();
      profile->nonempty_group_count = static_cast<std::size_t>(
          std::count_if(groups.begin(), groups.end(),
                        [](const auto& group) { return !group.empty(); }));
    } else {
      profile->group_count = 1;
      profile->nonempty_group_count = N > 0 ? 1 : 0;
      profile->worker_count = N > 0 ? 1 : 0;
    }
  }

  // Step 2: Rebuild guide paths with configurable refinement rounds.
  auto grouped_snapshot_cleared = false;
  for (int round = 0; round < REFINE_ROUNDS; ++round) {
    if (!PARALLEL_STALE_REBUILD) {
      // Keep original per-agent lifecycle in non-parallel mode.
      const auto rebuild_start =
          profile != nullptr ? Time::now() : Time::time_point{};
      for (int i = 0; i < N; ++i) {
        if (global_ct_active[i]) {
          global_ct.clearPath(i, guide_paths[i]);
          global_ct_active[i] = false;
        }
        replanners.front()->run(i, Q_from, guide_paths[i]);
        global_ct.enrollPath(i, guide_paths[i]);
        global_ct_active[i] =
            !guide_paths[i].empty() && guide_paths[i].front() != nullptr;
      }
      if (profile != nullptr) {
        profile->rebuild_wall_time_ms +=
            std::chrono::duration<double, std::milli>(Time::now() -
                                                      rebuild_start)
                .count();
      }
    } else {
      construct_parallel_round(Q_from, groups, round, grouped_snapshot_cleared,
                               profile);
    }
  }

  // Step 3-4: Export next-step guide (Q_to) and clear temporary CT entries.
  for (int i = 0; i < N; ++i) {
    Q_to[i] = guide_paths[i][1];
    if (!grouped_snapshot_cleared && global_ct_active[i]) {
      global_ct.clearPath(i, guide_paths[i]);
      global_ct_active[i] = false;
    }
  }
  if (profile != nullptr) {
    if (PARALLEL_STALE_REBUILD) {
      profile->worker_count = SEQUENTIAL_PROFILING
                                  ? (profile->nonempty_group_count > 0 ? 1 : 0)
                                  : effective_parallel_workers;
    }
    profile->total_time_ms =
        std::chrono::duration<double, std::milli>(Time::now() - construct_start)
            .count();
  }
}

LocalHeuristic LocalGuide::get(const int i, Vertex* v)
{
  if (!ON || Q_to[i] == nullptr) return D->get(i, v);
  if (v == Q_to[i]) return 0;
  return 1;
}

void LocalGuide::set_guide_paths(const std::vector<Path>& paths)
{
  if (paths.size() != static_cast<size_t>(N)) {
    std::cerr << "ERROR: paths size mismatch in set_guide_paths" << std::endl;
    return;
  }
  guide_paths = paths;
}

std::vector<Path> LocalGuide::get_current_guide_paths() const
{
  return guide_paths;
}

void LocalGuide::reconstruct_solution_paths(
    const std::vector<std::vector<Path>>& solution_paths)
{
  guide_paths_history.clear();
  guide_paths_history = solution_paths;
}

void LocalGuide::reconstruct_solution_groups(
    const AgentGroupsHistory& solution_groups)
{
  guide_groups_history.clear();
  guide_groups_history = solution_groups;
}

void LocalGuide::reconstruct_solution_voronoi_sites(
    const VoronoiSitesHistory& solution_sites)
{
  voronoi_sites_history.clear();
  voronoi_sites_history = solution_sites;
}
