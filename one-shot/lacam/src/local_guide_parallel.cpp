#include "../include/local_guide_parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

IndependentGroupCollisionBase::IndependentGroupCollisionBase(
    const Instance* ins)
    : collision_table(ins), snapshot(ins), paths(ins->N), active(ins->N, false)
{
  snapshot.reset(collision_table, paths, active);
}

GroupWorkerPool::GroupWorkerPool(const std::size_t worker_count)
{
  workers.reserve(worker_count);
  for (std::size_t i = 0; i < worker_count; ++i) {
    workers.emplace_back([this]() { workerLoop(); });
  }
}

GroupWorkerPool::~GroupWorkerPool()
{
  {
    std::lock_guard<std::mutex> lock(mutex);
    stopping = true;
  }
  work_available.notify_all();
  for (auto& worker : workers) worker.join();
}

void GroupWorkerPool::run(const std::size_t count,
                          std::function<void(std::size_t)> round_task)
{
  if (count == 0) return;
  {
    std::lock_guard<std::mutex> lock(mutex);
    task = std::move(round_task);
    task_count = count;
    next_task = 0;
    remaining_tasks = count;
    failure = nullptr;
    ++generation;
  }
  work_available.notify_all();

  std::unique_lock<std::mutex> lock(mutex);
  round_finished.wait(lock, [this]() { return remaining_tasks == 0; });
  const auto round_failure = failure;
  task = nullptr;
  lock.unlock();
  if (round_failure != nullptr) std::rethrow_exception(round_failure);
}

void GroupWorkerPool::workerLoop()
{
  std::size_t observed_generation = 0;
  while (true) {
    std::function<void(std::size_t)> current_task;
    {
      std::unique_lock<std::mutex> lock(mutex);
      work_available.wait(lock, [this, observed_generation]() {
        return stopping || generation != observed_generation;
      });
      if (stopping) return;
      observed_generation = generation;
      current_task = task;
    }

    while (true) {
      std::size_t index;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (observed_generation != generation || next_task == task_count) {
          break;
        }
        index = next_task++;
      }

      try {
        current_task(index);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex);
        if (failure == nullptr) failure = std::current_exception();
      }

      {
        std::lock_guard<std::mutex> lock(mutex);
        --remaining_tasks;
        if (remaining_tasks == 0) round_finished.notify_one();
      }
    }
  }
}

void LocalGuide::prepare_parallel_replanners(const AgentGroups& groups)
{
  if (group_replan_contexts.empty()) {
    if (groups.empty()) {
      throw std::runtime_error(
          "parallel Local Guide requires at least one group");
    }
    group_replan_contexts.resize(groups.size());
  } else if (group_replan_contexts.size() != groups.size()) {
    throw std::runtime_error(
        "Local Guide group count changed after replanner initialization");
  }

  // Empty regions do not contribute parallel work. Construct their large
  // replanner state lazily if an agent enters the region on a later call.
  for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
    if (groups[group_idx].empty() || group_replan_contexts[group_idx]) {
      continue;
    }
    auto context = std::make_unique<GroupReplanContext>();

    const auto collision_table_initialization_start = Time::now();
    context->local_ct = std::make_unique<CollisionTable>(
        ins, CollisionTableMode::LOCAL_OVERLAY);
    const auto collision_table_initialization_end = Time::now();
    collision_table_initialization_time_ms +=
        std::chrono::duration<double, std::milli>(
            collision_table_initialization_end -
            collision_table_initialization_start)
            .count();

    context->replanner = std::make_unique<SingleAgentReplanner>(
        ins, D, context->local_ct.get(), WINDOW, COLLISION_COST,
        base_seed + static_cast<int>(group_idx));
    ++replanner_setup_count;
    group_replan_contexts[group_idx] = std::move(context);
  }
}

void LocalGuide::construct_parallel_round(const Config& Q_from,
                                          const AgentGroups& groups,
                                          const int round,
                                          bool& grouped_snapshot_cleared,
                                          LocalGuideConstructProfile* profile)
{
  // Keep stale snapshot in global_ct during run so every replanner reads
  // consistent collision information from the previous state.
  const auto stale_paths_copy_start =
      SEQUENTIAL_PROFILING ? Time::now() : Time::time_point{};
  auto stale_paths = guide_paths;
  if (SEQUENTIAL_PROFILING) {
    const auto stale_paths_copy_end = Time::now();
    stale_paths_copy_time_ms +=
        std::chrono::duration<double, std::milli>(stale_paths_copy_end -
                                                  stale_paths_copy_start)
            .count();
  }
  if (INTERGROUP_REFINEMENT_SYNC || round == 0) {
    const auto collision_snapshot_start = Time::now();
    collision_snapshot.reset(global_ct, stale_paths, global_ct_active);
    const auto collision_snapshot_end = Time::now();
    collision_snapshot_build_time_ms +=
        std::chrono::duration<double, std::milli>(collision_snapshot_end -
                                                  collision_snapshot_start)
            .count();
  }

  std::vector<double> group_random_seed_setup_ms(groups.size(), 0.0);
  std::vector<double> group_local_ct_clear_ms(groups.size(), 0.0);
  std::vector<double> group_replanner_run_ms(groups.size(), 0.0);
  std::vector<double> group_local_ct_enroll_ms(groups.size(), 0.0);
  std::vector<std::size_t> group_local_ct_enroll_count(groups.size(), 0);
  std::vector<double> group_processing_ms(groups.size(), 0.0);
  const auto process_group = [&](const size_t group_idx) {
    const auto& group = groups[group_idx];
    if (group.empty()) return;
    auto random_seed_setup_ms = 0.0;
    auto local_ct_clear_ms = 0.0;
    auto replanner_run_ms = 0.0;
    auto local_ct_enroll_ms = 0.0;
    std::size_t local_ct_enrolls = 0;
    const auto group_start =
        SEQUENTIAL_PROFILING ? Time::now() : Time::time_point{};

    auto& context = *group_replan_contexts[group_idx];
    auto& local_ct = *context.local_ct;
    auto& local_replanner = *context.replanner;
    if (INTERGROUP_REFINEMENT_SYNC || round == 0) {
      local_ct.resetOverlayFrom(collision_snapshot);
    } else if (round == 1) {
      if (independent_group_collision_base == nullptr) {
        throw std::logic_error(
            "independent group collision base is not initialized");
      }
      local_ct.resetOverlayFrom(independent_group_collision_base->snapshot);
      for (const auto agent : group) {
        local_ct.enrollPath(agent, stale_paths[agent]);
      }
    }
    // Reset the group's seed for every refinement round.
    const auto random_seed_start =
        SEQUENTIAL_PROFILING ? Time::now() : Time::time_point{};
    local_replanner.resetRandomSeed(base_seed + static_cast<int>(group_idx));
    if (SEQUENTIAL_PROFILING) {
      const auto random_seed_end = Time::now();
      random_seed_setup_ms = std::chrono::duration<double, std::milli>(
                                 random_seed_end - random_seed_start)
                                 .count();
    }

    for (int i : group) {
      const auto clear_start =
          SEQUENTIAL_PROFILING ? Time::now() : Time::time_point{};
      local_ct.clearPath(i, stale_paths[i]);
      if (SEQUENTIAL_PROFILING) {
        const auto clear_end = Time::now();
        local_ct_clear_ms +=
            std::chrono::duration<double, std::milli>(clear_end - clear_start)
                .count();
      }

      const auto replanner_run_start =
          SEQUENTIAL_PROFILING ? Time::now() : Time::time_point{};
      local_replanner.run(i, Q_from, guide_paths[i]);
      if (SEQUENTIAL_PROFILING) {
        const auto replanner_run_end = Time::now();
        replanner_run_ms += std::chrono::duration<double, std::milli>(
                                replanner_run_end - replanner_run_start)
                                .count();
      }

      const auto enroll_start =
          SEQUENTIAL_PROFILING ? Time::now() : Time::time_point{};
      local_ct.enrollPath(i, guide_paths[i]);
      if (SEQUENTIAL_PROFILING) {
        const auto enroll_end = Time::now();
        local_ct_enroll_ms +=
            std::chrono::duration<double, std::milli>(enroll_end - enroll_start)
                .count();
      }
      ++local_ct_enrolls;
    }

    auto processing_ms = 0.0;
    if (SEQUENTIAL_PROFILING) {
      const auto group_end = Time::now();
      processing_ms =
          std::chrono::duration<double, std::milli>(group_end - group_start)
              .count();
    }
    group_random_seed_setup_ms[group_idx] = random_seed_setup_ms;
    group_local_ct_clear_ms[group_idx] = local_ct_clear_ms;
    group_replanner_run_ms[group_idx] = replanner_run_ms;
    group_local_ct_enroll_ms[group_idx] = local_ct_enroll_ms;
    group_local_ct_enroll_count[group_idx] = local_ct_enrolls;
    group_processing_ms[group_idx] = processing_ms;
  };

  if (SEQUENTIAL_PROFILING) {
    const auto rebuild_start =
        profile != nullptr ? Time::now() : Time::time_point{};
    for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
      process_group(group_idx);
    }
    if (profile != nullptr) {
      profile->rebuild_wall_time_ms +=
          std::chrono::duration<double, std::milli>(Time::now() - rebuild_start)
              .count();
    }
  } else {
    if (group_worker_pool == nullptr) {
      const auto worker_count =
          PARALLEL_WORKERS > 0
              ? std::min<std::size_t>(
                    groups.size(), static_cast<std::size_t>(PARALLEL_WORKERS))
              : groups.size();
      effective_parallel_workers = worker_count;
      group_worker_pool = std::make_unique<GroupWorkerPool>(worker_count);
    }
    const auto rebuild_start =
        profile != nullptr ? Time::now() : Time::time_point{};
    group_worker_pool->run(groups.size(), process_group);
    if (profile != nullptr) {
      profile->rebuild_wall_time_ms +=
          std::chrono::duration<double, std::milli>(Time::now() - rebuild_start)
              .count();
    }
  }

  // Aggregate only after all tasks finish to avoid races on profiling
  // counters while preserving one writer per guide_paths entry.
  for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
    random_seed_setup_time_ms += group_random_seed_setup_ms[group_idx];
    local_ct_clear_time_ms += group_local_ct_clear_ms[group_idx];
    replanner_run_time_ms += group_replanner_run_ms[group_idx];
    local_ct_enroll_time_ms += group_local_ct_enroll_ms[group_idx];
    local_ct_enroll_count += group_local_ct_enroll_count[group_idx];
    group_processing_time_ms += group_processing_ms[group_idx];
  }

  // Only another refinement round needs the merged paths in global_ct.
  // On the final round, discard the stale snapshot directly instead of
  // enrolling every new path and immediately clearing it again.
  if (!INTERGROUP_REFINEMENT_SYNC) {
    // global_ct is needed only by round 0. Later rounds retain and update
    // one independent collision-table state per group.
    if (round == 0) {
      for (int i = 0; i < N; ++i) {
        if (global_ct_active[i]) {
          global_ct.clearPath(i, stale_paths[i]);
          global_ct_active[i] = false;
        }
      }
      grouped_snapshot_cleared = true;
    }
  } else if (round + 1 < REFINE_ROUNDS) {
    for (int i = 0; i < N; ++i) {
      if (global_ct_active[i]) {
        global_ct.clearPath(i, stale_paths[i]);
      }
      global_ct.enrollPath(i, guide_paths[i]);
      global_ct_active[i] =
          !guide_paths[i].empty() && guide_paths[i].front() != nullptr;
    }
  } else {
    for (int i = 0; i < N; ++i) {
      if (global_ct_active[i]) {
        global_ct.clearPath(i, stale_paths[i]);
        global_ct_active[i] = false;
      }
    }
    grouped_snapshot_cleared = true;
  }
}

double LocalGuide::get_collision_table_initialization_time_ms() const
{
  return collision_table_initialization_time_ms;
}

double LocalGuide::get_collision_snapshot_build_time_ms() const
{
  return collision_snapshot_build_time_ms;
}

std::size_t LocalGuide::get_replanner_setup_count() const
{
  return replanner_setup_count;
}

double LocalGuide::get_stale_paths_copy_time_ms() const
{
  return stale_paths_copy_time_ms;
}

double LocalGuide::get_random_seed_setup_time_ms() const
{
  return random_seed_setup_time_ms;
}

double LocalGuide::get_local_ct_clear_time_ms() const
{
  return local_ct_clear_time_ms;
}

double LocalGuide::get_replanner_run_time_ms() const
{
  return replanner_run_time_ms;
}

double LocalGuide::get_local_ct_enroll_time_ms() const
{
  return local_ct_enroll_time_ms;
}

std::size_t LocalGuide::get_local_ct_enroll_count() const
{
  return local_ct_enroll_count;
}

double LocalGuide::get_group_processing_time_ms() const
{
  return group_processing_time_ms;
}

std::size_t LocalGuide::get_effective_parallel_workers() const
{
  return effective_parallel_workers;
}
