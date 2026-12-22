#include "../include/local_guide_parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

IndependentGroupCollisionBase::IndependentGroupCollisionBase(
    const Instance *ins)
    : collision_table(ins, true),
      snapshot(ins),
      paths(ins->N),
      active(ins->N, false)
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
  for (auto &worker : workers) worker.join();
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

namespace
{

  int stable_group_seed(const int base_seed, const std::size_t construct_index,
                        const int round, const std::size_t group)
  {
    std::uint64_t value = static_cast<std::uint32_t>(base_seed);
    value ^= (construct_index + 0x9e3779b9ULL) + (value << 6) + (value >> 2);
    value ^= (static_cast<std::uint64_t>(round) + 0x9e3779b9ULL) +
             (value << 6) + (value >> 2);
    value ^= (group + 0x9e3779b9ULL) + (value << 6) + (value >> 2);
    return static_cast<int>(static_cast<std::uint32_t>(value));
  }

}  // namespace

void LocalGuide::prepare_parallel_replanners(const AgentGroups &groups)
{
  if (group_replan_contexts.empty()) {
    group_replan_contexts.resize(groups.size());
  } else if (group_replan_contexts.size() != groups.size()) {
    throw std::runtime_error("LocalGuide group count changed during solve");
  }
  for (std::size_t group = 0; group < groups.size(); ++group) {
    if (groups[group].empty() || group_replan_contexts[group]) continue;
    auto context = std::make_unique<GroupReplanContext>();
    context->local_ct = std::make_unique<CollisionTable>(
        ins, true, false, CollisionTableMode::LOCAL_OVERLAY);
    context->replanner = std::make_unique<SingleAgentReplanner>(
        ins, D, context->local_ct.get(), WINDOW, COLLISION_COST,
        COLLISION_COST_ORDER, base_seed + static_cast<int>(group));
    group_replan_contexts[group] = std::move(context);
  }
}

void LocalGuide::construct_parallel_round(
    const Config &Q_from, const AgentGroups &groups,
    const std::vector<std::uint8_t> &is_at_goal, const int round)
{
  auto stale_paths = guide_paths;
  if (INTERGROUP_REFINEMENT_SYNC || round == 0) {
    const auto snapshot_start = Time::now();
    collision_snapshot.reset(global_ct, stale_paths, global_ct_active);
    collision_snapshot_build_time_ms +=
        std::chrono::duration<double, std::milli>(Time::now() - snapshot_start)
            .count();
  }

  std::vector<double> setup_times(groups.size(), 0.0);
  std::vector<double> replan_times(groups.size(), 0.0);
  std::vector<double> processing_times(groups.size(), 0.0);
  const auto process_group = [&](const std::size_t group_index) {
    const auto &group = groups[group_index];
    if (group.empty()) return;
    const auto processing_start = Time::now();
    auto &context = *group_replan_contexts[group_index];
    auto &local_ct = *context.local_ct;
    auto &replanner = *context.replanner;
    const auto setup_start = Time::now();
    if (INTERGROUP_REFINEMENT_SYNC || round == 0) {
      local_ct.resetOverlayFrom(collision_snapshot);
    } else {
      local_ct.resetOverlayFrom(independent_group_collision_base->snapshot);
      for (const auto agent : group) {
        if (CLEAR_GOAL_FIRST && is_at_goal[agent]) continue;
        if (!stale_paths[agent].empty() &&
            stale_paths[agent].front() != nullptr) {
          local_ct.enrollPath(agent, stale_paths[agent]);
        }
      }
    }
    setup_times[group_index] =
        std::chrono::duration<double, std::milli>(Time::now() - setup_start)
            .count();
    replanner.resetRandomSeed(
        stable_group_seed(base_seed, construct_count, round, group_index));

    const auto replan_start = Time::now();
    for (const auto agent : group) {
      if (CLEAR_GOAL_FIRST && is_at_goal[agent]) continue;
      if (NUM_REFINE == 0 &&
          guide_paths[agent][0] != guide_paths[agent].back()) {
        continue;
      }
      local_ct.clearPath(agent, stale_paths[agent]);
      replanner.run(agent, Q_from, guide_paths[agent], DETERMINISTIC);
      local_ct.enrollPath(agent, guide_paths[agent]);
    }
    replan_times[group_index] =
        std::chrono::duration<double, std::milli>(Time::now() - replan_start)
            .count();
    processing_times[group_index] = std::chrono::duration<double, std::milli>(
                                        Time::now() - processing_start)
                                        .count();
  };

  if (SEQUENTIAL_PROFILING) {
    effective_parallel_workers = 1;
    for (std::size_t group = 0; group < groups.size(); ++group) {
      process_group(group);
    }
  } else {
    if (group_worker_pool == nullptr) {
      const auto requested =
          PARALLEL_WORKERS > 0
              ? std::min<std::size_t>(groups.size(), PARALLEL_WORKERS)
              : groups.size();
      effective_parallel_workers = std::max<std::size_t>(1, requested);
      group_worker_pool =
          std::make_unique<GroupWorkerPool>(effective_parallel_workers);
    }
    group_worker_pool->run(groups.size(), process_group);
  }

  for (std::size_t group = 0; group < groups.size(); ++group) {
    collision_table_setup_time_ms += setup_times[group];
    replanner_run_time_ms += replan_times[group];
    group_processing_time_ms += processing_times[group];
  }

  // Merge only at the round barrier; workers never mutate global_ct.
  for (int agent = 0; agent < N; ++agent) {
    if (global_ct_active[agent]) {
      global_ct.clearPath(agent, stale_paths[agent]);
      global_ct_active[agent] = false;
    }
  }
  for (int agent = 0; agent < N; ++agent) {
    if (CLEAR_GOAL_FIRST && is_at_goal[agent]) continue;
    if (guide_paths[agent].empty() || guide_paths[agent].front() == nullptr) {
      continue;
    }
    global_ct.enrollPath(agent, guide_paths[agent]);
    global_ct_active[agent] = true;
  }
}

double LocalGuide::get_grouping_time_ms() const { return grouping_time_ms; }

double LocalGuide::get_collision_snapshot_build_time_ms() const
{
  return collision_snapshot_build_time_ms;
}

double LocalGuide::get_collision_table_setup_time_ms() const
{
  return collision_table_setup_time_ms;
}

double LocalGuide::get_replanner_run_time_ms() const
{
  return replanner_run_time_ms;
}

double LocalGuide::get_group_processing_time_ms() const
{
  return group_processing_time_ms;
}

std::size_t LocalGuide::get_effective_parallel_workers() const
{
  return effective_parallel_workers;
}
