#include <cassert>
#include <cstdio>
#include <fstream>
#include <lacam.hpp>
#include <planner.hpp>
#include <post_processing.hpp>

namespace {
bool same_solution_vertices(const Solution& lhs, const Solution& rhs)
{
  if (lhs.size() != rhs.size()) return false;
  for (std::size_t t = 0; t < lhs.size(); ++t) {
    if (lhs[t].size() != rhs[t].size()) return false;
    for (std::size_t i = 0; i < lhs[t].size(); ++i) {
      if (lhs[t][i]->id != rhs[t][i]->id) return false;
    }
  }
  return true;
}

bool collision_table_is_empty(const CollisionTable& collision_table)
{
  for (const auto& vertex_times : collision_table.body) {
    for (const auto& agents : vertex_times) {
      if (!agents.empty()) return false;
    }
  }
  for (const auto& goals : collision_table.body_last) {
    if (!goals.empty()) return false;
  }
  return true;
}
}  // namespace

int main()
{
  const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
  const auto map_filename = "../assets/random-32-32-10.map";
  const auto ins = Instance(scen_filename, map_filename, 3);
  const auto deadline = Deadline(1000);

  LocalGuide::ON = true;
  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::SEQUENTIAL_PROFILING = true;
  LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
  LocalGuide::PARALLEL_WORKERS = 0;
  LocalGuide::REFINE_ROUNDS = 2;
  LocalGuide::GROUPING = LocalGuideGrouping::GRID_2X2;
  LocalGuide::GROUPING_LOOKAHEAD = 0;

  auto result = solve_with_timing(ins, 0, &deadline, 0);
  assert(!result.solution.empty());
  assert(is_feasible_solution(ins, result.solution));

  const auto& local_guide = result.lacam->local_guide;
  assert(local_guide.group_worker_pool == nullptr);
  assert(local_guide.get_effective_parallel_workers() == 1);
  assert(local_guide.group_replan_contexts.size() == 4);
  std::size_t active_contexts = 0;
  for (const auto& context : local_guide.group_replan_contexts) {
    if (context != nullptr) ++active_contexts;
  }
  assert(local_guide.get_replanner_setup_count() == active_contexts);
  assert(active_contexts > 0);
  assert(local_guide.get_collision_table_initialization_time_ms() >= 0.0);
  assert(local_guide.get_collision_snapshot_build_time_ms() >= 0.0);
  assert(local_guide.get_stale_paths_copy_time_ms() >= 0.0);
  assert(local_guide.get_random_seed_setup_time_ms() >= 0.0);
  assert(local_guide.get_local_ct_clear_time_ms() >= 0.0);
  assert(local_guide.get_replanner_run_time_ms() > 0.0);
  assert(local_guide.get_local_ct_enroll_time_ms() >= 0.0);
  assert(local_guide.get_local_ct_enroll_count() > 0);
  assert(local_guide.get_group_processing_time_ms() >=
         local_guide.get_replanner_run_time_ms());

  const std::string output_name =
      "/tmp/lg-playground-sequential-profiling-result.txt";
  make_log(ins, result.solution, output_name, 0.0, map_filename, 0, false,
           &local_guide);
  std::ifstream output(output_name);
  const std::string contents((std::istreambuf_iterator<char>(output)),
                             std::istreambuf_iterator<char>());
  assert(contents.find("lg_sequential_profiling=true\n") != std::string::npos);
  assert(contents.find("lg_intergroup_refinement_sync=1\n") !=
         std::string::npos);
  assert(contents.find("lg_parallel_workers_requested=0\n") !=
         std::string::npos);
  assert(contents.find("lg_parallel_workers_effective=1\n") !=
         std::string::npos);
  assert(contents.find("lg_replanner_run_time_ms=") != std::string::npos);
  assert(contents.find("lg_collision_snapshot_build_time_ms=") !=
         std::string::npos);
  assert(contents.find("lg_group_processing_time_ms=") != std::string::npos);
  std::remove(output_name.c_str());

  const auto sequential_solution = result.solution;
  delete result.lacam;

  // The persistent worker pool must preserve the grouped stale-snapshot
  // algorithm used by sequential profiling.
  LocalGuide::SEQUENTIAL_PROFILING = false;
  const auto parallel_ins = Instance(scen_filename, map_filename, 3);
  const auto parallel_deadline = Deadline(1000);
  auto parallel_result =
      solve_with_timing(parallel_ins, 0, &parallel_deadline, 0);
  assert(same_solution_vertices(parallel_result.solution,
                                sequential_solution));
  assert(is_feasible_solution(parallel_ins, parallel_result.solution));
  assert(parallel_result.lacam->local_guide.get_effective_parallel_workers() ==
         parallel_result.lacam->local_guide.current_groups.size());
  delete parallel_result.lacam;

  // Without intergroup synchronization, round 1 and later must retain only
  // each group's local collision state. Sequential profiling and the worker
  // pool must still execute the same grouped algorithm.
  LocalGuide::INTERGROUP_REFINEMENT_SYNC = false;
  LocalGuide::SEQUENTIAL_PROFILING = true;
  LocalGuide::REFINE_ROUNDS = 3;
  const auto independent_sequential_ins =
      Instance(scen_filename, map_filename, 3);
  const auto independent_sequential_deadline = Deadline(1000);
  auto independent_sequential_result = solve_with_timing(
      independent_sequential_ins, 0, &independent_sequential_deadline, 0);
  assert(!independent_sequential_result.solution.empty());
  assert(is_feasible_solution(independent_sequential_ins,
                              independent_sequential_result.solution));
  assert(collision_table_is_empty(
      independent_sequential_result.lacam->local_guide.global_ct));
  for (const auto active :
       independent_sequential_result.lacam->local_guide.global_ct_active) {
    assert(!active);
  }

  const std::string independent_output_name =
      "/tmp/lg-playground-independent-groups-result.txt";
  make_log(independent_sequential_ins,
           independent_sequential_result.solution, independent_output_name,
           0.0, map_filename, 0, false,
           &independent_sequential_result.lacam->local_guide);
  std::ifstream independent_output(independent_output_name);
  const std::string independent_contents(
      (std::istreambuf_iterator<char>(independent_output)),
      std::istreambuf_iterator<char>());
  assert(independent_contents.find("lg_intergroup_refinement_sync=0\n") !=
         std::string::npos);
  std::remove(independent_output_name.c_str());

  const auto independent_sequential_solution =
      independent_sequential_result.solution;
  delete independent_sequential_result.lacam;

  LocalGuide::SEQUENTIAL_PROFILING = false;
  LocalGuide::PARALLEL_WORKERS = 2;
  const auto independent_parallel_ins =
      Instance(scen_filename, map_filename, 3);
  const auto independent_parallel_deadline = Deadline(1000);
  auto independent_parallel_result = solve_with_timing(
      independent_parallel_ins, 0, &independent_parallel_deadline, 0);
  assert(same_solution_vertices(independent_parallel_result.solution,
                                independent_sequential_solution));
  assert(is_feasible_solution(independent_parallel_ins,
                              independent_parallel_result.solution));
  assert(collision_table_is_empty(
      independent_parallel_result.lacam->local_guide.global_ct));
  assert(independent_parallel_result.lacam->local_guide
             .get_effective_parallel_workers() == 2);
  delete independent_parallel_result.lacam;

  // A requested worker count larger than the group count is capped.
  LocalGuide::PARALLEL_WORKERS = 10;
  const auto capped_parallel_ins =
      Instance(scen_filename, map_filename, 3);
  const auto capped_parallel_deadline = Deadline(1000);
  auto capped_parallel_result = solve_with_timing(
      capped_parallel_ins, 0, &capped_parallel_deadline, 0);
  assert(!capped_parallel_result.solution.empty());
  assert(is_feasible_solution(capped_parallel_ins,
                              capped_parallel_result.solution));
  assert(capped_parallel_result.lacam->local_guide
             .get_effective_parallel_workers() ==
         capped_parallel_result.lacam->local_guide.current_groups.size());
  delete capped_parallel_result.lacam;

  LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
  LocalGuide::PARALLEL_WORKERS = 0;
  return 0;
}
