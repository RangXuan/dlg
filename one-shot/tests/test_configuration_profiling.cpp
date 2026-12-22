#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

#include <lacam.hpp>
#include <planner.hpp>
#include <post_processing.hpp>

namespace {
void assert_valid_profiles(const LaCAM& lacam, const bool distributed,
                           const std::size_t expected_groups,
                           const std::size_t expected_workers)
{
  const auto& profiles = lacam.configuration_profiles;
  assert(profiles.size() == lacam.pibt.get_call_count());
  assert(!profiles.empty());
  for (std::size_t attempt = 0; attempt < profiles.size(); ++attempt) {
    const auto& profile = profiles[attempt];
    assert(profile.attempt_index == attempt);
    assert(profile.distributed == distributed);
    assert(profile.initialization_time_ms >= 0.0);
    assert(profile.lg_rebuild_wall_time_ms >= 0.0);
    assert(profile.lg_other_time_ms >= 0.0);
    assert(profile.lg_total_time_ms >= 0.0);
    assert(profile.lg_to_pibt_time_ms >= 0.0);
    assert(profile.pibt_time_ms >= 0.0);
    assert(profile.attempt_total_time_ms >= profile.pibt_time_ms);
    assert(profile.group_count == expected_groups);
    assert(profile.nonempty_group_count > 0);
    assert(profile.worker_count == expected_workers);
  }
}
}  // namespace

int main()
{
  const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
  const auto map_filename = "../assets/random-32-32-10.map";

  LocalGuide::ON = true;
  LocalGuide::SEQUENTIAL_PROFILING = false;
  LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
  LocalGuide::PARALLEL_WORKERS = 0;
  LocalGuide::REFINE_ROUNDS = 2;
  LocalGuide::GROUPING = LocalGuideGrouping::GRID_2X2;
  LocalGuide::GROUPING_LOOKAHEAD = 0;
  LocalGuide::SAVE = false;
  LocalGuide::SAVE_GROUPS = false;
  LocalGuide::SAVE_GROUP_SIZES = false;
  LocalGuide::SAVE_VORONOI_SITES = false;
  LocalGuide::SAVE_VORONOI_OWNERS = false;
  LaCAM::PROFILE_CONFIGURATION = true;

  LocalGuide::PARALLEL_STALE_REBUILD = false;
  const auto centralized_ins = Instance(scen_filename, map_filename, 3);
  const auto centralized_deadline = Deadline(1000);
  auto centralized =
      solve_with_timing(centralized_ins, 0, &centralized_deadline, 0);
  assert(!centralized.solution.empty());
  assert(is_feasible_solution(centralized_ins, centralized.solution));
  assert_valid_profiles(*centralized.lacam, false, 1, 1);
  delete centralized.lacam;

  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::PARALLEL_WORKERS = 2;
  const auto distributed_ins = Instance(scen_filename, map_filename, 3);
  const auto distributed_deadline = Deadline(1000);
  auto distributed =
      solve_with_timing(distributed_ins, 0, &distributed_deadline, 0);
  assert(!distributed.solution.empty());
  assert(is_feasible_solution(distributed_ins, distributed.solution));
  assert_valid_profiles(*distributed.lacam, true, 4, 2);

  const std::string output_name =
      "/tmp/lg-playground-configuration-profile.csv";
  assert(distributed.lacam->write_configuration_profiles(output_name));
  std::ifstream output(output_name);
  const std::string contents((std::istreambuf_iterator<char>(output)),
                             std::istreambuf_iterator<char>());
  assert(contents.find("mode,attempt,h_depth,l_depth,initialization_ms,") == 0);
  assert(contents.find("\ndistributed,0,") != std::string::npos);
  std::remove(output_name.c_str());
  delete distributed.lacam;

  LaCAM::PROFILE_CONFIGURATION = false;
  LocalGuide::PARALLEL_WORKERS = 0;
  return 0;
}
