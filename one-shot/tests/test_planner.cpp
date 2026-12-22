#include <cassert>
#include <lacam.hpp>
#include <planner.hpp>
#include <post_processing.hpp>

int main()
{
  {
    const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
    const auto map_filename = "../assets/random-32-32-10.map";
    const auto ins = Instance(scen_filename, map_filename, 3);
    const auto deadline = Deadline(200);
    auto solution = solve(ins, 0, &deadline);
    assert(is_feasible_solution(ins, solution));
  }

  {
    const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
    const auto map_filename = "../assets/random-32-32-10.map";
    const auto ins = Instance(scen_filename, map_filename, 3);
    const auto deadline = Deadline(1000);
    LocalGuide::ON = true;
    LocalGuide::PARALLEL_STALE_REBUILD = false;
    LocalGuide::SAVE = false;
    LocalGuide::SAVE_GROUPS = true;
    LocalGuide::SAVE_GROUP_SIZES = true;

    auto result = solve_with_timing(ins, 0, &deadline);
    assert(is_feasible_solution(ins, result.solution));
    assert(result.lacam->local_guide.get_history_size() == 0);
    assert(result.lacam->local_guide.get_groups_history_size() ==
           static_cast<int>(result.solution.size()) - 1);
    for (int step = 0;
         step < result.lacam->local_guide.get_groups_history_size(); ++step) {
      const auto& groups =
          result.lacam->local_guide.get_groups_at_step(step);
      assert(groups.size() == 1);
      assert(groups.front().size() == static_cast<std::size_t>(ins.N));
      for (int agent = 0; agent < ins.N; ++agent) {
        assert(groups.front()[agent] == agent);
      }
    }
    assert(result.lacam->local_guide.get_group_sizes_history_size() ==
           result.lacam->pibt.get_call_count());
    for (std::size_t construct = 0;
         construct <
         result.lacam->local_guide.get_group_sizes_history_size();
         ++construct) {
      const auto& group_sizes =
          result.lacam->local_guide.get_group_sizes_at_construct(construct);
      assert(group_sizes.size() == 1);
      assert(group_sizes.front() == static_cast<std::size_t>(ins.N));
    }
    delete result.lacam;
  }

  return 0;
}
