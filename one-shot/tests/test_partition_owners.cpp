#include <cassert>
#include <cstdio>
#include <fstream>
#include <lacam.hpp>
#include <planner.hpp>
#include <post_processing.hpp>

int main()
{
  const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
  const auto map_filename = "../assets/random-32-32-10.map";
  const auto ins = Instance(scen_filename, map_filename, 3);
  const auto deadline = Deadline(1000);

  LocalGuide::ON = true;
  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::REFINE_ROUNDS = 1;
  LocalGuide::GROUPING = LocalGuideGrouping::GRID_4X4;
  LocalGuide::GROUPING_LOOKAHEAD = 0;
  LocalGuide::SAVE = false;
  LocalGuide::SAVE_GROUPS = false;
  LocalGuide::SAVE_GROUP_SIZES = false;
  LocalGuide::SAVE_VORONOI_SITES = false;
  LocalGuide::SAVE_VORONOI_OWNERS = false;
  LocalGuide::SAVE_PARTITION_OWNERS = true;

  auto result = solve_with_timing(ins, 0, &deadline, 0);
  assert(!result.solution.empty());
  assert(is_feasible_solution(ins, result.solution));

  const auto& local_guide = result.lacam->local_guide;
  assert(local_guide.partition_is_static());
  assert(local_guide.get_partition_owners_history_size() == 1);
  assert(local_guide.get_groups_history_size() ==
         static_cast<int>(result.solution.size()) - 1);
  const auto owners = local_guide.get_partition_owners_at_step(0);
  assert(owners.size() == ins.G->V.size());
  for (std::size_t id = 0; id < owners.size(); ++id) {
    const auto* vertex = ins.G->V[id];
    const auto& owner = owners[id];
    const int col = static_cast<int>(
        static_cast<long long>(vertex->x) * 4 / ins.G->width);
    const int row = static_cast<int>(
        static_cast<long long>(vertex->y) * 4 / ins.G->height);
    assert(owner.vertex_index == vertex->index);
    assert(owner.x == vertex->x);
    assert(owner.y == vertex->y);
    assert(owner.group_index == row * 4 + col);
  }
  for (int step = 0; step < local_guide.get_groups_history_size(); ++step) {
    const auto& groups = local_guide.get_groups_at_step(step);
    assert(groups.size() == 16);
    for (std::size_t group = 0; group < groups.size(); ++group) {
      for (const int agent : groups[group]) {
        const auto* position = result.solution[step][agent];
        assert(owners[position->id].group_index == static_cast<int>(group));
      }
    }
  }

  const std::string output_name =
      "/tmp/lg-playground-grid-partition-owners-result.txt";
  make_log(ins, result.solution, output_name, 0.0, map_filename, 0, false,
           &local_guide);
  std::ifstream output(output_name);
  const std::string contents((std::istreambuf_iterator<char>(output)),
                             std::istreambuf_iterator<char>());
  assert(contents.find("lg_grouping=grid_4x4\n") != std::string::npos);
  assert(contents.find("local_guidance_partition_owners=\n") !=
         std::string::npos);
  assert(contents.find("local_guidance_groups=\n") != std::string::npos);
  assert(contents.find(
             "group_history_size=" +
             std::to_string(result.solution.size() - 1) + "\n") !=
         std::string::npos);
  assert(contents.find("step0:\ngroup0:") != std::string::npos);
  assert(contents.find("partition_grouping=grid_4x4\n") !=
         std::string::npos);
  assert(contents.find("partition_static=1\n") != std::string::npos);
  assert(contents.find("partition_owner_history_size=1\nstep0:\ncell") !=
         std::string::npos);
  std::remove(output_name.c_str());

  delete result.lacam;
  return 0;
}
