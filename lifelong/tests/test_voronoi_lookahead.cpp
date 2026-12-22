#include <cassert>
#include <local_guide.hpp>
#include <numeric>

int main()
{
  const Instance ins("../assets/empty-8-8.map",
                     std::vector<int>{0, 7, 9, 14, 49, 54, 56, 63},
                     std::vector<int>{63, 56, 54, 49, 14, 9, 7, 0});
  DistTable distances(ins);
  const Config moved_positions{ins.G->U[1],  ins.G->U[6],  ins.G->U[10],
                               ins.G->U[13], ins.G->U[50], ins.G->U[53],
                               ins.G->U[57], ins.G->U[62]};
  LocalGuide::ON = true;
  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::SEQUENTIAL_PROFILING = false;
  LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
  LocalGuide::CLEAR_GOAL_FIRST = false;
  LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
  LocalGuide::WINDOW = 6;
  LocalGuide::NUM_REFINE = 2;
  LocalGuide::VORONOI_GROUPS = 4;
  LocalGuide::LLOYD_ITERATIONS = 3;
  std::vector<int> order(ins.N);
  std::iota(order.rbegin(), order.rend(), 0);

  for (const int workers : {1, 3}) {
    LocalGuide::PARALLEL_WORKERS = workers;
    LocalGuide reference(&ins, &distances, 17);
    LocalGuide lookahead(&ins, &distances, 17);
    LocalGuide::GROUPING_LOOKAHEAD = 0;
    reference.build_configured_groups(ins.starts, *ins.G);
    const auto initial_sites = reference.get_static_voronoi_sites();
    const auto initial_owner = reference.get_static_voronoi_owner();

    for (int step = 0; step < 3; ++step) {
      const auto& current = step == 0 ? ins.starts : moved_positions;
      std::vector<Path> paths(ins.N, Path(LocalGuide::WINDOW, nullptr));
      Config expected_positions(ins.N, ins.G->U[27]);
      for (std::size_t agent = 0; agent < ins.N; ++agent) {
        paths[agent][0] = current[agent];
        paths[agent][3] = expected_positions[agent];
      }
      if (step == 2) {
        paths[0][3] = nullptr;
        expected_positions[0] = current[0];
      }
      lookahead.set_guide_paths(paths);
      LocalGuide::GROUPING_LOOKAHEAD = 3;
      lookahead.construct(current, order);

      assert(lookahead.get_static_voronoi_sites() == initial_sites);
      assert(lookahead.get_static_voronoi_owner() == initial_owner);
      assert(lookahead.MT == reference.MT);
      assert(lookahead.get_effective_parallel_workers() ==
             static_cast<std::size_t>(workers));
      const auto groups = lookahead.get_current_groups();
      assert(groups.size() == 4);
      std::vector<int> seen(ins.N, 0);
      for (std::size_t group = 0; group < groups.size(); ++group) {
        for (const int agent : groups[group]) {
          ++seen[agent];
          assert(static_cast<int>(group) ==
                 initial_owner[expected_positions[agent]->id]);
        }
      }
      for (const int count : seen) assert(count == 1);
    }

    // A later lifelong cycle receives the existing static partition.
    LocalGuide next_cycle(&ins, &distances, 17);
    next_cycle.set_static_voronoi_partition(initial_sites, initial_owner);
    next_cycle.set_guide_paths(
        std::vector<Path>(ins.N, Path(LocalGuide::WINDOW, ins.G->U[27])));
    const auto groups =
        next_cycle.build_configured_groups(moved_positions, *ins.G);
    assert(next_cycle.get_static_voronoi_sites() == initial_sites);
    assert(next_cycle.get_static_voronoi_owner() == initial_owner);
    assert(groups[initial_owner[ins.G->U[27]->id]].size() == ins.N);
  }
  return 0;
}
