#include <cassert>
#include <local_guide.hpp>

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
  LocalGuide::WINDOW = 6;
  LocalGuide::REFINE_ROUNDS = 2;
  LocalGuide::VORONOI_GROUPS = 4;
  LocalGuide::LLOYD_ITERATIONS = 3;

  for (const auto mode :
       {LocalGuideGrouping::VORONOI, LocalGuideGrouping::DYNAMIC_VORONOI,
        LocalGuideGrouping::EUCLIDEAN_VORONOI}) {
    LocalGuide::GROUPING = mode;
    for (const auto centroid : {LocalGuideLloydCentroid::REGION_AREA,
                                LocalGuideLloydCentroid::AGENT_DENSITY}) {
      LocalGuide::LLOYD_CENTROID = centroid;
      for (const int workers : {1, 3}) {
        LocalGuide::PARALLEL_WORKERS = workers;
        LocalGuide reference(&ins, &distances, 17);
        LocalGuide lookahead(&ins, &distances, 17);
        Vertices initial_sites;
        std::vector<int> initial_owner;

        for (int step = 0; step < 3; ++step) {
          const auto& current = step == 0 ? ins.starts : moved_positions;
          LocalGuide::GROUPING_LOOKAHEAD = 0;
          reference.build_configured_groups(current, *ins.G);
          if (step == 0) {
            initial_sites = reference.voronoi_sites;
            initial_owner = reference.voronoi_owner;
          }

          // Overlapping LG predictions are valid membership positions.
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
          lookahead.construct(current);

          assert(lookahead.voronoi_sites == reference.voronoi_sites);
          assert(lookahead.voronoi_owner == reference.voronoi_owner);
          assert(lookahead.MT == reference.MT);
          assert(lookahead.get_effective_parallel_workers() ==
                 static_cast<std::size_t>(workers));
          if (mode == LocalGuideGrouping::VORONOI) {
            assert(lookahead.voronoi_sites == initial_sites);
            assert(lookahead.voronoi_owner == initial_owner);
          }
          const auto groups = lookahead.get_current_groups();
          assert(groups.size() == 4);
          std::vector<int> seen(ins.N, 0);
          for (std::size_t group = 0; group < groups.size(); ++group) {
            for (const int agent : groups[group]) {
              ++seen[agent];
              assert(static_cast<int>(group) ==
                     reference.voronoi_owner[expected_positions[agent]->id]);
            }
          }
          for (const int count : seen) assert(count == 1);
        }
      }
    }
  }
  return 0;
}
