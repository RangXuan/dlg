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

  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::REFINE_ROUNDS = 1;
  LocalGuide::GROUPING = LocalGuideGrouping::EUCLIDEAN_VORONOI;
  LocalGuide::VORONOI_GROUPS = 3;
  LocalGuide::LLOYD_ITERATIONS = 2;
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::REGION_AREA;
  LocalGuide::SAVE_VORONOI_SITES = true;
  LocalGuide::SAVE_VORONOI_OWNERS = true;

  auto result = solve_with_timing(ins, 0, &deadline, 0);
  assert(!result.solution.empty());
  assert(is_feasible_solution(ins, result.solution));

  const auto& local_guide = result.lacam->local_guide;
  assert(local_guide.get_voronoi_sites_history_size() ==
         static_cast<int>(result.solution.size()) - 1);
  for (int step = 0; step < local_guide.get_voronoi_sites_history_size();
       ++step) {
    const auto owners = local_guide.get_voronoi_owners_at_step(step);
    assert(owners.size() == ins.G->V.size());
    const auto& groups = local_guide.get_groups_at_step(step);
    for (size_t group = 0; group < groups.size(); ++group) {
      for (const int agent : groups[group]) {
        const auto* position = result.solution[step][agent];
        assert(owners[position->id].group_index == static_cast<int>(group));
      }
    }
  }

  const std::string output_name =
      "/tmp/lg-playground-euclidean-voronoi-result.txt";
  make_log(ins, result.solution, output_name, 0.0, map_filename, 0, false,
           &local_guide);
  std::ifstream output(output_name);
  const std::string contents((std::istreambuf_iterator<char>(output)),
                             std::istreambuf_iterator<char>());
  assert(contents.find("local_guidance_voronoi_sites=\n") !=
         std::string::npos);
  assert(contents.find("local_guidance_voronoi_owners=\n") !=
         std::string::npos);
  assert(contents.find("step0:\nsite0:") != std::string::npos);
  assert(contents.find("step0:\ncell") != std::string::npos);
  std::remove(output_name.c_str());

  delete result.lacam;
  return 0;
}
