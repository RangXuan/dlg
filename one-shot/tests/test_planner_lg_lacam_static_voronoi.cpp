#include <cassert>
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
  LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
  LocalGuide::VORONOI_GROUPS = 3;
  LocalGuide::LLOYD_ITERATIONS = 3;
  // Static Voronoi must ignore this and use region-area centroids.
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;
  LocalGuide::SAVE_VORONOI_SITES = true;
  LocalGuide::SAVE_VORONOI_OWNERS = true;

  auto result = solve_with_timing(ins, 0, &deadline, 0);
  assert(!result.solution.empty());
  assert(is_feasible_solution(ins, result.solution));

  const auto& local_guide = result.lacam->local_guide;
  const int history_size = local_guide.get_voronoi_sites_history_size();
  assert(history_size == static_cast<int>(result.solution.size()) - 1);
  assert(history_size > 0);

  const auto& initial_sites = local_guide.get_voronoi_sites_at_step(0);
  const auto initial_owners = local_guide.get_voronoi_owners_at_step(0);
  assert(initial_sites.size() == 3);
  assert(initial_owners.size() == ins.G->V.size());

  for (int step = 0; step < history_size; ++step) {
    const auto& sites = local_guide.get_voronoi_sites_at_step(step);
    assert(sites.size() == initial_sites.size());
    for (std::size_t group = 0; group < sites.size(); ++group) {
      assert(sites[group].group_index == initial_sites[group].group_index);
      assert(sites[group].vertex_index == initial_sites[group].vertex_index);
      assert(sites[group].x == initial_sites[group].x);
      assert(sites[group].y == initial_sites[group].y);
    }

    const auto owners = local_guide.get_voronoi_owners_at_step(step);
    assert(owners.size() == initial_owners.size());
    for (std::size_t vertex = 0; vertex < owners.size(); ++vertex) {
      assert(owners[vertex].vertex_index ==
             initial_owners[vertex].vertex_index);
      assert(owners[vertex].group_index == initial_owners[vertex].group_index);
    }

    const auto& groups = local_guide.get_groups_at_step(step);
    for (std::size_t group = 0; group < groups.size(); ++group) {
      for (const int agent : groups[group]) {
        const auto* position = result.solution[step][agent];
        assert(owners[position->id].group_index == static_cast<int>(group));
      }
    }
  }

  delete result.lacam;
  return 0;
}
