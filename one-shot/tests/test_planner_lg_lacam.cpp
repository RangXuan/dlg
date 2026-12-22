#include <cassert>
#include <cstdio>
#include <fstream>
#include <lacam.hpp>
#include <numeric>
#include <planner.hpp>
#include <post_processing.hpp>

int main()
{
  const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
  const auto map_filename = "../assets/random-32-32-10.map";
  const auto ins = Instance(scen_filename, map_filename, 3);
  const auto deadline = Deadline(1000);

  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::REFINE_ROUNDS = 2;
  LocalGuide::GROUPING = LocalGuideGrouping::DYNAMIC_VORONOI;
  LocalGuide::VORONOI_GROUPS = 3;
  LocalGuide::LLOYD_ITERATIONS = 0;
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;
  LocalGuide::SAVE_GROUP_SIZES = true;
  LocalGuide::SAVE_VORONOI_SITES = true;
  LocalGuide::SAVE_VORONOI_OWNERS = true;
  LocalGuide::SAVE_PARTITION_OWNERS = true;

  auto result = solve_with_timing(ins, 0, &deadline, 0);
  assert(!result.solution.empty());
  assert(is_feasible_solution(ins, result.solution));
  assert(result.lacam->pibt.get_call_count() > 0);

  const auto& local_guide = result.lacam->local_guide;
  const auto groups = local_guide.get_current_groups();
  assert(groups.size() == 3);
  std::vector<int> group_memberships(ins.N, 0);
  for (const auto& group : groups) {
    for (const int agent : group) ++group_memberships[agent];
  }
  for (const int memberships : group_memberships) assert(memberships == 1);
  assert(local_guide.get_voronoi_sites_history_size() ==
         static_cast<int>(result.solution.size()) - 1);
  for (int step = 0; step < local_guide.get_voronoi_sites_history_size();
       ++step) {
    const auto& sites = local_guide.get_voronoi_sites_at_step(step);
    assert(sites.size() == 3);
    for (size_t group_index = 0; group_index < sites.size(); ++group_index) {
      const auto& site = sites[group_index];
      assert(site.group_index == group_index);
      const auto* vertex = ins.G->U[site.vertex_index];
      assert(vertex != nullptr);
      assert(vertex->x == site.x);
      assert(vertex->y == site.y);
    }

    const auto owners = local_guide.get_voronoi_owners_at_step(step);
    assert(owners.size() == ins.G->V.size());
    for (const auto* vertex : ins.G->V) {
      const auto& owner = owners[vertex->id];
      assert(owner.vertex_index == vertex->index);
      assert(owner.x == vertex->x);
      assert(owner.y == vertex->y);
      assert(0 <= owner.group_index && owner.group_index < 3);
    }

    const auto& step_groups = local_guide.get_groups_at_step(step);
    for (size_t group = 0; group < step_groups.size(); ++group) {
      for (const int agent : step_groups[group]) {
        const auto* position = result.solution[step][agent];
        assert(owners[position->id].group_index == static_cast<int>(group));
      }
    }
  }
  assert(local_guide.get_replanner_setup_count() == 3);
  assert(local_guide.get_local_ct_enroll_time_ms() >= 0.0);
  assert(local_guide.get_local_ct_enroll_count() > 0);
  assert(local_guide.get_group_sizes_history_size() ==
         result.lacam->pibt.get_call_count());
  for (std::size_t construct = 0;
       construct < local_guide.get_group_sizes_history_size(); ++construct) {
    const auto& group_sizes =
        local_guide.get_group_sizes_at_construct(construct);
    assert(group_sizes.size() == 3);
    assert(std::accumulate(group_sizes.begin(), group_sizes.end(),
                           std::size_t{0}) == static_cast<std::size_t>(ins.N));
  }

  const std::string output_name = "/tmp/lg-playground-voronoi-sites-result.txt";
  make_log(ins, result.solution, output_name, 0.0, map_filename, 0, false,
           &local_guide, -1.0, {},
           static_cast<long long>(result.lacam->pibt.get_call_count()));
  std::ifstream output(output_name);
  const std::string contents((std::istreambuf_iterator<char>(output)),
                             std::istreambuf_iterator<char>());
  assert(contents.find("local_guidance_voronoi_sites=\n") != std::string::npos);
  assert(contents.find("local_guidance_group_sizes=\n") != std::string::npos);
  assert(contents.find("group_size_history_size=" +
                       std::to_string(result.lacam->pibt.get_call_count()) +
                       "\n") != std::string::npos);
  assert(contents.find("construct0:") != std::string::npos);
  assert(contents.find("pibt_calls=" +
                       std::to_string(result.lacam->pibt.get_call_count()) +
                       "\n") != std::string::npos);
  assert(contents.find("site_history_size=" +
                       std::to_string(result.solution.size() - 1)) !=
         std::string::npos);
  assert(contents.find("step0:\nsite0:") != std::string::npos);
  assert(contents.find("local_guidance_voronoi_owners=\n") !=
         std::string::npos);
  assert(contents.find("lg_grouping=dynamic_voronoi\n") != std::string::npos);
  assert(contents.find("local_guidance_partition_owners=\n") !=
         std::string::npos);
  assert(contents.find("partition_grouping=dynamic_voronoi\n") !=
         std::string::npos);
  assert(contents.find("partition_static=0\n") != std::string::npos);
  assert(contents.find("partition_owner_history_size=" +
                       std::to_string(result.solution.size() - 1) + "\n") !=
         std::string::npos);
  assert(contents.find("owner_history_size=" +
                       std::to_string(result.solution.size() - 1)) !=
         std::string::npos);
  const auto* first_vertex = ins.G->V.front();
  const auto first_cell_record = "\ncell" +
                                 std::to_string(first_vertex->index) + ":" +
                                 std::to_string(first_vertex->x) + "," +
                                 std::to_string(first_vertex->y) + ",";
  assert(contents.find(first_cell_record) != std::string::npos);
  std::remove(output_name.c_str());

  delete result.lacam;
  return 0;
}
