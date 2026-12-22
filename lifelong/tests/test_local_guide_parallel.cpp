#include <algorithm>
#include <cassert>
#include <collision_table.hpp>
#include <local_guide.hpp>
#include <numeric>

namespace
{

  void assert_same_paths(const std::vector<Path> &lhs,
                         const std::vector<Path> &rhs)
  {
    assert(lhs.size() == rhs.size());
    for (std::size_t agent = 0; agent < lhs.size(); ++agent) {
      assert(lhs[agent] == rhs[agent]);
    }
  }

  void assert_same_collision_costs(const CollisionTable &lhs,
                                   const CollisionTable &rhs,
                                   const Instance &ins)
  {
    for (const auto *from : ins.G->V) {
      for (const auto *to : from->actions) {
        for (int time = 0; time < 4; ++time) {
          for (int excluded = -1; excluded < static_cast<int>(ins.N);
               ++excluded) {
            assert(lhs.getCollisionCost(from, to, time, excluded) ==
                   rhs.getCollisionCost(from, to, time, excluded));
          }
        }
      }
    }
  }

}  // namespace

int main()
{
  const auto map_filename = "../assets/empty-8-8.map";
  const std::vector<int> starts{0, 7, 9, 14, 49, 54, 56, 63};
  const std::vector<int> goals{63, 56, 54, 49, 14, 9, 7, 0};
  const Instance ins(map_filename, starts, goals);
  DistTable distances(ins);

  LocalGuide::ON = true;
  LocalGuide::DETERMINISTIC = true;
  LocalGuide::CLEAR_GOAL_FIRST = false;
  LocalGuide::PARALLEL_STALE_REBUILD = true;
  LocalGuide::SEQUENTIAL_PROFILING = false;
  LocalGuide::INTERGROUP_REFINEMENT_SYNC = true;
  LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
  LocalGuide::GROUPING_LOOKAHEAD = 0;
  LocalGuide::VORONOI_GROUPS = 4;
  LocalGuide::LLOYD_ITERATIONS = 2;
  LocalGuide::WINDOW = 6;
  LocalGuide::NUM_REFINE = 2;
  LocalGuide::COLLISION_COST = 2.0f;
  LocalGuide::COLLISION_COST_ORDER = 1e-7f;

  std::vector<int> reverse_order(ins.N);
  std::iota(reverse_order.rbegin(), reverse_order.rend(), 0);

  LocalGuide::PARALLEL_WORKERS = 1;
  LocalGuide single_worker(&ins, &distances, 17);
  single_worker.construct(ins.starts, reverse_order);

  const auto groups = single_worker.get_current_groups();
  std::vector<int> seen(ins.N, 0);
  std::vector<int> rank(ins.N, 0);
  for (std::size_t index = 0; index < reverse_order.size(); ++index) {
    rank[reverse_order[index]] = static_cast<int>(index);
  }
  for (const auto &group : groups) {
    assert(std::is_sorted(
        group.begin(), group.end(),
        [&](const int lhs, const int rhs) { return rank[lhs] < rank[rhs]; }));
    for (const auto agent : group) ++seen[agent];
  }
  assert(std::all_of(seen.begin(), seen.end(),
                     [](const int count) { return count == 1; }));
  const auto single_paths = single_worker.get_current_guide_paths();
  for (std::size_t agent = 0; agent < ins.N; ++agent) {
    const auto &path = single_paths[agent];
    assert(path.size() == static_cast<std::size_t>(LocalGuide::WINDOW));
    assert(path.front() == ins.starts[agent]);
    assert(std::find(path.begin(), path.end(), nullptr) == path.end());
  }
  assert(single_worker.get_current_voronoi_sites().size() == 4);
  assert(single_worker.get_current_voronoi_owners().size() == ins.G->V.size());

  LocalGuide::PARALLEL_WORKERS = 3;
  LocalGuide three_workers(&ins, &distances, 17);
  three_workers.construct(ins.starts, reverse_order);
  assert_same_paths(single_paths, three_workers.get_current_guide_paths());
  assert(single_worker.get_current_groups() ==
         three_workers.get_current_groups());
  assert(three_workers.get_effective_parallel_workers() == 3);

  LocalGuide::DETERMINISTIC = false;
  LocalGuide::PARALLEL_WORKERS = 1;
  LocalGuide seeded_single_worker(&ins, &distances, 23);
  seeded_single_worker.construct(ins.starts, reverse_order);
  LocalGuide::PARALLEL_WORKERS = 3;
  LocalGuide seeded_three_workers(&ins, &distances, 23);
  seeded_three_workers.construct(ins.starts, reverse_order);
  assert_same_paths(seeded_single_worker.get_current_guide_paths(),
                    seeded_three_workers.get_current_guide_paths());

  assert(single_worker.build_grid_groups(ins.starts, *ins.G, 2).size() == 4);
  assert(single_worker.build_grid_groups(ins.starts, *ins.G, 4).size() == 16);
  assert(single_worker.build_grid_groups(ins.starts, *ins.G, 8).size() == 64);

  CollisionTable snapshot_owner(&ins, true);
  CollisionTable expected(&ins, true);
  std::vector<Path> paths(ins.N);
  std::vector<bool> active(ins.N, false);
  paths[0] = {ins.G->U[0], ins.G->U[1], ins.G->U[2]};
  paths[1] = {ins.G->U[2], ins.G->U[1], ins.G->U[0]};
  for (int agent = 0; agent < 2; ++agent) {
    snapshot_owner.enrollPath(agent, paths[agent]);
    expected.enrollPath(agent, paths[agent]);
    active[agent] = true;
  }
  CollisionTableSnapshot snapshot(&ins);
  snapshot.reset(snapshot_owner, paths, active);
  CollisionTable overlay(&ins, true, false, CollisionTableMode::LOCAL_OVERLAY);
  overlay.resetOverlayFrom(snapshot);
  assert_same_collision_costs(overlay, expected, ins);

  overlay.clearPath(0, paths[0]);
  expected.clearPath(0, paths[0]);
  assert_same_collision_costs(overlay, expected, ins);
  Path replacement{ins.G->U[0], ins.G->U[8], ins.G->U[16]};
  overlay.enrollPath(0, replacement);
  expected.enrollPath(0, replacement);
  assert_same_collision_costs(overlay, expected, ins);

  CollisionTable counted(&ins);
  Path crossing_a{ins.G->U[0], ins.G->U[1], ins.G->U[2]};
  Path crossing_b{ins.G->U[2], ins.G->U[1], ins.G->U[0]};
  counted.enrollPath(0, crossing_a);
  counted.enrollPath(1, crossing_b);
  assert(counted.collision_cnt == 1);
  counted.clearPath(0, crossing_a);
  counted.clearPath(1, crossing_b);
  assert(counted.collision_cnt == 0);

  return 0;
}
