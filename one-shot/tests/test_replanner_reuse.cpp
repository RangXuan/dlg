#include <cassert>
#include <collision_table.hpp>
#include <dist_table.hpp>
#include <instance.hpp>
#include <single_agent_replanner.hpp>

namespace {
int legacy_collision_cost(const CollisionTable& table, const Vertex* from,
                          const Vertex* to, const int t_from,
                          const int excluded)
{
  const auto t_to = t_from + 1;
  auto collision = 0;
  if (t_to < static_cast<int>(table.body[to->id].size())) {
    for (const auto agent : table.body[to->id][t_to]) {
      if (agent != excluded) ++collision;
    }
  }
  if (t_to < static_cast<int>(table.body[from->id].size()) &&
      t_from < static_cast<int>(table.body[to->id].size())) {
    for (const auto first : table.body[from->id][t_to]) {
      for (const auto second : table.body[to->id][t_from]) {
        if (first == second && first != excluded) ++collision;
      }
    }
  }
  for (const auto& [agent, last_timestep] : table.body_last[to->id]) {
    if (agent != excluded && t_to > last_timestep) ++collision;
  }
  return collision;
}

void assert_matches_legacy_collision_cost(const CollisionTable& table,
                                          const Instance& ins,
                                          const int window)
{
  for (int t = 0; t < window + 2; ++t) {
    for (const auto* from : ins.G->V) {
      for (const auto* to : from->actions) {
        for (int excluded = -1; excluded < static_cast<int>(ins.N);
             ++excluded) {
          assert(table.getCollisionCost(from, to, t, excluded) ==
                 legacy_collision_cost(table, from, to, t, excluded));
        }
      }
    }
  }
}

void assert_collision_costs_equal(const CollisionTable& lhs,
                                  const CollisionTable& rhs,
                                  const Instance& ins, const int window)
{
  for (int t = 0; t < window + 2; ++t) {
    for (const auto* from : ins.G->V) {
      for (const auto* to : from->actions) {
        for (int excluded = -1; excluded < static_cast<int>(ins.N);
             ++excluded) {
          assert(lhs.getCollisionCost(from, to, t, excluded) ==
                 rhs.getCollisionCost(from, to, t, excluded));
        }
      }
    }
  }
}
}  // namespace

int main()
{
  const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
  const auto map_filename = "../assets/random-32-32-10.map";
  const auto ins = Instance(scen_filename, map_filename, 3);
  auto distances = DistTable(ins);

  constexpr int window = 10;
  std::vector<Path> paths;
  paths.reserve(ins.N);
  CollisionTable source(&ins);
  for (int i = 0; i < static_cast<int>(ins.N); ++i) {
    paths.emplace_back(window, ins.starts[i]);
    source.enrollPath(i, paths.back());
  }
  assert_matches_legacy_collision_cost(source, ins, window);

  CollisionTable reused(&ins);
  reused.copyStateFrom(source);
  assert(reused.body == source.body);
  assert(reused.body_last == source.body_last);

  // A reused table owns its snapshot and can be restored after local updates.
  reused.clearPath(0, paths[0]);
  assert(reused.body != source.body);
  reused.copyStateFrom(source);
  assert(reused.body == source.body);
  assert(reused.body_last == source.body_last);

  CollisionTable empty_ct(&ins);
  SingleAgentReplanner fresh(&ins, &distances, &empty_ct, window, 3.0f, 7);
  Path expected(window, nullptr);
  fresh.run(0, ins.starts, expected);

  SingleAgentReplanner persistent(&ins, &distances, &empty_ct, window, 3.0f,
                                  7);
  Path intermediate(window, nullptr);
  persistent.run(1, ins.starts, intermediate);
  persistent.resetRandomSeed(7);
  Path actual(window, nullptr);
  persistent.run(0, ins.starts, actual);

  // Reseeding once per group pass reproduces a freshly constructed replanner.
  assert(actual == expected);

  CollisionTable copied_snapshot(&ins);
  copied_snapshot.copyStateFrom(source);
  const std::vector<bool> active_paths(ins.N, true);
  CollisionTableSnapshot shared_snapshot(&ins);
  shared_snapshot.reset(source, paths, active_paths);
  CollisionTable overlay_snapshot(&ins, CollisionTableMode::LOCAL_OVERLAY);
  overlay_snapshot.resetOverlayFrom(shared_snapshot);
  assert(overlay_snapshot.isOverlay());
  assert_collision_costs_equal(copied_snapshot, overlay_snapshot, ins,
                               window);

  // The sparse overlay must reproduce a private deep copy after removing an
  // old path and enrolling a replacement, without changing the shared base.
  const auto source_body_before = source.body;
  const auto source_goals_before = source.body_last;
  copied_snapshot.clearPath(0, paths[0]);
  copied_snapshot.enrollPath(0, actual);
  assert_matches_legacy_collision_cost(copied_snapshot, ins, window);
  overlay_snapshot.clearPath(0, paths[0]);
  overlay_snapshot.enrollPath(0, actual);
  assert_collision_costs_equal(copied_snapshot, overlay_snapshot, ins,
                               window);
  assert(source.body == source_body_before);
  assert(source.body_last == source_goals_before);

  // Resetting an existing overlay discards only its local deltas.
  overlay_snapshot.resetOverlayFrom(shared_snapshot);
  assert_collision_costs_equal(source, overlay_snapshot, ins, window);

  // Clearing a stale path that was not registered in the global table must
  // not create a negative local occupancy delta.
  CollisionTable partial_source(&ins);
  std::vector<bool> partial_active(ins.N, false);
  for (int i = 1; i < static_cast<int>(ins.N); ++i) {
    partial_source.enrollPath(i, paths[i]);
    partial_active[i] = true;
  }
  CollisionTableSnapshot partial_shared_snapshot(&ins);
  partial_shared_snapshot.reset(partial_source, paths, partial_active);
  overlay_snapshot.resetOverlayFrom(partial_shared_snapshot);
  overlay_snapshot.clearPath(0, paths[0]);
  assert_collision_costs_equal(partial_source, overlay_snapshot, ins,
                               window);

  return 0;
}
