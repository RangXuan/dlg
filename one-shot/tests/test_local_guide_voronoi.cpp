#include <cassert>
#include <iostream>
#include <limits>
#include <local_guide.hpp>
#include <sstream>
#include <stdexcept>

static void assert_partition(const AgentGroups& groups, const int agent_count)
{
  std::vector<int> occurrences(agent_count, 0);
  for (const auto& group : groups) {
    for (const int agent : group) {
      assert(0 <= agent && agent < agent_count);
      ++occurrences[agent];
    }
  }
  for (const int count : occurrences) assert(count == 1);
}

static int find_agent_group(const AgentGroups& groups, const int agent)
{
  for (size_t group = 0; group < groups.size(); ++group) {
    for (const int member : groups[group]) {
      if (member == agent) return static_cast<int>(group);
    }
  }
  return -1;
}

static void assert_grid_partition(const AgentGroups& groups,
                                  const Config& positions, const Graph& map,
                                  const int divisions)
{
  assert(groups.size() == static_cast<size_t>(divisions * divisions));
  assert_partition(groups, static_cast<int>(positions.size()));

  std::vector<int> actual_group(positions.size(), -1);
  for (size_t group = 0; group < groups.size(); ++group) {
    for (const int agent : groups[group]) {
      actual_group[agent] = static_cast<int>(group);
    }
  }

  for (size_t agent = 0; agent < positions.size(); ++agent) {
    const auto* position = positions[agent];
    assert(position != nullptr);
    const int col = static_cast<int>(static_cast<long long>(position->x) *
                                     divisions / map.width);
    const int row = static_cast<int>(static_cast<long long>(position->y) *
                                     divisions / map.height);
    assert(actual_group[agent] == row * divisions + col);
  }
}

int main()
{
  const auto scen_filename = "../assets/random-32-32-10-random-1.scen";
  const auto map_filename = "../assets/random-32-32-10.map";
  const auto ins = Instance(scen_filename, map_filename, 12);
  auto distances = DistTable(ins);
  auto local_guide = LocalGuide(&ins, &distances, 0);
  assert(LocalGuide::GROUPING == LocalGuideGrouping::VORONOI);
  assert(LocalGuide::GROUPING_LOOKAHEAD == 0);
  assert(LocalGuide::LLOYD_CENTROID == LocalGuideLloydCentroid::REGION_AREA);
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;

  const auto one_partition =
      local_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 0);
  assert(one_partition.size() == 4);
  assert_partition(one_partition, ins.N);
  const auto fixed_sites = local_guide.voronoi_sites;
  const auto fixed_owner = local_guide.voronoi_owner;
  for (const auto* site : fixed_sites) {
    assert(std::find(ins.starts.begin(), ins.starts.end(), site) !=
           ins.starts.end());
  }

  // The same solver seed selects the same random agents as initial sites.
  auto same_seed_local_guide = LocalGuide(&ins, &distances, 0);
  same_seed_local_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 0);
  assert(same_seed_local_guide.voronoi_sites == fixed_sites);

  // Zero Lloyd iterations reuses the fixed sites and partition.
  const auto repeated_partition =
      local_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 0);
  assert(repeated_partition == one_partition);
  assert(local_guide.voronoi_sites == fixed_sites);
  assert(local_guide.voronoi_owner == fixed_owner);

  // Static graph Voronoi performs region-area Lloyd only on its first call,
  // regardless of the configured centroid mode, and then reuses the exact
  // sites and cell owners for later agent configurations.
  auto static_guide = LocalGuide(&ins, &distances, 0);
  auto static_reference_guide = LocalGuide(&ins, &distances, 0);
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;
  const auto static_partition =
      static_guide.build_static_voronoi_groups(ins.starts, *ins.G, 4, 3);
  assert_partition(static_partition, ins.N);
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::REGION_AREA;
  static_reference_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 3);
  assert(static_guide.voronoi_sites == static_reference_guide.voronoi_sites);
  assert(static_guide.voronoi_owner == static_reference_guide.voronoi_owner);

  const auto static_sites = static_guide.voronoi_sites;
  const auto static_owner = static_guide.voronoi_owner;
  LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
  LocalGuide::VORONOI_GROUPS = 4;
  LocalGuide::LLOYD_ITERATIONS = 10;
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;
  std::ostringstream static_debug_output;
  LocalGuide::DEBUG_VORONOI_SITES = true;
  auto* static_original_output = std::cout.rdbuf(static_debug_output.rdbuf());
  const auto static_reassigned =
      static_guide.build_configured_groups(ins.goals, *ins.G);
  std::cout.rdbuf(static_original_output);
  LocalGuide::DEBUG_VORONOI_SITES = false;
  assert_partition(static_reassigned, ins.N);
  assert(static_guide.voronoi_sites == static_sites);
  assert(static_guide.voronoi_owner == static_owner);
  assert(static_debug_output.str().find("metric=graph_static") !=
         std::string::npos);
  assert(static_debug_output.str().find("centroid=region_area") !=
         std::string::npos);
  assert(static_debug_output.str().find("phase=reused") != std::string::npos);
  for (std::size_t group = 0; group < static_reassigned.size(); ++group) {
    for (const int agent : static_reassigned[group]) {
      assert(static_owner[ins.goals[agent]->id] == static_cast<int>(group));
    }
  }

  const auto lloyd_partition =
      local_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 3);
  assert(lloyd_partition.size() == 4);
  assert_partition(lloyd_partition, ins.N);

  const auto resized_partition =
      local_guide.build_voronoi_groups(ins.starts, *ins.G, 7, 1);
  assert(resized_partition.size() == 7);
  assert_partition(resized_partition, ins.N);

  const auto grid_2x2 = local_guide.build_grid_2x2_groups(ins.starts, *ins.G);
  const auto grid_4x4 = local_guide.build_grid_4x4_groups(ins.starts, *ins.G);
  const auto grid_8x8 = local_guide.build_grid_8x8_groups(ins.starts, *ins.G);
  // Check each agent's spatial assignment on the bundled random map.
  assert_grid_partition(grid_2x2, ins.starts, *ins.G, 2);
  assert_grid_partition(grid_4x4, ins.starts, *ins.G, 4);
  assert_grid_partition(grid_8x8, ins.starts, *ins.G, 8);

  // The adversarial coloring separates cardinally adjacent cells and updates
  // membership when an agent moves between them.
  const auto adversarial = local_guide.build_adversarial_groups(ins.starts, 4);
  assert_partition(adversarial, ins.N);
  std::vector<int> adversarial_membership(ins.N, -1);
  for (size_t group = 0; group < adversarial.size(); ++group) {
    for (const int agent : adversarial[group]) {
      adversarial_membership[agent] = static_cast<int>(group);
      assert(static_cast<int>(group) ==
             (ins.starts[agent]->x + ins.starts[agent]->y) % 4);
    }
  }

  auto moved_positions = ins.starts;
  int moved_agent = -1;
  for (int agent = 0; agent < ins.N; ++agent) {
    if (ins.starts[agent]->neighbor.empty()) continue;
    moved_agent = agent;
    moved_positions[agent] = ins.starts[agent]->neighbor.front();
    break;
  }
  assert(moved_agent >= 0);
  const auto moved_adversarial =
      local_guide.build_adversarial_groups(moved_positions, 4);
  assert_partition(moved_adversarial, ins.N);
  std::vector<int> moved_membership(ins.N, -1);
  for (size_t group = 0; group < moved_adversarial.size(); ++group) {
    for (const int agent : moved_adversarial[group]) {
      moved_membership[agent] = static_cast<int>(group);
    }
  }
  assert(moved_membership[moved_agent] != adversarial_membership[moved_agent]);
  for (int agent = 0; agent < ins.N; ++agent) {
    if (agent == moved_agent) continue;
    assert(moved_membership[agent] == adversarial_membership[agent]);
  }

  LocalGuide::GROUPING = LocalGuideGrouping::ADVERSARIAL;
  LocalGuide::ADVERSARIAL_GROUPS = 4;
  assert(local_guide.build_configured_groups(ins.starts, *ins.G) ==
         adversarial);
  assert(local_guide.build_configured_groups(moved_positions, *ins.G) ==
         moved_adversarial);
  assert(local_guide.voronoi_sites.empty());
  assert(local_guide.voronoi_owner.empty());

  const auto sparse_adversarial =
      local_guide.build_adversarial_groups(ins.starts, ins.N + 1);
  assert(sparse_adversarial.size() == static_cast<size_t>(ins.N + 1));
  assert_partition(sparse_adversarial, ins.N);

  // Random-grid grouping is deterministic for a seed and coordinate, while
  // moving to another coordinate can dynamically change an agent's group.
  const auto random_groups = local_guide.build_random_groups(ins.starts, 4);
  assert(random_groups.size() == 4);
  assert_partition(random_groups, ins.N);
  assert(local_guide.build_random_groups(ins.starts, 4) == random_groups);

  auto random_moved_positions = ins.starts;
  const int initial_random_group = find_agent_group(random_groups, 0);
  bool found_different_random_grid = false;
  for (auto* candidate : ins.G->V) {
    random_moved_positions[0] = candidate;
    const auto candidate_groups =
        local_guide.build_random_groups(random_moved_positions, 4);
    if (find_agent_group(candidate_groups, 0) == initial_random_group) continue;
    found_different_random_grid = true;
    break;
  }
  assert(found_different_random_grid);

  LocalGuide::GROUPING = LocalGuideGrouping::RANDOM;
  LocalGuide::RANDOM_GROUPS = 4;
  assert(local_guide.build_configured_groups(ins.starts, *ins.G) ==
         random_groups);
  assert(local_guide.voronoi_sites.empty());
  assert(local_guide.voronoi_owner.empty());

  const auto sparse_random =
      local_guide.build_random_groups(ins.starts, ins.N + 1);
  assert(sparse_random.size() == static_cast<size_t>(ins.N + 1));
  assert_partition(sparse_random, ins.N);

  LocalGuide::GROUPING = LocalGuideGrouping::GRID_4X4;
  const auto configured_grid =
      local_guide.build_configured_groups(ins.starts, *ins.G);
  assert(configured_grid == grid_4x4);
  assert(local_guide.voronoi_sites.empty());
  assert(local_guide.voronoi_owner.empty());

  // A zero lookahead preserves current-position grouping. A positive value
  // selects the corresponding position from the previous LG even when the
  // agent did not follow it, with a per-agent fallback only when the requested
  // position is unavailable.
  auto lookahead_guide = LocalGuide(&ins, &distances, 0);
  std::vector<Path> lookahead_paths(ins.N, Path(LocalGuide::WINDOW, nullptr));
  for (int i = 0; i < ins.N; ++i) {
    lookahead_paths[i][0] = ins.starts[i];
    lookahead_paths[i][3] = ins.goals[i];
  }
  lookahead_guide.set_guide_paths(lookahead_paths);

  LocalGuide::GROUPING_LOOKAHEAD = 0;
  assert(lookahead_guide.get_grouping_positions(ins.starts) == ins.starts);

  LocalGuide::GROUPING_LOOKAHEAD = 3;
  assert(lookahead_guide.get_grouping_positions(ins.starts) == ins.goals);

  lookahead_paths[0][0] = ins.goals[0];
  lookahead_paths[1][3] = nullptr;
  lookahead_guide.set_guide_paths(lookahead_paths);
  const auto selected_positions =
      lookahead_guide.get_grouping_positions(ins.starts);
  assert(selected_positions[0] == ins.goals[0]);
  assert(selected_positions[1] == ins.starts[1]);
  for (int i = 2; i < ins.N; ++i) {
    assert(selected_positions[i] == ins.goals[i]);
  }
  LocalGuide::GROUPING_LOOKAHEAD = 0;

  LocalGuide::DEBUG_VORONOI_SITES = true;
  std::ostringstream debug_output;
  auto* original_output = std::cout.rdbuf(debug_output.rdbuf());
  local_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 2);
  std::cout.rdbuf(original_output);
  LocalGuide::DEBUG_VORONOI_SITES = false;
  const auto debug_text = debug_output.str();
  assert(debug_text.find("phase=before_lloyd") != std::string::npos);
  assert(debug_text.find("phase=lloyd iteration=1 changed=") !=
         std::string::npos);
  assert(debug_text.find("phase=final") != std::string::npos);
  assert(debug_text.find("site0={vertex=") != std::string::npos);

  // Euclidean Voronoi ignores obstacles and compares squared coordinate
  // distances. Equal distances are assigned to the lower group index.
  const auto euclidean_partition =
      local_guide.build_euclidean_voronoi_groups(ins.starts, *ins.G, 4, 0);
  assert(euclidean_partition.size() == 4);
  assert_partition(euclidean_partition, ins.N);
  assert(local_guide.voronoi_owner_is_euclidean);
  for (const auto* vertex : ins.G->V) {
    int expected_group = 0;
    long long expected_distance = std::numeric_limits<long long>::max();
    for (size_t group = 0; group < local_guide.voronoi_sites.size(); ++group) {
      const auto* site = local_guide.voronoi_sites[group];
      const long long dx = vertex->x - site->x;
      const long long dy = vertex->y - site->y;
      const long long distance = dx * dx + dy * dy;
      if (distance < expected_distance) {
        expected_group = static_cast<int>(group);
        expected_distance = distance;
      }
    }
    assert(local_guide.voronoi_owner[vertex->id] == expected_group);
  }

  LocalGuide::GROUPING = LocalGuideGrouping::EUCLIDEAN_VORONOI;
  LocalGuide::VORONOI_GROUPS = 4;
  LocalGuide::LLOYD_ITERATIONS = 2;
  const auto configured_euclidean =
      local_guide.build_configured_groups(ins.starts, *ins.G);
  assert(configured_euclidean.size() == 4);
  assert_partition(configured_euclidean, ins.N);

  local_guide.reconstruct_solution_voronoi_sites(
      {local_guide.get_current_voronoi_sites()});
  const auto euclidean_owners = local_guide.get_voronoi_owners_at_step(0);
  assert(euclidean_owners.size() == ins.G->V.size());
  for (const auto* vertex : ins.G->V) {
    assert(euclidean_owners[vertex->id].group_index ==
           local_guide.voronoi_owner[vertex->id]);
  }

  // General discrete Lloyd uses every traversable cell in a region rather
  // than only agent positions. Verify one update against the region centroid.
  auto region_area_guide = LocalGuide(&ins, &distances, 0);
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::REGION_AREA;
  region_area_guide.build_euclidean_voronoi_groups(ins.starts, *ins.G, 4, 0);
  const auto owner_before_region_update = region_area_guide.voronoi_owner;
  const auto sites_before_region_update = region_area_guide.voronoi_sites;
  std::vector<long long> region_sum_x(4, 0);
  std::vector<long long> region_sum_y(4, 0);
  std::vector<long long> region_cell_count(4, 0);
  for (const auto* vertex : ins.G->V) {
    const int group = owner_before_region_update[vertex->id];
    region_sum_x[group] += vertex->x;
    region_sum_y[group] += vertex->y;
    ++region_cell_count[group];
  }
  auto expected_region_sites = sites_before_region_update;
  for (int group = 0; group < 4; ++group) {
    Vertex* best = nullptr;
    long long best_cost = std::numeric_limits<long long>::max();
    for (auto* candidate : ins.G->V) {
      if (owner_before_region_update[candidate->id] != group) continue;
      const long long dx =
          candidate->x * region_cell_count[group] - region_sum_x[group];
      const long long dy =
          candidate->y * region_cell_count[group] - region_sum_y[group];
      const long long cost = dx * dx + dy * dy;
      if (best == nullptr || cost < best_cost ||
          (cost == best_cost && candidate->id < best->id)) {
        best = candidate;
        best_cost = cost;
      }
    }
    assert(best != nullptr);
    expected_region_sites[group] = best;
  }
  const auto region_area_partition =
      region_area_guide.build_euclidean_voronoi_groups(ins.starts, *ins.G, 4,
                                                       1);
  assert_partition(region_area_partition, ins.N);
  assert(region_area_guide.voronoi_sites == expected_region_sites);

  std::ostringstream region_debug_output;
  LocalGuide::DEBUG_VORONOI_SITES = true;
  original_output = std::cout.rdbuf(region_debug_output.rdbuf());
  region_area_guide.build_voronoi_groups(ins.starts, *ins.G, 4, 1);
  std::cout.rdbuf(original_output);
  LocalGuide::DEBUG_VORONOI_SITES = false;
  assert(region_debug_output.str().find("centroid=region_area") !=
         std::string::npos);
  LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;

  bool rejected_zero_groups = false;
  try {
    local_guide.build_voronoi_groups(ins.starts, *ins.G, 0, 0);
  } catch (const std::invalid_argument&) {
    rejected_zero_groups = true;
  }
  assert(rejected_zero_groups);

  bool rejected_excessive_groups = false;
  try {
    local_guide.build_voronoi_groups(ins.starts, *ins.G, ins.N + 1, 0);
  } catch (const std::invalid_argument&) {
    rejected_excessive_groups = true;
  }
  assert(rejected_excessive_groups);

  bool rejected_negative_iterations = false;
  try {
    local_guide.build_voronoi_groups(ins.starts, *ins.G, 4, -1);
  } catch (const std::invalid_argument&) {
    rejected_negative_iterations = true;
  }
  assert(rejected_negative_iterations);

  return 0;
}
