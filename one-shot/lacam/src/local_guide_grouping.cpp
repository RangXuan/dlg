#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "../include/local_guide.hpp"

const char* local_guide_grouping_name(const LocalGuideGrouping grouping)
{
  switch (grouping) {
    case LocalGuideGrouping::DYNAMIC_VORONOI:
      return "dynamic_voronoi";
    case LocalGuideGrouping::VORONOI:
      return "voronoi";
    case LocalGuideGrouping::EUCLIDEAN_VORONOI:
      return "euclidean_voronoi";
    case LocalGuideGrouping::ADVERSARIAL:
      return "adversarial";
    case LocalGuideGrouping::RANDOM:
      return "random";
    case LocalGuideGrouping::GRID_2X2:
      return "grid_2x2";
    case LocalGuideGrouping::GRID_4X4:
      return "grid_4x4";
    case LocalGuideGrouping::GRID_8X8:
      return "grid_8x8";
  }
  throw std::invalid_argument("unknown Local Guide grouping method");
}

bool is_voronoi_grouping(const LocalGuideGrouping grouping)
{
  return grouping == LocalGuideGrouping::DYNAMIC_VORONOI ||
         grouping == LocalGuideGrouping::VORONOI ||
         grouping == LocalGuideGrouping::EUCLIDEAN_VORONOI;
}

static int grid_divisions(const LocalGuideGrouping grouping)
{
  switch (grouping) {
    case LocalGuideGrouping::GRID_2X2:
      return 2;
    case LocalGuideGrouping::GRID_4X4:
      return 4;
    case LocalGuideGrouping::GRID_8X8:
      return 8;
    default:
      return 0;
  }
}

bool is_grid_grouping(const LocalGuideGrouping grouping)
{
  return grid_divisions(grouping) != 0;
}

static int get_rectangular_grid_index(const int coordinate, const int extent,
                                      const int partitions, const char* caller)
{
  if (partitions <= 0) {
    throw std::invalid_argument(std::string("invalid partition count in ") +
                                caller);
  }
  if (coordinate < 0 || coordinate >= extent) {
    throw std::invalid_argument(std::string("vertex outside map bounds in ") +
                                caller);
  }

  // Scale each axis independently. This keeps region extents within one cell
  // of each other even when the rectangular map is not evenly divisible.
  const long long scaled = static_cast<long long>(coordinate) * partitions;
  return static_cast<int>(scaled / extent);
}

static AgentGroups build_rectangular_grid_groups(const Config& Q_from,
                                                 const Graph& map,
                                                 const int agent_count,
                                                 const int divisions,
                                                 const char* caller)
{
  if (Q_from.size() != static_cast<size_t>(agent_count)) {
    throw std::invalid_argument(std::string("Q_from size mismatch in ") +
                                caller);
  }
  if (map.width <= 0 || map.height <= 0) {
    throw std::invalid_argument(std::string("invalid map size in ") + caller);
  }
  if (divisions <= 0) {
    throw std::invalid_argument(std::string("invalid grid size in ") + caller);
  }

  AgentGroups groups(divisions * divisions);
  for (int i = 0; i < agent_count; ++i) {
    auto v = Q_from[i];
    if (v == nullptr) continue;

    const int col =
        get_rectangular_grid_index(v->x, map.width, divisions, caller);
    const int row =
        get_rectangular_grid_index(v->y, map.height, divisions, caller);
    groups[row * divisions + col].push_back(i);
  }
  return groups;
}

AgentGroups LocalGuide::build_grid_2x2_groups(const Config& Q_from,
                                              const Graph& map)
{
  return build_rectangular_grid_groups(Q_from, map, N, 2,
                                       "build_grid_2x2_groups");
}

AgentGroups LocalGuide::build_grid_4x4_groups(const Config& Q_from,
                                              const Graph& map)
{
  return build_rectangular_grid_groups(Q_from, map, N, 4,
                                       "build_grid_4x4_groups");
}

AgentGroups LocalGuide::build_grid_8x8_groups(const Config& Q_from,
                                              const Graph& map)
{
  return build_rectangular_grid_groups(Q_from, map, N, 8,
                                       "build_grid_8x8_groups");
}

namespace
{

  void validate_voronoi_input(const Config& Q_from, const Graph& map,
                              const int agent_count, const int group_count,
                              const int lloyd_iterations)
  {
    if (Q_from.size() != static_cast<size_t>(agent_count)) {
      throw std::invalid_argument(
          "Q_from size mismatch in build_voronoi_groups");
    }
    if (map.V.empty()) {
      throw std::invalid_argument("empty map in build_voronoi_groups");
    }
    if (group_count <= 0 || group_count > agent_count) {
      throw std::invalid_argument(
          "Voronoi group count must be between 1 and the number of agents");
    }
    if (lloyd_iterations < 0) {
      throw std::invalid_argument("Lloyd iteration count must be non-negative");
    }
    for (const auto* v : Q_from) {
      if (v == nullptr || v->id < 0 || v->id >= map.size() ||
          map.V[v->id] != v) {
        throw std::invalid_argument(
            "invalid agent position in build_voronoi_groups");
      }
    }
  }

  // Select distinct agent positions without replacement. The solver seed makes
  // the random choice reproducible for experiments.
  Vertices initialize_voronoi_sites(const Config& Q_from, const int group_count,
                                    std::mt19937& random_engine)
  {
    Vertices candidates;
    std::unordered_set<int> candidate_ids;
    for (auto* v : Q_from) {
      if (!candidate_ids.insert(v->id).second) continue;
      candidates.push_back(v);
    }
    if (candidates.size() < static_cast<size_t>(group_count)) {
      throw std::invalid_argument(
          "Voronoi group count exceeds the number of distinct agent positions");
    }
    std::shuffle(candidates.begin(), candidates.end(), random_engine);
    candidates.resize(group_count);
    return candidates;
  }

  // Assign every reachable free cell to its closest site in graph distance.
  // Sites enter the queue in group-id order, which resolves equal distances
  // deterministically. A component without a site has infinite distance to all
  // sites and is assigned to group zero.
  std::vector<int> build_graph_voronoi(const Graph& map, const Vertices& sites)
  {
    std::vector<int> owner(map.size(), -1);
    std::queue<Vertex*> open;

    for (size_t k = 0; k < sites.size(); ++k) {
      auto* site = sites[k];
      owner[site->id] = static_cast<int>(k);
      open.push(site);
    }

    while (!open.empty()) {
      auto* v = open.front();
      open.pop();
      for (auto* u : v->neighbor) {
        if (owner[u->id] != -1) continue;
        owner[u->id] = owner[v->id];
        open.push(u);
      }
    }

    for (auto* v : map.V) {
      if (owner[v->id] == -1) owner[v->id] = 0;
    }
    return owner;
  }

  // Assign each traversable cell to the site with the smallest squared
  // Euclidean distance. Obstacles affect neither the distance nor the boundary;
  // ties are resolved by the lower group index.
  std::vector<int> build_euclidean_voronoi(const Graph& map,
                                           const Vertices& sites)
  {
    std::vector<int> owner(map.size(), 0);
    for (const auto* vertex : map.V) {
      int best_group = 0;
      long long best_distance = std::numeric_limits<long long>::max();
      for (std::size_t group = 0; group < sites.size(); ++group) {
        const long long dx = vertex->x - sites[group]->x;
        const long long dy = vertex->y - sites[group]->y;
        const long long distance = dx * dx + dy * dy;
        if (distance < best_distance) {
          best_group = static_cast<int>(group);
          best_distance = distance;
        }
      }
      owner[vertex->id] = best_group;
    }
    return owner;
  }

  AgentGroups assign_agents_to_voronoi(const Config& Q_from,
                                       const std::vector<int>& owner,
                                       const int group_count)
  {
    AgentGroups groups(group_count);
    for (size_t i = 0; i < Q_from.size(); ++i) {
      groups[owner[Q_from[i]->id]].push_back(static_cast<int>(i));
    }
    return groups;
  }

  // Samples are agents or traversable cells. Project each centroid to its
  // closest cell in the same region; zero-weight regions keep their sites.
  Vertices update_voronoi_sites(const Vertices& samples, const Graph& map,
                                const std::vector<int>& owner,
                                const Vertices& sites)
  {
    struct Centroid {
      long long x = 0, y = 0, weight = 0, cost = 0;
      Vertex* closest = nullptr;
    };
    std::vector<Centroid> centroids(sites.size());
    for (const auto* vertex : samples) {
      auto& centroid = centroids[owner[vertex->id]];
      centroid.x += vertex->x;
      centroid.y += vertex->y;
      ++centroid.weight;
    }
    auto updated = sites;
    for (auto* candidate : map.V) {
      const auto group = owner[candidate->id];
      auto& centroid = centroids[group];
      if (centroid.weight == 0) continue;
      const long long dx = candidate->x * centroid.weight - centroid.x;
      const long long dy = candidate->y * centroid.weight - centroid.y;
      const long long cost = dx * dx + dy * dy;
      if (centroid.closest == nullptr || cost < centroid.cost ||
          (cost == centroid.cost && candidate->id < centroid.closest->id)) {
        centroid.closest = updated[group] = candidate;
        centroid.cost = cost;
      }
    }
    return updated;
  }

  const char* get_lloyd_centroid_name()
  {
    return LocalGuide::LLOYD_CENTROID == LocalGuideLloydCentroid::AGENT_DENSITY
               ? "agent_density"
               : "region_area";
  }

  void print_voronoi_sites(const std::size_t build_index, const char* metric,
                           const char* phase, const Vertices& sites,
                           const int iteration = -1, const bool changed = false,
                           const char* centroid = nullptr)
  {
    std::ostringstream output;
    output << "[LocalGuide Voronoi] build=" << build_index
           << " metric=" << metric << " centroid="
           << (centroid == nullptr ? get_lloyd_centroid_name() : centroid)
           << " phase=" << phase;
    if (iteration >= 0) {
      output << " iteration=" << iteration
             << " changed=" << (changed ? "true" : "false");
    }
    output << " sites=";
    for (std::size_t group = 0; group < sites.size(); ++group) {
      if (group > 0) output << ',';
      const auto* site = sites[group];
      output << "site" << group << "={vertex=" << site->index
             << ",x=" << site->x << ",y=" << site->y << '}';
    }
    std::cout << output.str() << std::endl;
  }

}  // namespace

static void update_voronoi_partition(LocalGuide& guide,
                                     const Config& current_positions,
                                     const Graph& map, const int group_count,
                                     const int iterations,
                                     const LocalGuideGrouping mode)
{
  validate_voronoi_input(current_positions, map, guide.N, group_count,
                         iterations);
  const auto build_index = guide.voronoi_build_count++;
  const bool fixed = mode == LocalGuideGrouping::VORONOI;
  const bool euclidean = mode == LocalGuideGrouping::EUCLIDEAN_VORONOI;
  auto& sites = guide.voronoi_sites;
  auto& owner = guide.voronoi_owner;
  const auto build_partition =
      euclidean ? build_euclidean_voronoi : build_graph_voronoi;
  const char* metric = fixed       ? "graph_static"
                       : euclidean ? "euclidean"
                                   : "graph";
  const char* centroid = fixed ? "region_area" : get_lloyd_centroid_name();
  const auto print_sites = [&](const char* phase, const Vertices& values,
                               int iteration = -1, bool changed = false) {
    if (LocalGuide::DEBUG_VORONOI_SITES) {
      print_voronoi_sites(build_index, metric, phase, values, iteration,
                          changed, centroid);
    }
  };

  if (fixed && guide.voronoi_partition_is_static &&
      !guide.voronoi_owner_is_euclidean &&
      sites.size() == static_cast<size_t>(group_count) &&
      owner.size() == static_cast<size_t>(map.size())) {
    print_sites("reused", sites);
    return;
  }

  // Fixed partitions initialize once. Switching from a fixed partition or
  // from Euclidean to dynamic graph distance also selects fresh sites.
  if (fixed || guide.voronoi_partition_is_static ||
      (!euclidean && guide.voronoi_owner_is_euclidean)) {
    sites.clear();
    owner.clear();
  }
  if (guide.voronoi_owner_is_euclidean != euclidean) owner.clear();
  if (sites.size() != static_cast<size_t>(group_count)) {
    sites = initialize_voronoi_sites(current_positions, group_count, guide.MT);
    owner.clear();
  }
  if (owner.size() != static_cast<size_t>(map.size())) {
    owner = build_partition(map, sites);
  }
  guide.voronoi_owner_is_euclidean = euclidean;
  guide.voronoi_partition_is_static = fixed;

  // Static Voronoi always uses region area, regardless of centroid settings.
  const auto& samples = !fixed && LocalGuide::LLOYD_CENTROID ==
                                      LocalGuideLloydCentroid::AGENT_DENSITY
                            ? current_positions
                            : map.V;
  print_sites("before_lloyd", sites);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    auto updated = update_voronoi_sites(samples, map, owner, sites);
    const bool changed = updated != sites;
    print_sites("lloyd", updated, iteration + 1, changed);
    if (!changed) break;
    sites = std::move(updated);
    owner = build_partition(map, sites);
  }
  print_sites("final", sites);
}

AgentGroups LocalGuide::build_voronoi_groups(const Config& Q_from,
                                             const Graph& map,
                                             const int group_count,
                                             const int lloyd_iterations)
{
  update_voronoi_partition(*this, Q_from, map, group_count, lloyd_iterations,
                           LocalGuideGrouping::DYNAMIC_VORONOI);
  return assign_agents_to_voronoi(Q_from, voronoi_owner, group_count);
}

AgentGroups LocalGuide::build_static_voronoi_groups(const Config& Q_from,
                                                    const Graph& map,
                                                    const int group_count,
                                                    const int lloyd_iterations)
{
  update_voronoi_partition(*this, Q_from, map, group_count, lloyd_iterations,
                           LocalGuideGrouping::VORONOI);
  return assign_agents_to_voronoi(Q_from, voronoi_owner, group_count);
}

AgentGroups LocalGuide::build_euclidean_voronoi_groups(
    const Config& Q_from, const Graph& map, const int group_count,
    const int lloyd_iterations)
{
  update_voronoi_partition(*this, Q_from, map, group_count, lloyd_iterations,
                           LocalGuideGrouping::EUCLIDEAN_VORONOI);
  return assign_agents_to_voronoi(Q_from, voronoi_owner, group_count);
}

AgentGroups LocalGuide::build_adversarial_groups(const Config& Q_from,
                                                 const int group_count) const
{
  if (Q_from.size() != static_cast<size_t>(N)) {
    throw std::invalid_argument(
        "Q_from size mismatch in build_adversarial_groups");
  }
  if (group_count <= 0) {
    throw std::invalid_argument("adversarial group count must be positive");
  }

  // Interleave neighboring cells across groups instead of clustering them.
  // A cardinal move changes (x + y) by one, so moving agents dynamically
  // change groups when group_count > 1. This is O(N) and scans no map cells.
  AgentGroups groups(group_count);
  for (int agent = 0; agent < N; ++agent) {
    const auto* position = Q_from[agent];
    if (position == nullptr) {
      throw std::invalid_argument(
          "null agent position in build_adversarial_groups");
    }
    const auto coordinate_sum =
        static_cast<long long>(position->x) + position->y;
    const auto group = static_cast<int>(coordinate_sum % group_count);
    groups[group].push_back(agent);
  }
  return groups;
}

namespace
{

  // Counter-based pseudo-random value for a map cell. Unlike a stateful random
  // engine, this keeps a cell's group stable regardless of call or agent order.
  std::uint64_t random_grid_value(const int seed, const int grid_index)
  {
    auto value =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) << 32) ^
        static_cast<std::uint32_t>(grid_index);
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
  }

}  // namespace

AgentGroups LocalGuide::build_random_groups(const Config& Q_from,
                                            const int group_count) const
{
  if (Q_from.size() != static_cast<size_t>(N)) {
    throw std::invalid_argument("Q_from size mismatch in build_random_groups");
  }
  if (group_count <= 0) {
    throw std::invalid_argument("random group count must be positive");
  }

  // This behaves as if every map grid had received a seeded random value, but
  // computes values only for occupied cells. It therefore takes O(N + K)
  // rather than scanning the map as dynamic Voronoi grouping does.
  AgentGroups groups(group_count);
  for (int agent = 0; agent < N; ++agent) {
    const auto* position = Q_from[agent];
    if (position == nullptr) {
      throw std::invalid_argument("null agent position in build_random_groups");
    }
    const auto group = static_cast<int>(
        random_grid_value(base_seed, position->index) % group_count);
    groups[group].push_back(agent);
  }
  return groups;
}

AgentGroups LocalGuide::build_configured_groups(const Config& Q_from,
                                                const Graph& map)
{
  if (is_grid_grouping(GROUPING) ||
      GROUPING == LocalGuideGrouping::ADVERSARIAL ||
      GROUPING == LocalGuideGrouping::RANDOM) {
    voronoi_sites.clear();
    voronoi_owner.clear();
    voronoi_partition_is_static = false;
  }
  switch (GROUPING) {
    case LocalGuideGrouping::DYNAMIC_VORONOI:
    case LocalGuideGrouping::VORONOI:
    case LocalGuideGrouping::EUCLIDEAN_VORONOI:
      update_voronoi_partition(*this, Q_from, map, VORONOI_GROUPS,
                               LLOYD_ITERATIONS, GROUPING);
      return assign_agents_to_voronoi(get_grouping_positions(Q_from),
                                      voronoi_owner, VORONOI_GROUPS);
    case LocalGuideGrouping::ADVERSARIAL:
      return build_adversarial_groups(Q_from, ADVERSARIAL_GROUPS);
    case LocalGuideGrouping::RANDOM:
      return build_random_groups(Q_from, RANDOM_GROUPS);
    case LocalGuideGrouping::GRID_2X2:
      return build_grid_2x2_groups(get_grouping_positions(Q_from), map);
    case LocalGuideGrouping::GRID_4X4:
      return build_grid_4x4_groups(get_grouping_positions(Q_from), map);
    case LocalGuideGrouping::GRID_8X8:
      return build_grid_8x8_groups(get_grouping_positions(Q_from), map);
  }
  throw std::invalid_argument("unknown Local Guide grouping method");
}

Config LocalGuide::get_grouping_positions(const Config& current_positions) const
{
  if (GROUPING_LOOKAHEAD < 0) {
    throw std::invalid_argument("grouping lookahead must be non-negative");
  }
  if (GROUPING_LOOKAHEAD == 0) return current_positions;
  if (guide_paths.size() != current_positions.size()) {
    throw std::invalid_argument(
        "guide path count mismatch while selecting grouping positions");
  }

  auto grouping_positions = current_positions;
  for (size_t i = 0; i < current_positions.size(); ++i) {
    const auto& path = guide_paths[i];
    // A guide that was not followed remains anchored at the previous
    // timestep, but its requested position is still useful for grouping.
    // Missing guide positions fall back to the current position per agent.
    if (static_cast<size_t>(GROUPING_LOOKAHEAD) >= path.size()) continue;
    if (path[GROUPING_LOOKAHEAD] == nullptr) continue;
    grouping_positions[i] = path[GROUPING_LOOKAHEAD];
  }
  return grouping_positions;
}

VoronoiOwners LocalGuide::get_voronoi_owners_at_step(const int step) const
{
  const auto& site_snapshots = get_voronoi_sites_at_step(step);
  Vertices sites(site_snapshots.size(), nullptr);
  for (const auto& snapshot : site_snapshots) {
    if (snapshot.group_index >= sites.size() || snapshot.vertex_index < 0 ||
        snapshot.vertex_index >= static_cast<int>(ins->G->U.size())) {
      throw std::runtime_error("invalid Voronoi site snapshot");
    }
    auto* site = ins->G->U[snapshot.vertex_index];
    if (site == nullptr) {
      throw std::runtime_error("Voronoi site snapshot is on an obstacle");
    }
    sites[snapshot.group_index] = site;
  }
  if (std::find(sites.begin(), sites.end(), nullptr) != sites.end()) {
    throw std::runtime_error("incomplete Voronoi site snapshot");
  }

  const auto owner = GROUPING == LocalGuideGrouping::EUCLIDEAN_VORONOI
                         ? build_euclidean_voronoi(*ins->G, sites)
                         : build_graph_voronoi(*ins->G, sites);
  VoronoiOwners snapshots;
  snapshots.reserve(ins->G->V.size());
  for (const auto* vertex : ins->G->V) {
    snapshots.push_back(
        {vertex->index, vertex->x, vertex->y, owner[vertex->id]});
  }
  return snapshots;
}

bool LocalGuide::partition_is_static() const
{
  return GROUPING == LocalGuideGrouping::VORONOI || is_grid_grouping(GROUPING);
}

int LocalGuide::get_partition_owners_history_size() const
{
  if (is_grid_grouping(GROUPING)) return 1;
  if (!is_voronoi_grouping(GROUPING)) return 0;
  if (partition_is_static()) {
    return voronoi_sites_history.empty() ? 0 : 1;
  }
  return get_voronoi_sites_history_size();
}

PartitionOwners LocalGuide::get_partition_owners_at_step(const int step) const
{
  const auto history_size = get_partition_owners_history_size();
  if (step < 0 || step >= history_size) {
    throw std::out_of_range("Invalid partition-owner step number");
  }
  if (is_voronoi_grouping(GROUPING)) {
    return get_voronoi_owners_at_step(step);
  }

  const int divisions = grid_divisions(GROUPING);
  if (divisions == 0) {
    throw std::invalid_argument(
        "partition-owner output supports only Voronoi and grid grouping");
  }

  PartitionOwners snapshots;
  snapshots.reserve(ins->G->V.size());
  for (const auto* vertex : ins->G->V) {
    const int col = get_rectangular_grid_index(
        vertex->x, ins->G->width, divisions, "get_partition_owners_at_step");
    const int row = get_rectangular_grid_index(
        vertex->y, ins->G->height, divisions, "get_partition_owners_at_step");
    snapshots.push_back(
        {vertex->index, vertex->x, vertex->y, row * divisions + col});
  }
  return snapshots;
}

AgentGroups LocalGuide::get_current_groups() const { return current_groups; }

VoronoiSites LocalGuide::get_current_voronoi_sites() const
{
  VoronoiSites sites;
  sites.reserve(voronoi_sites.size());
  for (size_t group_index = 0; group_index < voronoi_sites.size();
       ++group_index) {
    const auto* site = voronoi_sites[group_index];
    if (site == nullptr) continue;
    sites.push_back({group_index, site->index, site->x, site->y});
  }
  return sites;
}
