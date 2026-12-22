#include <algorithm>
#include <iostream>
#include <queue>
#include <stdexcept>

#include "../include/local_guide.hpp"

namespace
{

  void validate_grouping_input(const Config &positions, const Graph &map,
                               const int agent_count, const int group_count)
  {
    if (positions.size() != static_cast<std::size_t>(agent_count)) {
      throw std::invalid_argument("grouping position count mismatch");
    }
    if (group_count <= 0 || group_count > agent_count) {
      throw std::invalid_argument("invalid static Voronoi group count");
    }
    if (map.V.empty()) throw std::invalid_argument("cannot group an empty map");
    for (auto *position : positions) {
      if (position == nullptr) {
        throw std::invalid_argument("null agent position while grouping");
      }
    }
  }

  Vertices initialize_sites(const Config &positions, const int group_count,
                            std::mt19937 &mt)
  {
    auto candidates = Vertices(positions.begin(), positions.end());
    std::sort(candidates.begin(), candidates.end(),
              [](const Vertex *a, const Vertex *b) { return a->id < b->id; });
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());
    if (candidates.size() < static_cast<std::size_t>(group_count)) {
      throw std::invalid_argument(
          "not enough distinct agent positions for static Voronoi sites");
    }
    std::shuffle(candidates.begin(), candidates.end(), mt);
    candidates.resize(group_count);
    return candidates;
  }

  std::vector<int> build_graph_voronoi(const Graph &map, const Vertices &sites)
  {
    std::vector<int> owner(map.size(), -1);
    std::queue<Vertex *> open;
    for (std::size_t group = 0; group < sites.size(); ++group) {
      auto *site = sites[group];
      owner[site->id] = static_cast<int>(group);
      open.push(site);
    }
    while (!open.empty()) {
      auto *vertex = open.front();
      open.pop();
      for (auto *next : vertex->neighbor) {
        if (owner[next->id] != -1) continue;
        owner[next->id] = owner[vertex->id];
        open.push(next);
      }
    }
    for (auto *vertex : map.V) {
      if (owner[vertex->id] < 0) owner[vertex->id] = 0;
    }
    return owner;
  }

  Vertices update_sites_by_region_area(const Graph &map,
                                       const std::vector<int> &owner,
                                       const Vertices &sites)
  {
    struct Centroid {
      long long x = 0, y = 0, weight = 0, cost = 0;
      Vertex *closest = nullptr;
    };
    std::vector<Centroid> centroids(sites.size());
    for (auto *vertex : map.V) {
      auto &centroid = centroids[owner[vertex->id]];
      centroid.x += vertex->x;
      centroid.y += vertex->y;
      ++centroid.weight;
    }

    auto updated = sites;
    for (auto *candidate : map.V) {
      const auto group = owner[candidate->id];
      auto &centroid = centroids[group];
      if (centroid.weight == 0) continue;
      const auto dx = candidate->x * centroid.weight - centroid.x;
      const auto dy = candidate->y * centroid.weight - centroid.y;
      const auto cost = dx * dx + dy * dy;
      if (centroid.closest == nullptr || cost < centroid.cost ||
          (cost == centroid.cost && candidate->id < centroid.closest->id)) {
        centroid.closest = updated[group] = candidate;
        centroid.cost = cost;
      }
    }
    return updated;
  }

  AgentGroups assign_agents(const Config &positions,
                            const std::vector<int> &owner,
                            const int group_count)
  {
    AgentGroups groups(group_count);
    for (std::size_t agent = 0; agent < positions.size(); ++agent) {
      groups[owner[positions[agent]->id]].push_back(static_cast<int>(agent));
    }
    return groups;
  }

}  // namespace

void LocalGuide::update_static_voronoi_partition(
    const Config &current_positions, const Graph &map, const int group_count,
    const int lloyd_iterations)
{
  validate_grouping_input(current_positions, map, N, group_count);
  if (lloyd_iterations < 0) {
    throw std::invalid_argument("Lloyd iteration count must be non-negative");
  }

  const auto needs_partition =
      voronoi_sites.size() != static_cast<std::size_t>(group_count) ||
      voronoi_owner.size() != static_cast<std::size_t>(map.size());
  if (needs_partition) {
    voronoi_sites = initialize_sites(current_positions, group_count, MT);
    voronoi_owner = build_graph_voronoi(map, voronoi_sites);
    for (int iteration = 0; iteration < lloyd_iterations; ++iteration) {
      auto updated =
          update_sites_by_region_area(map, voronoi_owner, voronoi_sites);
      const auto changed = updated != voronoi_sites;
      if (DEBUG_VORONOI_SITES) {
        std::cout << "[LocalGuide static Voronoi] iteration=" << iteration + 1
                  << " changed=" << changed << std::endl;
      }
      if (!changed) break;
      voronoi_sites = std::move(updated);
      voronoi_owner = build_graph_voronoi(map, voronoi_sites);
    }
  }
}

AgentGroups LocalGuide::build_static_voronoi_groups(const Config &Q_from,
                                                    const Graph &map,
                                                    const int group_count,
                                                    const int lloyd_iterations)
{
  update_static_voronoi_partition(Q_from, map, group_count, lloyd_iterations);
  return assign_agents(Q_from, voronoi_owner, group_count);
}

AgentGroups LocalGuide::build_grid_groups(const Config &Q_from,
                                          const Graph &map,
                                          const int divisions) const
{
  if (Q_from.size() != static_cast<std::size_t>(N) || divisions <= 0 ||
      map.width <= 0 || map.height <= 0) {
    throw std::invalid_argument("invalid fixed-grid grouping input");
  }
  AgentGroups groups(divisions * divisions);
  for (int agent = 0; agent < N; ++agent) {
    auto *position = Q_from[agent];
    if (position == nullptr) continue;
    const auto column =
        std::min(divisions - 1, position->x * divisions / map.width);
    const auto row =
        std::min(divisions - 1, position->y * divisions / map.height);
    groups[row * divisions + column].push_back(agent);
  }
  return groups;
}

AgentGroups LocalGuide::build_configured_groups(const Config &Q_from,
                                                const Graph &map)
{
  switch (GROUPING) {
    case LocalGuideGrouping::VORONOI:
      update_static_voronoi_partition(Q_from, map, VORONOI_GROUPS,
                                      LLOYD_ITERATIONS);
      return assign_agents(get_grouping_positions(Q_from), voronoi_owner,
                           VORONOI_GROUPS);
    case LocalGuideGrouping::GRID_2X2:
      return build_grid_groups(get_grouping_positions(Q_from), map, 2);
    case LocalGuideGrouping::GRID_4X4:
      return build_grid_groups(get_grouping_positions(Q_from), map, 4);
    case LocalGuideGrouping::GRID_8X8:
      return build_grid_groups(get_grouping_positions(Q_from), map, 8);
  }
  throw std::logic_error("unsupported LocalGuide grouping mode");
}

Config LocalGuide::get_grouping_positions(const Config &current_positions) const
{
  if (GROUPING_LOOKAHEAD < 0 || GROUPING_LOOKAHEAD >= WINDOW) {
    throw std::invalid_argument("grouping lookahead is outside LG window");
  }
  if (GROUPING_LOOKAHEAD == 0) return current_positions;
  auto positions = current_positions;
  for (std::size_t agent = 0; agent < positions.size(); ++agent) {
    const auto &path = guide_paths[agent];
    if (static_cast<std::size_t>(GROUPING_LOOKAHEAD) >= path.size()) continue;
    if (path[GROUPING_LOOKAHEAD] != nullptr) {
      positions[agent] = path[GROUPING_LOOKAHEAD];
    }
  }
  return positions;
}

VoronoiOwners LocalGuide::get_voronoi_owners_at_step(const int step) const
{
  const auto &snapshots = get_voronoi_sites_at_step(step);
  Vertices sites(snapshots.size(), nullptr);
  for (const auto &snapshot : snapshots) {
    if (snapshot.group_index >= sites.size() || snapshot.vertex_index < 0 ||
        snapshot.vertex_index >= static_cast<int>(ins->G->U.size())) {
      throw std::runtime_error("invalid LocalGuide Voronoi site snapshot");
    }
    sites[snapshot.group_index] = ins->G->U[snapshot.vertex_index];
  }
  if (sites.empty() ||
      std::find(sites.begin(), sites.end(), nullptr) != sites.end()) {
    throw std::runtime_error("incomplete LocalGuide Voronoi site snapshot");
  }
  const auto owner = build_graph_voronoi(*ins->G, sites);
  VoronoiOwners owners;
  owners.reserve(ins->G->V.size());
  for (const auto *vertex : ins->G->V) {
    owners.push_back({vertex->index, vertex->x, vertex->y, owner[vertex->id]});
  }
  return owners;
}

AgentGroups LocalGuide::get_current_groups() const { return current_groups; }

VoronoiSites LocalGuide::get_current_voronoi_sites() const
{
  VoronoiSites sites;
  sites.reserve(voronoi_sites.size());
  for (std::size_t group = 0; group < voronoi_sites.size(); ++group) {
    const auto *site = voronoi_sites[group];
    sites.push_back({group, site->index, site->x, site->y});
  }
  return sites;
}

VoronoiOwners LocalGuide::get_current_voronoi_owners() const
{
  VoronoiOwners owners;
  if (voronoi_owner.size() != static_cast<std::size_t>(V_size)) return owners;
  owners.reserve(ins->G->V.size());
  for (const auto *vertex : ins->G->V) {
    owners.push_back(
        {vertex->index, vertex->x, vertex->y, voronoi_owner[vertex->id]});
  }
  return owners;
}

void LocalGuide::set_static_voronoi_partition(const Vertices &sites,
                                              const std::vector<int> &owner)
{
  if (sites.empty() && owner.empty()) return;
  if (sites.size() != static_cast<std::size_t>(VORONOI_GROUPS) ||
      owner.size() != static_cast<std::size_t>(V_size)) {
    throw std::invalid_argument("invalid persistent static Voronoi partition");
  }
  voronoi_sites = sites;
  voronoi_owner = owner;
}

const Vertices &LocalGuide::get_static_voronoi_sites() const
{
  return voronoi_sites;
}

const std::vector<int> &LocalGuide::get_static_voronoi_owner() const
{
  return voronoi_owner;
}
