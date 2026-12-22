#include "../include/collision_table.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
std::size_t get_direction_index(const Vertex *from, const Vertex *to)
{
  if (to->x == from->x - 1 && to->y == from->y) return 0;
  if (to->x == from->x + 1 && to->y == from->y) return 1;
  if (to->x == from->x && to->y == from->y + 1) return 2;
  if (to->x == from->x && to->y == from->y - 1) return 3;
  if (to == from) return 4;
  return 5;
}

int get_path_collision_contribution(const Path &path, const Vertex *v_from,
                                    const Vertex *v_to, const int t_from)
{
  const auto t_to = t_from + 1;
  if (t_from < 0 || t_to < 0 || path.empty()) return 0;

  auto contribution = 0;
  if (static_cast<std::size_t>(t_to) < path.size()) {
    if (path[t_to] == v_to) ++contribution;
    if (path[t_from] == v_to && path[t_to] == v_from) ++contribution;
  }
  if (path.back() == v_to && t_to > static_cast<int>(path.size()) - 1) {
    ++contribution;
  }
  return contribution;
}
}  // namespace

CollisionTable::CollisionTable(const Instance *ins,
                               const CollisionTableMode mode)
    : body(mode == CollisionTableMode::OWNER ? ins->G->size() : 0),
      body_last(mode == CollisionTableMode::OWNER ? ins->G->size() : 0),
      N(ins->N),
      overlay_capable(mode == CollisionTableMode::LOCAL_OVERLAY),
      snapshot_base(nullptr),
      registered_path_refs(overlay_capable ? ins->N : 0, nullptr),
      registered_active(overlay_capable ? ins->N : 0, false),
      overridden_agents(overlay_capable ? ins->N : 0, false),
      vertex_deltas(overlay_capable ? ins->G->size() : 0),
      edge_deltas(overlay_capable ? ins->G->size() : 0),
      goal_deltas(overlay_capable ? ins->G->size() : 0)
{
}

CollisionTable::~CollisionTable() = default;

int CollisionTable::getCollisionCost(const Vertex *v_from, const Vertex *v_to,
                                     const int t_from,
                                     const int exclude_agent) const
{
  const auto t_to = t_from + 1;
  auto collision = 0;

  if (snapshot_base == nullptr) {
    if (t_to >= 0 &&
        static_cast<std::size_t>(t_to) < body[v_to->id].size()) {
      for (const auto agent : body[v_to->id][t_to]) {
        if (agent != exclude_agent) ++collision;
      }
    }

    if (t_from >= 0 && t_to >= 0 &&
        static_cast<std::size_t>(t_to) < body[v_from->id].size() &&
        static_cast<std::size_t>(t_from) < body[v_to->id].size()) {
      for (const auto first : body[v_from->id][t_to]) {
        for (const auto second : body[v_to->id][t_from]) {
          if (first == second && first != exclude_agent) ++collision;
        }
      }
    }

    for (const auto &[agent, last_timestep] : body_last[v_to->id]) {
      if (agent != exclude_agent && t_to > last_timestep) ++collision;
    }
    return collision;
  }

  const auto &source = *snapshot_base->base;
  if (t_to >= 0 &&
      static_cast<std::size_t>(t_to) < source.body[v_to->id].size()) {
    collision += static_cast<int>(source.body[v_to->id][t_to].size());
  }

  const auto reverse_action = get_direction_index(v_to, v_from);
  if (reverse_action < snapshot_base->edge_counts[v_to->id].size() &&
      t_from >= 0 &&
      static_cast<std::size_t>(t_from) <
          snapshot_base->edge_counts[v_to->id][reverse_action].size()) {
    collision +=
        snapshot_base->edge_counts[v_to->id][reverse_action][t_from];
  }

  for (const auto &[agent, last_timestep] : source.body_last[v_to->id]) {
    static_cast<void>(agent);
    if (t_to > last_timestep) ++collision;
  }
  collision += getOverlayCollisionDelta(v_to, t_from, reverse_action);

  if (exclude_agent >= 0) {
    collision -= getAgentCollisionContribution(exclude_agent, v_from, v_to,
                                               t_from);
  }
  return collision;
}

int CollisionTable::getOverlayCollisionDelta(
    const Vertex *v_to, const int t_from,
    const std::size_t reverse_action) const
{
  const auto t_to = t_from + 1;
  auto collision = 0;
  if (t_to >= 0 && static_cast<std::size_t>(t_to) <
                         vertex_deltas[v_to->id].size()) {
    collision += vertex_deltas[v_to->id][t_to];
  }
  if (reverse_action < edge_deltas[v_to->id].size() && t_from >= 0 &&
      static_cast<std::size_t>(t_from) <
          edge_deltas[v_to->id][reverse_action].size()) {
    collision += edge_deltas[v_to->id][reverse_action][t_from];
  }
  for (const auto &[last_timestep, delta] : goal_deltas[v_to->id]) {
    if (t_to > last_timestep) collision += delta;
  }
  return collision;
}

int CollisionTable::getAgentCollisionContribution(
    const int agent, const Vertex *v_from, const Vertex *v_to,
    const int t_from) const
{
  if (agent < 0 || agent >= N || snapshot_base == nullptr) return 0;
  if (!overridden_agents[agent]) {
    if (!(*snapshot_base->active)[agent]) return 0;
    return get_path_collision_contribution(
        (*snapshot_base->paths)[agent], v_from, v_to, t_from);
  }
  if (!registered_active[agent] || registered_path_refs[agent] == nullptr) {
    return 0;
  }
  return get_path_collision_contribution(*registered_path_refs[agent], v_from,
                                         v_to, t_from);
}

void CollisionTable::copyStateFrom(const CollisionTable &source)
{
  if (overlay_capable || source.overlay_capable || N != source.N ||
      body.size() != source.body.size()) {
    throw std::invalid_argument(
        "cannot copy collision-table state between incompatible tables");
  }
  body = source.body;
  body_last = source.body_last;
}

void CollisionTable::resetOverlayFrom(const CollisionTableSnapshot &source)
{
  if (!overlay_capable || source.base == nullptr || source.paths == nullptr ||
      source.active == nullptr || N != source.base->N ||
      edge_deltas.size() != source.base->body.size()) {
    throw std::invalid_argument("invalid collision-table overlay source");
  }

  clearOverlayDeltas();
  for (const auto agent : touched_agents) {
    registered_path_refs[agent] = nullptr;
    registered_active[agent] = false;
    overridden_agents[agent] = false;
  }
  touched_agents.clear();
  snapshot_base = &source;
}

bool CollisionTable::isOverlay() const { return snapshot_base != nullptr; }

void CollisionTable::applyOverlayPathDelta(const Path &path, const int delta)
{
  if (path.empty() || path.front() == nullptr || delta == 0) return;
  const auto final_time = path.size() - 1;
  for (std::size_t t = 0; t <= final_time; ++t) {
    const auto *vertex = path[t];
    if (vertex == nullptr) continue;
    auto &counts = vertex_deltas[vertex->id];
    if (counts.size() <= t) counts.resize(t + 1, 0);
    if (counts[t] == 0) touched_delta_vertices.emplace_back(vertex->id, t);
    counts[t] += delta;

    if (t == final_time || path[t + 1] == nullptr) continue;
    const auto action = get_direction_index(vertex, path[t + 1]);
    if (action >= edge_deltas[vertex->id].size()) {
      throw std::invalid_argument("path contains a non-graph transition");
    }
    auto &edge_times = edge_deltas[vertex->id][action];
    if (edge_times.size() <= t) edge_times.resize(t + 1, 0);
    if (edge_times[t] == 0) {
      touched_delta_edges.push_back({vertex->id, action, t});
    }
    edge_times[t] += delta;
  }
  if (path.back() != nullptr) {
    const auto goal_vertex = path.back()->id;
    if (goal_deltas[goal_vertex].empty()) {
      touched_delta_goals.push_back(goal_vertex);
    }
    goal_deltas[goal_vertex].emplace_back(static_cast<int>(final_time), delta);
  }
}

void CollisionTable::enrollPath(const int i, Path &path)
{
  if (snapshot_base == nullptr) {
    if (overlay_capable) {
      throw std::logic_error(
          "local collision-table overlay is not initialized");
    }
    if (path.empty() || path.front() == nullptr) return;
    const auto final_time = path.size() - 1;
    for (std::size_t t = 0; t <= final_time; ++t) {
      const auto *vertex = path[t];
      if (vertex == nullptr) continue;
      while (body[vertex->id].size() <= t) body[vertex->id].emplace_back();
      body[vertex->id][t].push_back(i);
    }
    if (path.back() != nullptr) {
      body_last[path.back()->id].emplace_back(i,
                                              static_cast<int>(final_time));
    }
    return;
  }

  applyOverlayPathDelta(path, 1);
  if (0 <= i && i < N) {
    if (!overridden_agents[i]) touched_agents.push_back(i);
    registered_path_refs[i] = &path;
    registered_active[i] = !path.empty() && path.front() != nullptr;
    overridden_agents[i] = true;
  }
}

void CollisionTable::clearPath(const int i, Path &path)
{
  if (snapshot_base == nullptr) {
    if (overlay_capable) {
      throw std::logic_error(
          "local collision-table overlay is not initialized");
    }
    if (path.empty() || path.front() == nullptr) return;
    const auto final_time = path.size() - 1;
    for (std::size_t t = 0; t <= final_time; ++t) {
      const auto *vertex = path[t];
      if (vertex == nullptr || t >= body[vertex->id].size()) continue;
      auto &entry = body[vertex->id][t];
      const auto itr = std::find(entry.begin(), entry.end(), i);
      if (itr != entry.end()) entry.erase(itr);
    }
    if (path.back() != nullptr) {
      auto &goals = body_last[path.back()->id];
      const auto goal = std::make_pair(i, static_cast<int>(final_time));
      const auto itr = std::find(goals.begin(), goals.end(), goal);
      if (itr != goals.end()) goals.erase(itr);
    }
    return;
  }

  if (i < 0 || i >= N || path.empty() || path.front() == nullptr) return;
  if (overridden_agents[i]) {
    if (!registered_active[i]) return;
    if (registered_path_refs[i] == nullptr ||
        *registered_path_refs[i] != path) {
      throw std::invalid_argument("overlay path does not match local state");
    }
  } else if ((*snapshot_base->active)[i]) {
    if ((*snapshot_base->paths)[i] != path) {
      throw std::invalid_argument("overlay path does not match snapshot");
    }
  } else {
    touched_agents.push_back(i);
    overridden_agents[i] = true;
    registered_active[i] = false;
    return;
  }

  applyOverlayPathDelta(path, -1);
  if (!overridden_agents[i]) touched_agents.push_back(i);
  overridden_agents[i] = true;
  registered_path_refs[i] = nullptr;
  registered_active[i] = false;
}

void CollisionTable::clearOverlayDeltas()
{
  for (const auto &[vertex, time] : touched_delta_vertices) {
    if (time < vertex_deltas[vertex].size()) vertex_deltas[vertex][time] = 0;
  }
  for (const auto &cell : touched_delta_edges) {
    if (cell.action < edge_deltas[cell.vertex].size() &&
        cell.time < edge_deltas[cell.vertex][cell.action].size()) {
      edge_deltas[cell.vertex][cell.action][cell.time] = 0;
    }
  }
  for (const auto vertex : touched_delta_goals) goal_deltas[vertex].clear();
  touched_delta_vertices.clear();
  touched_delta_edges.clear();
  touched_delta_goals.clear();
}

CollisionTableSnapshot::CollisionTableSnapshot(const Instance *ins)
    : base(nullptr), paths(nullptr), active(nullptr), edge_counts(ins->G->size())
{
}

void CollisionTableSnapshot::reset(
    const CollisionTable &source,
    const std::vector<Path> &registered_paths,
    const std::vector<bool> &registered_active)
{
  if (source.isOverlay() || registered_paths.size() != source.N ||
      registered_active.size() != source.N ||
      edge_counts.size() != source.body.size()) {
    throw std::invalid_argument("invalid shared collision-table snapshot");
  }

  for (const auto &cell : touched_edges) {
    if (cell.action < edge_counts[cell.vertex].size() &&
        cell.time < edge_counts[cell.vertex][cell.action].size()) {
      edge_counts[cell.vertex][cell.action][cell.time] = 0;
    }
  }
  touched_edges.clear();

  base = &source;
  paths = &registered_paths;
  active = &registered_active;
  for (int i = 0; i < source.N; ++i) {
    if (!registered_active[i]) continue;
    const auto &path = registered_paths[i];
    if (path.empty() || path.front() == nullptr) continue;
    for (std::size_t t = 0; t + 1 < path.size(); ++t) {
      if (path[t] == nullptr || path[t + 1] == nullptr) continue;
      const auto action = get_direction_index(path[t], path[t + 1]);
      if (action >= edge_counts[path[t]->id].size()) {
        throw std::invalid_argument("path contains a non-graph transition");
      }
      auto &times = edge_counts[path[t]->id][action];
      if (times.size() <= t) times.resize(t + 1, 0);
      if (times[t] == 0) {
        touched_edges.push_back({path[t]->id, action, t});
      }
      ++times[t];
    }
  }
}

void CollisionTable::print()
{
  std::cout << "=== CollisionTable dump (t <= 30) ===\n";
  if (snapshot_base != nullptr) {
    std::cout << "group-local overlay; base and sparse deltas are active\n";
  }
  for (int v = 0; v < static_cast<int>(body.size()); ++v) {
    for (int t = 0; t < static_cast<int>(body[v].size()) && t <= 30; ++t) {
      const auto &agents = body[v][t];
      if (agents.empty()) continue;
      std::cout << "Vertex " << v << ", Time " << t << " : ";
      for (auto agent : agents) std::cout << agent << ' ';
      std::cout << '\n';
    }
  }
  std::cout << "--- goal occupancy ---\n";
  for (int v = 0; v < static_cast<int>(body_last.size()); ++v) {
    for (auto [agent, last_t] : body_last[v]) {
      if (last_t <= 30) {
        std::cout << "Vertex " << v << " : (agent=" << agent
                  << ", goal_t=" << last_t << ")\n";
      }
    }
  }
  std::cout << "=== end ===\n";
}

void CollisionTable::printEntries() const
{
  std::size_t printed = 0;
  std::cout << "=== CollisionTable entries ===\n";
  if (snapshot_base != nullptr) {
    std::cout << "group-local overlay; base and sparse deltas are active\n";
  }
  for (std::size_t v = 0; v < body.size(); ++v) {
    for (std::size_t t = 0; t < body[v].size(); ++t) {
      for (const auto agent : body[v][t]) {
        std::cout << '[' << printed << "] body: vertex=" << v
                  << ", time=" << t << ", agent=" << agent << '\n';
        ++printed;
      }
    }
  }
  for (std::size_t v = 0; v < body_last.size(); ++v) {
    for (const auto &[agent, last_t] : body_last[v]) {
      std::cout << '[' << printed << "] goal: vertex=" << v
                << ", last_time=" << last_t << ", agent=" << agent << '\n';
      ++printed;
    }
  }
  std::cout << "=== CollisionTable entries shown: " << printed << " ===\n";
}
