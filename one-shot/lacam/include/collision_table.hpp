#pragma once

#include <array>
#include <cstddef>

#include "graph.hpp"
#include "instance.hpp"
#include "utils.hpp"

using CollisionEdgeCounts =
    std::vector<std::array<std::vector<int>, 5>>;

enum class CollisionTableMode {
  OWNER,
  LOCAL_OVERLAY,
};

struct CollisionTableSnapshot;

struct CollisionTable {
  // vertex, time, agents
  std::vector<std::vector<std::vector<int>>> body;
  // goal occupancy as (agent, last_timestep)
  std::vector<std::vector<std::pair<int, int>>> body_last;
  const int N;

  explicit CollisionTable(
      const Instance *ins,
      CollisionTableMode mode = CollisionTableMode::OWNER);
  ~CollisionTable();

  int getCollisionCost(const Vertex *v_from, const Vertex *v_to,
                       int t_from, int exclude_agent = -1) const;
  void copyStateFrom(const CollisionTable &source);
  // Start a group-local view over a read-only round snapshot. Subsequent
  // clear/enroll operations are stored as sparse deltas.
  void resetOverlayFrom(const CollisionTableSnapshot &source);
  bool isOverlay() const;
  void enrollPath(int i, Path &path);
  void clearPath(int i, Path &path);
  void print();
  void printEntries() const;

private:
  struct EdgeCell {
    int vertex;
    std::size_t action;
    std::size_t time;
  };

  const bool overlay_capable;
  const CollisionTableSnapshot *snapshot_base;

  // An overlay references paths owned by LocalGuide instead of copying them.
  std::vector<const Path *> registered_path_refs;
  std::vector<bool> registered_active;
  std::vector<bool> overridden_agents;
  std::vector<int> touched_agents;

  // Signed sparse occupancy changes for a group-local overlay.
  std::vector<std::vector<int>> vertex_deltas;
  CollisionEdgeCounts edge_deltas;
  std::vector<std::vector<std::pair<int, int>>> goal_deltas;
  std::vector<std::pair<int, std::size_t>> touched_delta_vertices;
  std::vector<EdgeCell> touched_delta_edges;
  std::vector<int> touched_delta_goals;

  int getOverlayCollisionDelta(const Vertex *v_to, int t_from,
                               std::size_t reverse_action) const;
  int getAgentCollisionContribution(int agent, const Vertex *v_from,
                                    const Vertex *v_to, int t_from) const;
  void applyOverlayPathDelta(const Path &path, int delta);
  void clearOverlayDeltas();
};

// Immutable edge index shared by group-local overlays. Vertex and goal
// occupancy stay in the global CollisionTable.
struct CollisionTableSnapshot {
  explicit CollisionTableSnapshot(const Instance *ins);

  void reset(const CollisionTable &source,
             const std::vector<Path> &registered_paths,
             const std::vector<bool> &registered_active);

private:
  friend struct CollisionTable;

  struct EdgeCell {
    int vertex;
    std::size_t action;
    std::size_t time;
  };

  const CollisionTable *base;
  const std::vector<Path> *paths;
  const std::vector<bool> *active;
  CollisionEdgeCounts edge_counts;
  std::vector<EdgeCell> touched_edges;
};
