/*
 * implementation of PIBT
 *
 * references:
 * Priority Inheritance with Backtracking for Iterative Multi-agent Path
 * Finding. Keisuke Okumura, Manao Machida, Xavier Défago & Yasumasa Tamura.
 * Artificial Intelligence (AIJ). 2022.
 *
 * swap:
 * Improving lacam for scalable eventually optimal multi-agent pathfinding.
 * Keisuke Okumura.
 * IJCAI. 2023.
 */
#pragma once
#include "dist_table.hpp"
#include "graph.hpp"
#include "instance.hpp"
#include "local_guide.hpp"
#include "utils.hpp"

// primary cost, next-step hindrance, random tie-break
using PIBTHeuristic = std::tuple<int, int, float>;

struct PIBT {
  const Instance *ins;
  std::mt19937 MT;
  std::uniform_real_distribution<float> rrd;  // random, real distribution

  // solver utils
  const int N;  // number of agents
  const int V_size;
  DistTable *D;

  // specific to PIBT
  const int NO_AGENT;
  std::vector<int> occupied_now;                 // for quick collision checking
  std::vector<int> occupied_next;                // for quick collision checking
  std::vector<std::array<Vertex *, 5> > C_next;  // next location candidates
  std::array<PIBTHeuristic, 5> C_cost;
  std::vector<std::array<int, 5> > C_indices;
  std::array<int, 4> neighbor_agents;

  // hyper parameters
  static bool ENABLE_NEXT_STEP_HINDRANCE;

  // guidance
  LocalGuide *local_guide;

  // Number of top-level configuration-generation attempts. Recursive
  // priority-inheritance calls to funcPIBT are intentionally excluded.
  std::size_t call_count;

  PIBT(const Instance *_ins, DistTable *_D, int seed = 0);
  ~PIBT();

  bool set_new_config(const Config &Q_from, Config &Q_to,
                      const std::vector<int> &order);
  std::size_t get_call_count() const;
  bool funcPIBT(const int i, const Config &Q_from, Config &Q_to);
  int get_next_step_hindrance(const int i, const Config &Q_from,
                              Vertex *u) const;

  int is_swap_required_and_possible(const int ai, const Config &Q_from,
                                    Config &Q_to, Vertex *v_i_target);
  bool is_swap_required(const int pusher, const int puller,
                        Vertex *v_pusher_origin, Vertex *v_puller_origin);
  bool is_swap_possible(Vertex *v_pusher_origin, Vertex *v_puller_origin);
};
