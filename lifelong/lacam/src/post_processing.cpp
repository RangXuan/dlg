#include "../include/post_processing.hpp"

#include "../include/dist_table.hpp"

bool is_feasible_solution(const Instance& ins, const Solution& solution,
                          const int verbose)
{
  if (solution.empty()) return true;

  // check start locations
  if (!is_same_config(solution.front(), ins.starts)) {
    info(1, verbose, "invalid starts");
    return false;
  }

  // check goal locations
  if (!is_same_config(solution.back(), ins.goals)) {
    info(1, verbose, "invalid goals");
    return false;
  }

  for (size_t t = 1; t < solution.size(); ++t) {
    for (size_t i = 0; i < ins.N; ++i) {
      auto v_i_from = solution[t - 1][i];
      auto v_i_to = solution[t][i];
      // check connectivity
      if (v_i_from != v_i_to &&
          std::find(v_i_to->neighbor.begin(), v_i_to->neighbor.end(),
                    v_i_from) == v_i_to->neighbor.end()) {
        info(1, verbose, "invalid move");
        return false;
      }

      // check conflicts
      for (size_t j = i + 1; j < ins.N; ++j) {
        auto v_j_from = solution[t - 1][j];
        auto v_j_to = solution[t][j];
        // vertex conflicts
        if (v_j_to == v_i_to) {
          info(1, verbose, "vertex conflict between agent-", i, " and agent-",
               j, " at vertex-", v_i_to->id, " at timestep ", t);
          return false;
        }
        // swap conflicts
        if (v_j_to == v_i_from && v_j_from == v_i_to) {
          info(1, verbose, "edge conflict");
          return false;
        }
      }
    }
  }

  return true;
}

bool is_feasible_solution_relax_goal(const Instance& ins,
                                     const Solution& solution,
                                     const int verbose)
{
  if (solution.empty()) return true;

  // check start locations
  if (!is_same_config(solution.front(), ins.starts)) {
    info(1, verbose, "invalid starts");
    return false;
  }

  std::vector<uint8_t> visited(ins.N, 0);
  int visited_cnt = 0;
  for (size_t t = 0; t < solution.size(); ++t) {
    for (size_t i = 0; i < ins.N; ++i) {
      if (visited[i]) continue;
      if (solution[t][i]->id == ins.goals[i]->id) {
        visited[i] = 1;
        ++visited_cnt;
      }
    }
  }
  if (visited_cnt != static_cast<int>(ins.N)) {
    info(1, verbose, "invalid relaxed goals");
    return false;
  }

  for (size_t t = 1; t < solution.size(); ++t) {
    for (size_t i = 0; i < ins.N; ++i) {
      auto v_i_from = solution[t - 1][i];
      auto v_i_to = solution[t][i];
      // check connectivity
      if (v_i_from != v_i_to &&
          std::find(v_i_to->neighbor.begin(), v_i_to->neighbor.end(),
                    v_i_from) == v_i_to->neighbor.end()) {
        info(1, verbose, "invalid move");
        return false;
      }

      // check conflicts
      for (size_t j = i + 1; j < ins.N; ++j) {
        auto v_j_from = solution[t - 1][j];
        auto v_j_to = solution[t][j];
        // vertex conflicts
        if (v_j_to == v_i_to) {
          info(1, verbose, "vertex conflict between agent-", i, " and agent-",
               j, " at vertex-", v_i_to->id, " at timestep ", t);
          return false;
        }
        // swap conflicts
        if (v_j_to == v_i_from && v_j_from == v_i_to) {
          info(1, verbose, "edge conflict");
          return false;
        }
      }
    }
  }

  return true;
}

void print_stats(const int verbose, const Deadline* deadline,
                 const Instance& ins, const Solution& solution,
                 const double comp_time_ms, const char* state_label)
{
  auto ceil = [](float x) { return std::ceil(x * 100) / 100; };
  auto dist_table = DistTable(ins);
  const auto makespan = get_makespan(solution);
  const auto makespan_lb = get_makespan_lower_bound(ins, dist_table);
  const auto sum_of_costs = get_sum_of_costs(solution);
  const auto sum_of_costs_lb = get_sum_of_costs_lower_bound(ins, dist_table);
  const bool solved =
      !solution.empty() && is_same_config(solution.back(), ins.goals);
  const char* label =
      state_label != nullptr ? state_label : (solved ? "solved" : "failed");
  info(2, verbose, deadline, label, "\tmakespan: ", makespan,
       " (lb=", makespan_lb, ", ub=", ceil((float)makespan / makespan_lb), ")",
       "\tsum_of_costs: ", sum_of_costs, " (lb=", sum_of_costs_lb,
       ", ub=", ceil((float)sum_of_costs / sum_of_costs_lb), ")");
}

// for log of map_name
static const std::regex r_map_name = std::regex(R"(.+/(.+))");

void make_log(const Instance& ins, const Solution& solution,
              const std::string& output_name, const double comp_time_ms,
              const std::string& map_name, const int seed, const bool log_short,
              const LocalGuide* local_guide, const double comp_time_init_ms,
              const Solution& solution_init,
              const std::vector<Config>* lifelong_goals_history,
              const LifelongLbSpMetrics* lifelong_lb_sp_metrics,
              const int goal_change_count,
              const std::vector<std::vector<Path>>* local_guidance_history,
              const bool* override_solved,
              const LifelongLocalGuideMetadata* lifelong_local_guide_metadata)
{
  // map name
  std::smatch results;
  const auto map_recorded_name =
      (std::regex_match(map_name, results, r_map_name)) ? results[1].str()
                                                        : map_name;

  // for instance-specific values
  auto dist_table = DistTable(ins);

  // log for visualizer
  auto get_x = [&](int k) { return k % ins.G->width; };
  auto get_y = [&](int k) { return k / ins.G->width; };
  std::ofstream log;
  log.open(output_name, std::ios::out);
  log << "agents=" << ins.N << "\n";
  log << "map_file=" << map_recorded_name << "\n";
  log << "solver=planner\n";
  bool solved_flag = override_solved ? *override_solved : !solution.empty();
  log << "solved=" << solved_flag << "\n";
  log << "soc=" << get_sum_of_costs(solution) << "\n";
  log << "soc_lb=" << get_sum_of_costs_lower_bound(ins, dist_table) << "\n";
  log << "makespan=" << get_makespan(solution) << "\n";
  log << "makespan_lb=" << get_makespan_lower_bound(ins, dist_table) << "\n";
  log << "sum_of_loss=" << get_sum_of_loss(solution) << "\n";
  log << "sum_of_loss_lb=" << get_sum_of_costs_lower_bound(ins, dist_table)
      << "\n";
  log << "comp_time=" << comp_time_ms << "\n";
  if (comp_time_init_ms >= 0.0) {
    log << "comp_time_init=" << comp_time_init_ms << "\n";
  }
  if (!solution_init.empty()) {
    log << "soc_init=" << get_sum_of_costs(solution_init) << "\n";
  }
  log << "seed=" << seed << "\n";
  if (LocalGuide::PARALLEL_STALE_REBUILD && local_guide != nullptr) {
    log << "lg_intergroup_refinement_sync="
        << LocalGuide::INTERGROUP_REFINEMENT_SYNC << "\n";
    log << "lg_parallel_workers_requested=" << LocalGuide::PARALLEL_WORKERS
        << "\n";
    log << "lg_parallel_workers_effective="
        << local_guide->get_effective_parallel_workers() << "\n";
    log << "lg_grouping_time_ms=" << local_guide->get_grouping_time_ms()
        << "\n";
    log << "lg_collision_snapshot_build_time_ms="
        << local_guide->get_collision_snapshot_build_time_ms() << "\n";
    log << "lg_collision_table_setup_time_ms="
        << local_guide->get_collision_table_setup_time_ms() << "\n";
    log << "lg_replanner_run_time_ms="
        << local_guide->get_replanner_run_time_ms() << "\n";
    log << "lg_group_processing_time_ms="
        << local_guide->get_group_processing_time_ms() << "\n";
  }
  if (LocalGuide::SEQUENTIAL_PROFILING && local_guide != nullptr) {
    log << "lg_sequential_profiling=true\n";
  }
  // Realtime-compatible metric from lifelong goals history, if available
  if (lifelong_goals_history != nullptr && !lifelong_goals_history->empty()) {
    long long total_completed_tasks_modified = 0;
    for (size_t t = 1; t < lifelong_goals_history->size(); ++t) {
      const auto& prev_goals = (*lifelong_goals_history)[t - 1];
      const auto& curr_goals = (*lifelong_goals_history)[t];
      const size_t n = std::min(prev_goals.size(), curr_goals.size());
      for (size_t i = 0; i < n; ++i) {
        if (curr_goals[i] != prev_goals[i]) ++total_completed_tasks_modified;
      }
    }
    log << "total_completed_tasks=" << total_completed_tasks_modified << "\n";
  }
  if (lifelong_lb_sp_metrics != nullptr) {
    log << "lb_sp_dist_sum=" << lifelong_lb_sp_metrics->dist_sum << "\n";
    log << "lb_sp_dist_avg_agent=" << lifelong_lb_sp_metrics->dist_avg_agent
        << "\n";
    log << "lb_sp_dist_max_agent=" << lifelong_lb_sp_metrics->dist_max_agent
        << "\n";
    log << "lb_sp_task_count=" << lifelong_lb_sp_metrics->task_count << "\n";
    log << "lb_sp_unreachable_task_count="
        << lifelong_lb_sp_metrics->unreachable_task_count << "\n";
  }
  if (log_short) return;
  log << "starts=";
  for (size_t i = 0; i < ins.N; ++i) {
    auto k = ins.starts[i]->index;
    log << "(" << get_x(k) << "," << get_y(k) << "),";
  }
  log << "\ngoals=";
  // Lifelong mode: output goals history per timestep if provided
  if (lifelong_goals_history != nullptr && !lifelong_goals_history->empty()) {
    log << "\n";
    for (size_t t = 0; t < lifelong_goals_history->size(); ++t) {
      log << t << ":";
      const auto& goals_at_t = (*lifelong_goals_history)[t];
      for (const auto& goal : goals_at_t) {
        auto k = goal->index;
        log << "(" << get_x(k) << "," << get_y(k) << "),";
      }
      log << "\n";
    }
  } else {
    for (size_t i = 0; i < ins.N; ++i) {
      auto k = ins.goals[i]->index;
      log << "(" << get_x(k) << "," << get_y(k) << "),";
    }
  }
  log << "\nsolution=\n";
  for (size_t t = 0; t < solution.size(); ++t) {
    log << t << ":";
    auto C = solution[t];
    for (auto v : C) {
      log << "(" << get_x(v->index) << "," << get_y(v->index) << "),";
    }
    log << "\n";
  }

  if (LocalGuide::ON && LocalGuide::SAVE &&
      (local_guide != nullptr || local_guidance_history != nullptr)) {
    log << "local_guidance=\n";
    if (local_guidance_history != nullptr) {
      log << "history_size=" << local_guidance_history->size() << "\n";
      for (size_t step = 0; step < local_guidance_history->size(); ++step) {
        const auto& paths = (*local_guidance_history)[step];
        log << "step" << step << ":\n";
        for (size_t i = 0; i < ins.N; ++i) {
          log << "agent" << i << ":";
          for (size_t t = 0; t < paths[i].size(); ++t) {
            if (paths[i][t] != nullptr) {
              log << "(" << get_x(paths[i][t]->index) << ","
                  << get_y(paths[i][t]->index) << "),";
            }
          }
          log << "\n";
        }
      }
    } else if (local_guide != nullptr) {
      log << "history_size=" << local_guide->get_history_size() << "\n";
      for (int step = 0; step < local_guide->get_history_size(); ++step) {
        const auto& paths = local_guide->get_paths_at_step(step);
        log << "step" << step << ":\n";
        for (size_t i = 0; i < ins.N; ++i) {
          log << "agent" << i << ":";
          for (size_t t = 0; t < paths[i].size(); ++t) {
            if (paths[i][t] != nullptr) {
              log << "(" << get_x(paths[i][t]->index) << ","
                  << get_y(paths[i][t]->index) << "),";
            }
          }
          log << "\n";
        }
      }
    }
  }

  if (LocalGuide::ON && LocalGuide::SAVE_GROUPS &&
      (local_guide != nullptr || lifelong_local_guide_metadata != nullptr)) {
    log << "local_guidance_groups=\n";
    const auto external_groups = lifelong_local_guide_metadata != nullptr
                                     ? &lifelong_local_guide_metadata->groups
                                     : nullptr;
    const auto group_history_size =
        external_groups != nullptr
            ? external_groups->size()
            : static_cast<std::size_t>(local_guide->get_groups_history_size());
    log << "group_history_size=" << group_history_size << "\n";
    for (std::size_t step = 0; step < group_history_size; ++step) {
      const auto &groups = external_groups != nullptr
                               ? (*external_groups)[step]
                               : local_guide->get_groups_at_step(step);
      log << "step" << step << ":\n";
      for (std::size_t group = 0; group < groups.size(); ++group) {
        log << "group" << group << ":";
        for (const auto agent : groups[group]) log << agent << ",";
        log << "\n";
      }
    }
  }

  if (LocalGuide::ON && LocalGuide::SAVE_GROUP_SIZES &&
      (local_guide != nullptr || lifelong_local_guide_metadata != nullptr)) {
    log << "local_guidance_group_sizes=\n";
    const auto external_sizes =
        lifelong_local_guide_metadata != nullptr
            ? &lifelong_local_guide_metadata->group_sizes
            : nullptr;
    const auto size_history_count =
        external_sizes != nullptr
            ? external_sizes->size()
            : local_guide->get_group_sizes_history_size();
    log << "group_size_history_size=" << size_history_count << "\n";
    for (std::size_t construct = 0; construct < size_history_count;
         ++construct) {
      const auto &sizes = external_sizes != nullptr
                              ? (*external_sizes)[construct]
                              : local_guide->get_group_sizes_at_construct(
                                    construct);
      log << "construct" << construct << ":";
      for (const auto size : sizes) log << size << ",";
      log << "\n";
    }
  }

  if (LocalGuide::ON && LocalGuide::SAVE_VORONOI_SITES &&
      (local_guide != nullptr || lifelong_local_guide_metadata != nullptr)) {
    log << "local_guidance_voronoi_sites=\n";
    const auto external_sites =
        lifelong_local_guide_metadata != nullptr
            ? &lifelong_local_guide_metadata->voronoi_sites
            : nullptr;
    const auto site_history_size =
        external_sites != nullptr
            ? external_sites->size()
            : static_cast<std::size_t>(
                  local_guide->get_voronoi_sites_history_size());
    log << "site_history_size=" << site_history_size << "\n";
    for (std::size_t step = 0; step < site_history_size; ++step) {
      const auto &sites = external_sites != nullptr
                              ? (*external_sites)[step]
                              : local_guide->get_voronoi_sites_at_step(step);
      log << "step" << step << ":\n";
      for (const auto &site : sites) {
        log << "site" << site.group_index << ":" << site.vertex_index << ","
            << site.x << "," << site.y << "\n";
      }
    }
  }

  if (LocalGuide::ON && LocalGuide::SAVE_VORONOI_OWNERS &&
      (local_guide != nullptr || lifelong_local_guide_metadata != nullptr)) {
    log << "local_guidance_voronoi_owners=\n";
    const auto external_owners =
        lifelong_local_guide_metadata != nullptr
            ? &lifelong_local_guide_metadata->voronoi_owners
            : nullptr;
    const auto owner_history_size =
        external_owners != nullptr
            ? external_owners->size()
            : static_cast<std::size_t>(
                  local_guide->get_voronoi_sites_history_size());
    log << "owner_history_size=" << owner_history_size << "\n";
    for (std::size_t step = 0; step < owner_history_size; ++step) {
      const auto owners = external_owners != nullptr
                              ? (*external_owners)[step]
                              : local_guide->get_voronoi_owners_at_step(step);
      log << "step" << step << ":\n";
      for (const auto &owner : owners) {
        log << "cell" << owner.vertex_index << ":" << owner.x << ","
            << owner.y << "," << owner.group_index << "\n";
      }
    }
  }

  log.close();
}
