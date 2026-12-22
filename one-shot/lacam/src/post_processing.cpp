#include "../include/post_processing.hpp"

#include "../include/dist_table.hpp"

bool is_feasible_solution(const Instance &ins, const Solution &solution,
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

void print_stats(const int verbose, const Deadline *deadline,
                 const Instance &ins, const Solution &solution,
                 const double comp_time_ms, const std::size_t pibt_calls)
{
  auto ceil = [](float x) { return std::ceil(x * 100) / 100; };
  auto dist_table = DistTable(ins);
  const auto makespan = get_makespan(solution);
  const auto makespan_lb = get_makespan_lower_bound(ins, dist_table);
  const auto sum_of_costs = get_sum_of_costs(solution);
  const auto sum_of_costs_lb = get_sum_of_costs_lower_bound(ins, dist_table);
  const auto sum_of_loss = get_sum_of_loss(solution);
  info(1, verbose, deadline, "solved", "\tcomp_time_ms: ", comp_time_ms,
       "\tmakespan: ", makespan, " (lb=", makespan_lb,
       ", ub=", ceil((float)makespan / makespan_lb), ")",
       "\tsum_of_costs: ", sum_of_costs, " (lb=", sum_of_costs_lb,
       ", ub=", ceil((float)sum_of_costs / sum_of_costs_lb), ")",
       "\tsum_of_loss: ", sum_of_loss, " (lb=", sum_of_costs_lb,
       ", ub=", ceil((float)sum_of_loss / sum_of_costs_lb), ")",
       "\tpibt_calls: ", pibt_calls);
}

// for log of map_name
static const std::regex r_map_name = std::regex(R"(.+/(.+))");

void make_log(const Instance &ins, const Solution &solution,
              const std::string &output_name, const double comp_time_ms,
              const std::string &map_name, const int seed, const bool log_short,
              const LocalGuide *local_guide, const double comp_time_init_ms,
              const Solution &solution_init, const long long pibt_calls)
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
  log << "solved=" << !solution.empty() << "\n";
  log << "soc=" << get_sum_of_costs(solution) << "\n";
  log << "soc_lb=" << get_sum_of_costs_lower_bound(ins, dist_table) << "\n";
  log << "makespan=" << get_makespan(solution) << "\n";
  log << "makespan_lb=" << get_makespan_lower_bound(ins, dist_table) << "\n";
  log << "sum_of_loss=" << get_sum_of_loss(solution) << "\n";
  log << "sum_of_loss_lb=" << get_sum_of_costs_lower_bound(ins, dist_table)
      << "\n";
  log << "comp_time=" << comp_time_ms << "\n";
  if (pibt_calls >= 0) log << "pibt_calls=" << pibt_calls << "\n";
  if (!LocalGuide::ON) {
    log << "lg_grouping=disabled\n";
  } else if (!LocalGuide::PARALLEL_STALE_REBUILD) {
    log << "lg_grouping=centralized\n";
  } else {
    log << "lg_grouping="
        << local_guide_grouping_name(LocalGuide::GROUPING) << "\n";
  }
  if (LocalGuide::PARALLEL_STALE_REBUILD && local_guide != nullptr) {
    log << "lg_intergroup_refinement_sync="
        << LocalGuide::INTERGROUP_REFINEMENT_SYNC << "\n";
    log << "lg_parallel_workers_requested=" << LocalGuide::PARALLEL_WORKERS
        << "\n";
    log << "lg_parallel_workers_effective="
        << local_guide->get_effective_parallel_workers() << "\n";
  }
  if (LocalGuide::SEQUENTIAL_PROFILING && local_guide != nullptr) {
    log << "lg_sequential_profiling=true\n";
    log << "lg_collision_table_initialization_time_ms="
        << local_guide->get_collision_table_initialization_time_ms() << "\n";
    log << "lg_collision_snapshot_build_time_ms="
        << local_guide->get_collision_snapshot_build_time_ms() << "\n";
    log << "lg_stale_paths_copy_time_ms="
        << local_guide->get_stale_paths_copy_time_ms() << "\n";
    log << "lg_random_seed_setup_time_ms="
        << local_guide->get_random_seed_setup_time_ms() << "\n";
    log << "lg_local_ct_clear_time_ms="
        << local_guide->get_local_ct_clear_time_ms() << "\n";
    log << "lg_replanner_run_time_ms="
        << local_guide->get_replanner_run_time_ms() << "\n";
    log << "lg_local_ct_enroll_time_ms="
        << local_guide->get_local_ct_enroll_time_ms() << "\n";
    log << "lg_group_processing_time_ms="
        << local_guide->get_group_processing_time_ms() << "\n";
  }
  if (comp_time_init_ms >= 0.0) {
    log << "comp_time_init=" << comp_time_init_ms << "\n";
  }
  if (!solution_init.empty()) {
    log << "soc_init=" << get_sum_of_costs(solution_init) << "\n";
  }
  log << "seed=" << seed << "\n";
  if (log_short) return;
  log << "starts=";
  for (size_t i = 0; i < ins.N; ++i) {
    auto k = ins.starts[i]->index;
    log << "(" << get_x(k) << "," << get_y(k) << "),";
  }
  log << "\ngoals=";
  for (size_t i = 0; i < ins.N; ++i) {
    auto k = ins.goals[i]->index;
    log << "(" << get_x(k) << "," << get_y(k) << "),";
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

  if (LocalGuide::ON && local_guide != nullptr) {
    if (LocalGuide::SAVE) {
      log << "local_guidance=\n";
      log << "history_size=" << local_guide->get_history_size() << "\n";

      for (int step = 0; step < local_guide->get_history_size(); ++step) {
        const auto &paths = local_guide->get_paths_at_step(step);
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

    if (LocalGuide::SAVE_GROUPS || LocalGuide::SAVE_PARTITION_OWNERS) {
      log << "local_guidance_groups=\n";
      log << "group_history_size=" << local_guide->get_groups_history_size()
          << "\n";
      for (int step = 0; step < local_guide->get_groups_history_size(); ++step) {
        const auto &groups = local_guide->get_groups_at_step(step);
        log << "step" << step << ":\n";
        for (size_t g = 0; g < groups.size(); ++g) {
          log << "group" << g << ":";
          for (auto agent : groups[g]) log << agent << ",";
          log << "\n";
        }
      }
    }

    if (LocalGuide::SAVE_GROUP_SIZES) {
      log << "local_guidance_group_sizes=\n";
      log << "group_size_history_size="
          << local_guide->get_group_sizes_history_size() << "\n";
      for (std::size_t construct = 0;
           construct < local_guide->get_group_sizes_history_size();
           ++construct) {
        const auto& group_sizes =
            local_guide->get_group_sizes_at_construct(construct);
        log << "construct" << construct << ":";
        for (const auto group_size : group_sizes) {
          log << group_size << ",";
        }
        log << "\n";
      }
    }

    if (LocalGuide::SAVE_VORONOI_SITES) {
      log << "local_guidance_voronoi_sites=\n";
      log << "site_history_size="
          << local_guide->get_voronoi_sites_history_size() << "\n";
      for (int step = 0;
           step < local_guide->get_voronoi_sites_history_size(); ++step) {
        const auto& sites = local_guide->get_voronoi_sites_at_step(step);
        log << "step" << step << ":\n";
        for (const auto& site : sites) {
          log << "site" << site.group_index << ":" << site.vertex_index << ","
              << site.x << "," << site.y << "\n";
        }
      }
    }

    if (LocalGuide::SAVE_VORONOI_OWNERS) {
      log << "local_guidance_voronoi_owners=\n";
      log << "owner_history_size="
          << local_guide->get_voronoi_sites_history_size() << "\n";
      for (int step = 0;
           step < local_guide->get_voronoi_sites_history_size(); ++step) {
        const auto owners = local_guide->get_voronoi_owners_at_step(step);
        log << "step" << step << ":\n";
        for (const auto& owner : owners) {
          log << "cell" << owner.vertex_index << ":" << owner.x << ","
              << owner.y << "," << owner.group_index << "\n";
        }
      }
    }

    if (LocalGuide::SAVE_PARTITION_OWNERS) {
      log << "local_guidance_partition_owners=\n";
      log << "partition_grouping="
          << local_guide_grouping_name(LocalGuide::GROUPING) << "\n";
      log << "partition_static=" << local_guide->partition_is_static()
          << "\n";
      log << "partition_owner_history_size="
          << local_guide->get_partition_owners_history_size() << "\n";
      for (int step = 0;
           step < local_guide->get_partition_owners_history_size(); ++step) {
        const auto owners = local_guide->get_partition_owners_at_step(step);
        log << "step" << step << ":\n";
        for (const auto& owner : owners) {
          log << "cell" << owner.vertex_index << ":" << owner.x << ","
              << owner.y << "," << owner.group_index << "\n";
        }
      }
    }
  }

  log.close();
}
