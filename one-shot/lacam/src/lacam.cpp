#include "../include/lacam.hpp"

bool LaCAM::ANYTIME = false;
bool LaCAM::PROFILE_CONFIGURATION = false;

HNode::HNode(Config _Q, DistTable *D, HNode *_parent)
    : Q(_Q),
      parent(_parent),
      depth(parent == nullptr ? 0 : parent->depth + 1),
      g(parent == nullptr ? 0 : parent->g),
      priorities(Q.size()),
      order(Q.size(), 0),
      search_tree(),
      local_guide_paths(),
      local_guide_groups(),
      local_guide_voronoi_sites()
{
  search_tree.push(new LNode());
  const auto N = Q.size();

  for (auto i = 0; i < N; ++i) {
    // set priorities
    if (parent == nullptr) {
      // initialize
      priorities[i] = std::make_tuple(0, 0, (float)D->get(i, Q[i]) / 10000);
    } else {
      // dynamic priorities, akin to PIBT
      auto &&pp = parent->priorities[i];
      auto p = (D->get(i, Q[i]) != 0) ? (std::get<0>(pp) + 1) : 0;
      auto q = (D->get(i, Q[i]) == 0) ? std::get<1>(pp) - 1 : 0;
      priorities[i] = std::make_tuple(p, q, std::get<2>(pp));
    }

    // compute cost, sum-of-loss
    if (parent != nullptr) {
      if (parent->Q[i] != Q[i] || D->get(i, Q[i]) > 0) g += 1;
    }
  }

  // set order
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int i, int j) { return priorities[i] > priorities[j]; });
}

HNode::~HNode()
{
  while (!search_tree.empty()) {
    delete search_tree.front();
    search_tree.pop();
  }
}

LNode::LNode() : who(), where(), depth(0) {}

LNode::LNode(LNode *parent, int i, Vertex *v)
    : who(parent->who), where(parent->where), depth(parent->depth + 1)
{
  who.push_back(i);
  where.push_back(v);
}

LNode::~LNode() {};

LaCAM::LaCAM(const Instance *_ins, DistTable *_D, int _verbose,
             const Deadline *_deadline, int _seed)
    : ins(_ins),
      D(_D),
      deadline(_deadline),
      seed(_seed),
      MT(std::mt19937(seed)),
      verbose(_verbose),
      pibt(ins, D, seed),
      local_guide(ins, D, seed),
      loop_cnt(0),
      configuration_profiles()
{
}

LaCAM::~LaCAM() {}

Solution LaCAM::solve()
{
  solver_info(1, "LaCAM begins");

  pibt.local_guide = &local_guide;

  // setup search
  auto OPEN = std::deque<HNode *>();
  auto EXPLORED = std::unordered_map<Config, HNode *, ConfigHasher>();
  HNodes GC_HNodes;

  // insert initial node
  auto H_init = new HNode(ins->starts, D);
  OPEN.push_front(H_init);
  EXPLORED[H_init->Q] = H_init;
  GC_HNodes.push_back(H_init);

  HNode *H_goal = nullptr;

  // search loop
  solver_info(2, "search iteration begins");
  while (!OPEN.empty() && !is_expired(deadline)) {
    ++loop_cnt;

    // do not pop here!
    auto H = OPEN.front();  // high-level node

    // check upper bounds
    if (H_goal != nullptr && H->g >= H_goal->g) {
      OPEN.pop_front();
      solver_info(3, "prune, g=", H->g, " >= ", H_goal->g);
      OPEN.push_front(H_init);
      continue;
    }

    // check goal condition
    if (is_same_config(H->Q, ins->goals)) {
      if (H_goal == nullptr) {
        H_goal = H;
        solver_info(2, "found solution, g=", H->g);
        if (!ANYTIME) break;
      } else if (H->g < H_goal->g) {
        solver_info(2, "update solution, g:", H_goal->g, " -> ", H->g);
        H_goal = H;
      }
    }

    // extract constraints
    if (H->search_tree.empty()) {
      OPEN.pop_front();
      continue;
    }
    auto L = H->search_tree.front();
    H->search_tree.pop();

    // create successors at the high-level search
    const auto q_to_initialization_start =
        PROFILE_CONFIGURATION ? Time::now() : Time::time_point{};
    auto Q_to = Config(ins->N, nullptr);
    auto q_to_initialization_time_ms = 0.0;
    if (PROFILE_CONFIGURATION) {
      q_to_initialization_time_ms =
          std::chrono::duration<double, std::milli>(
              Time::now() - q_to_initialization_start)
              .count();
    }
    auto res =
        set_new_config(H, L, Q_to, q_to_initialization_time_ms);

    // low level search
    if (res && L->depth < H->Q.size()) {
      const auto i = H->order[L->depth];
      auto &&C = H->Q[i]->actions;
      std::shuffle(C.begin(), C.end(), MT);  // randomize
      for (auto u : C) H->search_tree.push(new LNode(L, i, u));
    }
    delete L;
    if (!res) continue;

    // check explored list
    auto iter = EXPLORED.find(Q_to);
    if (iter != EXPLORED.end()) {
      // known configuration
      auto H_known = iter->second;
      auto H_new = new HNode(Q_to, D, H);
      if (H_known->g < H_new->g) {
        OPEN.push_front(H_known);
        delete H_new;
      } else {
        // replace
        OPEN.push_front(H_new);
        EXPLORED[H_new->Q] = H_new;
        GC_HNodes.push_back(H_new);
      }
    } else {
      // new one -> insert
      auto H_new = new HNode(Q_to, D, H);
      OPEN.push_front(H_new);
      EXPLORED[H_new->Q] = H_new;
      GC_HNodes.push_back(H_new);
    }
  }

  // backtrack
  Solution solution;
  std::vector<std::vector<Path>>
      solution_local_guide_paths;
  AgentGroupsHistory solution_local_guide_groups;
  VoronoiSitesHistory solution_local_guide_voronoi_sites;
  const auto save_local_guide_paths = LocalGuide::SAVE;
  const auto save_partition_voronoi_sites =
      LocalGuide::SAVE_PARTITION_OWNERS &&
      is_voronoi_grouping(LocalGuide::GROUPING);
  const auto save_local_guide_voronoi_sites =
      LocalGuide::SAVE_VORONOI_SITES || LocalGuide::SAVE_VORONOI_OWNERS ||
      save_partition_voronoi_sites;
  const auto save_local_guide_groups =
      LocalGuide::SAVE_GROUPS || LocalGuide::SAVE_PARTITION_OWNERS ||
      save_local_guide_voronoi_sites;
  {
    auto H = H_goal;
    while (H != nullptr) {
      solution.push_back(H->Q);
      if (save_local_guide_paths && !H->local_guide_paths.empty()) {
        solution_local_guide_paths.push_back(H->local_guide_paths);
      }
      if (save_local_guide_groups && !H->local_guide_groups.empty()) {
        solution_local_guide_groups.push_back(H->local_guide_groups);
      }
      if (save_local_guide_voronoi_sites &&
          !H->local_guide_voronoi_sites.empty()) {
        solution_local_guide_voronoi_sites.push_back(
            H->local_guide_voronoi_sites);
      }
      H = H->parent;
    }
    std::reverse(solution.begin(), solution.end());
    if (save_local_guide_paths) {
      std::reverse(solution_local_guide_paths.begin(),
                   solution_local_guide_paths.end());
    }
    if (save_local_guide_groups) {
      std::reverse(solution_local_guide_groups.begin(),
                   solution_local_guide_groups.end());
    }
    if (save_local_guide_voronoi_sites) {
      std::reverse(solution_local_guide_voronoi_sites.begin(),
                   solution_local_guide_voronoi_sites.end());
    }

    if (!solution_local_guide_paths.empty()) {
      local_guide.reconstruct_solution_paths(solution_local_guide_paths);
      solver_info(2, "reconstructed LocalGuide solution paths with ",
                  solution_local_guide_paths.size(), " steps");
    }
    if (!solution_local_guide_groups.empty()) {
      local_guide.reconstruct_solution_groups(solution_local_guide_groups);
      solver_info(2, "reconstructed LocalGuide solution groups with ",
                  solution_local_guide_groups.size(), " steps");
    }
    if (!solution_local_guide_voronoi_sites.empty()) {
      local_guide.reconstruct_solution_voronoi_sites(
          solution_local_guide_voronoi_sites);
      solver_info(2, "reconstructed LocalGuide Voronoi sites with ",
                  solution_local_guide_voronoi_sites.size(), " steps");
    }
  }

  if (solution.empty() && OPEN.empty()) solver_info(2, "unsolvable instance");

  // end processing
  for (auto &&H : GC_HNodes) delete H;  // memory management

  return solution;
}

bool LaCAM::set_new_config(HNode *H, LNode *L, Config &Q_to,
                           const double q_to_initialization_time_ms)
{
  LocalGuideConstructProfile local_guide_profile;
  local_guide.construct(
      H->Q, PROFILE_CONFIGURATION ? &local_guide_profile : nullptr);

  const auto lg_to_pibt_start =
      PROFILE_CONFIGURATION ? Time::now() : Time::time_point{};
  if (LocalGuide::SAVE) {
    H->local_guide_paths = local_guide.get_current_guide_paths();
  }
  if (LocalGuide::SAVE_GROUPS || LocalGuide::SAVE_VORONOI_SITES ||
      LocalGuide::SAVE_VORONOI_OWNERS ||
      LocalGuide::SAVE_PARTITION_OWNERS) {
    H->local_guide_groups = local_guide.get_current_groups();
  }
  if (LocalGuide::SAVE_VORONOI_SITES || LocalGuide::SAVE_VORONOI_OWNERS ||
      (LocalGuide::SAVE_PARTITION_OWNERS &&
       is_voronoi_grouping(LocalGuide::GROUPING))) {
    H->local_guide_voronoi_sites = local_guide.get_current_voronoi_sites();
  }

  for (auto d = 0; d < L->depth; ++d) Q_to[L->who[d]] = L->where[d];
  auto lg_to_pibt_time_ms = 0.0;
  if (PROFILE_CONFIGURATION) {
    lg_to_pibt_time_ms = std::chrono::duration<double, std::milli>(
                             Time::now() - lg_to_pibt_start)
                             .count();
  }

  const auto pibt_start =
      PROFILE_CONFIGURATION ? Time::now() : Time::time_point{};
  const auto success = pibt.set_new_config(H->Q, Q_to, H->order);
  if (PROFILE_CONFIGURATION) {
    const auto pibt_time_ms = std::chrono::duration<double, std::milli>(
                                  Time::now() - pibt_start)
                                  .count();
    const auto lg_other_time_ms =
        std::max(0.0, local_guide_profile.total_time_ms -
                          local_guide_profile.initialization_time_ms -
                          local_guide_profile.rebuild_wall_time_ms);
    const auto initialization_time_ms =
        q_to_initialization_time_ms +
        local_guide_profile.initialization_time_ms;
    configuration_profiles.push_back(
        {configuration_profiles.size(), H->depth, L->depth,
         LocalGuide::PARALLEL_STALE_REBUILD, initialization_time_ms,
         local_guide_profile.rebuild_wall_time_ms, lg_other_time_ms,
         local_guide_profile.total_time_ms, lg_to_pibt_time_ms, pibt_time_ms,
         q_to_initialization_time_ms + local_guide_profile.total_time_ms +
             lg_to_pibt_time_ms + pibt_time_ms,
         local_guide_profile.group_count,
         local_guide_profile.nonempty_group_count,
         local_guide_profile.worker_count, success});
  }
  return success;
}

bool LaCAM::write_configuration_profiles(const std::string &filename) const
{
  std::ofstream output(filename, std::ios::out);
  if (!output) {
    std::cerr << "failed to open configuration profile: " << filename
              << std::endl;
    return false;
  }

  output << "mode,attempt,h_depth,l_depth,initialization_ms,"
            "lg_rebuild_wall_ms,lg_other_ms,lg_total_ms,lg_to_pibt_ms,"
            "pibt_ms,attempt_total_ms,groups,nonempty_groups,workers,"
            "pibt_success\n";
  output << std::setprecision(9);
  for (const auto &profile : configuration_profiles) {
    output << (profile.distributed ? "distributed" : "centralized") << ','
           << profile.attempt_index << ',' << profile.high_level_depth << ','
           << profile.low_level_depth << ','
           << profile.initialization_time_ms << ','
           << profile.lg_rebuild_wall_time_ms << ','
           << profile.lg_other_time_ms << ',' << profile.lg_total_time_ms << ','
           << profile.lg_to_pibt_time_ms << ',' << profile.pibt_time_ms << ','
           << profile.attempt_total_time_ms << ',' << profile.group_count << ','
           << profile.nonempty_group_count << ',' << profile.worker_count << ','
           << profile.pibt_success << '\n';
  }
  return static_cast<bool>(output);
}
