#include <algorithm>
#include <argparse/argparse.hpp>
#include <chrono>
#include <lifelong_runner.hpp>
#include <planner.hpp>
#include <post_processing.hpp>
#include <random>
#include <unordered_set>

int main(int argc, char* argv[])
{
  // arguments parser
  auto program = argparse::ArgumentParser("lacam", "0.1.0");
  program.add_argument("-m", "--map").help("map file").required();
  program.add_argument("-i", "--scen").help("scenario file").default_value("");
  program.add_argument("-N", "--num")
      .help("number of agents")
      .scan<'d', int>()
      .required();
  program.add_argument("-s", "--seed")
      .help("seed")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("-v", "--verbose")
      .help("verbose")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("-t", "--time_limit_sec")
      .help("time limit sec")
      .scan<'g', float>()
      .default_value(3.0f);
  // Horizon control for LaCAM
  program.add_argument("--lacam_horizon")
      .help("limit LaCAM high-level depth (solution steps); -1 for unlimited")
      .scan<'d', int>()
      .default_value(-1);
  program.add_argument("--anytime")
      .help(
          "anytime search: keep searching until time limit; with "
          "--lacam_horizon, treat horizon as a depth cap (do not stop at "
          "horizon)")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--rewrite")
      .help(
          "enable LaCAM3-style rewrite (rewire/relax costs when reaching an "
          "explored configuration)")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--rewrite_log")
      .help("log rewrite relaxations (cost improvements)")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--rewrite_log_goal_only")
      .help(
          "with --rewrite_log, only log relaxations that improve the current "
          "goal node")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--rewrite_log_summary")
      .help("print a rewrite relaxation summary at the end of each solve")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--rewrite_log_level")
      .help("verbosity level used by --rewrite_log/--rewrite_log_summary")
      .scan<'d', int>()
      .default_value(2);
  program.add_argument("--rewrite_log_max")
      .help(
          "maximum number of rewrite relaxation logs per solve (0 disables "
          "per-relaxation logging)")
      .scan<'d', int>()
      .default_value(50);
  program.add_argument("--lacam_cost")
      .help(
          "LaCAM cost mode: legacy, unreached_count, weighted_sum, "
          "lexi_unreached_move, next_goal_miss")
      .default_value(std::string("legacy"));
  program.add_argument("--lacam_cost_w_unreached")
      .help(
          "weight for unreached_count term (used by --lacam_cost weighted_sum)")
      .scan<'d', int>()
      .default_value(1);
  program.add_argument("--lacam_cost_w_move")
      .help("weight for move_count term (used by --lacam_cost weighted_sum)")
      .scan<'d', int>()
      .default_value(1);
  program.add_argument("--lacam_unreached_after")
      .help(
          "in weighted_sum, compute unreached term after the transition (more "
          "myopic/immediate)")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--relax_goal")
      .help(
          "relax goal condition: each agent must visit its goal at least once "
          "(not necessarily simultaneously)")
      .default_value(true)
      .implicit_value(true);
  program.add_argument("--strict_goal")
      .help(
          "disable relax_goal behavior (require final configuration equals "
          "goals)")
      .default_value(false)
      .implicit_value(true);
  // Lifelong control
  program.add_argument("-S", "--steps")
      .help("number of execution steps (lifelong mode)")
      .scan<'d', int>()
      .default_value(-1);
  program.add_argument("--lifelong")
      .help("enable Lifelong LaCAM (replan each step and execute one step)")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lifelong_random_goals")
      .help(
          "in lifelong mode, ignore scenario goals/predefined-goals and assign "
          "random goals")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("-o", "--output")
      .help("output file")
      .default_value("./build/result.txt");
  program.add_argument("-l", "--log_short")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--log-local-guidance")
      .help(
          "include LocalGuide (step-by-step guidance paths) in output log; can "
          "be large")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--log-all-step")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lifelong_seed_mode")
      .help(
          "initialization source for Lifelong LaCAM local guide: plan, "
          "local_guide, none")
      .default_value(std::string("plan"));

  // solver parameters
  program.add_argument("--no_pibt_swap")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--pibt_num")
      .help("number of PIBT trials for Monte-Carlo configuration generation")
      .scan<'d', int>()
      .default_value(1);
  program.add_argument("--mc_no_heuristic")
      .help(
          "disable heuristic_cost in MC candidate selection (MC uses edge-cost "
          "only)")
      .default_value(false)
      .implicit_value(true);

  // PIBT tie-breaking (ported from pibt-tiebreaking)
  program.add_argument("--no_hindrance")
      .help("disable PIBT next-step hindrance tie-break")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--pibt_sort")
      .help(
          "PIBT tie-break mode: 0=legacy(random), 1=prefer-free, "
          "2=hindrance+regret, 3=regret+hindrance")
      .scan<'d', int>()
      .default_value(2);
  program.add_argument("--num_regret_sampling")
      .help("PIBT regret resampling iterations (0 disables regret)")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("--new_regret_weight")
      .help("PIBT regret EMA weight in [0,1]")
      .scan<'g', float>()
      .default_value(0.9f);

  program.add_argument("--lg")
      .help("enable local guidance (default: on)")
      .default_value(true)
      .implicit_value(true);
  program.add_argument("--disable_lg")
      .help("disable local guidance")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_num_refine").scan<'d', int>().default_value(2);
  program.add_argument("--lg_refine_rounds")
      .help("number of local-guide refinement rounds")
      .scan<'d', int>()
      .default_value(2);
  program.add_argument("--lg_window").scan<'d', int>().default_value(10);
  program.add_argument("--lg_grouping")
      .help("grouping method: voronoi, grid_2x2, grid_4x4, or grid_8x8")
      .default_value(std::string("voronoi"));
  program.add_argument("--lg_grouping_lookahead")
      .help(
          "LG steps ahead for group membership; Voronoi partitions use "
          "current positions; 0 uses current positions for membership")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("--lg_voronoi_groups")
      .help("number of static Voronoi groups: 4, 16, 32, or 64")
      .scan<'d', int>()
      .default_value(32);
  program.add_argument("--lg_lloyd_iterations")
      .help("number of Lloyd updates for the initial static Voronoi partition")
      .scan<'d', int>()
      .default_value(3);
  program.add_argument("--lg_lloyd_centroid")
      .help(
          "Lloyd centroid weighting: agent_density or region_area; voronoi "
          "uses region_area")
      .default_value(std::string("region_area"));
  program.add_argument("--lg_collision_cost")
      .help("collision cost for dynamic window adjustment")
      .scan<'g', float>()
      .default_value(3.0f);
  program.add_argument("--lg_collision_cost_order")
      .help("collision cost order for dynamic window adjustment")
      .scan<'g', float>()
      .default_value(1e-7f);
  program.add_argument("--lg_parallel")
      .help("enable grouped parallel local-guide rebuilding")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_parallel_workers")
      .help("number of LG workers; omitted means one worker per group")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("--lg_disable_intergroup_sync")
      .help("after round 0, refine each group without other groups' paths")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--sequential_profiling")
      .help("run the grouped rebuild sequentially while collecting timings")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_save")
      .help("save local guidance paths in the output log")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_save_cluster")
      .help("save local guidance groups in the output log")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_save_group_sizes")
      .help("save every group's size for each LG construction")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_save_voronoi_sites")
      .help("save static Voronoi sites in the output log")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_save_voronoi_owners")
      .help("save each traversable cell's Voronoi owner")
      .default_value(false)
      .implicit_value(true);
  program.add_argument("--lg_debug_voronoi_sites")
      .help("print static Voronoi site initialization and Lloyd updates")
      .default_value(false)
      .implicit_value(true);

  program.add_argument("--gg_margin").scan<'d', int>().default_value(10);
  program.add_argument("--gg").default_value(false).implicit_value(true);

  program.add_argument("--lns").default_value(false).implicit_value(true);
  program.add_argument("--plns_num_refiners").scan<'d', int>().default_value(8);
  program.add_argument("--lns_nb_strategy")
      .help(
          "LNS neighborhood selection: block, random, intersection, randomwalk")
      .default_value(std::string("block"));
  program.add_argument("--lns_nb_size")
      .help("LNS neighborhood size; -1 uses legacy size sampling")
      .scan<'d', int>()
      .default_value(-1);
  program.add_argument("--lns_relax_objective")
      .help("LNS objective under --relax_goal: first_goal_time, t1")
      .default_value(std::string("first_goal_time"));

  // deterministic
  program.add_argument("-d", "--deterministic")
      .help("disable randomness in solver (PIBT/LocalGuide)")
      .default_value(false)
      .implicit_value(true);

  try {
    program.parse_args(argc, argv);
  } catch (const std::runtime_error& err) {
    std::cerr << err.what() << std::endl;
    std::cerr << program;
    std::exit(1);
  }

  // setup instance
  const auto verbose = program.get<int>("verbose");
  const auto time_limit_sec = program.get<float>("time_limit_sec");
  const auto scen_name = program.get<std::string>("scen");
  const auto seed = program.get<int>("seed");
  const auto map_name = program.get<std::string>("map");
  const auto output_name = program.get<std::string>("output");
  const auto log_short = program.get<bool>("log_short");
  const auto N = program.get<int>("num");
  const auto lifelong = program.get<bool>("lifelong");
  const auto lifelong_random_goals = program.get<bool>("lifelong_random_goals");
  const auto seed_mode_str = program.get<std::string>("lifelong_seed_mode");
  LifelongSeedMode lifelong_seed_mode = LifelongSeedMode::PrevLocalGuide;
  if (seed_mode_str == "plan") {
    lifelong_seed_mode = LifelongSeedMode::PrevPlan;
  } else if (seed_mode_str == "local_guide") {
    lifelong_seed_mode = LifelongSeedMode::PrevLocalGuide;
  } else if (seed_mode_str == "none") {
    lifelong_seed_mode = LifelongSeedMode::None;
  } else {
    std::cerr << "Unknown --lifelong_seed_mode '" << seed_mode_str
              << "'. Falling back to 'plan'." << std::endl;
  }

  Instance ins = scen_name.size() > 0 ? Instance(scen_name, map_name, N)
                                      : Instance(map_name, N, seed);
  if (lifelong_random_goals && lifelong && scen_name.size() > 0) {
    // RHCR-like benchmarking: use scenario starts but randomize goals, and
    // ignore additional predefined goals.
    std::mt19937 rng(seed + 1000);

    std::vector<Vertex*> vertices = ins.G->V;
    std::shuffle(vertices.begin(), vertices.end(), rng);

    Config randomized_goals;
    randomized_goals.reserve(ins.N);

    std::unordered_set<Vertex*> used;
    used.reserve(ins.N * 2);

    size_t cursor = 0;
    for (size_t agent_id = 0; agent_id < ins.N; ++agent_id) {
      while (cursor < vertices.size() &&
             (vertices[cursor] == ins.starts[agent_id] ||
              used.find(vertices[cursor]) != used.end())) {
        ++cursor;
      }
      if (cursor >= vertices.size()) {
        std::cerr << "Failed to assign random initial goals: not enough free "
                     "vertices."
                  << std::endl;
        return 1;
      }
      randomized_goals.push_back(vertices[cursor]);
      used.insert(vertices[cursor]);
      ++cursor;
    }

    ins.goals = randomized_goals;
    ins.agent_predefined_goals.assign(ins.N, {});
  } else if (lifelong_random_goals && !lifelong) {
    std::cerr << "Warning: --lifelong_random_goals is set but --lifelong is "
                 "not enabled; ignoring."
              << std::endl;
  }
  if (!ins.is_valid(1)) return 1;

  // set hyper parameters

  // local guide
  LocalGuide::ON = program.get<bool>("lg") && !program.get<bool>("disable_lg");
  LocalGuide::WINDOW = program.get<int>("lg_window");
  if (LocalGuide::WINDOW < 2) {
    std::cerr << "--lg_window must be at least 2" << std::endl;
    return 1;
  }
  LocalGuide::NUM_REFINE = program.is_used("lg_refine_rounds")
                               ? program.get<int>("lg_refine_rounds")
                               : program.get<int>("lg_num_refine");
  LocalGuide::SEQUENTIAL_PROFILING = program.get<bool>("sequential_profiling");
  LocalGuide::PARALLEL_STALE_REBUILD =
      program.get<bool>("lg_parallel") || LocalGuide::SEQUENTIAL_PROFILING;
  const auto parallel_workers_specified =
      program.is_used("lg_parallel_workers");
  LocalGuide::PARALLEL_WORKERS = program.get<int>("lg_parallel_workers");
  if (parallel_workers_specified && LocalGuide::PARALLEL_WORKERS <= 0) {
    std::cerr << "--lg_parallel_workers must be positive" << std::endl;
    return 1;
  }
  if (LocalGuide::PARALLEL_WORKERS > 0 && !LocalGuide::PARALLEL_STALE_REBUILD) {
    std::cerr << "--lg_parallel_workers requires --lg_parallel or "
                 "--sequential_profiling"
              << std::endl;
    return 1;
  }
  if (LocalGuide::SEQUENTIAL_PROFILING && LocalGuide::PARALLEL_WORKERS > 1) {
    std::cerr << "--sequential_profiling requires "
                 "--lg_parallel_workers to be omitted or set to 1"
              << std::endl;
    return 1;
  }
  LocalGuide::INTERGROUP_REFINEMENT_SYNC =
      !program.get<bool>("lg_disable_intergroup_sync");
  if (!LocalGuide::INTERGROUP_REFINEMENT_SYNC &&
      !LocalGuide::PARALLEL_STALE_REBUILD) {
    std::cerr << "--lg_disable_intergroup_sync requires --lg_parallel or "
                 "--sequential_profiling"
              << std::endl;
    return 1;
  }
  LocalGuide::GROUPING_LOOKAHEAD = program.get<int>("lg_grouping_lookahead");
  if (LocalGuide::GROUPING_LOOKAHEAD < 0 ||
      LocalGuide::GROUPING_LOOKAHEAD >= LocalGuide::WINDOW) {
    std::cerr << "--lg_grouping_lookahead must be between 0 and "
              << LocalGuide::WINDOW - 1 << std::endl;
    return 1;
  }
  const auto grouping = program.get<std::string>("lg_grouping");
  if (grouping == "voronoi") {
    LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
  } else if (grouping == "grid_2x2") {
    LocalGuide::GROUPING = LocalGuideGrouping::GRID_2X2;
  } else if (grouping == "grid_4x4") {
    LocalGuide::GROUPING = LocalGuideGrouping::GRID_4X4;
  } else if (grouping == "grid_8x8") {
    LocalGuide::GROUPING = LocalGuideGrouping::GRID_8X8;
  } else {
    std::cerr << "--lg_grouping must be one of: voronoi, grid_2x2, "
                 "grid_4x4, grid_8x8"
              << std::endl;
    return 1;
  }
  LocalGuide::VORONOI_GROUPS = program.get<int>("lg_voronoi_groups");
  if (LocalGuide::VORONOI_GROUPS != 4 && LocalGuide::VORONOI_GROUPS != 16 &&
      LocalGuide::VORONOI_GROUPS != 32 && LocalGuide::VORONOI_GROUPS != 64) {
    std::cerr << "--lg_voronoi_groups must be one of: 4, 16, 32, 64"
              << std::endl;
    return 1;
  }
  if (LocalGuide::PARALLEL_STALE_REBUILD &&
      LocalGuide::GROUPING == LocalGuideGrouping::VORONOI &&
      LocalGuide::VORONOI_GROUPS > static_cast<int>(ins.N)) {
    std::cerr << "--lg_voronoi_groups must not exceed the agent count"
              << std::endl;
    return 1;
  }
  LocalGuide::LLOYD_ITERATIONS = program.get<int>("lg_lloyd_iterations");
  if (LocalGuide::LLOYD_ITERATIONS < 0) {
    std::cerr << "--lg_lloyd_iterations must be non-negative" << std::endl;
    return 1;
  }
  const auto lloyd_centroid = program.get<std::string>("lg_lloyd_centroid");
  if (lloyd_centroid == "agent_density") {
    LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::AGENT_DENSITY;
  } else if (lloyd_centroid == "region_area") {
    LocalGuide::LLOYD_CENTROID = LocalGuideLloydCentroid::REGION_AREA;
  } else {
    std::cerr << "--lg_lloyd_centroid must be one of: agent_density, "
                 "region_area"
              << std::endl;
    return 1;
  }

  LocalGuide::COLLISION_COST = program.get<float>("lg_collision_cost");
  LocalGuide::COLLISION_COST_ORDER =
      program.get<float>("lg_collision_cost_order");
  LocalGuide::SAVE =
      program.get<bool>("lg_save") || program.get<bool>("log-local-guidance");
  LocalGuide::SAVE_GROUPS = program.get<bool>("lg_save_cluster");
  LocalGuide::SAVE_GROUP_SIZES = program.get<bool>("lg_save_group_sizes");
  LocalGuide::SAVE_VORONOI_SITES = program.get<bool>("lg_save_voronoi_sites");
  LocalGuide::SAVE_VORONOI_OWNERS = program.get<bool>("lg_save_voronoi_owners");
  LocalGuide::DEBUG_VORONOI_SITES = program.get<bool>("lg_debug_voronoi_sites");
  LocalGuide::CLEAR_GOAL_FIRST =
      program.get<bool>("relax_goal") && !program.get<bool>("strict_goal");

  // global guide
  GlobalGuide::ON = program.get<bool>("gg");
  GlobalGuide::COST_MARGIN = program.get<int>("gg_margin");

  // pibt
  PIBT::SWAP = !program.get<bool>("no_pibt_swap");
  PIBT::NEXT_STEP_HINDRANCE = !program.get<bool>("no_hindrance");
  PIBT::SWITCH_ORDER = program.get<int>("pibt_sort");
  PIBT::NUM_REGRET_SAMPLING =
      std::max(0, program.get<int>("num_regret_sampling"));
  PIBT::NEW_REGRET_WEIGHT =
      std::min(1.0f, std::max(0.0f, program.get<float>("new_regret_weight")));
  LaCAM::PIBT_NUM = std::max(1, program.get<int>("pibt_num"));
  LaCAM::MC_USE_HEURISTIC = !program.get<bool>("mc_no_heuristic");
  // LaCAM horizon
  LaCAM::ANYTIME = program.get<bool>("anytime");
  LaCAM::REWRITE = program.get<bool>("rewrite");
  LaCAM::REWRITE_LOG = program.get<bool>("rewrite_log");
  LaCAM::REWRITE_LOG_GOAL_ONLY = program.get<bool>("rewrite_log_goal_only");
  LaCAM::REWRITE_LOG_SUMMARY = program.get<bool>("rewrite_log_summary");
  LaCAM::REWRITE_LOG_LEVEL = std::max(0, program.get<int>("rewrite_log_level"));
  LaCAM::REWRITE_LOG_MAX = std::max(0, program.get<int>("rewrite_log_max"));
  {
    const auto cost_mode = program.get<std::string>("lacam_cost");
    if (cost_mode == "legacy") {
      LaCAM::COST_MODE = LaCAM::CostMode::LegacyEdge;
    } else if (cost_mode == "unreached_count") {
      LaCAM::COST_MODE = LaCAM::CostMode::UnreachedCount;
    } else if (cost_mode == "weighted_sum") {
      LaCAM::COST_MODE = LaCAM::CostMode::WeightedSumUnreachedMove;
    } else if (cost_mode == "lexi_unreached_move") {
      LaCAM::COST_MODE = LaCAM::CostMode::LexiUnreachedMove;
    } else if (cost_mode == "next_goal_miss") {
      LaCAM::COST_MODE = LaCAM::CostMode::NextGoalMissCount;
    } else {
      std::cerr << "Unknown --lacam_cost '" << cost_mode
                << "'. Falling back to 'legacy'." << std::endl;
      LaCAM::COST_MODE = LaCAM::CostMode::LegacyEdge;
    }
  }
  LaCAM::COST_W_UNREACHED =
      std::max(0, program.get<int>("lacam_cost_w_unreached"));
  LaCAM::COST_W_MOVE = std::max(0, program.get<int>("lacam_cost_w_move"));
  LaCAM::UNREACHED_USE_AFTER = program.get<bool>("lacam_unreached_after");
  LaCAM::STEP_LIMIT = program.get<int>("lacam_horizon");
  LaCAM::RELAX_GOAL =
      program.get<bool>("relax_goal") && !program.get<bool>("strict_goal");

  // lns, plns
  LNS::ON = program.get<bool>("lns");
  LNS::RELAX_GOAL_CONDITION =
      program.get<bool>("relax_goal") && !program.get<bool>("strict_goal");
  {
    // Only meaningful when RELAX_GOAL_CONDITION is enabled.
    const auto obj = program.get<std::string>("lns_relax_objective");
    if (!LNS::RELAX_GOAL_CONDITION || obj == "first_goal_time") {
      LNS::RELAX_OBJECTIVE_T1 = false;
    } else if (obj == "t1") {
      LNS::RELAX_OBJECTIVE_T1 = true;
    } else {
      std::cerr << "Unknown --lns_relax_objective '" << obj
                << "'. Falling back to 'first_goal_time'." << std::endl;
      LNS::RELAX_OBJECTIVE_T1 = false;
    }
  }
  PLNS::NUM_REFINERS = program.get<int>("plns_num_refiners");
  LNS::NEIGHBOR_SIZE = program.get<int>("lns_nb_size");
  {
    const auto nb = program.get<std::string>("lns_nb_strategy");
    if (nb == "block") {
      LNS::NEIGHBOR_STRATEGY = LNS::NeighborhoodStrategy::RandomBlock;
    } else if (nb == "random") {
      LNS::NEIGHBOR_STRATEGY = LNS::NeighborhoodStrategy::RandomAgents;
    } else if (nb == "intersection") {
      LNS::NEIGHBOR_STRATEGY = LNS::NeighborhoodStrategy::Intersection;
    } else if (nb == "randomwalk") {
      LNS::NEIGHBOR_STRATEGY = LNS::NeighborhoodStrategy::RandomWalk;
    } else {
      std::cerr << "Unknown --lns_nb_strategy '" << nb
                << "'. Falling back to 'block'." << std::endl;
      LNS::NEIGHBOR_STRATEGY = LNS::NeighborhoodStrategy::RandomBlock;
    }
  }

  // deterministic
  const auto deterministic = program.get<bool>("deterministic");
  PIBT::DETERMINISTIC = deterministic;
  LocalGuide::DETERMINISTIC = deterministic;

  // solve
  const auto steps_limit = program.get<int>("steps");

  if (!lifelong) {
    const auto deadline = Deadline(time_limit_sec * 1000);
    auto result = solve_with_timing(ins, verbose - 1, &deadline, seed);
    auto solution = result.solution;
    auto solution_init = result.solution_init;
    auto lacam = result.lacam;
    const auto comp_time_ms = deadline.elapsed_ms();
    const auto comp_time_init_ms = result.comp_time_init_ms;
    const auto log_local_guidance =
        LocalGuide::SAVE || LocalGuide::SAVE_GROUPS ||
        LocalGuide::SAVE_GROUP_SIZES || LocalGuide::SAVE_VORONOI_SITES ||
        LocalGuide::SAVE_VORONOI_OWNERS;

    // failure
    if (solution.empty()) {
      info(1, verbose, &deadline, "failed to solve");
      delete lacam;
      return 1;
    }

    // check feasibility
    const auto relax_goal = program.get<bool>("relax_goal");
    const bool feasible =
        relax_goal ? is_feasible_solution_relax_goal(ins, solution, verbose)
                   : is_feasible_solution(ins, solution, verbose);
    if (!feasible) {
      info(0, verbose, &deadline, "invalid solution");
      delete lacam;
      return 1;
    }

    // post processing
    const char* solved_label = relax_goal ? "solved" : nullptr;
    print_stats(verbose, &deadline, ins, solution, comp_time_ms, solved_label);
    // Only pass comp_time_init_ms if LNS was used
    const auto comp_time_init_to_log = LNS::ON ? comp_time_init_ms : -1.0;
    const auto empty_solution = Solution();
    const auto& solution_init_to_log = LNS::ON ? solution_init : empty_solution;
    const auto* local_guide_to_log =
        (log_local_guidance || LocalGuide::PARALLEL_STALE_REBUILD)
            ? &lacam->local_guide
            : nullptr;
    if (relax_goal) {
      const bool solved_override = true;
      make_log(ins, solution, output_name, comp_time_ms, map_name, seed,
               log_short, local_guide_to_log, comp_time_init_to_log,
               solution_init_to_log,
               /*lifelong_goals_history=*/nullptr,
               /*lifelong_lb_sp_metrics=*/nullptr, /*goal_change_count=*/0,
               /*local_guidance_history=*/nullptr, &solved_override);
    } else {
      make_log(ins, solution, output_name, comp_time_ms, map_name, seed,
               log_short, local_guide_to_log, comp_time_init_to_log,
               solution_init_to_log);
    }
    delete lacam;
    return 0;
  }

  // Lifelong LaCAM mode (outer loop: replan each step)
  const auto log_all_step = program.get<bool>("log-all-step");
  const auto log_local_guidance = LocalGuide::SAVE || LocalGuide::SAVE_GROUPS ||
                                  LocalGuide::SAVE_GROUP_SIZES ||
                                  LocalGuide::SAVE_VORONOI_SITES ||
                                  LocalGuide::SAVE_VORONOI_OWNERS;
  return run_lifelong(ins, verbose, time_limit_sec, seed, steps_limit,
                      output_name, map_name, log_short, lifelong_seed_mode,
                      log_all_step, log_local_guidance);
}
