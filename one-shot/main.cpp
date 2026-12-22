#include <argparse/argparse.hpp>
#include <lacam.hpp>
#include <planner.hpp>
#include <post_processing.hpp>

int main(int argc, char *argv[])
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
  program.add_argument("-o", "--output")
      .help("output file")
      .default_value("./build/result.txt");
  program.add_argument("-l", "--log_short")
      .default_value(false)
      .implicit_value(true);

  // solver parameters
  program.add_argument("--lg").default_value(true).implicit_value(true).help(
      "enable local guidance (default: on)");
  program.add_argument("--disable_lg")
      .default_value(false)
      .implicit_value(true)
      .help("disable local guidance");
  program.add_argument("--lg_window").scan<'d', int>().default_value(20);
  program.add_argument("--lg_refine_rounds")
      .help("number of local-guide refinement rounds")
      .scan<'d', int>()
      .default_value(2);
  program.add_argument("--lg_grouping")
      .help(
          "grouping method: dynamic_voronoi, voronoi, "
          "euclidean_voronoi, adversarial, random, grid_2x2, grid_4x4, "
          "or grid_8x8")
      .default_value("voronoi");
  program.add_argument("--lg_grouping_lookahead")
      .help(
          "LG steps ahead for group membership; Voronoi partitions use "
          "current positions; 0 uses current positions for membership")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("--lg_voronoi_groups")
      .help("number of Voronoi groups (at most the agent count)")
      .scan<'d', int>()
      .default_value(32);
  program.add_argument("--lg_adversarial_groups")
      .help("number of coordinate-colored adversarial groups")
      .scan<'d', int>()
      .default_value(4);
  program.add_argument("--lg_random_groups")
      .help("number of seeded random-grid groups")
      .scan<'d', int>()
      .default_value(4);
  program.add_argument("--lg_lloyd_iterations")
      .help(
          "number of Lloyd centroid updates; voronoi applies them "
          "only to its initial partition")
      .scan<'d', int>()
      .default_value(3);
  program.add_argument("--lg_lloyd_centroid")
      .help("Lloyd centroid weighting: agent_density or region_area")
      .default_value("region_area");
  program.add_argument("--lg_collision_cost")
      .help("collision cost for dynamic window adjustment")
      .scan<'g', float>()
      .default_value(3.0f);
  program.add_argument("--lg_parallel")
      .default_value(false)
      .implicit_value(true)
      .help("enable parallel local-guide rebuild");
  program.add_argument("--lg_parallel_workers")
      .help(
          "number of local-guide worker threads; when omitted, use one "
          "worker per group")
      .scan<'d', int>()
      .default_value(0);
  program.add_argument("--lg_disable_intergroup_sync")
      .default_value(false)
      .implicit_value(true)
      .help(
          "use global collision information only in refinement round 0; "
          "later rounds refine each group independently");
  program.add_argument("--sequential_profiling")
      .default_value(false)
      .implicit_value(true)
      .help(
          "run grouped local-guide rebuilds sequentially with detailed "
          "profiling");
  program.add_argument("--config_profile")
      .help(
          "write per-configuration initialization, local-guide rebuild, and "
          "PIBT wall-clock timings to CSV")
      .default_value("");
  program.add_argument("--lg_save")
      .default_value(false)
      .implicit_value(true)
      .help("save local guidance paths for visualization");
  program.add_argument("--lg_save_cluster")
      .default_value(false)
      .implicit_value(true)
      .help("save local guidance cluster groups for visualization");
  program.add_argument("--lg_save_group_sizes")
      .default_value(false)
      .implicit_value(true)
      .help(
          "save each partition group's agent count for every local-guide "
          "construction");
  program.add_argument("--lg_save_voronoi_sites")
      .default_value(false)
      .implicit_value(true)
      .help("save Voronoi sites for each solution timestep");
  program.add_argument("--lg_save_voronoi_owners")
      .default_value(false)
      .implicit_value(true)
      .help("save each traversable vertex's Voronoi group");
  program.add_argument("--lg_save_partition_owners")
      .default_value(false)
      .implicit_value(true)
      .help(
          "save each traversable vertex's Voronoi or grid partition group "
          "and each timestep's agent groups");
  program.add_argument("--lg_debug_voronoi_sites")
      .default_value(false)
      .implicit_value(true)
      .help("print Voronoi sites before, during, and after Lloyd updates");
  program.add_argument("--disable_pibt_hindrance")
      .default_value(false)
      .implicit_value(true)
      .help("disable next-step hindrance tie-break in PIBT");

  try {
    program.parse_args(argc, argv);
  } catch (const std::runtime_error &err) {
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
  const auto config_profile_name = program.get<std::string>("config_profile");
  const auto log_short = program.get<bool>("log_short");
  const auto N = program.get<int>("num");
  const auto ins = scen_name.size() > 0 ? Instance(scen_name, map_name, N)
                                        : Instance(map_name, N, seed);
  if (!ins.is_valid(1)) return 1;

  // set hyper parameters

  // local guide
  LocalGuide::ON = !program.get<bool>("disable_lg") && program.get<bool>("lg");
  LocalGuide::SEQUENTIAL_PROFILING = program.get<bool>("sequential_profiling");
  const auto lg_parallel = program.get<bool>("lg_parallel");
  LocalGuide::PARALLEL_STALE_REBUILD =
      lg_parallel || LocalGuide::SEQUENTIAL_PROFILING;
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
  LocalGuide::WINDOW = program.get<int>("lg_window");
  LocalGuide::REFINE_ROUNDS = program.get<int>("lg_refine_rounds");
  LocalGuide::GROUPING_LOOKAHEAD = program.get<int>("lg_grouping_lookahead");
  if (LocalGuide::GROUPING_LOOKAHEAD < 0 ||
      LocalGuide::GROUPING_LOOKAHEAD >= LocalGuide::WINDOW) {
    std::cerr << "--lg_grouping_lookahead must be between 0 and "
              << LocalGuide::WINDOW - 1 << std::endl;
    return 1;
  }
  const auto grouping = program.get<std::string>("lg_grouping");
  if (grouping == "dynamic_voronoi") {
    LocalGuide::GROUPING = LocalGuideGrouping::DYNAMIC_VORONOI;
  } else if (grouping == "voronoi") {
    LocalGuide::GROUPING = LocalGuideGrouping::VORONOI;
  } else if (grouping == "euclidean_voronoi") {
    LocalGuide::GROUPING = LocalGuideGrouping::EUCLIDEAN_VORONOI;
  } else if (grouping == "adversarial") {
    LocalGuide::GROUPING = LocalGuideGrouping::ADVERSARIAL;
  } else if (grouping == "random") {
    LocalGuide::GROUPING = LocalGuideGrouping::RANDOM;
  } else if (grouping == "grid_2x2") {
    LocalGuide::GROUPING = LocalGuideGrouping::GRID_2X2;
  } else if (grouping == "grid_4x4") {
    LocalGuide::GROUPING = LocalGuideGrouping::GRID_4X4;
  } else if (grouping == "grid_8x8") {
    LocalGuide::GROUPING = LocalGuideGrouping::GRID_8X8;
  } else {
    std::cerr << "--lg_grouping must be one of: dynamic_voronoi, voronoi, "
                 "euclidean_voronoi, adversarial, random, grid_2x2, grid_4x4, "
                 "grid_8x8"
              << std::endl;
    return 1;
  }
  LocalGuide::VORONOI_GROUPS = program.get<int>("lg_voronoi_groups");
  LocalGuide::ADVERSARIAL_GROUPS = program.get<int>("lg_adversarial_groups");
  LocalGuide::RANDOM_GROUPS = program.get<int>("lg_random_groups");
  LocalGuide::LLOYD_ITERATIONS = program.get<int>("lg_lloyd_iterations");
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

  const bool uses_voronoi =
      LocalGuide::GROUPING == LocalGuideGrouping::DYNAMIC_VORONOI ||
      LocalGuide::GROUPING == LocalGuideGrouping::VORONOI ||
      LocalGuide::GROUPING == LocalGuideGrouping::EUCLIDEAN_VORONOI;
  if (LocalGuide::PARALLEL_STALE_REBUILD && uses_voronoi &&
      (LocalGuide::VORONOI_GROUPS <= 0 || LocalGuide::VORONOI_GROUPS > ins.N)) {
    std::cerr << "--lg_voronoi_groups must be between 1 and " << ins.N
              << std::endl;
    return 1;
  }
  if (LocalGuide::PARALLEL_STALE_REBUILD && uses_voronoi &&
      LocalGuide::LLOYD_ITERATIONS < 0) {
    std::cerr << "--lg_lloyd_iterations must be non-negative" << std::endl;
    return 1;
  }
  if (LocalGuide::PARALLEL_STALE_REBUILD &&
      LocalGuide::GROUPING == LocalGuideGrouping::ADVERSARIAL &&
      LocalGuide::ADVERSARIAL_GROUPS <= 0) {
    std::cerr << "--lg_adversarial_groups must be positive" << std::endl;
    return 1;
  }
  if (LocalGuide::PARALLEL_STALE_REBUILD &&
      LocalGuide::GROUPING == LocalGuideGrouping::RANDOM &&
      LocalGuide::RANDOM_GROUPS <= 0) {
    std::cerr << "--lg_random_groups must be positive" << std::endl;
    return 1;
  }

  LocalGuide::COLLISION_COST = program.get<float>("lg_collision_cost");
  LocalGuide::SAVE = program.get<bool>("lg_save");
  LocalGuide::SAVE_GROUPS = program.get<bool>("lg_save_cluster");
  LocalGuide::SAVE_GROUP_SIZES = program.get<bool>("lg_save_group_sizes");
  LocalGuide::SAVE_VORONOI_SITES = program.get<bool>("lg_save_voronoi_sites");
  LocalGuide::SAVE_VORONOI_OWNERS = program.get<bool>("lg_save_voronoi_owners");
  LocalGuide::SAVE_PARTITION_OWNERS =
      program.get<bool>("lg_save_partition_owners");
  if (LocalGuide::SAVE_PARTITION_OWNERS &&
      (!LocalGuide::ON || !LocalGuide::PARALLEL_STALE_REBUILD)) {
    std::cerr << "--lg_save_partition_owners requires enabled Local Guidance "
                 "and --lg_parallel or --sequential_profiling"
              << std::endl;
    return 1;
  }
  if (LocalGuide::SAVE_PARTITION_OWNERS && !uses_voronoi &&
      !is_grid_grouping(LocalGuide::GROUPING)) {
    std::cerr << "--lg_save_partition_owners supports only Voronoi and grid "
                 "grouping"
              << std::endl;
    return 1;
  }
  LocalGuide::DEBUG_VORONOI_SITES = program.get<bool>("lg_debug_voronoi_sites");
  PIBT::ENABLE_NEXT_STEP_HINDRANCE =
      !program.get<bool>("disable_pibt_hindrance");
  LaCAM::PROFILE_CONFIGURATION = !config_profile_name.empty();

  // solve
  const auto deadline = Deadline(time_limit_sec * 1000);
  auto result = solve_with_timing(ins, verbose - 1, &deadline, seed);
  auto solution = result.solution;
  auto lacam = result.lacam;
  const auto comp_time_ms = deadline.elapsed_ms();
  const auto pibt_calls = lacam->pibt.get_call_count();
  if (!config_profile_name.empty() &&
      !lacam->write_configuration_profiles(config_profile_name)) {
    delete lacam;
    return 1;
  }

  // failure
  if (solution.empty()) {
    info(1, verbose, &deadline, "failed to solve",
         "\tpibt_calls: ", pibt_calls);
    delete lacam;
    return 1;
  }

  // check feasibility
  if (!is_feasible_solution(ins, solution, verbose)) {
    info(0, verbose, &deadline, "invalid solution",
         "\tpibt_calls: ", pibt_calls);
    delete lacam;
    return 1;
  }

  // post processing
  print_stats(verbose, &deadline, ins, solution, comp_time_ms, pibt_calls);
  if (LocalGuide::SEQUENTIAL_PROFILING) {
    info(1, verbose, "local-guide sequential profiling detail",
         "\tcollision_table_initialization_time_ms: ",
         lacam->local_guide.get_collision_table_initialization_time_ms(),
         "\tcollision_snapshot_build_time_ms: ",
         lacam->local_guide.get_collision_snapshot_build_time_ms(),
         "\tstale_paths_copy_time_ms: ",
         lacam->local_guide.get_stale_paths_copy_time_ms(),
         "\trandom_seed_setup_time_ms: ",
         lacam->local_guide.get_random_seed_setup_time_ms(),
         "\tlocal_ct_clear_time_ms: ",
         lacam->local_guide.get_local_ct_clear_time_ms(),
         "\treplanner_run_time_ms: ",
         lacam->local_guide.get_replanner_run_time_ms(),
         "\tlocal_ct_enroll_time_ms: ",
         lacam->local_guide.get_local_ct_enroll_time_ms(),
         "\tgroup_processing_time_ms: ",
         lacam->local_guide.get_group_processing_time_ms(), "\n");
  }
  make_log(ins, solution, output_name, comp_time_ms, map_name, seed, log_short,
           &lacam->local_guide, -1.0, {}, static_cast<long long>(pibt_calls));
  delete lacam;
  return 0;
}
