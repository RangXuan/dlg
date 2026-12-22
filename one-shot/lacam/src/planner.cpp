#include "../include/planner.hpp"

#include "../include/dist_table.hpp"
#include "../include/lacam.hpp"

namespace
{
  SolveResult run_lg_lacam(const Instance &ins, DistTable *D, int verbose,
                           const Deadline *deadline, int seed)
  {
    info(1, verbose, "set distance table");

    auto lacam = new LaCAM(&ins, D, verbose, deadline, seed);
    info(1, verbose, "start lacam");

    auto solution = lacam->solve();
    return {solution, lacam};
  }
}  // namespace

SolveResult solve_with_timing(const Instance &ins, int verbose,
                              const Deadline *deadline, int seed)
{
  auto D = DistTable(ins);
  return run_lg_lacam(ins, &D, verbose, deadline, seed);
}

Solution solve(const Instance &ins, int verbose, const Deadline *deadline,
               int seed)
{
  auto result = solve_with_timing(ins, verbose, deadline, seed);
  auto solution = result.solution;
  delete result.lacam;
  return solution;
}
