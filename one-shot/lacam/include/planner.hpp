#pragma once

#include "instance.hpp"

struct LaCAM;

struct SolveResult {
  Solution solution;
  LaCAM *lacam;
};

SolveResult solve_with_timing(const Instance &ins, const int verbose = 0,
                              const Deadline *deadline = nullptr,
                              int seed = 0);

Solution solve(const Instance &ins, const int verbose = 0,
               const Deadline *deadline = nullptr, int seed = 0);
