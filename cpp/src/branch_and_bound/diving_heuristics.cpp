/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "diving_heuristics.hpp"

#include <branch_and_bound/branch_and_bound.hpp>
#include <branch_and_bound/fractional.hpp>
#include <branch_and_bound/utils.hpp>
#include <dual_simplex/solve.hpp>

namespace cuopt::mathematical_optimization::mip {

using simplex::logger_t;
using simplex::lp_problem_t;

template <typename i_t, typename f_t>
branch_variable_t<i_t> line_search_diving(const std::vector<i_t>& fractional,
                                          const std::vector<f_t>& solution,
                                          const std::vector<f_t>& root_solution,
                                          logger_t& log)
{
  constexpr f_t eps            = 1e-6;
  i_t branch_var               = -1;
  f_t min_score                = std::numeric_limits<f_t>::max();
  branch_direction_t round_dir = branch_direction_t::NONE;

  for (i_t j : fractional) {
    f_t score              = inf;
    branch_direction_t dir = branch_direction_t::NONE;

    if (solution[j] < root_solution[j] - eps) {
      f_t f = solution[j] - std::floor(solution[j]);
      f_t d = root_solution[j] - solution[j];
      score = f / d;
      dir   = branch_direction_t::DOWN;

    } else if (solution[j] > root_solution[j] + eps) {
      f_t f = std::ceil(solution[j]) - solution[j];
      f_t d = solution[j] - root_solution[j];
      score = f / d;
      dir   = branch_direction_t::UP;
    }

    if (min_score > score) {
      min_score  = score;
      branch_var = j;
      round_dir  = dir;
    }
  }

  // If the current solution is equal to the root solution, arbitrarily
  // set the branch variable to the first fractional variable and round it down
  if (round_dir == branch_direction_t::NONE) {
    branch_var = fractional[0];
    round_dir  = branch_direction_t::DOWN;
  }

  assert(round_dir != branch_direction_t::NONE);
  assert(branch_var >= 0);

  log.debug("Line search diving: selected var %d with val = %e, round dir = %d and score = %e\n",
            branch_var,
            solution[branch_var],
            round_dir,
            min_score);

  return {branch_var, round_dir};
}

template <typename i_t, typename f_t>
branch_variable_t<i_t> pseudocost_diving(pseudo_costs_t<i_t, f_t>& pc,
                                         const std::vector<i_t>& fractional,
                                         const std::vector<f_t>& solution,
                                         const std::vector<f_t>& root_solution,
                                         logger_t& log)
{
  const i_t num_fractional = fractional.size();
  if (num_fractional == 0) return {-1, branch_direction_t::NONE};

  f_t avg_down = pc.compute_pseudocost_average_down();
  f_t avg_up   = pc.compute_pseudocost_average_up();

  i_t branch_var               = fractional[0];
  f_t max_score                = std::numeric_limits<f_t>::lowest();
  branch_direction_t round_dir = branch_direction_t::DOWN;
  constexpr f_t eps            = f_t(1e-6);

  for (i_t j : fractional) {
    f_t f_down     = solution[j] - std::floor(solution[j]);
    f_t f_up       = std::ceil(solution[j]) - solution[j];
    f_t pc_down    = pc.get_pseudocost_down(j, avg_down);
    f_t pc_up      = pc.get_pseudocost_up(j, avg_up);
    f_t score_down = std::sqrt(f_up) * (1 + pc_up) / (1 + pc_down);
    f_t score_up   = std::sqrt(f_down) * (1 + pc_down) / (1 + pc_up);

    f_t score              = 0;
    branch_direction_t dir = branch_direction_t::DOWN;

    f_t root_val = root_solution[j];

    if (solution[j] < root_val - f_t(0.4)) {
      score = score_down;
      dir   = branch_direction_t::DOWN;
    } else if (solution[j] > root_val + f_t(0.4)) {
      score = score_up;
      dir   = branch_direction_t::UP;
    } else if (f_down < f_t(0.3)) {
      score = score_down;
      dir   = branch_direction_t::DOWN;
    } else if (f_down > f_t(0.7)) {
      score = score_up;
      dir   = branch_direction_t::UP;
    } else if (pc_down < pc_up + eps) {
      score = score_down;
      dir   = branch_direction_t::DOWN;
    } else {
      score = score_up;
      dir   = branch_direction_t::UP;
    }

    if (score > max_score) {
      max_score  = score;
      branch_var = j;
      round_dir  = dir;
    }
  }

  if (round_dir == branch_direction_t::NONE) {
    branch_var = fractional[0];
    round_dir  = branch_direction_t::DOWN;
  }

  log.debug("Pseudocost diving: selected var %d with val = %e, round dir = %d and score = %e\n",
            branch_var,
            solution[branch_var],
            round_dir,
            max_score);

  return {branch_var, round_dir};
}

template <typename i_t, typename f_t>
branch_variable_t<i_t> guided_diving(pseudo_costs_t<i_t, f_t>& pc,
                                     const std::vector<i_t>& fractional,
                                     const std::vector<f_t>& solution,
                                     const std::vector<f_t>& incumbent,
                                     logger_t& log)
{
  const i_t num_fractional = fractional.size();
  if (num_fractional == 0) return {-1, branch_direction_t::NONE};

  f_t avg_down = pc.compute_pseudocost_average_down();
  f_t avg_up   = pc.compute_pseudocost_average_up();

  i_t branch_var               = fractional[0];
  f_t max_score                = std::numeric_limits<f_t>::lowest();
  branch_direction_t round_dir = branch_direction_t::DOWN;
  constexpr f_t eps            = f_t(1e-6);

  for (i_t j : fractional) {
    f_t f_down    = solution[j] - std::floor(solution[j]);
    f_t f_up      = std::ceil(solution[j]) - solution[j];
    f_t down_dist = std::abs(incumbent[j] - std::floor(solution[j]));
    f_t up_dist   = std::abs(std::ceil(solution[j]) - incumbent[j]);
    branch_direction_t dir =
      down_dist < up_dist + eps ? branch_direction_t::DOWN : branch_direction_t::UP;

    f_t pc_down = pc.get_pseudocost_down(j, avg_down);
    f_t pc_up   = pc.get_pseudocost_up(j, avg_up);
    f_t score1  = dir == branch_direction_t::DOWN ? 5 * pc_down * f_down : 5 * pc_up * f_up;
    f_t score2  = dir == branch_direction_t::DOWN ? pc_up * f_up : pc_down * f_down;
    f_t score   = (score1 + score2) / 6;

    if (score > max_score) {
      max_score  = score;
      branch_var = j;
      round_dir  = dir;
    }
  }

  log.debug("Guided diving: selected var %d with val = %e, round dir = %d and score = %e\n",
            branch_var,
            solution[branch_var],
            round_dir,
            max_score);

  return {branch_var, round_dir};
}

template <typename i_t, typename f_t>
void calculate_variable_locks(const lp_problem_t<i_t, f_t>& lp_problem,
                              std::vector<i_t>& up_locks,
                              std::vector<i_t>& down_locks)
{
  constexpr f_t eps = 1E-6;
  up_locks.assign(lp_problem.num_cols, 0);
  down_locks.assign(lp_problem.num_cols, 0);

  for (i_t j = 0; j < lp_problem.num_cols; ++j) {
    i_t start = lp_problem.A.col_start[j];
    i_t end   = lp_problem.A.col_start[j + 1];

    for (i_t p = start; p < end; ++p) {
      f_t val = lp_problem.A.x[p];
      if (std::abs(val) > eps) {
        up_locks[j]++;
        down_locks[j]++;
      }
    }
  }
}

template <typename i_t, typename f_t>
branch_variable_t<i_t> coefficient_diving(const lp_problem_t<i_t, f_t>& lp_problem,
                                          const std::vector<i_t>& fractional,
                                          const std::vector<f_t>& solution,
                                          const std::vector<i_t>& up_locks,
                                          const std::vector<i_t>& down_locks,
                                          logger_t& log)
{
  i_t branch_var               = -1;
  i_t min_locks                = std::numeric_limits<i_t>::max();
  branch_direction_t round_dir = branch_direction_t::NONE;
  constexpr f_t eps            = 1e-6;

  for (i_t j : fractional) {
    f_t f_down    = solution[j] - std::floor(solution[j]);
    f_t f_up      = std::ceil(solution[j]) - solution[j];
    i_t up_lock   = up_locks[j];
    i_t down_lock = down_locks[j];
    f_t upper     = lp_problem.upper[j];
    f_t lower     = lp_problem.lower[j];
    if (std::isfinite(upper)) { up_lock++; }
    if (std::isfinite(lower)) { down_lock++; }
    i_t alpha = std::min(up_lock, down_lock);

    if (min_locks > alpha) {
      min_locks  = alpha;
      branch_var = j;

      if (up_lock < down_lock) {
        round_dir = branch_direction_t::UP;
      } else if (up_lock > down_lock) {
        round_dir = branch_direction_t::DOWN;
      } else if (f_down < f_up + eps) {
        round_dir = branch_direction_t::DOWN;
      } else {
        round_dir = branch_direction_t::UP;
      }
    }
  }

  assert(round_dir != branch_direction_t::NONE);
  assert(branch_var >= 0);

  log.debug(
    "Coefficient diving: selected var %d with val = %e, round dir = %d and min locks = %d\n",
    branch_var,
    solution[branch_var],
    round_dir,
    min_locks);

  return {branch_var, round_dir};
}

template <typename i_t, typename f_t>
branch_variable_t<i_t> farkas_diving(const lp_problem_t<i_t, f_t>& lp,
                                     const std::vector<i_t>& fractional,
                                     const std::vector<f_t>& solution,
                                     f_t zero_tol,
                                     logger_t& log)
{
  if (fractional.size() == 0) return {-1, branch_direction_t::NONE};

  i_t branch_var               = -1;
  f_t max_score                = -1;
  branch_direction_t round_dir = branch_direction_t::NONE;

  for (i_t j : fractional) {
    f_t c                  = lp.objective[j];
    f_t f_down             = solution[j] - std::floor(solution[j]);
    f_t f_up               = std::ceil(solution[j]) - solution[j];
    f_t score              = 0;
    branch_direction_t dir = branch_direction_t::NONE;

    if (c > zero_tol) {
      dir = branch_direction_t::DOWN;
    } else if (c < -zero_tol) {
      dir = branch_direction_t::UP;
    } else if (f_down < 0.5) {
      dir = branch_direction_t::DOWN;
    } else {
      dir = branch_direction_t::UP;
    }

    if (dir == branch_direction_t::UP) {
      score = std::isfinite(lp.upper[j])
                ? (lp.upper[j] - std::floor(solution[j])) * f_up * std::abs(c)
                : std::numeric_limits<f_t>::infinity();
    } else {
      score = std::isfinite(lp.lower[j])
                ? (std::ceil(solution[j]) - lp.lower[j]) * f_down * std::abs(c)
                : std::numeric_limits<f_t>::infinity();
    }

    if (score > max_score) {
      max_score  = score;
      branch_var = j;
      round_dir  = dir;
    }
  }

  assert(round_dir != branch_direction_t::NONE);
  assert(branch_var >= 0);

  log.debug("Farkas diving: selected var %d with val = %e, round dir = %d\n",
            branch_var,
            solution[branch_var],
            round_dir);

  return {branch_var, round_dir};
}

template <typename i_t, typename f_t>
branch_variable_t<i_t> vector_length_diving(const lp_problem_t<i_t, f_t>& lp,
                                            const std::vector<i_t>& fractional,
                                            const std::vector<f_t>& solution,
                                            logger_t& log)
{
  if (fractional.size() == 0) return {-1, branch_direction_t::NONE};

  constexpr f_t eps            = 1E-6;
  i_t branch_var               = -1;
  f_t min_score                = std::numeric_limits<f_t>::infinity();
  branch_direction_t round_dir = branch_direction_t::NONE;

  for (i_t j : fractional) {
    f_t c                  = lp.objective[j];
    f_t f_down             = solution[j] - std::floor(solution[j]);
    f_t f_up               = std::ceil(solution[j]) - solution[j];
    i_t column_length      = lp.A.col_start[j + 1] - lp.A.col_start[j];
    f_t score              = 0;
    branch_direction_t dir = branch_direction_t::NONE;

    if (c < 0) {
      dir   = branch_direction_t::DOWN;
      score = (f_down * std::abs(c) + eps) / (column_length + 1);
    } else {
      dir   = branch_direction_t::UP;
      score = (f_up * std::abs(c) + eps) / (column_length + 1);
    }

    if (score < min_score) {
      branch_var = j;
      round_dir  = dir;
      min_score  = score;
    }
  }

  assert(round_dir != branch_direction_t::NONE);
  assert(branch_var >= 0);

  log.debug("Vector length diving: selected var %d with val = %e, round dir = %d and score = %e\n",
            branch_var,
            solution[branch_var],
            round_dir,
            min_score);

  return {branch_var, round_dir};
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE
template branch_variable_t<int> line_search_diving(const std::vector<int>& fractional,
                                                   const std::vector<double>& solution,
                                                   const std::vector<double>& root_solution,
                                                   logger_t& log);

template branch_variable_t<int> pseudocost_diving(pseudo_costs_t<int, double>& pc,
                                                  const std::vector<int>& fractional,
                                                  const std::vector<double>& solution,
                                                  const std::vector<double>& root_solution,
                                                  logger_t& log);

template branch_variable_t<int> guided_diving(pseudo_costs_t<int, double>& pc,
                                              const std::vector<int>& fractional,
                                              const std::vector<double>& solution,
                                              const std::vector<double>& incumbent,
                                              logger_t& log);

template void calculate_variable_locks(const lp_problem_t<int, double>& lp_problem,
                                       std::vector<int>& up_locks,
                                       std::vector<int>& down_locks);

template branch_variable_t<int> coefficient_diving(const lp_problem_t<int, double>& lp_problem,
                                                   const std::vector<int>& fractional,
                                                   const std::vector<double>& solution,
                                                   const std::vector<int>& up_locks,
                                                   const std::vector<int>& down_locks,
                                                   logger_t& log);

template branch_variable_t<int> farkas_diving(const lp_problem_t<int, double>& lp_problem,
                                              const std::vector<int>& fractional,
                                              const std::vector<double>& solution,
                                              double zero_tol,
                                              logger_t& log);

template branch_variable_t<int> vector_length_diving(const lp_problem_t<int, double>& lp_problem,
                                                     const std::vector<int>& fractional,
                                                     const std::vector<double>& solution,
                                                     logger_t& log);

#endif

}  // namespace cuopt::mathematical_optimization::mip
