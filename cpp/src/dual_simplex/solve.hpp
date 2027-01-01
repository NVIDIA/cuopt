/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <dual_simplex/basis_updates.hpp>
#include <dual_simplex/initial_basis.hpp>
#include <dual_simplex/presolve.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>
#include <math_optimization/types.hpp>

namespace cuopt {
struct work_limit_context_t;
}

namespace cuopt::mathematical_optimization {
template <typename i_t, typename f_t>
class barrier_cache_t;
}  // namespace cuopt::mathematical_optimization

namespace cuopt::mathematical_optimization::simplex {

template <typename i_t, typename f_t>
bool is_mip(const user_problem_t<i_t, f_t>& problem);

enum class lp_status_t {
  OPTIMAL                 = 0,
  INFEASIBLE              = 1,
  UNBOUNDED               = 2,
  UNBOUNDED_OR_INFEASIBLE = 3,
  ITERATION_LIMIT         = 4,
  TIME_LIMIT              = 5,
  NUMERICAL_ISSUES        = 6,
  CUTOFF                  = 7,
  CONCURRENT_LIMIT        = 8,
  WORK_LIMIT              = 9,
  UNSET                   = 10
};

static std::string lp_status_to_string(lp_status_t status)
{
  switch (status) {
    case lp_status_t::OPTIMAL: return "OPTIMAL";
    case lp_status_t::INFEASIBLE: return "INFEASIBLE";
    case lp_status_t::UNBOUNDED: return "UNBOUNDED";
    case lp_status_t::UNBOUNDED_OR_INFEASIBLE: return "UNBOUNDED_OR_INFEASIBLE";
    case lp_status_t::ITERATION_LIMIT: return "ITERATION_LIMIT";
    case lp_status_t::TIME_LIMIT: return "TIME_LIMIT";
    case lp_status_t::NUMERICAL_ISSUES: return "NUMERICAL_ISSUES";
    case lp_status_t::CUTOFF: return "CUTOFF";
    case lp_status_t::CONCURRENT_LIMIT: return "CONCURRENT_LIMIT";
    case lp_status_t::WORK_LIMIT: return "WORK_LIMIT";
    case lp_status_t::UNSET: return "UNSET";
  }
  return "UNKNOWN";
}

template <typename i_t, typename f_t>
f_t compute_objective(const lp_problem_t<i_t, f_t>& problem, const std::vector<f_t>& x);

template <typename i_t, typename f_t>
f_t compute_user_objective(const lp_problem_t<i_t, f_t>& lp, const std::vector<f_t>& x);

template <typename i_t, typename f_t>
f_t compute_user_objective(const lp_problem_t<i_t, f_t>& lp, f_t obj);

template <typename i_t, typename f_t>
void compute_objective_gap(const lp_problem_t<i_t, f_t>& problem,
                           f_t primal_obj,
                           f_t dual_obj,
                           f_t& objective_gap,
                           f_t& relative_objective_gap);

template <typename i_t, typename f_t>
f_t compute_user_abs_gap(const lp_problem_t<i_t, f_t>& lp, f_t obj_value, f_t lower_bound);

template <typename f_t>
f_t compute_user_relative_gap(f_t user_obj, f_t user_lower_bound);

template <typename i_t, typename f_t>
f_t compute_presolved_objective(const lp_problem_t<i_t, f_t>& lp, f_t user_obj);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program_advanced(const lp_problem_t<i_t, f_t>& original_lp,
                                          const f_t start_time,
                                          const simplex_solver_settings_t<i_t, f_t>& settings,
                                          lp_solution_t<i_t, f_t>& original_solution,
                                          std::vector<variable_status_t>& vstatus,
                                          std::vector<f_t>& edge_norms,
                                          f_t& work_estimate,
                                          work_limit_context_t* work_unit_context = nullptr);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program_advanced(const lp_problem_t<i_t, f_t>& original_lp,
                                          const f_t start_time,
                                          const simplex_solver_settings_t<i_t, f_t>& settings,
                                          lp_solution_t<i_t, f_t>& original_solution,
                                          std::vector<variable_status_t>& vstatus,
                                          std::vector<f_t>& edge_norms,
                                          work_limit_context_t* work_unit_context = nullptr)
{
  f_t work_estimate = 0.0;
  return solve_linear_program_advanced(original_lp,
                                       start_time,
                                       settings,
                                       original_solution,
                                       vstatus,
                                       edge_norms,
                                       work_estimate,
                                       work_unit_context);
}

// Solve the LP using dual simplex and keep the `basis_update_mpf_t`
// for future use.
template <typename i_t, typename f_t>
lp_status_t solve_linear_program_with_advanced_basis(
  const lp_problem_t<i_t, f_t>& original_lp,
  const f_t start_time,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  lp_solution_t<i_t, f_t>& original_solution,
  basis_update_mpf_t<i_t, f_t>& ft,
  std::vector<i_t>& basic_list,
  std::vector<i_t>& nonbasic_list,
  std::vector<variable_status_t>& vstatus,
  std::vector<f_t>& edge_norms,
  f_t& work_estimate,
  work_limit_context_t* work_unit_context = nullptr);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program_with_advanced_basis(
  const lp_problem_t<i_t, f_t>& original_lp,
  const f_t start_time,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  lp_solution_t<i_t, f_t>& original_solution,
  basis_update_mpf_t<i_t, f_t>& ft,
  std::vector<i_t>& basic_list,
  std::vector<i_t>& nonbasic_list,
  std::vector<variable_status_t>& vstatus,
  std::vector<f_t>& edge_norms,
  work_limit_context_t* work_unit_context = nullptr)
{
  f_t work_estimate = 0.0;
  return solve_linear_program_with_advanced_basis(original_lp,
                                                  start_time,
                                                  settings,
                                                  original_solution,
                                                  ft,
                                                  basic_list,
                                                  nonbasic_list,
                                                  vstatus,
                                                  edge_norms,
                                                  work_estimate,
                                                  work_unit_context);
}

template <typename i_t, typename f_t>
lp_status_t solve_linear_program_with_barrier(
  const user_problem_t<i_t, f_t>& user_problem,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  lp_solution_t<i_t, f_t>& solution,
  cuopt::mathematical_optimization::barrier_cache_t<i_t, f_t>* cache = nullptr);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program_with_barrier(
  const user_problem_t<i_t, f_t>& user_problem,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  f_t start_time,
  lp_solution_t<i_t, f_t>& solution,
  cuopt::mathematical_optimization::barrier_cache_t<i_t, f_t>* cache = nullptr);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program_with_primal(const user_problem_t<i_t, f_t>& user_problem,
                                             const simplex_solver_settings_t<i_t, f_t>& settings,
                                             f_t start_time,
                                             lp_solution_t<i_t, f_t>& solution);
template <typename i_t, typename f_t>
lp_status_t solve_linear_program_with_barrier(
  const user_problem_t<i_t, f_t>& user_problem,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  f_t start_time,
  lp_solution_t<i_t, f_t>& solution,
  cuopt::mathematical_optimization::barrier_cache_t<i_t, f_t>* cache,
  const raft::handle_t* handle_ptr);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program(const user_problem_t<i_t, f_t>& user_problem,
                                 const simplex_solver_settings_t<i_t, f_t>& settings,
                                 lp_solution_t<i_t, f_t>& solution);

template <typename i_t, typename f_t>
lp_status_t solve_linear_program(const user_problem_t<i_t, f_t>& user_problem,
                                 const simplex_solver_settings_t<i_t, f_t>& settings,
                                 f_t start_time,
                                 lp_solution_t<i_t, f_t>& solution);

template <typename i_t, typename f_t>
i_t solve_mip(const user_problem_t<i_t, f_t>& user_problem, mip_solution_t<i_t, f_t>& solution);

template <typename i_t, typename f_t>
i_t solve_mip_with_guess(const user_problem_t<i_t, f_t>& problem,
                         const simplex_solver_settings_t<i_t, f_t>& settings,
                         const std::vector<f_t>& guess,
                         mip_solution_t<i_t, f_t>& solution);

template <typename i_t, typename f_t>
i_t solve(const user_problem_t<i_t, f_t>& user_problem,
          const simplex_solver_settings_t<i_t, f_t>& settings,
          std::vector<f_t>& primal_solution);

}  // namespace cuopt::mathematical_optimization::simplex
