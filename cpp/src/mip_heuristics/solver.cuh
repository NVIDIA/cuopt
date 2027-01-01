/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>
#include <cuopt/mathematical_optimization/mip/solver_stats.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <utilities/timer.hpp>
#pragma once

namespace cuopt::mathematical_optimization::mip {

enum class mip_status_t;

template <typename i_t, typename f_t>
class mip_solver_t {
 public:
  explicit mip_solver_t(const problem_t<i_t, f_t>& op_problem,
                        const mip_solver_settings_t<i_t, f_t>& solver_settings,
                        timer_t timer);

  solution_t<i_t, f_t> run_solver();
  void record_branch_and_bound_result(mip_status_t status, bool has_incumbent);
  solver_stats_t<i_t, f_t>& get_solver_stats() { return context.stats; }

  mip_solver_context_t<i_t, f_t> context;
  // reference to the original problem
  const problem_t<i_t, f_t>& op_problem_;
  const mip_solver_settings_t<i_t, f_t>& solver_settings_;
  timer_t timer_;

 private:
  // Joins the early heuristics on the Papilo model and uncrushes their incumbents.
  void stop_early_heuristics();
};

}  // namespace cuopt::mathematical_optimization::mip
