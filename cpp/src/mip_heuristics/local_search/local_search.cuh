/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <mip_heuristics/diversity/population.cuh>
#include <mip_heuristics/feasibility_jump/fj_cpu.cuh>
#include <mip_heuristics/local_search/feasibility_pump/feasibility_pump.cuh>
#include <mip_heuristics/local_search/line_segment_search/line_segment_search.cuh>
#include <mip_heuristics/ruin-repair-lns/population_feed.cuh>
#include <mip_heuristics/solver.cuh>
#include <utilities/omp_helpers.hpp>
#include <utilities/timer.hpp>

namespace cuopt::mathematical_optimization::mip {

// make sure RANDOM is always the last
enum class ls_method_t : int {
  FJ_ANNEALING = 0,
  FJ_LINE_SEGMENT,
  RANDOM,
  LS_METHODS_SIZE = RANDOM
};

template <typename i_t, typename f_t>
struct ls_config_t {
  bool at_least_one_parent_feasible{true};
  f_t best_objective_of_parents{std::numeric_limits<f_t>::lowest()};
  i_t n_local_mins_for_line_segment       = 50;
  i_t n_points_to_search_for_line_segment = 5;
  i_t n_local_mins                        = 2500;
  i_t iteration_limit_for_line_segment    = 20 * n_local_mins_for_line_segment;
  i_t iteration_limit                     = 20 * n_local_mins;
  ls_method_t ls_method                   = ls_method_t::RANDOM;
};

template <typename i_t, typename f_t, typename Round, typename Retry>
bool round_or_retry(const mip_solver_context_t<i_t, f_t>& context, Round round, Retry retry)
{
  if (round()) { return true; }
  // Branch and bound may have finished while rounding solved its own LP.
  if (context.branch_and_bound_has_optimal_solution.load()) { return false; }
  return retry();
}

template <typename i_t, typename f_t>
class local_search_t {
 public:
  local_search_t() = delete;
  local_search_t(mip_solver_context_t<i_t, f_t>& context,
                 rmm::device_uvector<f_t>& lp_optimal_solution_);

  // Reserve one persistent CPUFJ worker to improve the population's best feasible incumbent
  // by reusing its private climber across ruin-and-repair iterations.
  void start_cpufj_lns_improvement_thread(population_t<i_t, f_t>& population);
  void stop_cpufj_lns_improvement_thread();
  void generate_fast_solution(solution_t<i_t, f_t>& solution, timer_t timer);
  bool generate_solution(solution_t<i_t, f_t>& solution,
                         bool perturb,
                         population_t<i_t, f_t>* population_ptr,
                         f_t time_limit = 300.);
  bool run_fj_until_timer(solution_t<i_t, f_t>& solution,
                          const weight_t<i_t, f_t>& weights,
                          timer_t timer);
  bool run_local_search(solution_t<i_t, f_t>& solution,
                        const weight_t<i_t, f_t>& weights,
                        timer_t timer,
                        const ls_config_t<i_t, f_t>& ls_config);
  bool run_fj_annealing(solution_t<i_t, f_t>& solution,
                        timer_t timer,
                        const ls_config_t<i_t, f_t>& ls_config);
  bool run_fj_line_segment(solution_t<i_t, f_t>& solution,
                           timer_t timer,
                           const ls_config_t<i_t, f_t>& ls_config);
  bool run_fj_on_zero(solution_t<i_t, f_t>& solution, timer_t timer);
  bool check_fj_on_lp_optimal(solution_t<i_t, f_t>& solution, bool perturb, timer_t timer);
  bool run_staged_fp(solution_t<i_t, f_t>& solution,
                     timer_t timer,
                     population_t<i_t, f_t>* population_ptr);
  bool run_fp(solution_t<i_t, f_t>& solution,
              timer_t timer,
              population_t<i_t, f_t>* population_ptr = nullptr);
  void resize_vectors(problem_t<i_t, f_t>& problem, const raft::handle_t* handle_ptr);

  bool do_fj_solve(solution_t<i_t, f_t>& solution,
                   fj_t<i_t, f_t>& fj,
                   f_t time_limit,
                   const std::string& source);
  fj_improvement_callback_t<f_t> make_fj_improvement_callback(
    problem_t<i_t, f_t>* publication_problem);

  i_t ls_threads() const { return ls_cpu_fj.size(); }

  // Start CPUFJ thread for deterministic mode with B&B integration
  void start_cpufj_deterministic(mip::branch_and_bound_t<i_t, f_t>& bb);
  void stop_cpufj_deterministic();
  void save_solution_and_add_cutting_plane(solution_t<i_t, f_t>& solution,
                                           rmm::device_uvector<f_t>& best_solution,
                                           f_t& best_objective);
  void resize_to_new_problem();
  void resize_to_old_problem(problem_t<i_t, f_t>* old_problem_ptr);
  void reset_alpha_and_run_recombiners(solution_t<i_t, f_t>& solution,
                                       problem_t<i_t, f_t>* old_problem_ptr,
                                       population_t<i_t, f_t>* population_ptr,
                                       i_t i,
                                       i_t last_unimproved_iteration,
                                       rmm::device_uvector<f_t>& best_solution,
                                       f_t& best_objective);
  void reset_alpha_and_save_solution(solution_t<i_t, f_t>& solution,
                                     problem_t<i_t, f_t>* old_problem_ptr,
                                     population_t<i_t, f_t>* population_ptr,
                                     i_t i,
                                     i_t last_unimproved_iteration,
                                     rmm::device_uvector<f_t>& best_solution,
                                     f_t& best_objective);

  mip_solver_context_t<i_t, f_t>& context;
  rmm::device_uvector<f_t>& lp_optimal_solution;
  bool lp_optimal_exists{false};
  rmm::device_uvector<f_t> fj_sol_on_lp_opt;
  fj_t<i_t, f_t> fj;
  constraint_prop_t<i_t, f_t> constraint_prop;
  line_segment_search_t<i_t, f_t> line_segment_search;
  feasibility_pump_t<i_t, f_t> fp;
  std::mt19937 rng;

  std::vector<std::unique_ptr<fj_cpu_climber_t<i_t, f_t>>> ls_cpu_fj;
  std::unique_ptr<fj_cpu_climber_t<i_t, f_t>> deterministic_cpu_fj;
  // Single persistent climber reused across every ruin-and-repair iteration of the LNS
  // improvement worker, so that only the first iteration pays the O(nnz) climber construction.
  std::unique_ptr<fj_cpu_climber_t<i_t, f_t>> scratch_cpu_fj_lns;
  std::unique_ptr<lns_population_feed_t<i_t, f_t>> lns_population_feed;
  // Validate population seeds against the model before CPUFJ caps or strengthens its domains.
  std::vector<typename type_2<f_t>::type> lns_original_bounds;
  std::vector<var_t> lns_original_types;
  problem_t<i_t, f_t> problem_with_objective_cut;
  bool cutting_plane_added_for_active_run{false};

  omp_atomic_t<f_t> local_search_best_obj{std::numeric_limits<double>::max()};

 private:
  bool retry_lp_and_feasibility_jump(solution_t<i_t, f_t>& solution, const timer_t& timer);
};

}  // namespace cuopt::mathematical_optimization::mip
