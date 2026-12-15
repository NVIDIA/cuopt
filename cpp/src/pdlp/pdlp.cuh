/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <branch_and_bound/shared_strong_branching_context.hpp>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>

#include <pdlp/cusparse_view.hpp>
#include <pdlp/distributed_pdlp/multi_gpu_engine.hpp>
#include <pdlp/dual_bound.cuh>
#include <pdlp/initial_scaling_strategy/initial_scaling.cuh>
#include <pdlp/pdhg.hpp>
#include <pdlp/pdlp_climber_strategy.hpp>
#include <pdlp/restart_strategy/pdlp_restart_strategy.cuh>
#include <pdlp/step_size_strategy/adaptive_step_size_strategy.hpp>
#include <pdlp/swap_and_resize_helper.cuh>
#include <pdlp/termination_strategy/convergence_information.hpp>
#include <pdlp/termination_strategy/termination_strategy.hpp>

#include <mip_heuristics/problem/problem.cuh>

#include <utilities/timer.hpp>

#include <cuda/stream>
#include <raft/core/handle.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <optional>
#include <unordered_set>

namespace cuopt::mathematical_optimization::pdlp {
/**
 * @brief Solver for an optimization problem (Currently only linear program) to be solved,
 * pdlp_parameters and pdlp_internal_state
 *
 * @tparam i_t  Data type of indexes
 * @tparam f_t  Data type of the variables and their weights in the equations
 *
 */
template <typename i_t, typename f_t>
class pdlp_solver_t {
 public:
  static_assert(std::is_integral<i_t>::value,
                "'pdlp_solver_t' accepts only integer types for indexes");
  static_assert(std::is_floating_point<f_t>::value,
                "'pdlp_solver_t' accepts only floating point types for weights");

  /**
   * @brief An implementation of PDLP - First order solver for linear (and quadratic programming)
   *
   * For full description of algorithm, see https://arxiv.org/abs/2106.04756
   *
   * @param[in] op_problem An mip::problem_t<i_t, f_t> object with a
   * representation of a linear program
   * @param[in] is_distributed_sub_pdlp true when constructed as a shard of a
   * multi-GPU solve.
   */
  pdlp_solver_t(mip::problem_t<i_t, f_t>& op_problem,
                pdlp_solver_settings_t<i_t, f_t> const& settings,
                bool is_batch_mode           = false,
                bool is_distributed_sub_pdlp = false);

  // Multi-GPU solver constructor. `index_t` is the model's index type and may be wider
  // than the solver's i_t: the problem is partitioned into per-GPU shards addressed in i_t.
  template <typename index_t>
  pdlp_solver_t(mip::problem_t<i_t, f_t>& placeholder_problem,
                cuopt::mathematical_optimization::io::mps_data_model_t<index_t, f_t> const& mps,
                pdlp_solver_settings_t<i_t, f_t> const& settings);

  optimization_problem_solution_t<i_t, f_t> run_solver(const timer_t& timer);

  f_t get_primal_weight_h(i_t id) const;
  f_t get_step_size_h(i_t id) const;
  i_t get_total_pdhg_iterations() const;
  pdlp::pdlp_termination_strategy_t<i_t, f_t>& get_current_termination_strategy();

  void swap_context(const thrust::universal_host_pinned_vector<swap_pair_t<i_t>>& swap_pairs);
  void resize_context(i_t new_size);
  void swap_all_context(const thrust::universal_host_pinned_vector<swap_pair_t<i_t>>& swap_pairs);
  void resize_all_context(i_t new_size);
  void resize_and_swap_all_context_loop(
    const std::unordered_set<i_t>& climber_strategies_to_remove);

  void set_problem_ptr(mip::problem_t<i_t, f_t>* problem_ptr_);

  // Interface to let MIP set an initial solution
  // Users will keep on using the optimization_problem to provide an initial solution
  void set_initial_primal_solution(const rmm::device_uvector<f_t>& initial_primal_solution);
  void set_initial_dual_solution(const rmm::device_uvector<f_t>& initial_dual_solution);
  void set_initial_primal_weight(f_t initial_primal_weight);
  void set_initial_step_size(f_t initial_primal_weight);
  void set_initial_k(i_t initial_k);
  void set_relative_primal_tolerance_factor(f_t primal_tolerance_factor);

  using primal_quality_adapter_t =
    typename convergence_information_t<i_t, f_t>::primal_quality_adapter_t;

  const primal_quality_adapter_t& get_best_quality(const primal_quality_adapter_t& current,
                                                   const primal_quality_adapter_t& other);

  void set_inside_mip(bool inside_mip);

  void compute_initial_step_size();
  void compute_initial_primal_weight();
  // Thin dispatch wrappers used by run_solver so single-GPU and multi-GPU
  // callers hit the same call sites.
  void scale_problem();
  void create_spmv_op_plans();

  // Needed by multi-GPU to mutate them
  pdlp_initial_scaling_strategy_t<i_t, f_t>& get_initial_scaling_strategy();
  pdlp_restart_strategy_t<i_t, f_t>& get_restart_strategy();

  // Per-shard primal/dual step sizes are private state on pdlp_solver_t but
  // are needed inside the multi-GPU dispatch paths that fan out a master cub
  // call across all shards' pdhg_solver_t::*_transform methods.
  rmm::device_uvector<f_t>& get_primal_step_size() { return primal_step_size_; }
  rmm::device_uvector<f_t>& get_dual_step_size() { return dual_step_size_; }
  // Multi-GPU restart broadcast needs to mirror master's primal_weight /
  // best_primal_weight onto every shard after each cuPDLPx restart so that
  // downstream shard-side restart machinery stays in sync with master.
  rmm::device_uvector<f_t>& get_primal_weight() { return primal_weight_; }
  rmm::device_uvector<f_t>& get_best_primal_weight() { return best_primal_weight_; }
  rmm::device_uvector<f_t>& get_step_size() { return step_size_; }
  raft::handle_t const* get_handle_ptr() const { return handle_ptr_; }

 private:
  void print_termination_criteria(const timer_t& timer, bool is_average = false);
  void print_final_termination_criteria(
    const timer_t& timer,
    const convergence_information_t<i_t, f_t>& convergence_information,
    const pdlp_termination_status_t& termination_status,
    bool is_average = false);
  std::optional<optimization_problem_solution_t<i_t, f_t>> check_termination(const timer_t& timer);
  std::optional<optimization_problem_solution_t<i_t, f_t>> check_batch_termination(
    const timer_t& timer);
  // Snapshot the current iterate of climber `i` (batch-local index) into
  // `batch_solution_to_return_` at its `original_index` slot
  void snapshot_climber_into_return(size_t i);
  // flush GPU termination stats into `batch_solution_to_return_` and construct the final solution.
  optimization_problem_solution_t<i_t, f_t> finalize_batch_return();
  optimization_problem_solution_t<i_t, f_t> finalize_batch_return_with_limit_reached(
    pdlp_termination_status_t limit_reached_status);
  std::optional<optimization_problem_solution_t<i_t, f_t>> check_limits(const timer_t& timer);
  void record_best_primal_so_far(const pdlp::pdlp_termination_strategy_t<i_t, f_t>& current,
                                 const pdlp::pdlp_termination_strategy_t<i_t, f_t>& average,
                                 const pdlp_termination_status_t& termination_current,
                                 const pdlp_termination_status_t& termination_average);

  void take_step([[maybe_unused]] i_t total_pdlp_iterations,
                 [[maybe_unused]] bool is_major_iteration);
  // Advance the iteration counters for the single PDHG step that was just taken by
  // take_step: ++total_pdlp_iterations_ / ++internal_solver_iterations_ and, in
  // never_restart_to_average mode, bump restart_strategy_'s iteration counter on
  // master + every shard. Called explicitly from run_solver after termination/restart
  // so that those checks observe the pre-step counter value.
  void increment_pdhg_iteration_counters();
  void take_adaptive_step(i_t total_pdlp_iterations, bool is_major_iteration);
  void take_constant_step(bool is_major_iteration);
  void project_initial_primal_transform();
  /**
   * @brief Update current primal & dual solution by setting new solutions and triggering a
   * recomputation of the primal weight and step size
   *
   * @param primal Initial primal solution
   * @param dual Initial dual solution
   */
  void update_primal_dual_solutions(std::optional<const rmm::device_uvector<f_t>*> primal,
                                    std::optional<const rmm::device_uvector<f_t>*> dual);

  // Initial number of climbers (derived from settings.fixed_batch_size / settings.new_bounds at
  // ctor time).
  // Stable throughout solving — use this whenever you need the ORIGINAL batch size, since
  // `climber_strategies_` shrinks as climbers finish via resize_and_swap_all_context_loop.
  const size_t original_batch_size_;
  std::vector<pdlp_climber_strategy_t> climber_strategies_;
  bool batch_mode_{false};

  raft::handle_t const* handle_ptr_;
  cuda::stream_ref stream_view_;
  // Intentionnaly take a copy to avoid an unintentional modification in the calling context
  const pdlp_solver_settings_t<i_t, f_t> settings_;
  mip::shared_strong_branching_context_view_t<i_t, f_t> sb_view_{settings_.shared_sb_solved};

  mip::problem_t<i_t, f_t>* problem_ptr;
  // Valid lower bound from the current dual iterate, computed with the iteration log (every 1000
  // iterations) and reported through settings_.dual_bound_callback
  bool reports_dual_bound();
  void report_dual_bound();
  std::unique_ptr<lagrangian_dual_bound_t<i_t, f_t>> dual_bound_;
  f_t best_dual_bound_{-std::numeric_limits<f_t>::infinity()};  // solver space
  // Combined bounds in op_problem_scaled_ will only be scaled if
  // compute_initial_primal_weight_before_scaling is false because of compute_initial_primal_weight
  mip::problem_t<i_t, f_t> op_problem_scaled_;

  rmm::device_uvector<f_t> unscaled_primal_avg_solution_;
  rmm::device_uvector<f_t> unscaled_dual_avg_solution_;

  i_t primal_size_h_;
  i_t dual_size_h_;

  rmm::device_uvector<f_t> primal_step_size_;
  rmm::device_uvector<f_t> dual_step_size_;

  /**
  The primal and dual step sizes are parameterized as:
    tau = primal_step_size = step_size / primal_weight
    sigma = dual_step_size = step_size * primal_weight.
  The primal_weight factor is named as such because this parameterization is
  equivalent to defining the Bregman divergences as:
  D_x(x, x bar) = 0.5 * primal_weight ||x - x bar||_2^2, and
  D_y(y, y bar) = 0.5 / primal_weight ||y - y bar||_2^2.

  The parameter primal_weight is adjusted smoothly at each restart; to balance the
  primal and dual distances traveled since the last restart.
  */
  rmm::device_uvector<f_t> primal_weight_;
  rmm::device_uvector<f_t> best_primal_weight_;
  rmm::device_uvector<f_t> step_size_;

  // Step size strategy
  pdlp::adaptive_step_size_strategy_t<i_t, f_t> step_size_strategy_;

 public:
  // std::optional because multi_gpu_engine_t is non-default-constructible
  // (collectively bootstraps NCCL, owns RMM resources). Stays nullopt in
  // single-GPU mode; emplaced by the multi-GPU ctor.
  std::optional<multi_gpu_engine_t<i_t, f_t>> multi_gpu_engine;

  // Inner solver
  pdlp::pdhg_solver_t<i_t, f_t> pdhg_solver_;

  // This solver is the multi-GPU PDLP master orchestrator iff it owns the
  // multi-GPU engine. Shards (sub-solvers) leave the optional empty -> false.
  // Single-GPU PDLP reports false.
  bool is_distributed_master() const;

 private:
  void compute_fixed_error();
  // Finalize the fixed-point error from the just-taken major step: handles the batch-mode
  // COL/ROW transposes required by compute_fixed_error and then calls it (which may clear
  // entries of has_restarted_).
  void finalize_fixed_point_error();

  pdlp_warm_start_data_t<i_t, f_t> get_filled_warmed_start_data();

  void transpose_problem_fields(bool to_row);
  void transpose_primal_dual_to_row(rmm::device_uvector<f_t>& primal_to_transpose,
                                    rmm::device_uvector<f_t>& dual_to_transpose,
                                    rmm::device_uvector<f_t>& dual_slack_to_transpose);
  void transpose_primal_dual_back_to_col(rmm::device_uvector<f_t>& primal_to_transpose,
                                         rmm::device_uvector<f_t>& dual_to_transpose,
                                         rmm::device_uvector<f_t>& dual_slack_to_transpose);
  void prepare_batch_layout_for_evaluation();
  void restore_batch_layout_for_pdhg();
  bool prepare_average_solution();
  void unscale_iterates_for_evaluation(bool include_average);
  void scale_iterates_for_solver(bool include_average);
  void pdlp_try_restart(bool is_major_iteration, bool artificial_restart);

  // Initial scaling strategy
  pdlp::pdlp_initial_scaling_strategy_t<i_t, f_t> initial_scaling_strategy_;

  // For the average evaluation
  pdlp::cusparse_view_t<i_t, f_t> average_op_problem_evaluation_cusparse_view_;
  pdlp::cusparse_view_t<i_t, f_t> current_op_problem_evaluation_cusparse_view_;

  // Restart strategy
  pdlp::pdlp_restart_strategy_t<i_t, f_t> restart_strategy_;
  // Per-iteration scratch: true (1) for each climber that restarted this outer iteration.
  // Written by pdlp_try_restart (via restart_strategy_.compute_restart) and consumed/cleared by
  // compute_fixed_error. Reset at the top of every outer iteration in run_solver.
  std::vector<int> has_restarted_;
  // Termination strategy
  pdlp::pdlp_termination_strategy_t<i_t, f_t> average_termination_strategy_;
  pdlp::pdlp_termination_strategy_t<i_t, f_t> current_termination_strategy_;

  /* Two counters are necessary because of the PDLP warm start data
   *  total_pdlp_iterations_: total, counting potential previous PDLP iterations
   *    Useful for:
   *      - Not triggerring on the min iteration restart
   *      - Not triggering a check_limits without optimality check
   *      - Correct restart information
   * internal_solver_iterations_: only current PDLP object iterations
   *    Useful for:
   *      - Returning the correct amount of iterations in the solution object
   *      - Correct iteration limit trigger
   */
  i_t total_pdlp_iterations_{0};
  i_t internal_solver_iterations_{0};

  // Initial solution
  rmm::device_uvector<f_t> initial_primal_;
  rmm::device_uvector<f_t> initial_dual_;
  // Used in the context of MIP to relaunch PDLP from a pseudo previous state
  std::optional<f_t> initial_primal_weight_;
  std::optional<f_t> initial_step_size_;
  std::optional<i_t> initial_k_;

  const rmm::device_scalar<f_t> reusable_device_scalar_value_1_;
  const rmm::device_scalar<f_t> reusable_device_scalar_value_0_;

  optimization_problem_solution_t<i_t, f_t> batch_solution_to_return_;

  // Only used if save_best_primal_so_far is toggeled
  optimization_problem_solution_t<i_t, f_t> best_primal_solution_so_far;
  primal_quality_adapter_t best_primal_quality_so_far_;
  // Flag to indicate if solver is being called from MIP. No logging is done in this case.
  bool inside_mip_{false};
};

}  // namespace cuopt::mathematical_optimization::pdlp
