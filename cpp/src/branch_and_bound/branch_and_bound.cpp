/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <branch_and_bound/branch_and_bound.hpp>
#include <branch_and_bound/degenerate_pivots.hpp>
#include <branch_and_bound/diving_heuristics.hpp>
#include <branch_and_bound/domain_propagation.hpp>
#include <branch_and_bound/fractional.hpp>
#include <branch_and_bound/mip_node.hpp>
#include <branch_and_bound/pseudo_costs.hpp>
#include <branch_and_bound/symmetry.hpp>

#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>  // benchmark_info_t

#include <cuts/cuts.hpp>
#include <mip_heuristics/feasibility_jump/fj_cpu_worker.cuh>
#include <mip_heuristics/mip_constants.hpp>
#include <presolve/conflict_graph/clique_table.cuh>
#include <presolve/third_party_presolve.hpp>

#include <dual_simplex/basis_solves.hpp>
#include <dual_simplex/crossover.hpp>
#include <dual_simplex/initial_basis.hpp>
#include <dual_simplex/logger.hpp>
#include <dual_simplex/phase2.hpp>
#include <dual_simplex/presolve.hpp>
#include <dual_simplex/primal.hpp>
#include <dual_simplex/random.hpp>
#include <dual_simplex/user_problem.hpp>
#include <linear_algebra/vector_math.hpp>
#include <math_optimization/tic_toc.hpp>

#include <raft/core/nvtx.hpp>
#include <utilities/circular_deque.hpp>
#include <utilities/hashing.hpp>

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <list>
#include <string>
#include <utilities/scope_guard.hpp>
#include <vector>

#define SUBMIP_VERBOSE false
#if SUBMIP_VERBOSE
#define DEBUG_SUBMIP(fmt, ...) settings_.log.print_format(fmt, __VA_ARGS__);
#else
#define DEBUG_SUBMIP(fmt, ...)
#endif

namespace cuopt::mathematical_optimization::mip {

using simplex::basis_update_mpf_t;
using simplex::compute_objective;
using simplex::compute_user_objective;
using simplex::crossover_status_t;
using simplex::crush_primal_solution;
using simplex::decompress_vstatus;
using simplex::dual_phase2_with_advanced_basis;
using simplex::dual_status_t;
using simplex::logger_t;
using simplex::lp_problem_t;
using simplex::lp_solution_t;
using simplex::lp_status_t;
using simplex::mip_solution_t;
using simplex::simplex_solver_settings_t;
using simplex::solve_linear_program_with_advanced_basis;
using simplex::uncrush_primal_solution;
using simplex::user_problem_t;
using simplex::variable_status_t;
using simplex::variable_type_t;

namespace {

template <typename i_t, typename f_t>
void full_variable_types(const user_problem_t<i_t, f_t>& original_problem,
                         const lp_problem_t<i_t, f_t>& original_lp,
                         std::vector<variable_type_t>& var_types)
{
  var_types = original_problem.var_types;
  if (original_lp.num_cols > original_problem.num_cols) {
    var_types.resize(original_lp.num_cols);
    for (i_t k = original_problem.num_cols; k < original_lp.num_cols; k++) {
      var_types[k] = variable_type_t::CONTINUOUS;
    }
  }
}

template <typename i_t, typename f_t>
bool check_guess(const lp_problem_t<i_t, f_t>& original_lp,
                 const simplex_solver_settings_t<i_t, f_t>& settings,
                 const std::vector<variable_type_t>& var_types,
                 const std::vector<f_t>& guess,
                 f_t& primal_error,
                 f_t& bound_error,
                 i_t& num_fractional,
                 f_t& integrality_error)
{
  bool feasible = false;
  std::vector<f_t> residual(original_lp.num_rows);
  residual = original_lp.rhs;
  matrix_vector_multiply(original_lp.A, 1.0, guess, -1.0, residual);
  primal_error           = vector_norm_inf<i_t, f_t>(residual);
  bound_error            = 0.0;
  integrality_error      = 0.0;
  constexpr bool verbose = false;
  for (i_t j = 0; j < original_lp.num_cols; j++) {
    if (var_types[j] == variable_type_t::INTEGER) {
      integrality_error = std::max(integrality_error, std::abs(guess[j] - std::round(guess[j])));
    }

    // l_j <= x_j  infeas means x_j < l_j or l_j - x_j > 0
    const f_t low_bound_err = std::max(0.0, original_lp.lower[j] - guess[j]);
    // x_j <= u_j infeas means u_j < x_j or x_j - u_j > 0
    const f_t up_bound_err = std::max(0.0, guess[j] - original_lp.upper[j]);

    if (verbose && (low_bound_err > settings.primal_tol || up_bound_err > settings.primal_tol)) {
      settings.log.printf(
        "Bound error %d variable value %e. Low %e Upper %e. Low Error %e Up Error %e\n",
        j,
        guess[j],
        original_lp.lower[j],
        original_lp.upper[j],
        low_bound_err,
        up_bound_err);
    }
    bound_error = std::max(bound_error, std::max(low_bound_err, up_bound_err));
  }
  if (verbose) { settings.log.printf("Bounds infeasibility %e\n", bound_error); }
  std::vector<i_t> fractional;
  num_fractional = fractional_variables(settings, guess, var_types, fractional);
  if (verbose) { settings.log.printf("Fractional in solution %d\n", num_fractional); }
  if (bound_error < settings.primal_tol && primal_error < 2 * settings.primal_tol &&
      num_fractional == 0) {
    if (verbose) { settings.log.printf("Solution is feasible\n"); }
    feasible = true;
  }
  return feasible;
}

template <typename i_t, typename f_t>
void set_uninitialized_steepest_edge_norms(const lp_problem_t<i_t, f_t>& lp,
                                           const std::vector<i_t>& basic_list,
                                           std::vector<f_t>& edge_norms)
{
  if (edge_norms.size() != lp.num_cols) { edge_norms.resize(lp.num_cols, -1.0); }
  for (i_t k = 0; k < lp.num_rows; k++) {
    const i_t j = basic_list[k];
    if (edge_norms[j] <= 0.0) { edge_norms[j] = 1e-4; }
  }
}

dual_status_t convert_lp_status_to_dual_status(lp_status_t status)
{
  if (status == lp_status_t::OPTIMAL) {
    return dual_status_t::OPTIMAL;
  } else if (status == lp_status_t::INFEASIBLE) {
    return dual_status_t::DUAL_UNBOUNDED;
  } else if (status == lp_status_t::ITERATION_LIMIT) {
    return dual_status_t::ITERATION_LIMIT;
  } else if (status == lp_status_t::TIME_LIMIT) {
    return dual_status_t::TIME_LIMIT;
  } else if (status == lp_status_t::WORK_LIMIT) {
    return dual_status_t::WORK_LIMIT;
  } else if (status == lp_status_t::NUMERICAL_ISSUES) {
    return dual_status_t::NUMERICAL;
  } else if (status == lp_status_t::CUTOFF) {
    return dual_status_t::CUTOFF;
  } else if (status == lp_status_t::CONCURRENT_LIMIT) {
    return dual_status_t::CONCURRENT_LIMIT;
  } else if (status == lp_status_t::UNSET) {
    return dual_status_t::UNSET;
  } else {
    return dual_status_t::NUMERICAL;
  }
}

// When `show_diving` is true, each diving and sub-MIP strategy gets its own letter;
// otherwise every dive collapses to 'D' and every sub-MIP to 'S'.
inline char feasible_solution_symbol(search_strategy_t strategy, bool show_diving)
{
  if (strategy == search_strategy_t::BEST_FIRST) return 'B';

  if (!show_diving) {
    if (strategy == search_strategy_t::RINS || strategy == search_strategy_t::RENS ||
        strategy == search_strategy_t::MUTATION) {
      return 'S';
    }
    return 'D';
  }

  switch (strategy) {
    case search_strategy_t::BEST_FIRST: return 'B';
    case search_strategy_t::COEFFICIENT_DIVING: return 'C';
    case search_strategy_t::LINE_SEARCH_DIVING: return 'L';
    case search_strategy_t::PSEUDOCOST_DIVING: return 'P';
    case search_strategy_t::GUIDED_DIVING: return 'G';
    case search_strategy_t::FARKAS_DIVING: return 'F';
    case search_strategy_t::VECTOR_LENGTH_DIVING: return 'V';
    case search_strategy_t::RINS: return 'I';
    case search_strategy_t::RENS: return 'E';
    case search_strategy_t::MUTATION: return 'M';
  }

  return 'U';
}

template <typename f_t>
f_t sgn(f_t x)
{
  return x < 0 ? -1 : 1;
}

template <typename i_t, typename f_t>
f_t compute_user_abs_gap(const lp_problem_t<i_t, f_t>& lp, f_t obj_value, f_t lower_bound)
{
  // abs_gap = |user_obj - user_lower| = |obj_scale| * |obj_value - lower_bound|
  // obj_constant cancels out in the subtraction; obj_scale sign must be removed via abs
  f_t gap = std::abs(lp.obj_scale) * (obj_value - lower_bound);
  if (gap < -1e-4) { CUOPT_LOG_DEBUG("Gap is negative %e", gap); }
  return gap;
}

template <typename f_t>
f_t user_relative_gap(f_t user_obj, f_t user_lower_bound)
{
  f_t user_mip_gap = user_obj == 0.0
                       ? (user_lower_bound == 0.0 ? 0.0 : std::numeric_limits<f_t>::infinity())
                       : std::abs(user_obj - user_lower_bound) / std::abs(user_obj);
  if (std::isnan(user_mip_gap)) { return std::numeric_limits<f_t>::infinity(); }
  return user_mip_gap;
}

template <typename f_t>
std::string to_percentage(f_t value)
{
  if (value == std::numeric_limits<f_t>::infinity()) return "-";
  if (value > 1e-3) { return std::format("{:5.1f}%", value * 100); }
  return std::format("{:5.2f}%", value * 100);
}

}  // namespace

template <typename i_t, typename f_t>
branch_and_bound_t<i_t, f_t>::branch_and_bound_t(
  const user_problem_t<i_t, f_t>& user_problem,
  const simplex_solver_settings_t<i_t, f_t>& solver_settings,
  f_t start_time,
  const probing_implied_bound_t<i_t, f_t>& probing_implied_bound,
  std::shared_ptr<mip::clique_table_t<i_t, f_t>> clique_table,
  mip_symmetry_t<i_t, f_t>* symmetry)
  : original_problem_(user_problem),
    settings_(solver_settings),
    probing_implied_bound_(probing_implied_bound),
    clique_table_(std::move(clique_table)),
    symmetry_(symmetry),
    original_lp_(user_problem.handle_ptr, 1, 1, 1),
    Arow_(1, 1, 0),
    incumbent_(1),
    root_relax_soln_(1, 1),
    root_crossover_soln_(1, 1),
    seed_generator_(solver_settings.random_seed),
    pc_(1, solver_settings),
    solver_status_(mip_status_t::UNSET)
{
  exploration_stats_.start_time = start_time;
#ifdef PRINT_CONSTRAINT_MATRIX
  settings_.log.printf("A");
  original_problem_.A.print_matrix();
#endif

  simplex::dualize_info_t<i_t, f_t> dualize_info;
  simplex::convert_user_problem(
    original_problem_, settings_, original_lp_, new_slacks_, dualize_info);
  full_variable_types(original_problem_, original_lp_, var_types_);

  // Range of the nonzero |c_j| over the integer variables (objective dynamism for Farkas diving).
  original_lp_.max_abs_obj_coeff = 0;
  original_lp_.min_abs_obj_coeff = inf;
  for (i_t j = 0; j < original_lp_.num_cols; ++j) {
    const f_t abs_c = std::abs(original_lp_.objective[j]);
    if (var_types_[j] == variable_type_t::CONTINUOUS || abs_c <= settings_.zero_tol) { continue; }
    original_lp_.max_abs_obj_coeff = std::max(original_lp_.max_abs_obj_coeff, abs_c);
    original_lp_.min_abs_obj_coeff = std::min(original_lp_.min_abs_obj_coeff, abs_c);
  }
  if (original_lp_.max_abs_obj_coeff == 0) { original_lp_.min_abs_obj_coeff = 0; }

  // Check slack
#ifdef CHECK_SLACKS
  assert(new_slacks_.size() == original_lp_.num_rows);
  for (i_t slack : new_slacks_) {
    const i_t col_start = original_lp_.A.col_start[slack];
    const i_t col_end   = original_lp_.A.col_start[slack + 1];
    const i_t col_len   = col_end - col_start;
    if (col_len != 1) {
      settings_.log.printf("Slack %d has %d nzs\n", slack, col_len);
      assert(col_len == 1);
    }
    const i_t i = original_lp_.A.i[col_start];
    const f_t x = original_lp_.A.x[col_start];
    if (std::abs(x) != 1.0) {
      settings_.log.printf("Slack %d row %d has non-unit coefficient %e\n", slack, i, x);
      assert(std::abs(x) == 1.0);
    }
  }
#endif

  // root_lp_current_lower_bound_ is set here only: PDLP can report a root bound
  // (set_root_lower_bound) before solve() starts, and a reset there would erase it.
  upper_bound_                 = inf;
  root_objective_              = std::numeric_limits<f_t>::quiet_NaN();
  root_lp_current_lower_bound_ = -inf;
}

template <typename i_t, typename f_t>
f_t branch_and_bound_t<i_t, f_t>::get_lower_bound()
{
  f_t lower_bound = lower_bound_numerical_.load(std::memory_order::relaxed);

  if (bfs_worker_pool_.is_initialized()) {
    for (i_t i = 0; i < bfs_worker_pool_.size(); ++i) {
      if (bfs_worker_pool_[i]->is_active) {
        lower_bound =
          std::min(lower_bound, bfs_worker_pool_[i]->lower_bound.load(std::memory_order::relaxed));
        lower_bound = std::min(lower_bound, bfs_worker_pool_[i]->node_queue.get_lower_bound());
      }
    }
  }

  if (std::isfinite(lower_bound)) {
    return lower_bound;
  } else if (std::isfinite(root_objective_)) {
    return root_objective_;
  } else {
    // While the root LP is solving: the best valid bound a root solver reported so far
    const f_t root_lower_bound = root_lp_current_lower_bound_.load(std::memory_order::relaxed);
    return std::isfinite(root_lower_bound) ? root_lower_bound : -inf;
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_root_lower_bound(f_t lower_bound, bool from_pdlp)
{
  std::lock_guard<std::mutex> lock(root_lower_bound_mutex_);
  // keep only an improvement (also rejects -inf and NaN)
  if (!(lower_bound > root_lp_current_lower_bound_.load(std::memory_order::relaxed))) { return; }
  root_lp_current_lower_bound_.store(lower_bound, std::memory_order::relaxed);
  if (from_pdlp) {
    settings_.log.printf("PDLP dual bound: %+.6e. Time %.2f\n",
                         compute_user_objective(original_lp_, lower_bound),
                         toc(exploration_stats_.start_time));
  }
  // Once the tree search runs, report() owns the user bound
  if (!is_running_) { update_user_bound(original_lp_, lower_bound); }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_initial_upper_bound(f_t bound)
{
  upper_bound_ = bound;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_initial_pseudocost(
  const pseudo_costs_t<i_t, f_t>& parent_pc, const std::vector<i_t>& reduced_to_original)
{
  pc_.resize(original_lp_.num_cols);
  pc_.set_initial_pseudocost(parent_pc, reduced_to_original);
  has_initial_pseudocost_ = true;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::halt_solver()
{
  std::lock_guard lock(active_submip_solvers_mutex_);
  node_concurrent_halt_.store(true, std::memory_order::release);

  for (i_t i = 0; i < active_submip_solvers_.size(); ++i) {
    if (active_submip_solvers_[i]) { active_submip_solvers_[i]->halt_solver(); }
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::print_table_header()
{
  std::string header = std::format("{:^1}|{:^12}|{:^12}|{:^19}|{:^15}|{:^8}|{:^7}|{:^11}|{:^11}|",
                                   "",
                                   "Explored",
                                   "Unexplored",
                                   "Objective",
                                   "Bound",
                                   "IntInf",
                                   "Depth",
                                   "Iter/Node",
                                   "Gap");
  if (settings_.deterministic) { header += std::format("{:^8}|", "Work"); }
  header += std::format("{:^8}|", "Time");
  settings_.log.printf("%s\n", header.c_str());
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::report_heuristic(f_t obj, char symbol)
{
  if (is_running_) {
    f_t lower_bound           = get_lower_bound();
    f_t user_obj              = compute_user_objective(original_lp_, obj);
    f_t user_lower            = compute_user_objective(original_lp_, lower_bound);
    f_t user_gap              = user_relative_gap(user_obj, user_lower);
    std::string user_gap_text = to_percentage(user_gap);

    std::string log_line =
      std::format("{} {:>12} {:>12} {:^+19.6e} {:^+15.6e} {:>8} {:>7} {:^11} {:^11}",
                  symbol,
                  "",  // nodes explored
                  "",  // nodes unexplored
                  user_obj,
                  user_lower,
                  "",  // integer infeasible
                  "",  // depth
                  "",  // iter/node
                  user_gap_text);

    if (settings_.deterministic) { log_line += std::format("{:^8}", ""); }
    log_line += std::format(" {:>8.2f}", toc(exploration_stats_.start_time));
    settings_.log.printf("%s\n", log_line.c_str());
  } else {
    if (solving_root_relaxation_.load(std::memory_order::relaxed)) {
      f_t user_obj   = compute_user_objective(original_lp_, obj);
      f_t user_lower = compute_user_objective(
        original_lp_, root_lp_current_lower_bound_.load(std::memory_order::relaxed));
      f_t user_gap              = user_relative_gap(user_obj, user_lower);
      std::string user_gap_text = to_percentage(user_gap);
      settings_.log.print_format(
        "New solution from primal heuristics. Objective {:+.6e}. Gap {}. Time {:.2f}\n",
        user_obj,
        user_gap_text,
        toc(exploration_stats_.start_time));
    } else {
      settings_.log.printf("New solution from primal heuristics. Objective %+.6e. Time %.2f\n",
                           compute_user_objective(original_lp_, obj),
                           toc(exploration_stats_.start_time));
    }
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::report(const lp_problem_t<i_t, f_t>& lp,
                                          char symbol,
                                          f_t obj,
                                          f_t lower_bound,
                                          i_t node_depth,
                                          i_t node_int_infeas,
                                          double work_time)
{
  update_user_bound(lp, lower_bound);
  const i_t nodes_explored   = exploration_stats_.nodes_explored;
  const i_t nodes_unexplored = exploration_stats_.nodes_unexplored;
  const f_t user_obj         = compute_user_objective(lp, obj);
  const f_t user_lower       = compute_user_objective(lp, lower_bound);
  const f_t iters            = static_cast<f_t>(exploration_stats_.total_simplex_iters);
  const f_t iter_node        = nodes_explored > 0 ? iters / nodes_explored : iters;
  f_t user_gap               = user_relative_gap(user_obj, user_lower);
  std::string user_gap_text  = to_percentage(user_gap);

  std::string log_line =
    std::format("{:^1} {:>12} {:>12} {:^+19.6e} {:^+15.6e} {:>8} {:>7} {:^11.1e} {:^11}",
                symbol,
                nodes_explored,
                nodes_unexplored,
                user_obj,
                user_lower,
                node_int_infeas,
                node_depth,
                iter_node,
                user_gap_text);
  if (work_time >= 0) { log_line += std::format(" {:>8.2f}", work_time); }
  log_line += std::format(" {:>8.2f}", toc(exploration_stats_.start_time));
  settings_.log.printf("%s\n", log_line.c_str());
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::update_user_bound(const lp_problem_t<i_t, f_t>& lp,
                                                     f_t lower_bound)
{
  if (user_bound_callback_ == nullptr) { return; }
  f_t user_lower = compute_user_objective(lp, lower_bound);
  user_bound_callback_(user_lower);
}

// If the objective is integral or must move in steps than
// the lower bound will be different from the leaf objective.
// We use the leaf objective for RINS (on_optimal_callback)
// and if we are integer feasible (handle_integer_solution).
// We use the lower bound to decide if we should fathom the
// node or branch.
template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::snap_to_lattice(const lp_problem_t<i_t, f_t>& lp,
                                                   mip_node_t<i_t, f_t>* node_ptr,
                                                   f_t leaf_obj)
{
  if (lp.objective_step.has_step()) {
    f_t step = lp.objective_step.step_size;
    f_t bias = lp.objective_step.bias;
    // Round up to next value on the lattice: k * step + bias >= leaf_obj
    f_t k                 = std::ceil((leaf_obj - bias) / step - settings_.integer_tol);
    node_ptr->lower_bound = k * step + bias;
  } else if (lp.objective_is_integral) {
    node_ptr->lower_bound = std::ceil(leaf_obj - settings_.integer_tol);
  }
}

template <typename i_t, typename f_t>
f_t branch_and_bound_t<i_t, f_t>::compute_node_cutoff(const lp_problem_t<i_t, f_t>& lp,
                                                      f_t upper_bound) const
{
  if (lp.objective_step.has_step()) {
    f_t step = lp.objective_step.step_size;
    f_t bias = lp.objective_step.bias;
    f_t k    = std::ceil((upper_bound - bias) / step - settings_.integer_tol);
    return (k - 1) * step + bias + settings_.dual_tol;
  } else if (lp.objective_is_integral) {
    return std::ceil(upper_bound - settings_.integer_tol) - 1 + settings_.dual_tol;
  }
  return upper_bound + settings_.dual_tol;
}

template <typename i_t, typename f_t>
bool branch_and_bound_t<i_t, f_t>::accept_new_incumbent(f_t obj)
{
  f_t upper_bound = upper_bound_.load(std::memory_order::relaxed);
  if (!std::isfinite(upper_bound)) return true;

  // If B&B does not contain a valid incumbent yet, accept one that have equal or
  // better objective than the current upper bound. This happens when populating the
  // incumbent from the early heuristics.
  if (!incumbent_.has_incumbent) return obj <= upper_bound + settings_.primal_tol;

  f_t threshold = upper_bound - settings_.primal_tol;
  f_t step      = 0.0;
  if (original_lp_.objective_step.has_step()) {
    step = original_lp_.objective_step.step_size;
  } else if (original_lp_.objective_is_integral) {
    step = 1.0;
  }
  if (step > 0.0) {
    // Half a step above the greatest lattice value strictly below the upper bound.
    const f_t lattice_below = compute_node_cutoff(original_lp_, upper_bound) - settings_.dual_tol;
    threshold               = std::min(threshold, lattice_below + 0.5 * step);
  }
  return obj < threshold;
}

template <typename i_t, typename f_t>
bool branch_and_bound_t<i_t, f_t>::set_solution_from_heuristics(const std::vector<f_t>& solution,
                                                                char symbol)
{
  mutex_original_lp_.lock();
  if (solution.size() != original_problem_.num_cols) {
    settings_.log.printf(
      "Solution size mismatch %ld %d\n", solution.size(), original_problem_.num_cols);
  }
  std::vector<f_t> crushed_solution;
  crush_primal_solution<i_t, f_t>(
    original_problem_, original_lp_, solution, new_slacks_, crushed_solution);
  f_t obj = compute_objective(original_lp_, crushed_solution);

  mutex_original_lp_.unlock();
  bool is_feasible    = false;
  bool attempt_repair = false;
  bool success        = false;

  settings_.log.debug_format(
    "{} found solution with obj={:.4g}", symbol, compute_user_objective(original_lp_, obj));

  if (accept_new_incumbent(obj)) {
    f_t primal_err;
    f_t bound_err;
    f_t integral_err;
    i_t num_fractional;
    mutex_original_lp_.lock();
    if (crushed_solution.size() != original_lp_.num_cols) {
      // original problem has been modified since the solution was crushed
      // we need to re-crush the solution
      crush_primal_solution<i_t, f_t>(
        original_problem_, original_lp_, solution, new_slacks_, crushed_solution);
    }
    is_feasible = check_guess(original_lp_,
                              settings_,
                              var_types_,
                              crushed_solution,
                              primal_err,
                              bound_err,
                              num_fractional,
                              integral_err);
    mutex_original_lp_.unlock();

    if (is_feasible) {
      std::lock_guard lock(mutex_upper_);
      if (accept_new_incumbent(obj)) {
        f_t current_upper_bound = upper_bound_.load(std::memory_order::relaxed);
        upper_bound_            = std::min(current_upper_bound, obj);
        incumbent_.set_incumbent_solution(obj, crushed_solution);
        if (current_upper_bound > upper_bound_.load(std::memory_order::relaxed)) {
          report_heuristic(obj, symbol);
          success = true;
        }
      }
    } else {
      attempt_repair         = true;
      constexpr bool verbose = false;
      if (verbose) {
        settings_.log.printf(
          "Injected solution infeasible. Constraint error %e bound error %e integer infeasible "
          "%d\n",
          primal_err,
          bound_err,
          num_fractional);
      }
    }
  } else {
    settings_.log.debug("Solution objective not better than current upper_bound_. Not accepted.\n");
  }

  if (attempt_repair) {
    mutex_repair_.lock();
    repair_queue_.push_back(solution);
    mutex_repair_.unlock();
  }

  if (success) {
    f_t lower_bound = get_lower_bound();
    f_t user_lower  = compute_user_objective(original_lp_, lower_bound);
    f_t user_obj    = compute_user_objective(original_lp_, obj);
    f_t abs_gap     = compute_user_abs_gap(original_lp_, obj, lower_bound);
    f_t rel_gap     = user_relative_gap(user_obj, user_lower);

    if (rel_gap <= settings_.relative_mip_gap_tol || abs_gap <= settings_.absolute_mip_gap_tol) {
      solver_status_        = mip_status_t::OPTIMAL;
      node_concurrent_halt_ = true;
    }
  }

  return success;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::queue_external_solution_deterministic(
  const std::vector<f_t>& solution, double work_unit_ts)
{
  // In deterministic mode, queue the solution to be processed at the correct work unit timestamp
  // This ensures deterministic ordering of solution events

  if (solution.size() != original_problem_.num_cols) {
    settings_.log.printf(
      "Solution size mismatch %ld %d\n", solution.size(), original_problem_.num_cols);
    return;
  }

  mutex_original_lp_.lock();
  std::vector<f_t> crushed_solution;
  crush_primal_solution<i_t, f_t>(
    original_problem_, original_lp_, solution, new_slacks_, crushed_solution);
  f_t obj = compute_objective(original_lp_, crushed_solution);

  // Validate solution before queueing
  f_t primal_err;
  f_t bound_err;
  i_t num_fractional;
  f_t integral_err;
  bool is_feasible = check_guess(original_lp_,
                                 settings_,
                                 var_types_,
                                 crushed_solution,
                                 primal_err,
                                 bound_err,
                                 num_fractional,
                                 integral_err);
  mutex_original_lp_.unlock();

  if (!is_feasible) {
    // Queue the uncrushed solution for repair; it will be crushed at
    // consumption time so that the crush reflects the current LP state
    // (which may have gained slack columns from cuts added after this point).
    mutex_repair_.lock();
    repair_queue_.push_back(solution);
    mutex_repair_.unlock();
    return;
  }

  // Queue the solution with its work unit timestamp
  mutex_heuristic_queue_.lock();
  heuristic_solution_queue_.push_back({obj, std::move(crushed_solution), 0, -1, 0, work_unit_ts});
  mutex_heuristic_queue_.unlock();
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_solution_from_cpu_fj(f_t obj,
                                                            const std::vector<f_t>& assignment,
                                                            double work_units)
{
  std::vector<f_t> user_assignment;
  mutex_original_lp_.lock();
  uncrush_primal_solution(original_problem_, original_lp_, assignment, user_assignment);
  mutex_original_lp_.unlock();
  settings_.log.debug_format("CPUFJ found solution with objective {:.16e}\n", obj);
  // In deterministic mode the solution must be ordered by its work-unit timestamp so
  // B&B sees incumbents in a reproducible sequence; otherwise apply it immediately.
  if (settings_.deterministic) {
    queue_external_solution_deterministic(user_assignment, work_units);
  } else {
    if (settings_.solution_callback != nullptr) {
      settings_.solution_callback(user_assignment, obj);
    }
    set_solution_from_heuristics(user_assignment,
                                 settings_.mip_hyper_params.heuristic_show_type ? 'J' : 'H');
  }
}

// We need to do this dance of uncrush methods since we are working on the presolved space of
// the augmented system (structural + slack + cuts), while the `set_solution_from_heuristics`
// expects a solution on the user space. So we go from presolved space -> augmented space ->
// user space.
template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_solution_from_submip(
  const lp_problem_t<i_t, f_t>& lp,
  const std::vector<f_t>& solution,
  const third_party_presolve_t<i_t, f_t>& presolver,
  search_strategy_t type,
  submip_stats_t& submip_stats,
  f_t fixrate,
  [[maybe_unused]] std::string_view log_prefix)
{
  bool check_postsolve = false;
  std::vector<f_t> leaf_sol;
  presolver.uncrush_primal_solution(solution, leaf_sol, check_postsolve);
  f_t obj = compute_objective(lp, leaf_sol);

  std::vector<f_t> user_sol;
  mutex_original_lp_.lock();
  uncrush_primal_solution(original_problem_, lp, leaf_sol, user_sol);
  mutex_original_lp_.unlock();

  DEBUG_SUBMIP("{}Sub-MIP found a feasible solution with obj={:.4g}",
               log_prefix,
               compute_user_objective(lp, obj));

  bool success = set_solution_from_heuristics(
    user_sol, feasible_solution_symbol(type, settings_.mip_hyper_params.heuristic_show_type));
  if (success) {
    submip_stats.save_success(fixrate);
    if (settings_.solution_callback != nullptr) { settings_.solution_callback(user_sol, obj); }
  }
}

template <typename i_t, typename f_t>
bool branch_and_bound_t<i_t, f_t>::repair_solution(const std::vector<f_t>& edge_norms,
                                                   const std::vector<f_t>& potential_solution,
                                                   f_t& repaired_obj,
                                                   std::vector<f_t>& repaired_solution)
{
  bool feasible = false;
  repaired_obj  = std::numeric_limits<f_t>::quiet_NaN();
  i_t n         = original_lp_.num_cols;
  assert(potential_solution.size() == n);

  lp_problem_t repair_lp = original_lp_;

  // Fix integer variables
  for (i_t j = 0; j < n; ++j) {
    if (var_types_[j] == variable_type_t::INTEGER) {
      const f_t fixed_val = std::round(potential_solution[j]);
      repair_lp.lower[j]  = fixed_val;
      repair_lp.upper[j]  = fixed_val;
    }
  }

  lp_solution_t<i_t, f_t> lp_solution(original_lp_.num_rows, original_lp_.num_cols);

  i_t iter                              = 0;
  f_t lp_start_time                     = tic();
  simplex_solver_settings_t lp_settings = settings_;
  lp_settings.time_limit                = settings_.time_limit - toc(exploration_stats_.start_time);
  if (lp_settings.time_limit <= 0.0) { return false; }
  lp_settings.concurrent_halt            = &node_concurrent_halt_;
  std::vector<variable_status_t> vstatus = root_vstatus_;
  lp_settings.set_log(false);
  lp_settings.inside_mip           = 2;
  std::vector<f_t> leaf_edge_norms = edge_norms;
  f_t repair_work_estimate         = 0.0;
  // should probably set the cut off here lp_settings.cut_off
  dual_status_t lp_status = simplex::dual_phase2(2,
                                                 0,
                                                 lp_start_time,
                                                 repair_lp,
                                                 lp_settings,
                                                 vstatus,
                                                 lp_solution,
                                                 iter,
                                                 leaf_edge_norms,
                                                 repair_work_estimate);
  repaired_solution       = lp_solution.x;

  if (lp_status == dual_status_t::OPTIMAL) {
    f_t primal_error;
    f_t bound_error;
    i_t num_fractional;
    f_t integral_err;
    feasible               = check_guess(original_lp_,
                           settings_,
                           var_types_,
                           lp_solution.x,
                           primal_error,
                           bound_error,
                           num_fractional,
                           integral_err);
    repaired_obj           = compute_objective(original_lp_, repaired_solution);
    constexpr bool verbose = false;
    if (verbose) {
      settings_.log.printf(
        "After repair: feasible %d primal error %e bound error %e fractional %d. Objective %e\n",
        feasible,
        primal_error,
        bound_error,
        num_fractional,
        repaired_obj);
    }
  }

  return feasible;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::repair_heuristic_solutions()
{
  raft::common::nvtx::range scope("BB::repair_heuristics");
  // Check if there are any solutions to repair
  std::vector<std::vector<f_t>> to_repair;
  mutex_repair_.lock();
  if (repair_queue_.size() > 0) {
    to_repair = repair_queue_;
    repair_queue_.clear();
  }
  mutex_repair_.unlock();

  if (to_repair.size() > 0) {
    settings_.log.debug("Attempting to repair %ld injected solutions\n", to_repair.size());
    for (const std::vector<f_t>& uncrushed_solution : to_repair) {
      std::vector<f_t> crushed_solution;
      crush_primal_solution<i_t, f_t>(
        original_problem_, original_lp_, uncrushed_solution, new_slacks_, crushed_solution);
      std::vector<f_t> repaired_solution;
      f_t repaired_obj;
      bool is_feasible =
        repair_solution(edge_norms_, crushed_solution, repaired_obj, repaired_solution);
      if (is_feasible) {
        mutex_upper_.lock();
        if (accept_new_incumbent(repaired_obj)) {
          upper_bound_ = std::min(upper_bound_.load(std::memory_order::relaxed), repaired_obj);
          incumbent_.set_incumbent_solution(repaired_obj, repaired_solution);
          report_heuristic(repaired_obj, 'H');

          if (settings_.solution_callback != nullptr) {
            std::vector<f_t> original_x;
            uncrush_primal_solution(original_problem_, original_lp_, repaired_solution, original_x);
            settings_.solution_callback(original_x, repaired_obj);
          }
        }

        mutex_upper_.unlock();
      }
    }
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_solution_at_root(mip_solution_t<i_t, f_t>& solution,
                                                        const cut_info_t<i_t, f_t>& cut_info)
{
  mutex_upper_.lock();
  incumbent_.set_incumbent_solution(root_objective_, root_relax_soln_.x);
  incumbent_.has_incumbent = true;
  upper_bound_             = root_objective_;
  mutex_upper_.unlock();

  print_cut_info(settings_, cut_info);

  // We should be done here
  uncrush_primal_solution(original_problem_, original_lp_, incumbent_.x, solution.x);
  solution.objective          = incumbent_.objective;
  solution.lower_bound        = root_objective_;
  solution.nodes_explored     = 0;
  solution.simplex_iterations = root_relax_soln_.iterations;
  settings_.log.printf("Optimal solution found at root node. Objective %.16e. Time %.2f.\n",
                       compute_user_objective(original_lp_, root_objective_),
                       toc(exploration_stats_.start_time));

  if (settings_.solution_callback != nullptr) {
    settings_.solution_callback(solution.x, solution.objective);
  }

  if (settings_.heuristic_preemption_callback != nullptr) {
    settings_.heuristic_preemption_callback();
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::set_final_solution(mip_solution_t<i_t, f_t>& solution,
                                                      f_t lower_bound)
{
  if (solver_status_ == mip_status_t::HALT) { settings_.log.debug("Stopping the solver...\n"); }

  if (solver_status_ == mip_status_t::NUMERICAL) {
    settings_.log.printf("Numerical issue encountered. Stopping the solver...\n");
  }

  if (solver_status_ == mip_status_t::TIME_LIMIT) {
    settings_.log.printf("Time limit reached. Stopping the solver...\n");
  }

  if (solver_status_ == mip_status_t::WORK_LIMIT) {
    settings_.log.printf("Work limit reached. Stopping the solver...\n");
  }

  if (solver_status_ == mip_status_t::NODE_LIMIT) {
    settings_.log.printf("Node limit reached. Stopping the solver...\n");
  }

  if (solver_status_ == mip_status_t::ITERATION_LIMIT) {
    settings_.log.debug("Simplex iteration limit reached. Stopping the solver...\n");
  }

  if (settings_.heuristic_preemption_callback != nullptr) {
    settings_.heuristic_preemption_callback();
  }

  f_t user_obj =
    compute_user_objective(original_lp_, upper_bound_.load(std::memory_order::relaxed));
  f_t user_bound       = compute_user_objective(original_lp_, lower_bound);
  f_t gap              = std::abs(user_obj - user_bound);
  f_t gap_rel          = user_relative_gap(user_obj, user_bound);
  bool is_maximization = original_lp_.obj_scale < 0.0;

  settings_.log.print_format(
    "Explored {} nodes ({} simplex iterations) in {:.2f}s.",
    exploration_stats_.nodes_explored.load(std::memory_order::relaxed),
    exploration_stats_.total_simplex_iters.load(std::memory_order::relaxed),
    toc(exploration_stats_.start_time));

  if (exploration_stats_.orbital_fixing_nodes.load(std::memory_order::relaxed) > 0 ||
      exploration_stats_.orbital_conflict_nodes.load(std::memory_order::relaxed) > 0) {
    settings_.log.print_format(
      "Orbital fixing applied at {} nodes, {} total variable fixings, "
      "{} nodes with conflicting orbits\n",
      exploration_stats_.orbital_fixing_nodes.load(std::memory_order::relaxed),
      exploration_stats_.orbital_fixings_applied.load(std::memory_order::relaxed),
      exploration_stats_.orbital_conflict_nodes.load(std::memory_order::relaxed));
  }
  if (exploration_stats_.lexical_reduction_nodes.load(std::memory_order::relaxed) > 0) {
    settings_.log.print_format(
      "Lexical reduction applied at {} nodes, {} total variable fixings, {} nodes pruned\n",
      exploration_stats_.lexical_reduction_nodes.load(std::memory_order::relaxed),
      exploration_stats_.lexical_reduction_fixings_applied.load(std::memory_order::relaxed),
      exploration_stats_.lexical_reduction_pruned_nodes.load(std::memory_order::relaxed));
  }
  if (integer_pivots_.load(std::memory_order::relaxed) > 0) {
    settings_.log.print_format("Number of integer pivots: {}\n",
                               integer_pivots_.load(std::memory_order::relaxed));
  }

  if (gap <= settings_.absolute_mip_gap_tol || gap_rel <= settings_.relative_mip_gap_tol) {
    solver_status_ = mip_status_t::OPTIMAL;
#ifdef CHECK_CUTS_AGAINST_SAVED_SOLUTION
    if (settings_.inside_submip == 0 && has_solver_space_incumbent()) {
      write_solution_for_cut_verification(original_lp_, incumbent_.x);
    }
#endif
    if (gap > 0 && gap <= settings_.absolute_mip_gap_tol) {
      settings_.log.printf("Optimal solution found within absolute MIP gap tolerance (%.1e)\n",
                           settings_.absolute_mip_gap_tol);
    } else if (gap > 0 && gap_rel <= settings_.relative_mip_gap_tol) {
      settings_.log.printf("Optimal solution found within relative MIP gap tolerance (%.1e)\n",
                           settings_.relative_mip_gap_tol);
    } else {
      settings_.log.printf("Optimal solution found.\n");
    }
  }

  if (solver_status_ == mip_status_t::UNSET) {
    if (exploration_stats_.nodes_explored > 0 && exploration_stats_.nodes_unexplored == 0 &&
        upper_bound_ == inf) {
      solver_status_ = mip_status_t::INFEASIBLE;
    }
  }

  if (has_solver_space_incumbent()) {
    uncrush_primal_solution(original_problem_, original_lp_, incumbent_.x, solution.x);
    solution.objective     = incumbent_.objective;
    solution.has_incumbent = true;
  }

  solution.lower_bound        = lower_bound;
  solution.nodes_explored     = exploration_stats_.nodes_explored;
  solution.simplex_iterations = exploration_stats_.total_simplex_iters;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::add_feasible_solution(const lp_problem_t<i_t, f_t>& lp,
                                                         f_t leaf_objective,
                                                         const std::vector<f_t>& leaf_solution,
                                                         i_t leaf_depth,
                                                         search_strategy_t thread_type)
{
  // The root diving uses a frozen problem for the cut pass that it was
  // launched from. Later cut passes may modify the problem, causing a dimension mismatch
  // when the root diving find a feasible solution.
  mutex_original_lp_.lock();
  std::vector<f_t> sol;
  if (leaf_solution.size() != original_lp_.num_cols) {
    std::vector<f_t> uncrushed_incumbent;
    uncrush_primal_solution(original_problem_, lp, leaf_solution, uncrushed_incumbent);
    crush_primal_solution(original_problem_, original_lp_, uncrushed_incumbent, new_slacks_, sol);
  }
  mutex_original_lp_.unlock();

  bool success = false;
  settings_.log.debug(
    "%c found a feasible solution with obj=%.10e.\n",
    feasible_solution_symbol(thread_type, settings_.mip_hyper_params.heuristic_show_type),
    compute_user_objective(lp, leaf_objective));

  mutex_upper_.lock();
  if (accept_new_incumbent(leaf_objective)) {
    incumbent_.set_incumbent_solution(leaf_objective, sol.empty() ? leaf_solution : sol);
    upper_bound_.fetch_min(leaf_objective, std::memory_order::relaxed);

    char symbol =
      feasible_solution_symbol(thread_type, settings_.mip_hyper_params.heuristic_show_type);
    report(lp, symbol, leaf_objective, get_lower_bound(), leaf_depth, 0);
    success = true;

    if (settings_.solution_callback != nullptr) {
      std::vector<f_t> original_x;
      uncrush_primal_solution(original_problem_, lp, incumbent_.x, original_x);
      settings_.solution_callback(original_x, leaf_objective);
    }
  }
  mutex_upper_.unlock();

  if (success) {
    f_t lower_bound = get_lower_bound();
    f_t user_lower  = compute_user_objective(original_lp_, lower_bound);
    f_t user_obj    = compute_user_objective(original_lp_, leaf_objective);
    f_t abs_gap     = compute_user_abs_gap(original_lp_, leaf_objective, lower_bound);
    f_t rel_gap     = user_relative_gap(user_obj, user_lower);

    if (rel_gap <= settings_.relative_mip_gap_tol || abs_gap <= settings_.absolute_mip_gap_tol) {
      solver_status_        = mip_status_t::OPTIMAL;
      node_concurrent_halt_ = true;
    }
  }
}

// Martin's criteria for the preferred rounding direction (see [1])
// [1] A. Martin, “Integer Programs with Block Structure,”
// Technische Universit¨at Berlin, Berlin, 1999. Accessed: Aug. 08, 2025.
// [Online]. Available: https://opus4.kobv.de/opus4-zib/frontdoor/index/index/docId/391
template <typename f_t>
branch_direction_t martin_criteria(f_t val, f_t root_val)
{
  const f_t down_val  = std::floor(root_val);
  const f_t up_val    = std::ceil(root_val);
  const f_t down_dist = val - down_val;
  const f_t up_dist   = up_val - val;
  constexpr f_t eps   = 1e-6;

  if (down_dist < up_dist + eps) {
    return branch_direction_t::DOWN;

  } else {
    return branch_direction_t::UP;
  }
}

template <typename i_t, typename f_t>
branch_variable_t<i_t> branch_and_bound_t<i_t, f_t>::variable_selection(
  mip_node_t<i_t, f_t>* node_ptr,
  const std::vector<i_t>& fractional,
  branch_and_bound_worker_t<i_t, f_t>* worker)
{
  logger_t log;
  log.log                      = false;
  i_t branch_var               = -1;
  branch_direction_t round_dir = branch_direction_t::NONE;
  std::vector<f_t>& solution   = worker->leaf_solution.x;

  switch (worker->search_strategy) {
    case search_strategy_t::BEST_FIRST:

      if (settings_.reliability_branching != 0) {
        branch_var = worker->pseudo_costs.reliable_variable_selection(node_ptr,
                                                                      fractional,
                                                                      worker,
                                                                      var_types_,
                                                                      exploration_stats_,
                                                                      upper_bound_,
                                                                      bfs_worker_pool_.num_idle(),
                                                                      new_slacks_,
                                                                      original_lp_);
      } else {
        branch_var = worker->pseudo_costs.variable_selection(fractional, solution);
      }

      round_dir = martin_criteria(solution[branch_var], worker->root_solution[branch_var]);

      return {branch_var, round_dir};

    case search_strategy_t::COEFFICIENT_DIVING:
      if (worker->var_up_locks.empty()) {
        calculate_variable_locks(
          worker->leaf_problem, worker->var_up_locks, worker->var_down_locks);
      }

      return coefficient_diving(worker->leaf_problem,
                                fractional,
                                solution,
                                worker->var_up_locks,
                                worker->var_down_locks,
                                log);

    case search_strategy_t::LINE_SEARCH_DIVING:
      return line_search_diving(fractional, solution, worker->root_solution, log);

    case search_strategy_t::PSEUDOCOST_DIVING:
      return pseudocost_diving(
        worker->pseudo_costs, fractional, solution, worker->root_solution, log);

    case search_strategy_t::GUIDED_DIVING:
      assert(!worker->current_incumbent.empty());
      return guided_diving(
        worker->pseudo_costs, fractional, solution, worker->current_incumbent, log);

    case search_strategy_t::FARKAS_DIVING:
      return farkas_diving(worker->leaf_problem, fractional, solution, settings_.zero_tol, log);

    case search_strategy_t::VECTOR_LENGTH_DIVING:
      return vector_length_diving(worker->leaf_problem, fractional, solution, log);

    case search_strategy_t::RINS:  // This is used for solving the DFS of the sub-MIP.
    case search_strategy_t::RENS:
    case search_strategy_t::MUTATION:
      branch_var = worker->pseudo_costs.variable_selection(fractional, solution);
      round_dir  = martin_criteria(solution[branch_var], worker->root_solution[branch_var]);
      return {branch_var, round_dir};
  }

  log.debug("Unknown variable selection method: %d\n", worker->search_strategy);
  return {-1, branch_direction_t::NONE};
}

// ============================================================================
// Policies for update_tree
// These allow sharing the tree update logic between the default and deterministic codepaths
// ============================================================================

// Compiler is able to devirtualize the policy objects in update_tree_impl.
// This is for self-documenting purposes
template <typename i_t, typename f_t>
struct tree_update_policy_t {
  virtual ~tree_update_policy_t()                                                  = default;
  virtual f_t upper_bound() const                                                  = 0;
  virtual void update_pseudo_costs(mip_node_t<i_t, f_t>* node, f_t obj)            = 0;
  virtual void handle_integer_solution(mip_node_t<i_t, f_t>* node,
                                       f_t obj,
                                       const std::vector<f_t>& x)                  = 0;
  virtual branch_variable_t<i_t> select_branch_variable(mip_node_t<i_t, f_t>* node,
                                                        const std::vector<i_t>& fractional,
                                                        const std::vector<f_t>& x) = 0;
  virtual void update_objective_estimate(mip_node_t<i_t, f_t>* node,
                                         const std::vector<i_t>& fractional,
                                         const std::vector<f_t>& x)                = 0;
  virtual void on_node_completed(mip_node_t<i_t, f_t>* node,
                                 node_status_t status,
                                 branch_direction_t dir)                           = 0;
  virtual void on_numerical_issue(mip_node_t<i_t, f_t>*)                           = 0;
  virtual void graphviz(search_tree_t<i_t, f_t>&, mip_node_t<i_t, f_t>*, const char*, f_t) = 0;
};

template <typename i_t, typename f_t>
struct nondeterministic_policy_t : tree_update_policy_t<i_t, f_t> {
  branch_and_bound_t<i_t, f_t>& bnb;
  branch_and_bound_worker_t<i_t, f_t>* worker;
  logger_t& log;

  nondeterministic_policy_t(branch_and_bound_t<i_t, f_t>& bnb,
                            branch_and_bound_worker_t<i_t, f_t>* worker,
                            logger_t& log)
    : bnb(bnb), worker(worker), log(log)
  {
  }

  f_t upper_bound() const override { return bnb.get_upper_bound(); }

  void update_pseudo_costs(mip_node_t<i_t, f_t>* node, f_t leaf_obj) override
  {
    worker->pseudo_costs.update_pseudo_costs(node, leaf_obj);
  }

  void handle_integer_solution(mip_node_t<i_t, f_t>* node,
                               f_t obj,
                               const std::vector<f_t>& x) override
  {
    bnb.add_feasible_solution(worker->leaf_problem, obj, x, node->depth, worker->search_strategy);
  }

  branch_variable_t<i_t> select_branch_variable(mip_node_t<i_t, f_t>* node,
                                                const std::vector<i_t>& fractional,
                                                const std::vector<f_t>&) override
  {
    return bnb.variable_selection(node, fractional, worker);
  }

  void update_objective_estimate(mip_node_t<i_t, f_t>* node,
                                 const std::vector<i_t>& fractional,
                                 const std::vector<f_t>& x) override
  {
    if (worker->search_strategy == search_strategy_t::BEST_FIRST) {
      node->objective_estimate =
        worker->pseudo_costs.obj_estimate(fractional, x, node->lower_bound);
    }
  }

  void on_numerical_issue(mip_node_t<i_t, f_t>* node) override
  {
    if (worker->search_strategy == search_strategy_t::BEST_FIRST) {
      bnb.lower_bound_numerical_.fetch_min(node->lower_bound, std::memory_order::relaxed);
      log.printf("LP returned numerical issue on node %d. Best bound set to %+10.6e.\n",
                 node->node_id,
                 compute_user_objective(
                   bnb.original_lp_, bnb.lower_bound_numerical_.load(std::memory_order::relaxed)));
    }
  }

  void graphviz(search_tree_t<i_t, f_t>& tree,
                mip_node_t<i_t, f_t>* node,
                const char* label,
                f_t value) override
  {
    tree.graphviz_node(log, node, label, value);
  }

  void on_node_completed(mip_node_t<i_t, f_t>*, node_status_t, branch_direction_t) override
  { /* no-op */ }
};

template <typename i_t, typename f_t, typename WorkerT>
struct deterministic_policy_base_t : tree_update_policy_t<i_t, f_t> {
  branch_and_bound_t<i_t, f_t>& bnb;
  WorkerT& worker;

  deterministic_policy_base_t(branch_and_bound_t<i_t, f_t>& bnb, WorkerT& worker)
    : bnb(bnb), worker(worker)
  {
  }

  f_t upper_bound() const override { return worker.local_upper_bound; }

  void update_pseudo_costs(mip_node_t<i_t, f_t>* node, f_t leaf_obj) override
  {
    if (node->branch_var < 0) return;
    f_t change = std::max(leaf_obj - node->lower_bound, f_t(0));
    f_t frac   = node->branch_dir == branch_direction_t::DOWN
                   ? node->fractional_val - std::floor(node->fractional_val)
                   : std::ceil(node->fractional_val) - node->fractional_val;
    if (frac > 1e-10) {
      worker.pc_snapshot.queue_update(
        node->branch_var, node->branch_dir, change / frac, worker.clock, worker.worker_id);
    }
  }

  void on_numerical_issue(mip_node_t<i_t, f_t>*) override { /* no-op */ }
  void graphviz(search_tree_t<i_t, f_t>&, mip_node_t<i_t, f_t>*, const char*, f_t) override
  { /* no-op */ }
};

template <typename i_t, typename f_t>
struct deterministic_bfs_policy_t
  : deterministic_policy_base_t<i_t, f_t, deterministic_bfs_worker_t<i_t, f_t>> {
  using base = deterministic_policy_base_t<i_t, f_t, deterministic_bfs_worker_t<i_t, f_t>>;
  using base::base;

  void handle_integer_solution(mip_node_t<i_t, f_t>* node,
                               f_t obj,
                               const std::vector<f_t>& x) override
  {
    if (obj < this->worker.local_upper_bound) {
      this->worker.local_upper_bound = obj;
      this->worker.integer_solutions.push_back(
        {obj, x, node->depth, this->worker.worker_id, this->worker.next_solution_seq++});
    }
  }

  branch_variable_t<i_t> select_branch_variable(mip_node_t<i_t, f_t>*,
                                                const std::vector<i_t>& fractional,
                                                const std::vector<f_t>& x) override
  {
    i_t var  = this->worker.pc_snapshot.variable_selection(fractional, x);
    auto dir = martin_criteria(x[var], this->worker.root_solution[var]);
    return {var, dir};
  }

  void update_objective_estimate(mip_node_t<i_t, f_t>* node,
                                 const std::vector<i_t>& fractional,
                                 const std::vector<f_t>& x) override
  {
    logger_t log;
    log.log = false;
    node->objective_estimate =
      this->worker.pc_snapshot.obj_estimate(fractional, x, node->lower_bound);
  }

  void on_node_completed(mip_node_t<i_t, f_t>* node,
                         node_status_t status,
                         branch_direction_t dir) override
  {
    switch (status) {
      case node_status_t::INFEASIBLE: this->worker.record_infeasible(node); break;
      case node_status_t::FATHOMED: this->worker.record_fathomed(node, node->lower_bound); break;
      case node_status_t::INTEGER_FEASIBLE:
        this->worker.record_integer_solution(node, node->lower_bound);
        break;
      case node_status_t::HAS_CHILDREN:
        this->worker.record_branched(node,
                                     node->get_down_child()->node_id,
                                     node->get_up_child()->node_id,
                                     node->branch_var,
                                     node->fractional_val);
        this->bnb.exploration_stats_.nodes_unexplored += 2;
        this->worker.enqueue_children_for_plunge(node->get_down_child(), node->get_up_child(), dir);
        break;
      case node_status_t::NUMERICAL: this->worker.record_numerical(node); break;
      default: break;
    }
    if (status != node_status_t::HAS_CHILDREN) { this->worker.recompute_basis = true; }
  }

  void on_numerical_issue(mip_node_t<i_t, f_t>* node) override
  {
    this->worker.local_lower_bound_ceiling =
      std::min<f_t>(node->lower_bound, this->worker.local_lower_bound_ceiling);
  }
};

template <typename i_t, typename f_t>
struct deterministic_diving_policy_t
  : deterministic_policy_base_t<i_t, f_t, deterministic_diving_worker_t<i_t, f_t>> {
  using base = deterministic_policy_base_t<i_t, f_t, deterministic_diving_worker_t<i_t, f_t>>;

  circular_deque_t<mip_node_t<i_t, f_t>*>& stack;
  i_t max_backtrack_depth;

  deterministic_diving_policy_t(branch_and_bound_t<i_t, f_t>& bnb,
                                deterministic_diving_worker_t<i_t, f_t>& worker,
                                circular_deque_t<mip_node_t<i_t, f_t>*>& stack,
                                i_t max_backtrack_depth)
    : base(bnb, worker), stack(stack), max_backtrack_depth(max_backtrack_depth)
  {
  }

  void handle_integer_solution(mip_node_t<i_t, f_t>* node,
                               f_t obj,
                               const std::vector<f_t>& x) override
  {
    if (obj < this->worker.local_upper_bound) {
      this->worker.local_upper_bound = obj;
      this->worker.queue_integer_solution(obj, x, node->depth);
    }
  }

  branch_variable_t<i_t> select_branch_variable(mip_node_t<i_t, f_t>*,
                                                const std::vector<i_t>& fractional,
                                                const std::vector<f_t>& x) override
  {
    logger_t log;
    log.log = false;

    switch (this->worker.diving_type) {
      case search_strategy_t::PSEUDOCOST_DIVING:
        return pseudocost_diving(
          this->worker.pc_snapshot, fractional, x, this->worker.root_solution, log);

      case search_strategy_t::LINE_SEARCH_DIVING:
        return line_search_diving<i_t, f_t>(fractional, x, this->worker.root_solution, log);

      case search_strategy_t::GUIDED_DIVING:
        if (this->worker.incumbent_snapshot.empty()) {
          return pseudocost_diving(
            this->worker.pc_snapshot, fractional, x, this->worker.root_solution, log);
        } else {
          return guided_diving(
            this->worker.pc_snapshot, fractional, x, this->worker.incumbent_snapshot, log);
        }

      case search_strategy_t::COEFFICIENT_DIVING: {
        if (this->worker.var_up_locks.empty()) {
          calculate_variable_locks(
            this->worker.leaf_problem, this->worker.var_up_locks, this->worker.var_down_locks);
        }

        return coefficient_diving<i_t, f_t>(this->worker.leaf_problem,
                                            fractional,
                                            x,
                                            this->worker.var_up_locks,
                                            this->worker.var_down_locks,
                                            log);
      }

      case search_strategy_t::VECTOR_LENGTH_DIVING:
        return vector_length_diving(this->worker.leaf_problem, fractional, x, log);

      case search_strategy_t::FARKAS_DIVING:
        return farkas_diving(
          this->worker.leaf_problem, fractional, x, this->bnb.settings_.zero_tol, log);

      default: CUOPT_LOG_ERROR("Invalid diving method!"); return {-1, branch_direction_t::NONE};
    }
  }

  void update_objective_estimate(mip_node_t<i_t, f_t>* node,
                                 const std::vector<i_t>& fractional,
                                 const std::vector<f_t>& x) override
  { /* no-op */
  }

  void on_node_completed(mip_node_t<i_t, f_t>* node,
                         node_status_t status,
                         branch_direction_t dir) override
  {
    if (status == node_status_t::HAS_CHILDREN) {
      if (dir == branch_direction_t::UP) {
        stack.push_front(node->get_down_child());
        stack.push_front(node->get_up_child());
      } else {
        stack.push_front(node->get_up_child());
        stack.push_front(node->get_down_child());
      }
      if (stack.size() > 1 && stack.front()->depth - stack.back()->depth > max_backtrack_depth) {
        stack.pop_back();
      }
      this->worker.recompute_basis = false;
    } else {
      this->worker.recompute_basis = true;
    }
  }
};

template <typename i_t, typename f_t>
template <typename WorkerT, typename Policy>
std::pair<node_status_t, branch_direction_t> branch_and_bound_t<i_t, f_t>::update_tree_impl(
  mip_node_t<i_t, f_t>* node_ptr,
  search_tree_t<i_t, f_t>& search_tree,
  WorkerT* worker,
  dual_status_t lp_status,
  Policy& policy)
{
  const f_t abs_fathom_tol               = settings_.absolute_mip_gap_tol / 10;
  lp_problem_t<i_t, f_t>& leaf_problem   = worker->leaf_problem;
  lp_solution_t<i_t, f_t>& leaf_solution = worker->leaf_solution;
  const f_t upper_bound                  = policy.upper_bound();
  node_status_t status                   = node_status_t::PENDING;
  branch_direction_t round_dir           = branch_direction_t::NONE;

  worker->recompute_basis = true;

  if (lp_status == dual_status_t::DUAL_UNBOUNDED) {
    node_ptr->lower_bound = upper_bound;
    policy.graphviz(search_tree, node_ptr, "infeasible", upper_bound);
    status = node_status_t::INFEASIBLE;

  } else if (lp_status == dual_status_t::CUTOFF) {
    node_ptr->lower_bound = upper_bound;
    policy.graphviz(search_tree, node_ptr, "cut off", upper_bound);
    status = node_status_t::FATHOMED;

  } else if (lp_status == dual_status_t::OPTIMAL) {
    std::vector<i_t> leaf_fractional;
    i_t num_frac =
      fractional_variables(settings_, leaf_solution.x, worker->var_types, leaf_fractional);

#ifdef DEBUG_FRACTIONAL_FIXED
    for (i_t j : leaf_fractional) {
      if (leaf_problem.lower[j] == leaf_problem.upper[j]) {
        printf(
          "Node %d: Fixed variable %d has a fractional value %e. Lower %e upper %e. Variable "
          "status %d\n",
          node_ptr->node_id,
          j,
          leaf_solution.x[j],
          leaf_problem.lower[j],
          leaf_problem.upper[j],
          node_ptr->vstatus[j]);
      }
    }
#endif

    f_t leaf_obj = compute_objective(leaf_problem, leaf_solution.x);

    policy.graphviz(search_tree, node_ptr, "lower bound", leaf_obj);
    policy.update_pseudo_costs(node_ptr, leaf_obj);
    node_ptr->lower_bound = leaf_obj;
    snap_to_lattice(leaf_problem, node_ptr, leaf_obj);

    if (num_frac == 0) {
      policy.handle_integer_solution(node_ptr, leaf_obj, leaf_solution.x);
      policy.graphviz(search_tree, node_ptr, "integer feasible", leaf_obj);
      status = node_status_t::INTEGER_FEASIBLE;

    } else if (node_ptr->lower_bound <= upper_bound + abs_fathom_tol) {
      auto [branch_var, dir] =
        policy.select_branch_variable(node_ptr, leaf_fractional, leaf_solution.x);
      round_dir = dir;

      assert(worker->leaf_vstatus.size() == leaf_problem.num_cols);
      assert(branch_var >= 0);
      assert(dir != branch_direction_t::NONE);

      policy.update_objective_estimate(node_ptr, leaf_fractional, leaf_solution.x);
      worker->recompute_basis = false;

      logger_t log;
      log.log = false;
      search_tree.branch(node_ptr,
                         branch_var,
                         leaf_solution.x[branch_var],
                         num_frac,
                         worker->leaf_vstatus,
                         leaf_problem,
                         log);
      node_ptr->set_status(node_status_t::HAS_CHILDREN);
      status = node_status_t::HAS_CHILDREN;

    } else {
      policy.graphviz(search_tree, node_ptr, "fathomed", node_ptr->lower_bound);
      status = node_status_t::FATHOMED;
    }
  } else if (lp_status == dual_status_t::TIME_LIMIT) {
    policy.graphviz(search_tree, node_ptr, "timeout", 0.0);
    status = node_status_t::PENDING;
  } else if (lp_status == dual_status_t::WORK_LIMIT) {
    policy.graphviz(search_tree, node_ptr, "work limit", 0.0);
    status = node_status_t::PENDING;
  } else {
    policy.on_numerical_issue(node_ptr);
    policy.graphviz(search_tree, node_ptr, "numerical", 0.0);
    status = node_status_t::NUMERICAL;
  }

  policy.on_node_completed(node_ptr, status, round_dir);

  // `set_status` may free `node_ptr` for an inactive status, so it must be the last access.
  if (inactive_status(status)) { node_ptr->set_status(status); }
  return {status, round_dir};
}

template <typename i_t, typename f_t>
std::pair<node_status_t, branch_direction_t> branch_and_bound_t<i_t, f_t>::update_tree(
  mip_node_t<i_t, f_t>* node_ptr,
  search_tree_t<i_t, f_t>& search_tree,
  branch_and_bound_worker_t<i_t, f_t>* worker,
  dual_status_t lp_status,
  logger_t& log)
{
  nondeterministic_policy_t<i_t, f_t> policy{*this, worker, log};
  return update_tree_impl(node_ptr, search_tree, worker, lp_status, policy);
}

template <typename i_t, typename f_t>
bool branch_and_bound_t<i_t, f_t>::apply_symmetry_reductions(
  mip_node_t<i_t, f_t>* node_ptr,
  branch_and_bound_worker_t<i_t, f_t>* worker,
  branch_and_bound_stats_t<i_t, f_t>& stats)
{
  i_t start_stack_index = worker->domain_propagation.size();

  // Perform orbital fixing
  auto* orbital_fixing = worker->orbital_fixing.get();
  if (orbital_fixing != nullptr && !orbital_fixing->disabled()) {
    i_t prev_fix  = node_ptr->orbital_fix_zero.size() + node_ptr->orbital_fix_one.size();
    i_t conflicts = orbital_fixing->orbital_fixing(symmetry_,
                                                   settings_,
                                                   node_ptr,
                                                   worker->leaf_problem,
                                                   original_lp_.lower,
                                                   original_lp_.upper,
                                                   worker->domain_propagation);
    i_t new_fix   = node_ptr->orbital_fix_zero.size() + node_ptr->orbital_fix_one.size();
    if (new_fix > prev_fix) {
      ++stats.orbital_fixing_nodes;
      stats.orbital_fixings_applied += (new_fix - prev_fix);
    }
    if (conflicts > 0) { ++stats.orbital_conflict_nodes; }
  } else if (orbital_fixing != nullptr) {
    orbital_fixing->propagate_cumulative_fixings(node_ptr);
  }

  if (settings_.symmetry == 2 && worker->lexical_reduction != nullptr) {
    i_t lexical_reductions_info = worker->lexical_reduction->lexical_reduce(
      symmetry_, node_ptr, worker->leaf_problem, worker->domain_propagation);
    if (lexical_reductions_info > 0) {
      stats.lexical_reduction_nodes++;
      stats.lexical_reduction_fixings_applied += lexical_reductions_info;
    }
    if (lexical_reductions_info == -1) {
      stats.lexical_reduction_pruned_nodes++;
      return false;
    }
  }

  return worker->domain_propagation.propagate_from_stack(
    worker->Arow, worker->var_types, settings_, worker->leaf_problem, start_stack_index);
}

template <typename i_t, typename f_t>
dual_status_t branch_and_bound_t<i_t, f_t>::solve_node_lp(
  mip_node_t<i_t, f_t>* node_ptr,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  branch_and_bound_worker_t<i_t, f_t>* worker,
  branch_and_bound_stats_t<i_t, f_t>& stats,
  logger_t& log,
  int64_t iter_limit)
{
  raft::common::nvtx::range scope("BB::solve_node");
#ifdef DEBUG_BRANCHING
  i_t num_integer_variables = 0;
  for (i_t j = 0; j < original_lp_.num_cols; j++) {
    if (var_types_[j] == variable_type_t::INTEGER) { num_integer_variables++; }
  }
  if (node_ptr->depth > num_integer_variables) {
    std::vector<i_t> branched_variables(original_lp_.num_cols, 0);
    std::vector<f_t> branched_lower(original_lp_.num_cols, std::numeric_limits<f_t>::quiet_NaN());
    std::vector<f_t> branched_upper(original_lp_.num_cols, std::numeric_limits<f_t>::quiet_NaN());
    mip_node_t<i_t, f_t>* parent = node_ptr->parent;
    while (parent != nullptr) {
      if (original_lp_.lower[parent->branch_var] != 0.0 ||
          original_lp_.upper[parent->branch_var] != 1.0) {
        break;
      }
      if (branched_variables[parent->branch_var] == 1) {
        printf(
          "Variable %d already branched. Previous lower %e upper %e. Current lower %e upper %e.\n",
          parent->branch_var,
          branched_lower[parent->branch_var],
          branched_upper[parent->branch_var],
          parent->branch_var_lower,
          parent->branch_var_upper);
      }
      branched_variables[parent->branch_var] = 1;
      branched_lower[parent->branch_var]     = parent->branch_var_lower;
      branched_upper[parent->branch_var]     = parent->branch_var_upper;
      parent                                 = parent->parent;
    }
    if (parent == nullptr) {
      printf("Depth %d > num_integer_variables %d\n", node_ptr->depth, num_integer_variables);
    }
  }
#endif

  simplex_solver_settings_t lp_settings = settings;
  if (lp_settings.concurrent_halt == nullptr) {
    lp_settings.concurrent_halt = &node_concurrent_halt_;
  }
  lp_settings.set_log(false);
  lp_settings.cut_off =
    compute_node_cutoff(worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed));
  lp_settings.inside_mip = 2;
  lp_settings.time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
  if (lp_settings.time_limit <= 0.0) { return dual_status_t::TIME_LIMIT; }
  lp_settings.scale_columns   = false;
  lp_settings.iteration_limit = std::min<int64_t>(iter_limit, std::numeric_limits<i_t>::max());

#ifdef LOG_NODE_SIMPLEX
  lp_settings.set_log(true);
  std::stringstream ss;
  ss << "simplex-" << std::this_thread::get_id() << ".log";
  std::string logname;
  ss >> logname;
  lp_settings.log.set_log_file(logname, "a");
  lp_settings.log.log_to_console = false;
  lp_settings.log.printf(
    "%scurrent node: id = %d, depth = %d, branch var = %d, branch dir = %s, fractional val = "
    "%f, variable lower bound = %f, variable upper bound = %f, branch vstatus = %d\n\n",
    settings_.log.log_prefix.c_str(),
    node_ptr->node_id,
    node_ptr->depth,
    node_ptr->branch_var,
    node_ptr->branch_dir == branch_direction_t::DOWN ? "DOWN" : "UP",
    node_ptr->fractional_val,
    node_ptr->branch_var_lower,
    node_ptr->branch_var_upper,
    node_ptr->vstatus[node_ptr->branch_var]);
#endif

  bool feasible           = worker->update_variable_bounds(node_ptr, lp_settings);
  dual_status_t lp_status = dual_status_t::DUAL_UNBOUNDED;
  worker->leaf_edge_norms = worker->root_edge_norm;
  if (worker->recompute_basis && worker->orbital_fixing &&
      worker->search_strategy == search_strategy_t::BEST_FIRST) {
    worker->orbital_fixing->reset(symmetry_, node_ptr);
  }

  if (feasible) {
    feasible = apply_symmetry_reductions(node_ptr, worker, stats);

    if (feasible) {
      lp_settings.time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
      if (lp_settings.time_limit <= 0.0) { return dual_status_t::TIME_LIMIT; }

      if (worker->search_strategy == search_strategy_t::BEST_FIRST) {
        if (!worker->domain_propagation.propagate_objective(worker->Arow,
                                                            worker->var_types,
                                                            settings_,
                                                            worker->leaf_problem,
                                                            lp_settings.cut_off)) {
          return dual_status_t::CUTOFF;
        }
      }

      i_t node_iter          = 0;
      f_t lp_start_time      = tic();
      f_t node_work_estimate = 0.0;

      lp_status = dual_phase2_with_advanced_basis(2,
                                                  0,
                                                  worker->recompute_basis,
                                                  lp_start_time,
                                                  worker->leaf_problem,
                                                  lp_settings,
                                                  worker->leaf_vstatus,
                                                  worker->basis_factors,
                                                  worker->basic_list,
                                                  worker->nonbasic_list,
                                                  worker->leaf_solution,
                                                  node_iter,
                                                  worker->leaf_edge_norms,
                                                  node_work_estimate);

      if (lp_status == dual_status_t::NUMERICAL) {
        log.debug_format("Numerical issue node {}. Resolving from scratch.\n", node_ptr->node_id);
        lp_status_t second_status =
          solve_linear_program_with_advanced_basis(worker->leaf_problem,
                                                   lp_start_time,
                                                   lp_settings,
                                                   worker->leaf_solution,
                                                   worker->basis_factors,
                                                   worker->basic_list,
                                                   worker->nonbasic_list,
                                                   worker->leaf_vstatus,
                                                   worker->leaf_edge_norms,
                                                   node_work_estimate);

        lp_status = convert_lp_status_to_dual_status(second_status);
      }

      stats.total_lp_solve_time += toc(lp_start_time);
      stats.total_simplex_iters += node_iter;

      if (lp_status == dual_status_t::OPTIMAL) {
        if (settings_.dual_degenerate_pivots == 2 ||
            (settings_.dual_degenerate_pivots == 1 &&
             worker->search_strategy != search_strategy_t::BEST_FIRST)) {
          std::vector<i_t> fractional;
          i_t num_fractional =
            fractional_variables(settings_, worker->leaf_solution.x, worker->var_types, fractional);
          f_t integer_pivot_work = 0.0;  // Diagnostic only; do not charge node LP work.
          i_t num_integer_increased =
            pivot_out_integer_variables(worker->leaf_problem,
                                        lp_settings,
                                        worker->new_slacks,
                                        worker->var_types,
                                        lp_start_time,
                                        root_relax_work_estimate_,
                                        std::numeric_limits<f_t>::infinity(),
                                        worker->basic_list,
                                        worker->nonbasic_list,
                                        worker->leaf_vstatus,
                                        worker->leaf_solution,
                                        worker->basis_factors,
                                        num_fractional,
                                        fractional,
                                        integer_pivot_work);
          if (num_integer_increased > 0) {
            integer_pivots_.fetch_add(num_integer_increased, std::memory_order::relaxed);
          }
        }
      }
    }
  }

#ifdef LOG_NODE_SIMPLEX
  lp_settings.log.printf("\nLP status: %d\n\n", lp_status);
#endif

  return lp_status;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::plunge_with(bfs_worker_t<i_t, f_t>* worker,
                                               mip_node_t<i_t, f_t>* start_node)
{
  assert(worker != nullptr && worker->is_active.load(std::memory_order::relaxed));
  assert(start_node != nullptr);

  worker->recompute_basis = true;
  worker->ensure_orbital_fixing();

  // The branching of the start node itself is applied when its LP is solved.
  if (start_node->parent != nullptr) {
    worker->domain_propagation.rebuild_variable_bounds(start_node->parent->get_path_to_root());
  } else {
    worker->domain_propagation.clear();
  }

  bool is_start_feasible = worker->rebuild_bounds_from_stack(original_lp_, settings_);
  if (!is_start_feasible) {
    start_node->lower_bound = inf;
    search_tree_.graphviz_node(settings_.log, start_node, "infeasible", inf);
    start_node->set_status(node_status_t::INFEASIBLE);
    ++exploration_stats_.nodes_explored;
    --exploration_stats_.nodes_unexplored;
    return;
  }

  // Stack holds at most 2 entries: the preferred child + its sibling.
  // The sibling is evicted to the queue before a new pair of children is added.
  circular_deque_t<mip_node_t<i_t, f_t>*> stack(2);
  stack.push_front(start_node);

  f_t lower_bound = get_lower_bound();
  f_t upper_bound = upper_bound_;
  f_t user_obj    = compute_user_objective(worker->leaf_problem, upper_bound);
  f_t user_lower  = compute_user_objective(worker->leaf_problem, lower_bound);
  f_t rel_gap     = user_relative_gap(user_obj, user_lower);
  f_t abs_gap     = compute_user_abs_gap(worker->leaf_problem, upper_bound, lower_bound);

  bool can_launch_new_submip = true;

  while (stack.size() > 0 && (solver_status_ == mip_status_t::UNSET && is_running_) &&
         rel_gap > settings_.relative_mip_gap_tol && abs_gap > settings_.absolute_mip_gap_tol) {
    if (worker->worker_id == 0) { repair_heuristic_solutions(); }

    if (worker->active_diving_workers < worker->max_diving_workers &&
        worker->node_queue.diving_queue_size() > 0) {
      launch_diving_worker(worker);
    }

    if (bfs_worker_pool_.num_idle() > 0 && worker->node_queue.best_first_queue_size() > 0) {
      launch_bfs_worker(worker);
    }

    assert(stack.size() <= 2);
    mip_node_t<i_t, f_t>* node_ptr = stack.front();
    stack.pop_front();
    ++exploration_stats_.nodes_being_solved;

    // This is based on three assumptions:
    // - The stack only contains sibling nodes, i.e., the current node and it sibling (if
    // applicable)
    // - The current node and its siblings uses the lower bound of the parent before solving the LP
    // relaxation
    // - The lower bound of the parent is lower or equal to its children
    worker->lower_bound = node_ptr->lower_bound;

    if (node_ptr->lower_bound > upper_bound_.load(std::memory_order::relaxed)) {
      search_tree_.graphviz_node(settings_.log, node_ptr, "cutoff", node_ptr->lower_bound);
      node_ptr->set_status(node_status_t::FATHOMED);
      worker->recompute_basis = true;
      --exploration_stats_.nodes_unexplored;
      --exploration_stats_.nodes_being_solved;
      continue;
    }

    f_t now = toc(exploration_stats_.start_time);

    f_t time_since_last_log =
      exploration_stats_.last_log == 0 ? 1.0 : toc(exploration_stats_.last_log);
    i_t nodes_since_last_log = exploration_stats_.nodes_since_last_log;

    if (((nodes_since_last_log >= 1000 || abs_gap < 10 * settings_.absolute_mip_gap_tol) &&
         time_since_last_log >= 1) ||
        (time_since_last_log > 30) || now > settings_.time_limit) {
      if (exploration_stats_.report_solver_progress.exchange(false, std::memory_order::relaxed)) {
        report(worker->leaf_problem,
               ' ',
               upper_bound_,
               lower_bound,
               node_ptr->depth,
               node_ptr->integer_infeasible);
        exploration_stats_.last_log               = tic();
        exploration_stats_.nodes_since_last_log   = 0;
        exploration_stats_.report_solver_progress = true;
      }
    }

    if (settings_.received_halt_signal()) {
      solver_status_        = mip_status_t::HALT;
      node_concurrent_halt_ = true;
      stack.push_front(node_ptr);
      --exploration_stats_.nodes_being_solved;
      break;
    }

    if (now > settings_.time_limit) {
      solver_status_ = mip_status_t::TIME_LIMIT;
      stack.push_front(node_ptr);
      --exploration_stats_.nodes_being_solved;
      break;
    }

    if (exploration_stats_.nodes_explored + exploration_stats_.nodes_being_solved >
        settings_.node_limit) {
      solver_status_ = mip_status_t::NODE_LIMIT;
      stack.push_front(node_ptr);
      --exploration_stats_.nodes_being_solved;
      break;
    }

    if (exploration_stats_.total_simplex_iters >
        settings_.mip_hyper_params.bnb_simplex_iteration_limit) {
      solver_status_ = mip_status_t::ITERATION_LIMIT;
      stack.push_front(node_ptr);
      --exploration_stats_.nodes_being_solved;
      break;
    }

    decompress_vstatus(
      node_ptr->packed_vstatus, worker->leaf_problem.num_cols, worker->leaf_vstatus);
    assert(worker->leaf_vstatus.size() == worker->leaf_problem.num_cols);

    simplex_solver_settings_t lp_settings = settings_;
    lp_settings.concurrent_halt           = &node_concurrent_halt_;
    dual_status_t lp_status =
      solve_node_lp(node_ptr, lp_settings, worker, exploration_stats_, settings_.log);
    ++exploration_stats_.nodes_since_last_log;
    ++exploration_stats_.nodes_explored;
    --exploration_stats_.nodes_unexplored;
    --exploration_stats_.nodes_being_solved;

    if (lp_status == dual_status_t::TIME_LIMIT) {
      solver_status_ = mip_status_t::TIME_LIMIT;
      stack.push_front(node_ptr);
      break;
    }

    if (lp_status == dual_status_t::CONCURRENT_LIMIT) {
      stack.push_front(node_ptr);
      break;
    }

    if (lp_status == dual_status_t::ITERATION_LIMIT) {
      stack.push_front(node_ptr);
      break;
    }

    auto [node_status, round_dir] =
      update_tree(node_ptr, search_tree_, worker, lp_status, settings_.log);

    worker->recompute_basis = node_status != node_status_t::HAS_CHILDREN;

    if (node_status == node_status_t::HAS_CHILDREN) {
      if (can_launch_new_submip) {
        can_launch_new_submip = !launch_submip_worker(worker->leaf_solution.x);
      }

      // The stack should only contain the children of the current parent.
      // If the stack size is greater than 0,
      // we pop the current node from the stack and place it in the global heap,
      // since we are about to add the two children to the stack
      if (stack.size() > 0) {
        mip_node_t<i_t, f_t>* node = stack.back();
        stack.pop_back();
        worker->node_queue.push_atomic(node);
      }

      exploration_stats_.nodes_unexplored += 2;

      if (round_dir == branch_direction_t::UP) {
        if (worker->node_queue.best_first_queue_size() < min_node_queue_size_) {
          worker->node_queue.push_atomic(node_ptr->get_down_child());
        } else {
          stack.push_front(node_ptr->get_down_child());
        }

        stack.push_front(node_ptr->get_up_child());
      } else {
        if (worker->node_queue.best_first_queue_size() < min_node_queue_size_) {
          worker->node_queue.push_atomic(node_ptr->get_up_child());
        } else {
          stack.push_front(node_ptr->get_up_child());
        }

        stack.push_front(node_ptr->get_down_child());
      }
    } else {
      worker->backtrack_bound_changes();
    }

    lower_bound = get_lower_bound();
    upper_bound = upper_bound_;
    user_obj    = compute_user_objective(worker->leaf_problem, upper_bound);
    user_lower  = compute_user_objective(worker->leaf_problem, lower_bound);
    rel_gap     = user_relative_gap(user_obj, user_lower);
    abs_gap     = compute_user_abs_gap(worker->leaf_problem, upper_bound, lower_bound);
  }

  if (solver_status_ == mip_status_t::TIME_LIMIT || solver_status_ == mip_status_t::OPTIMAL) {
    node_concurrent_halt_ = 1;
  }

  // If the solver exits early without consuming the local stack, or converged according to
  // the gap rules while nodes are still pending, put those nodes back into the global queue
  // before returning.
  while (!stack.empty()) {
    auto node = stack.front();
    stack.pop_front();
    worker->node_queue.push_atomic(node);
  }

  // The worker is no longer exploring the tree. Set its lower bound to infinity to avoid
  // interfering with the global lower bound calculation.
  worker->lower_bound = std::numeric_limits<f_t>::infinity();
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::launch_bfs_worker(bfs_worker_t<i_t, f_t>* worker)
{
  // The status may change after the caller checks its search-loop condition.
  if (solver_status_ != mip_status_t::UNSET) { return; }

  bfs_worker_t<i_t, f_t>* idle_worker = bfs_worker_pool_.pop_idle_worker();
  if (!idle_worker) return;

  assert(idle_worker->is_active.load(std::memory_order::relaxed) == false);
  assert(idle_worker->node_queue.best_first_queue_size() == 0);

  // Pre-emptively set the lower bound of the idle worker for the top of the heap
  // so it is visible to all workers.
  idle_worker->lower_bound = worker->node_queue.get_lower_bound();
  idle_worker->set_active();

  bool success = idle_worker->node_queue.steal_from(worker->node_queue, 1);

  // Update to the actual lower bound of the stolen node (another worker may attempt to
  // steal the same node at the same time)
  idle_worker->lower_bound = idle_worker->node_queue.get_lower_bound();

  // If the idle worker is set to active (i.e., its node queue has a valid node),
  // launch a openmp task to run the best-first search for that worker
  if (success) {
#pragma omp task affinity(*idle_worker) priority(CUOPT_CRITICAL_TASK_PRIORITY) default(none) \
  firstprivate(idle_worker)
    best_first_search_with(idle_worker);
  } else {
    // The idle worker was not successfully initialized. This should occur
    // rarely or even none at all. Keep here for safety.
    bfs_worker_pool_.return_worker_to_pool(idle_worker);
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::work_stealing(bfs_worker_t<i_t, f_t>* worker)
{
  if (bfs_worker_pool_.size() < 2) { return; }
  i_t nodes_to_steal = settings_.mip_hyper_params.bnb_nodes_per_steal;
  i_t max_attempts   = settings_.mip_hyper_params.bnb_max_steal_attempts;
  for (i_t i = 0; i < max_attempts; ++i) {
    i_t victim_id                  = worker->rng.uniform(0, bfs_worker_pool_.size());
    bfs_worker_t<i_t, f_t>* victim = bfs_worker_pool_[victim_id];
    if (worker->steal_from(victim, nodes_to_steal)) { break; }
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::best_first_search_with(bfs_worker_t<i_t, f_t>* worker)
{
  f_t lower_bound = get_lower_bound();
  f_t user_obj =
    compute_user_objective(worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed));
  f_t user_lower = compute_user_objective(worker->leaf_problem, lower_bound);
  f_t abs_gap    = compute_user_abs_gap(
    worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed), lower_bound);
  f_t rel_gap                        = user_relative_gap(user_obj, user_lower);
  f_t steal_chance                   = settings_.mip_hyper_params.bnb_steal_chance;
  node_queue_t<i_t, f_t>& node_queue = worker->node_queue;

  mip_hyper_params_t<i_t, f_t> diving_settings = settings_.mip_hyper_params;
  if (diving_settings.diving_guided != 0 && !has_solver_space_incumbent()) {
    diving_settings.diving_guided = 0;
  }

  if (diving_settings.diving_farkas != 0) {
    f_t obj_dyn;
    if (std::abs(worker->leaf_problem.min_abs_obj_coeff) < settings_.zero_tol) {
      obj_dyn = std::abs(worker->leaf_problem.max_abs_obj_coeff) < settings_.zero_tol
                  ? 0
                  : std::numeric_limits<f_t>::infinity();
    } else {
      obj_dyn =
        std::log10(worker->leaf_problem.max_abs_obj_coeff / worker->leaf_problem.min_abs_obj_coeff);
    }
    if (obj_dyn < diving_settings.diving_farkas_obj_dynamism_tol) {
      diving_settings.diving_farkas = 0;
    }
  }

  worker->calculate_max_diving_workers(bfs_worker_pool_.size(), diving_worker_pool_.size());
  worker->update_diving_heuristic_list(diving_settings);

  while (solver_status_ == mip_status_t::UNSET && abs_gap > settings_.absolute_mip_gap_tol &&
         rel_gap > settings_.relative_mip_gap_tol && node_queue.best_first_queue_size() > 0) {
    if (submip_halt_callback_) {
      // Stops the solver if the callback returns "true". This happens when the lower bound
      // in the sub-MIP solve is greater than the upper bound of the main solve (this can
      // happen if one of the worker in the main solve found a better incumbent during the
      // sub-MIP solve). The sub-MIP solve also stops if the status in the main solver changed
      // (i.e., the gap in the main solve is sufficiently small, it reaches time/node/work limit,
      // etc.)
      bool stop = submip_halt_callback_(user_obj, user_lower);
      if (stop) {
        node_concurrent_halt_ = 1;
        solver_status_        = mip_status_t::HALT;
        settings_.log.debug_format(
          "Received halt signal. Current best obj={:.6e} and best bound={:.6e}\n",
          user_obj,
          user_lower);
        break;
      }
    }

    if (settings_.received_halt_signal()) {
      solver_status_        = mip_status_t::HALT;
      node_concurrent_halt_ = true;
      break;
    }

    // If the guided diving was disabled previously due to the lack of an incumbent solution,
    // re-enable as soon as a new incumbent is found.
    if (diving_worker_pool_.size() > 0 && settings_.mip_hyper_params.diving_guided != 0 &&
        diving_settings.diving_guided == 0) {
      if (has_solver_space_incumbent()) {
        diving_settings.diving_guided = 1;
        worker->update_diving_heuristic_list(diving_settings);
      }
    }

    if (toc(exploration_stats_.start_time) > settings_.time_limit) {
      solver_status_ = mip_status_t::TIME_LIMIT;
      break;
    }

    // Pre-emptively set the lower bound of the worker
    worker->lower_bound              = node_queue.get_lower_bound();
    mip_node_t<i_t, f_t>* start_node = node_queue.pop();
    if (!start_node) continue;
    worker->lower_bound = start_node->lower_bound;

    if (upper_bound_.load(std::memory_order::relaxed) < start_node->lower_bound) {
      // This node was put on the heap earlier but its lower bound is now greater than the
      // current upper bound
      search_tree_.graphviz_node(settings_.log, start_node, "cutoff", start_node->lower_bound);
      start_node->set_status(node_status_t::FATHOMED);
      --exploration_stats_.nodes_unexplored;
      continue;
    }

    plunge_with(worker, start_node);

    lower_bound = get_lower_bound();
    user_obj =
      compute_user_objective(worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed));
    user_lower = compute_user_objective(worker->leaf_problem, lower_bound);
    abs_gap    = compute_user_abs_gap(
      worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed), lower_bound);
    rel_gap = user_relative_gap(user_obj, user_lower);

    if (abs_gap <= settings_.absolute_mip_gap_tol || rel_gap <= settings_.relative_mip_gap_tol) {
      solver_status_ = mip_status_t::OPTIMAL;
      break;
    }

    // Steal a node with some probability or when it is empty. The victim is determined at random.
    if (node_queue.best_first_queue_size() == 0 || worker->rng.next_double() < steal_chance) {
      work_stealing(worker);
    }
  }

  if (solver_status_ != mip_status_t::UNSET) { halt_solver(); }

  // If the worker has still nodes in the queue (this can happen if it was stopped due to
  // time limit, small gap or other reason), then do not add back to the pool to avoid
  // constantly trying to start it again
  if (worker->node_queue.best_first_queue_size() == 0) {
    bfs_worker_pool_.return_worker_to_pool(worker);
  }

  // We explored the entire tree and no worker is running. Set is_running_ to false to stop
  // the submip.
  if (bfs_worker_pool_.num_idle() == bfs_worker_pool_.size()) {
    is_running_ = false;
    halt_solver();
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::dive_with(diving_worker_t<i_t, f_t>* worker,
                                             const simplex_solver_settings_t<i_t, f_t>& settings)
{
  raft::common::nvtx::range scope("BB::diving_thread");
  if (worker->orbital_fixing) { worker->orbital_fixing->disable(); }
  logger_t log;
  log.log = false;

  const i_t diving_node_limit = settings.mip_hyper_params.diving_node_limit;
  const i_t backtrack_limit   = settings.mip_hyper_params.diving_backtrack_limit;
  worker->recompute_basis     = true;

  bool is_start_feasible = worker->rebuild_bounds_from_stack(original_lp_, settings);
  if (!is_start_feasible) {
    if (worker->search_strategy != search_strategy_t::RINS &&
        worker->search_strategy != search_strategy_t::RENS &&
        worker->search_strategy != search_strategy_t::MUTATION && !settings.inside_root_node) {
      diving_worker_pool_.return_worker_to_pool(worker);
    }
    return;
  }

  search_tree_t<i_t, f_t> dive_tree(std::move(worker->start_node));

  // Since we are perform a DFS with a limit amount of backtracking, the
  // stack can hold at most `backtrack_limit` + 2 siblings nodes of the
  // current level
  circular_deque_t<mip_node_t<i_t, f_t>*> stack(backtrack_limit + 4);
  stack.push_front(&dive_tree.root);

  branch_and_bound_stats_t<i_t, f_t> dive_stats;
  f_t lower_bound = get_lower_bound();
  f_t upper_bound = upper_bound_;
  f_t user_obj    = compute_user_objective(worker->leaf_problem, upper_bound);
  f_t user_lower  = compute_user_objective(worker->leaf_problem, lower_bound);
  f_t rel_gap     = user_relative_gap(user_obj, user_lower);
  f_t abs_gap     = compute_user_abs_gap(worker->leaf_problem, upper_bound, lower_bound);

  while (stack.size() > 0 && (solver_status_ == mip_status_t::UNSET && is_running_) &&
         rel_gap > settings.relative_mip_gap_tol && abs_gap > settings.absolute_mip_gap_tol &&
         !settings.received_halt_signal()) {
    mip_node_t<i_t, f_t>* node_ptr = stack.front();
    stack.pop_front();

    worker->lower_bound = node_ptr->lower_bound;

    if (node_ptr->lower_bound > upper_bound_.load(std::memory_order::relaxed)) {
      worker->recompute_basis = true;
      if (stack.size() >= 1) {
        for (i_t i = 0; i < node_ptr->depth - stack.front()->depth; ++i) {
          worker->backtrack_bound_changes();
        }
      }
      continue;
    }

    if (toc(exploration_stats_.start_time) > settings_.time_limit) {
      node_concurrent_halt_ = 1;
      solver_status_        = mip_status_t::TIME_LIMIT;
      break;
    }
    if (dive_stats.nodes_explored >= diving_node_limit) { break; }

    int64_t bnb_lp_iters = exploration_stats_.total_simplex_iters;
    f_t factor           = settings_.mip_hyper_params.diving_iteration_limit_factor;
    int64_t offset       = settings_.mip_hyper_params.diving_iteration_limit_offset;
    int64_t max_iter     = offset + factor * bnb_lp_iters - dive_stats.total_simplex_iters;
    if (max_iter <= 0) { break; }

    decompress_vstatus(
      node_ptr->packed_vstatus, worker->leaf_problem.num_cols, worker->leaf_vstatus);
    assert(worker->leaf_vstatus.size() == worker->leaf_problem.num_cols);

    dual_status_t lp_status = solve_node_lp(node_ptr, settings, worker, dive_stats, log, max_iter);
    ++dive_stats.nodes_explored;

    if (lp_status == dual_status_t::TIME_LIMIT) {
      node_concurrent_halt_ = 1;
      solver_status_        = mip_status_t::TIME_LIMIT;
      break;
    }
    if (lp_status == dual_status_t::CONCURRENT_LIMIT) { break; }
    if (lp_status == dual_status_t::ITERATION_LIMIT) { break; }

    const i_t depth               = node_ptr->depth;
    auto [node_status, round_dir] = update_tree(node_ptr, dive_tree, worker, lp_status, log);
    worker->recompute_basis       = node_status != node_status_t::HAS_CHILDREN;

    if (node_status == node_status_t::HAS_CHILDREN) {
      if (round_dir == branch_direction_t::UP) {
        stack.push_front(node_ptr->get_down_child());
        stack.push_front(node_ptr->get_up_child());
      } else {
        stack.push_front(node_ptr->get_up_child());
        stack.push_front(node_ptr->get_down_child());
      }
    } else {
      if (stack.size() >= 1) {
        for (i_t i = 0; i < depth - stack.front()->depth + 1; ++i) {
          worker->backtrack_bound_changes();
        }
      }
    }

    // Remove nodes that we can no longer backtrack to (i.e., from the current node, we can only
    // backtrack to a node that is has a depth of at most 5 levels lower than the current node).
    while (stack.size() > 1 && stack.front()->depth - stack.back()->depth > backtrack_limit) {
      stack.pop_back();
    }

    lower_bound = get_lower_bound();
    upper_bound = upper_bound_;
    user_obj    = compute_user_objective(worker->leaf_problem, upper_bound);
    user_lower  = compute_user_objective(worker->leaf_problem, lower_bound);
    rel_gap     = user_relative_gap(user_obj, user_lower);
    abs_gap     = compute_user_abs_gap(worker->leaf_problem, upper_bound, lower_bound);
  }

  // This is called from the RINS method which already handle the return to the
  // pool part. Besides, they do not share the same pool.
  if (worker->search_strategy != search_strategy_t::RINS &&
      worker->search_strategy != search_strategy_t::RENS &&
      worker->search_strategy != search_strategy_t::MUTATION && !settings.inside_root_node) {
    diving_worker_pool_.return_worker_to_pool(worker);
  }
}

template <typename i_t, typename f_t>
bool branch_and_bound_t<i_t, f_t>::launch_diving_worker(bfs_worker_t<i_t, f_t>* bfs_worker)
{
  if (!bfs_worker->is_diving_enabled()) return false;

  // Get an idle worker.
  diving_worker_t<i_t, f_t>* diving_worker = diving_worker_pool_.pop_idle_worker();
  if (diving_worker == nullptr) { return false; }

  bool success = bfs_worker->node_queue.diving_init(diving_worker->start_node,
                                                    diving_worker->domain_propagation);
  if (!success) {
    diving_worker_pool_.return_worker_to_pool(diving_worker);
    return false;
  }

  if (upper_bound_.load(std::memory_order::relaxed) < diving_worker->start_node.lower_bound) {
    diving_worker_pool_.return_worker_to_pool(diving_worker);
    return false;
  }

  if (toc(exploration_stats_.start_time) > settings_.time_limit ||
      solver_status_ != mip_status_t::UNSET) {
    diving_worker_pool_.return_worker_to_pool(diving_worker);
    return false;
  }

  auto strategy                  = bfs_worker->next_diving_heuristic();
  diving_worker->search_strategy = strategy;
  diving_worker->bfs_worker      = bfs_worker;

  if (strategy == search_strategy_t::GUIDED_DIVING) {
    mutex_upper_.lock();
    diving_worker->current_incumbent = incumbent_.x;
    mutex_upper_.unlock();
  }

  diving_worker->set_active();
  ++bfs_worker->active_diving_workers;

  assert(bfs_worker->active_diving_workers.load(std::memory_order::relaxed) <=
         bfs_worker->max_diving_workers);

#pragma omp task affinity(*diving_worker) priority(CUOPT_DEFAULT_TASK_PRIORITY) default(none) \
  firstprivate(diving_worker)
  dive_with(diving_worker, settings_);

  return true;
}

template <typename i_t, typename f_t>
bool branch_and_bound_t<i_t, f_t>::launch_submip_worker(const std::vector<f_t>& sol)
{
  bool enable_rins = settings_.mip_hyper_params.submip_rins != 0;
  bool enable_rens = settings_.mip_hyper_params.submip_rens != 0;
  bool enable_mutation =
    settings_.mip_hyper_params.submip_mutation != 0 && !settings_.inside_submip;

  if (solver_status_ != mip_status_t::UNSET) return false;
  if (node_concurrent_halt_.load(std::memory_order::acquire)) return false;
  if (!enable_rins && !enable_rens && !enable_mutation) return false;
  if (!enable_rens && !incumbent_.has_incumbent) return false;
  if (submip_worker_pool_.num_idle() == 0) return false;

  diving_worker_t<i_t, f_t>* worker = submip_worker_pool_.pop_idle_worker();
  if (!worker) return false;

  mutex_upper_.lock();
  bool has_incumbent = incumbent_.has_incumbent;
  bool use_mutation  = has_incumbent && enable_mutation && worker->worker_id == 0;
  bool use_rins      = has_incumbent && enable_rins && !use_mutation;
  if (use_mutation || use_rins) worker->current_incumbent = incumbent_.x;
  mutex_upper_.unlock();

  if (!use_mutation && !use_rins && !enable_rens) {
    submip_worker_pool_.return_worker_to_pool(worker);
    return false;
  }

  // Note that this node does not have the vstatus (it was cleared at the start of B&B exploration)
  worker->start_node         = mip_node_t<i_t, f_t>(root_objective_, root_vstatus_);
  worker->leaf_vstatus       = root_vstatus_;
  worker->leaf_problem.lower = original_lp_.lower;
  worker->leaf_problem.upper = original_lp_.upper;
  worker->leaf_solution.x    = sol;
  worker->search_strategy    = use_rins ? search_strategy_t::RINS : search_strategy_t::RENS;
  worker->set_active();

  simplex_solver_settings_t<i_t, f_t> submip_settings = settings_;
  submip_settings.concurrent_halt                     = &node_concurrent_halt_;

  if (use_mutation) {
    worker->search_strategy = search_strategy_t::MUTATION;
#pragma omp task priority(CUOPT_DEFAULT_TASK_PRIORITY) affinity(worker) firstprivate(worker)
    mutation(worker, submip_settings);
    return true;
  }

  if (settings_.inside_submip) {
    // LLVM libomp's GOMP compatibility path skips GCC's firstprivate copy
    // function for included tasks.
    recursive_submip(worker, submip_settings);
  } else {
#pragma omp task priority(CUOPT_DEFAULT_TASK_PRIORITY) affinity(worker) \
  firstprivate(worker, submip_settings)
    recursive_submip(worker, submip_settings);
  }

  return true;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::solve_submip(diving_worker_t<i_t, f_t>* worker,
                                                submip_stats_t& submip_stats,
                                                f_t fixrate,
                                                i_t simplex_iter_used,
                                                simplex_solver_settings_t<i_t, f_t> submip_settings)
{
  double start_time = tic();

  // If not enough variables was fixed (the neighbourhood is too loose) or the sub-MIP already
  // found a solution that improved the incumbent, then do a DFS with a backtrack_limit of 5
  // levels up to try to find a feasible solution quickly from the neighbourhood.
  if (fixrate < submip_settings.mip_hyper_params.submip_min_fixrate_cap ||
      (submip_settings.inside_submip && submip_stats.total_success != 0)) {
    worker->start_node.packed_vstatus = simplex::compress_vstatus(worker->leaf_vstatus);

    fj_cpu_worker_t<i_t, f_t> submip_fj_cpu_worker;
    if (settings_.mip_hyper_params.submip_enable_cpufj) {
      submip_fj_cpu_worker.improvement_callback =
        [this](f_t obj, const std::vector<f_t>& assignment, double work_units) {
          this->set_solution_from_cpu_fj(obj, assignment, work_units);
        };

      f_t time_limit =
        std::max<f_t>(submip_settings.time_limit - toc(exploration_stats_.start_time), 0);
      f_t work_limit = 1.0;
      submip_fj_cpu_worker.create_worker(worker->leaf_problem,
                                         worker->var_types,
                                         original_problem_.num_cols,
                                         worker->leaf_solution.x,
                                         submip_settings,
                                         std::format("{} [CPU FJ]", submip_settings.log.log_prefix),
                                         worker->rng.next_i64());
      submip_fj_cpu_worker.run_sync(time_limit, work_limit);
    }

    DEBUG_SUBMIP("{}Running a quick DFS. fixrate={:.4g}", submip_settings.log.log_prefix, fixrate);

    simplex_solver_settings_t<i_t, f_t> dfs_settings = submip_settings;
    dfs_settings.mip_hyper_params.diving_backtrack_limit =
      settings_.mip_hyper_params.submip_dfs_max_backtrack;
    worker->domain_propagation.clear();
    dive_with(worker, dfs_settings);
    return;
  }

  bool is_root_heuristic = submip_settings.inside_root_node;
  i_t submip_level       = settings_.mip_hyper_params.submip_level + 1;
  f_t user_lower         = compute_user_objective(worker->leaf_problem, get_lower_bound());
  f_t user_obj =
    compute_user_objective(worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed));
  f_t rel_gap  = user_relative_gap(user_obj, user_lower);
  i_t explored = exploration_stats_.nodes_explored;

  submip_settings.print_presolve_stats                     = false;
  submip_settings.num_threads                              = 1;
  submip_settings.reliability_branching                    = 0;
  submip_settings.clique_cuts                              = 0;
  submip_settings.zero_half_cuts                           = 0;
  submip_settings.inside_submip                            = 1;
  submip_settings.strong_branching_simplex_iteration_limit = 50;
  submip_settings.inside_root_node                         = 0;
  submip_settings.mip_hyper_params.submip_level            = submip_level;
  submip_settings.benchmark_info_ptr                       = nullptr;
  submip_settings.log.log                                  = SUBMIP_VERBOSE;
  std::string_view log_prefix                              = submip_settings.log.log_prefix;

  bool max_recursion = submip_level > settings_.mip_hyper_params.submip_max_level;
  submip_settings.mip_hyper_params.submip_rins =
    settings_.mip_hyper_params.submip_rins != 0 && !max_recursion;
  submip_settings.mip_hyper_params.submip_rens =
    settings_.mip_hyper_params.submip_rens != 0 && !max_recursion;

  submip_settings.node_limit = settings_.mip_hyper_params.submip_node_limit_offset + explored / 20;

  // Add offset only on the top call, we want number of simplex iteration to decay
  // as we go down the recursion to avoid spending too much time in the deeper levels.
  int64_t iter_offset =
    settings_.inside_submip ? 0 : settings_.mip_hyper_params.submip_iteration_limit_offset;
  int64_t simplex_iter = exploration_stats_.total_simplex_iters;
  f_t iter_ratio       = settings_.mip_hyper_params.submip_iteration_limit_ratio;

  submip_settings.mip_hyper_params.bnb_simplex_iteration_limit =
    iter_offset + simplex_iter * iter_ratio - simplex_iter_used;
  if (submip_settings.mip_hyper_params.bnb_simplex_iteration_limit <= 0) { return; }

  submip_settings.time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
  if (submip_settings.time_limit <= 0) { return; }

  submip_settings.relative_mip_gap_tol =
    std::min(settings_.mip_hyper_params.submip_target_mip_gap, rel_gap);

  DEBUG_SUBMIP("{}Sub-MIP: fixrate={:.2f}", log_prefix, fixrate)
  DEBUG_SUBMIP(
    "{}Sub-MIP solve settings: time_limit={:.2f}, node_limit={}, iter_limit={} (current_iter={}), "
    "tol={:g}",
    log_prefix,
    submip_settings.time_limit,
    submip_settings.node_limit,
    submip_settings.mip_hyper_params.bnb_simplex_iteration_limit,
    exploration_stats_.total_simplex_iters.load(std::memory_order::relaxed),
    submip_settings.relative_mip_gap_tol);

  // The `worker->leaf_problem` is directly converted to an `user_problem_t`, meaning that
  // there is only equality rows (the range row vector is empty) and it contains
  // structural + slacks + cuts constraints/variables.
  user_problem_t<i_t, f_t> submip_problem(original_problem_.handle_ptr);
  simplex::convert_lp_to_user_problem(
    worker->leaf_problem, worker->var_types, settings_, submip_problem);

  third_party_presolve_t<i_t, f_t> presolver;
  f_t presolve_time_limit = std::min(0.1 * submip_settings.time_limit, 60.0);
  third_party_presolve_status_t presolver_status =
    presolver.apply_to_subproblem(submip_problem, submip_settings, presolve_time_limit, 1);

  double presolve_time = toc(start_time);

  if (presolver_status == third_party_presolve_status_t::INFEASIBLE ||
      presolver_status == third_party_presolve_status_t::UNBNDORINFEAS ||
      presolver_status == third_party_presolve_status_t::UNBOUNDED) {
    DEBUG_SUBMIP("{}Presolve detected infeasibility", log_prefix);
    submip_stats.save_infeasible(fixrate);
    return;
  }

  // Also handle optimal
  if (submip_problem.num_rows == 0 || submip_problem.num_cols == 0) {
    DEBUG_SUBMIP("{}Reduced to a trivial {} x {} problem; solving by bound pushing",
                 log_prefix,
                 submip_problem.num_rows,
                 submip_problem.num_cols);
    submip_stats.save_empty();
    return;
  }

  if (toc(exploration_stats_.start_time) > settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return;
  }

  if (submip_settings.received_halt_signal()) { return; }

  submip_settings.heuristic_preemption_callback   = nullptr;
  submip_settings.dual_simplex_objective_callback = nullptr;
  submip_settings.set_simplex_solution_callback   = nullptr;
  submip_settings.solution_callback =
    [this, &presolver, fixrate, &submip_stats, log_prefix, worker](const std::vector<f_t>& solution,
                                                                   f_t obj) {
      this->set_solution_from_submip(worker->leaf_problem,
                                     solution,
                                     presolver,
                                     worker->search_strategy,
                                     submip_stats,
                                     fixrate,
                                     log_prefix);
    };

  DEBUG_SUBMIP("{}Sub-MIP: {} constraints, {} variables, {} nonzeros\n",
               log_prefix,
               submip_problem.num_rows,
               submip_problem.num_cols,
               submip_problem.A.nnz());

  probing_implied_bound_t<i_t, f_t> empty_probing(submip_problem.num_cols);
  submip_settings.time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
  if (submip_settings.time_limit <= 0.0) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return;
  }

  branch_and_bound_t submip_bnb(submip_problem, submip_settings, tic(), empty_probing);
  mip_solution_t<i_t, f_t> submip_solution(submip_problem.num_cols);

  std::vector<f_t> presolved_incumbent;

  // We do not have an incumbent yet, so skip the initial guess.
  if (!worker->current_incumbent.empty()) {
    // Crush the incumbent to presolve space. It may not be valid for the sub-MIP since we
    // may fix integer variables that does not match the current incumbent to reach the target
    // fix rate.
    presolver.crush_primal_solution(submip_problem, worker->current_incumbent, presolved_incumbent);
    submip_bnb.set_initial_guess(presolved_incumbent);
  }

  // Even if we do not have a valid incumbent now, the upper bound can still be set by the early
  // heuristics.
  if (std::isfinite(upper_bound_.load(std::memory_order::relaxed))) {
    const f_t user_upper =
      compute_user_objective(worker->leaf_problem, upper_bound_.load(std::memory_order::relaxed));
    const f_t submip_cutoff = compute_presolved_objective(submip_bnb.original_lp_, user_upper);
    submip_bnb.set_initial_upper_bound(submip_cutoff);
  }

  if (!is_root_heuristic)
    submip_bnb.set_initial_pseudocost(pc_, presolver.get_reduced_to_original_map());

  if (submip_halt_callback_) {
    // Copy the halt callback to the deeper level.
    submip_bnb.set_submip_halt_callback(submip_halt_callback_);
  } else {
    // This should only be called by the main solver.
    submip_bnb.set_submip_halt_callback([this](f_t, f_t submip_lower_bound) {
      f_t user_upper = compute_user_objective(this->original_lp_,
                                              this->upper_bound_.load(std::memory_order::relaxed));
      bool is_cutoff = original_lp_.obj_scale > 0 ? submip_lower_bound > user_upper
                                                  : user_upper > submip_lower_bound;
      bool is_solver_running =
        this->solver_status_ == mip_status_t::UNSET && this->is_running_ && !node_concurrent_halt_;
      return is_cutoff || !is_solver_running || this->settings_.received_halt_signal();
    });
  }

  fj_cpu_worker_t<i_t, f_t> submip_fj_cpu_worker;

  if (settings_.mip_hyper_params.submip_enable_cpufj) {
    // Since we do not have an incumbent, use the LP solution of the last round of variable fixing
    // in RENS.
    if (worker->search_strategy == search_strategy_t::RENS) {
      presolver.crush_primal_solution(submip_problem, worker->leaf_solution.x, presolved_incumbent);
    }

    // Launch a CPU FJ worker on the presolved sub-MIP with a fixed budget (in terms of work units)
    // to run in parallel with the cut-and-branch algorithm with the goal of finding a quick
    // feasible solution for the sub-MIP problem. The CPU FJ uses the current incumbent (crushed
    // into the presolved space) as initial guess. The worker is automatically stop when we go out
    // of the scope.
    std::vector<f_t> initial_guess;
    crush_primal_solution(submip_problem,
                          submip_bnb.original_lp_,
                          presolved_incumbent,
                          submip_bnb.new_slacks_,
                          initial_guess);

    submip_fj_cpu_worker.improvement_callback =
      [&submip_bnb](f_t obj, const std::vector<f_t>& solution, double work_units) {
        submip_bnb.set_solution_from_cpu_fj(obj, solution, work_units);
      };

    f_t time_limit = submip_settings.time_limit;
    f_t work_limit = 1.0;
    submip_fj_cpu_worker.create_worker(submip_bnb.original_lp_,
                                       submip_bnb.var_types_,
                                       submip_bnb.original_problem_.num_cols,
                                       initial_guess,
                                       submip_bnb.settings_,
                                       std::format("{} [CPU FJ]", log_prefix),
                                       worker->rng.next_i64());
    submip_fj_cpu_worker.run_async(time_limit, work_limit);
  }

  active_submip_solvers_mutex_.lock();
  active_submip_solvers_[worker->worker_id] = &submip_bnb;
  const bool halted = node_concurrent_halt_.load(std::memory_order::acquire);
  active_submip_solvers_mutex_.unlock();

  scope_guard solver_scope([&]() {
    active_submip_solvers_mutex_.lock();
    active_submip_solvers_[worker->worker_id] = nullptr;
    active_submip_solvers_mutex_.unlock();
  });

  if (halted) { submip_bnb.halt_solver(); }

  mip_status_t submip_status = submip_bnb.solve(submip_solution);
  f_t submip_time            = toc(start_time);

  DEBUG_SUBMIP(
    "{}Sub-MIP: status={}, iterations={} (total={}), presolve_time={:.2f}, total_time={:.2f} \n",
    log_prefix,
    mip_status_to_string(submip_status),
    submip_solution.simplex_iterations,
    exploration_stats_.total_simplex_iters.load(std::memory_order::relaxed),
    presolve_time,
    submip_time);

  if (submip_status == mip_status_t::NUMERICAL) { return; }
  if (submip_status == mip_status_t::INFEASIBLE || submip_status == mip_status_t::UNBOUNDED) {
    submip_stats.save_infeasible(fixrate);
    return;
  }

  if (submip_solution.has_incumbent) {
    set_solution_from_submip(worker->leaf_problem,
                             submip_solution.x,
                             presolver,
                             worker->search_strategy,
                             submip_stats,
                             fixrate,
                             log_prefix);
  }

  // Accumulate simplex iterations to determine when to stop exploring the sub-MIP
  if (settings_.inside_submip) {
    exploration_stats_.total_simplex_iters += submip_solution.simplex_iterations;
  }
}

template <typename i_t, typename f_t>
f_t submip_get_max_fixrate(const submip_stats_t& stats,
                           const mip_hyper_params_t<i_t, f_t>& submip_settings,
                           pcgenerator_t& rng)
{
  // Adaptive fix rate based on previous successes and failures.
  f_t low  = submip_settings.submip_base_target_fixrate;
  f_t high = submip_settings.submip_base_target_fixrate;

  if (stats.total_infeasible > 0) {
    f_t infeasible_avg_fixrate = stats.average_infeasible_fixrate();
    high                       = 0.8 * infeasible_avg_fixrate;
    low                        = std::min(low, high);
  }

  if (stats.total_success > 0) {
    f_t success_avg_fixrate = stats.average_success_fixrate();
    low                     = std::min(low, 0.8 * success_avg_fixrate);
    high                    = std::max(high, 1.05 * success_avg_fixrate);
  }

  high        = std::min(high, 0.9);
  low         = std::max(low, 0.1);
  f_t fixrate = high > low ? rng.uniform(low, high) : low;
  return fixrate;
}

template <typename i_t, typename f_t>
void get_unfixed_integer_variables(const std::vector<f_t>& lower,
                                   const std::vector<f_t>& upper,
                                   const std::vector<variable_type_t>& var_types,
                                   f_t fixed_tol,
                                   std::vector<i_t>& integer_list)
{
  for (i_t j = 0; j < var_types.size(); ++j) {
    if (var_types[j] == variable_type_t::CONTINUOUS) { continue; }
    if (std::abs(lower[j] - upper[j]) <= fixed_tol) { continue; }
    integer_list.push_back(j);
  }

  assert(!integer_list.empty() && "The integer list cannot be empty!");
}

template <typename i_t, typename f_t>
i_t apply_mutation(const csr_matrix_t<i_t, f_t>& Arow,
                   const std::vector<variable_type_t>& var_types,
                   const simplex_solver_settings_t<i_t, f_t>& settings,
                   const std::vector<f_t>& incumbent,
                   const std::vector<i_t>& integer_list,
                   i_t target_num_fixed,
                   f_t start_time,
                   lp_problem_t<i_t, f_t>& lp,
                   domain_propagation_t<i_t, f_t>& domain_propagation)
{
  i_t num_fixed = 0;
  for (i_t j : integer_list) {
    if (num_fixed >= target_num_fixed) break;
    if (toc(start_time) >= settings.time_limit || settings.received_halt_signal()) return -1;
    if (std::abs(lp.lower[j] - lp.upper[j]) <= settings.fixed_tol) continue;
    f_t fixed_val = std::clamp(std::round(incumbent[j]), lp.lower[j], lp.upper[j]);
    i_t start     = domain_propagation.size();
    bound_change_t<i_t, f_t> bound_change{.var       = j,
                                          .new_upper = fixed_val,
                                          .new_lower = fixed_val,
                                          .origin    = bound_change_origin_t::BRANCH};
    if (!domain_propagation.apply_and_propagate(Arow, var_types, settings, bound_change, lp)) {
      return -1;
    }
    num_fixed += domain_propagation.count_fixed_integers(var_types, settings, start);
  }

  return num_fixed;
}

template <typename i_t, typename f_t>
i_t apply_rens_fixings(const csr_matrix_t<i_t, f_t>& Arow,
                       const std::vector<variable_type_t>& var_types,
                       const simplex_solver_settings_t<i_t, f_t>& settings,
                       const std::vector<f_t>& node_solution,
                       const std::vector<i_t>& integer_list,
                       i_t target_num_fixed,
                       f_t start_time,
                       lp_problem_t<i_t, f_t>& lp,
                       domain_propagation_t<i_t, f_t>& domain_propagation)
{
  i_t num_fixed = 0;
  for (i_t j : integer_list) {
    if (num_fixed >= target_num_fixed) break;
    if (toc(start_time) >= settings.time_limit || settings.received_halt_signal()) return -1;
    if (std::abs(lp.lower[j] - lp.upper[j]) <= settings.fixed_tol) continue;

    bound_change_t<i_t, f_t> bound_change{.var = j, .origin = bound_change_origin_t::BRANCH};
    bound_change.new_lower = std::clamp(std::floor(node_solution[j]), lp.lower[j], lp.upper[j]);
    bound_change.new_upper = std::clamp(std::ceil(node_solution[j]), lp.lower[j], lp.upper[j]);

    if (bound_change.new_lower != lp.lower[j] || bound_change.new_upper != lp.upper[j]) {
      i_t start = domain_propagation.size();
      if (!domain_propagation.apply_and_propagate(Arow, var_types, settings, bound_change, lp)) {
        return -1;
      }
      num_fixed += domain_propagation.count_fixed_integers(var_types, settings, start);
    }
  }

  return num_fixed;
}

template <typename i_t, typename f_t>
i_t apply_rins_fixings(const csr_matrix_t<i_t, f_t>& Arow,
                       const std::vector<variable_type_t>& var_types,
                       const simplex_solver_settings_t<i_t, f_t>& settings,
                       const std::vector<f_t>& current_sol,
                       const std::vector<i_t>& integer_list,
                       const std::vector<f_t>& incumbent,
                       i_t target_num_fixed,
                       f_t start_time,
                       lp_problem_t<i_t, f_t>& lp,
                       domain_propagation_t<i_t, f_t>& domain_propagation)
{
  i_t num_fixed = 0;
  for (i_t j : integer_list) {
    if (num_fixed >= target_num_fixed) break;
    if (toc(start_time) >= settings.time_limit || settings.received_halt_signal()) return -1;
    if (std::abs(lp.lower[j] - lp.upper[j]) <= settings.fixed_tol) continue;
    if (std::abs(current_sol[j] - incumbent[j]) <= settings.integer_tol) {
      f_t fixed_val = std::clamp(std::round(incumbent[j]), lp.lower[j], lp.upper[j]);
      i_t start     = domain_propagation.size();
      bound_change_t<i_t, f_t> bound_change{.var       = j,
                                            .new_upper = fixed_val,
                                            .new_lower = fixed_val,
                                            .origin    = bound_change_origin_t::BRANCH};
      if (!domain_propagation.apply_and_propagate(Arow, var_types, settings, bound_change, lp)) {
        return -1;
      }
      num_fixed += domain_propagation.count_fixed_integers(var_types, settings, start);
    }
  }

  return num_fixed;
}

template <typename i_t, typename f_t>
i_t extend_variable_fixings(const csr_matrix_t<i_t, f_t>& Arow,
                            const std::vector<variable_type_t>& var_types,
                            const simplex_solver_settings_t<i_t, f_t>& settings,
                            const std::vector<f_t>& obj_coeffs,
                            const std::vector<i_t>& fractional,
                            const std::vector<f_t>& current_sol,
                            const std::vector<f_t>& root_solution,
                            const std::vector<i_t>& integer_list,
                            i_t target_num_fixed,
                            f_t start_time,
                            lp_problem_t<i_t, f_t>& lp,
                            domain_propagation_t<i_t, f_t>& domain_propagation)
{
  std::vector<std::tuple<f_t, i_t, f_t>> candidates;
  for (i_t j : fractional) {
    if (std::abs(lp.lower[j] - lp.upper[j]) <= settings.fixed_tol) { continue; }
    if (toc(start_time) >= settings.time_limit || settings.received_halt_signal()) return -1;

    f_t root_change = current_sol[j] - root_solution[j];
    f_t obj_coeff   = obj_coeffs[j];
    f_t fixed_val   = 0;

    if (root_change >= 0.4) {
      fixed_val = std::ceil(current_sol[j]);
    } else if (root_change <= -0.4) {
      fixed_val = std::floor(current_sol[j]);
    } else if (obj_coeff > settings.zero_tol) {
      fixed_val = std::ceil(current_sol[j]);
    } else if (obj_coeff < -settings.zero_tol) {
      fixed_val = std::floor(current_sol[j]);
    } else {
      fixed_val = std::round(current_sol[j]);
    }

    candidates.push_back(std::make_tuple(std::abs(fixed_val - current_sol[j]), j, fixed_val));
  }

  std::sort(candidates.begin(), candidates.end(), [](auto a, auto b) {
    return std::get<0>(a) < std::get<0>(b);
  });

  i_t num_fixed         = 0;
  f_t accumulate_change = 0;

  for (auto [dist, j, fixed_val] : candidates) {
    if (num_fixed >= target_num_fixed) break;
    if (toc(start_time) >= settings.time_limit || settings.received_halt_signal()) return -1;

    fixed_val = std::clamp(fixed_val, lp.lower[j], lp.upper[j]);
    i_t start = domain_propagation.size();
    bound_change_t<i_t, f_t> bound_change{.var       = j,
                                          .new_upper = fixed_val,
                                          .new_lower = fixed_val,
                                          .origin    = bound_change_origin_t::BRANCH};
    if (!domain_propagation.apply_and_propagate(Arow, var_types, settings, bound_change, lp)) {
      return -1;
    }
    num_fixed += domain_propagation.count_fixed_integers(var_types, settings, start);

    // Limit the amount of fixing to the current LP.
    accumulate_change += dist;
    if (accumulate_change >= 0.5) break;
  }

  return num_fixed;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::mutation(diving_worker_t<i_t, f_t>* worker,
                                            simplex_solver_settings_t<i_t, f_t> submip_settings)
{
  raft::common::nvtx::range scope("BB::mutation_thread");
  if (worker->orbital_fixing) { worker->orbital_fixing->disable(); }

  i_t submip_level = settings_.mip_hyper_params.submip_level + 1;
  submip_settings.log.log_prefix =
    std::format("[{} {}] ", search_strategy_to_string(worker->search_strategy), submip_level);

  assert((worker->search_strategy == search_strategy_t::MUTATION) &&
         "Sub-MIP worker must be set to MUTATION type");

  ++mutation_stats_.total_calls;

  branch_and_bound_stats_t<i_t, f_t> stats;
  mip_node_t<i_t, f_t>& node = worker->start_node;
  std::vector<f_t>& lower    = worker->leaf_problem.lower;
  std::vector<f_t>& upper    = worker->leaf_problem.upper;

  std::vector<i_t> integer_list;
  get_unfixed_integer_variables(
    lower, upper, worker->var_types, submip_settings.fixed_tol, integer_list);
  worker->rng.shuffle(integer_list);
  worker->domain_propagation.compute_activities(worker->leaf_problem, worker->Arow);

  f_t target_fixrate =
    submip_get_max_fixrate(mutation_stats_, submip_settings.mip_hyper_params, worker->rng);
  i_t target_num_fixed = target_fixrate * integer_list.size();
  i_t num_fixed        = apply_mutation(worker->Arow,
                                 worker->var_types,
                                 submip_settings,
                                 worker->current_incumbent,
                                 integer_list,
                                 target_num_fixed,
                                 exploration_stats_.start_time,
                                 worker->leaf_problem,
                                 worker->domain_propagation);
  f_t fixrate          = static_cast<f_t>(num_fixed) / integer_list.size();

  DEBUG_SUBMIP("{} fixed variables = {:.0f} ({:.2f}), target fixrate = {} ({:.2f})",
               submip_settings.log.log_prefix,
               fixrate * integer_list.size(),
               fixrate,
               target_num_fixed,
               target_fixrate);

  if (num_fixed < 0) {
    DEBUG_SUBMIP("{}stopped fixing (infeasible, halted or time limit reached).",
                 submip_settings.log.log_prefix)

    // If the pool is uninitialized (i.e., in the root node), then this just inactivate the worker.
    if (!submip_settings.inside_root_node) {
      submip_worker_pool_.return_worker_to_pool(worker);
    } else {
      worker->cleanup();
    }
    return;
  }

  solve_submip(worker, mutation_stats_, fixrate, stats.total_simplex_iters, submip_settings);

  DEBUG_SUBMIP(
    "{}success={}, infeasible={}, calls={}, fixrate={:.4g} ({:.0f}/{}), max_fixrate={:.4g}\n",
    submip_settings.log.log_prefix,
    mutation_stats_.total_success.load(std::memory_order::relaxed),
    mutation_stats_.total_infeasible.load(std::memory_order::relaxed),
    mutation_stats_.total_calls.load(std::memory_order::relaxed),
    fixrate,
    fixrate * integer_list.size(),
    integer_list.size(),
    target_fixrate);

  // If the pool is uninitialized (i.e., in the root node), then this just inactivate the worker.
  if (!submip_settings.inside_root_node) {
    submip_worker_pool_.return_worker_to_pool(worker);
  } else {
    worker->cleanup();
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::recursive_submip(
  diving_worker_t<i_t, f_t>* worker, simplex_solver_settings_t<i_t, f_t> submip_settings)
{
  raft::common::nvtx::range scope("BB::submip_thread");
  if (worker->orbital_fixing) { worker->orbital_fixing->disable(); }

  i_t submip_level = submip_settings.mip_hyper_params.submip_level + 1;
  submip_settings.log.log_prefix =
    std::format("[{} {}] ", search_strategy_to_string(worker->search_strategy), submip_level);

  assert((worker->search_strategy == search_strategy_t::RINS ||
          worker->search_strategy == search_strategy_t::RENS) &&
         "Sub-MIP worker must be set to RINS or RENS type");

  submip_stats_t& submip_stats =
    worker->search_strategy == search_strategy_t::RINS ? rins_stats_ : rens_stats_;

  ++submip_stats.total_calls;

  bool has_submip         = false;
  worker->recompute_basis = true;

  branch_and_bound_stats_t<i_t, f_t> stats;
  mip_node_t<i_t, f_t>& node    = worker->start_node;
  std::vector<f_t>& lower       = worker->leaf_problem.lower;
  std::vector<f_t>& upper       = worker->leaf_problem.upper;
  std::vector<f_t>& current_sol = worker->leaf_solution.x;
  worker->domain_propagation.compute_activities(worker->leaf_problem, worker->Arow);

  std::vector<i_t> fractional;
  i_t num_frac = fractional_variables(submip_settings, current_sol, worker->var_types, fractional);

  std::vector<i_t> integer_list;
  get_unfixed_integer_variables(
    lower, upper, worker->var_types, submip_settings.fixed_tol, integer_list);

  i_t num_integers = integer_list.size();
  f_t max_fixrate =
    submip_get_max_fixrate(submip_stats, submip_settings.mip_hyper_params, worker->rng);
  f_t min_fixrate = submip_settings.mip_hyper_params.submip_min_fixrate;
  f_t fixrate     = 0;
  i_t num_fixed   = 0;
  f_t close_ratio = submip_settings.mip_hyper_params.submip_round_close_ratio;

  i_t round = 0;

  while (solver_status_ == mip_status_t::UNSET && is_running_ &&
         !submip_settings.received_halt_signal()) {
    f_t prev_stack_size = worker->domain_propagation.size();
    f_t prev_fixrate    = fixrate;
    f_t target_fixrate  = worker->search_strategy == search_strategy_t::RINS
                            ? max_fixrate
                            : std::min(1.0 - (1.0 - fixrate) * close_ratio, max_fixrate);
    i_t new_fixings     = 0;

    i_t round_num_fixed = (target_fixrate - prev_fixrate) * num_integers;
    if (round_num_fixed == 0) {
      target_fixrate  = max_fixrate;
      round_num_fixed = (target_fixrate - prev_fixrate) * num_integers;
      if (round_num_fixed == 0) {
        has_submip = fixrate > 0;
        break;
      }
    }

    // Shuffle the fractional and integer list, so every variable has the same chance to the picked
    // (we iterate the list in order).
    worker->rng.shuffle(integer_list);
    worker->rng.shuffle(fractional);

    if (worker->search_strategy == search_strategy_t::RINS) {
      // RINS neighbourhood: Fix all the integer variables where the current solution matches the
      // incumbent. We are using the `max_fixrate` here to allow RINS to fix all integer variables
      // that it can within our budget.
      new_fixings = apply_rins_fixings(worker->Arow,
                                       worker->var_types,
                                       submip_settings,
                                       current_sol,
                                       integer_list,
                                       worker->current_incumbent,
                                       round_num_fixed,
                                       exploration_stats_.start_time,
                                       worker->leaf_problem,
                                       worker->domain_propagation);
      if (new_fixings < 0) {
        DEBUG_SUBMIP("{}Round {}: stopped fixing (infeasible, halted or time limit reached).",
                     submip_settings.log.log_prefix,
                     round)
        break;
      }

      num_fixed += new_fixings;
      fixrate = static_cast<f_t>(num_fixed) / integer_list.size();

      // The RINS neighbourhood ran dry. If it is already tight enough, take it rather than
      // diluting it with fixings that do not agree with the incumbent.
      if (prev_fixrate == fixrate && fixrate >= min_fixrate) {
        has_submip = true;
        break;
      }

    } else if (worker->search_strategy == search_strategy_t::RENS) {
      new_fixings = apply_rens_fixings(worker->Arow,
                                       worker->var_types,
                                       submip_settings,
                                       current_sol,
                                       integer_list,
                                       round_num_fixed,
                                       exploration_stats_.start_time,
                                       worker->leaf_problem,
                                       worker->domain_propagation);
      if (new_fixings < 0) {
        DEBUG_SUBMIP("{}Round {}: stopped fixing (infeasible, halted or time limit reached).",
                     submip_settings.log.log_prefix,
                     round)
        break;
      }

      num_fixed += new_fixings;
      fixrate = static_cast<f_t>(num_fixed) / integer_list.size();
    }

    // Even considering the entire integer list, we were unable to fix a single variable in this
    // iteration. Iterate over the fractional variables again and fixing those that closest to
    // an integer solution first in order to reach the fixing threshold.
    if (fixrate == prev_fixrate && prev_stack_size == worker->domain_propagation.size()) {
      new_fixings = extend_variable_fixings(worker->Arow,
                                            worker->var_types,
                                            submip_settings,
                                            worker->leaf_problem.objective,
                                            fractional,
                                            current_sol,
                                            worker->root_solution,
                                            integer_list,
                                            round_num_fixed,
                                            exploration_stats_.start_time,
                                            worker->leaf_problem,
                                            worker->domain_propagation);
      if (new_fixings < 0) {
        DEBUG_SUBMIP("{}Round {}: stopped fixing (infeasible, halted or time limit reached).",
                     submip_settings.log.log_prefix,
                     round)
        break;
      }

      num_fixed += new_fixings;
      fixrate = static_cast<f_t>(num_fixed) / integer_list.size();

      if (fixrate >= min_fixrate) {
        has_submip = true;
        break;
      }
    }

    DEBUG_SUBMIP(
      "{}Round {}: fixed {:.0f} ({:.2f}) -> {:.0f} ({:.2f}) variables ({:+}). round target = {} "
      "({:.2f}). "
      "max fixrate = {:.4g}",
      submip_settings.log.log_prefix,
      round,
      prev_fixrate * num_integers,
      prev_fixrate,
      fixrate * num_integers,
      fixrate,
      new_fixings,
      round_num_fixed,
      target_fixrate,
      max_fixrate);

    if (fixrate >= max_fixrate) {
      has_submip = true;
      break;
    }

    if (toc(exploration_stats_.start_time) >= submip_settings.time_limit) {
      solver_status_ = mip_status_t::TIME_LIMIT;
      break;
    }

    // After fixing the variables, re-solve the LP relaxation. We use the optimal solution
    // in the next iteration to find additional variable fixings.
    // We continue to do this until enough variables were fixed or no variable is left to fix.
    logger_t log;
    log.log = false;

    int64_t iter_offset        = submip_settings.inside_submip
                                   ? 0
                                   : submip_settings.mip_hyper_params.submip_iteration_limit_offset;
    int64_t simplex_iter       = exploration_stats_.total_simplex_iters;
    f_t iter_ratio             = submip_settings.mip_hyper_params.submip_iteration_limit_ratio;
    int64_t simplex_iter_limit = iter_offset + simplex_iter * iter_ratio;
    int64_t max_iter           = simplex_iter_limit - stats.total_simplex_iters;
    if (max_iter <= 0) {
      DEBUG_SUBMIP("{}Round {}: max iteration reached! {}/{}",
                   submip_settings.log.log_prefix,
                   round,
                   stats.total_simplex_iters.load(std::memory_order::relaxed),
                   simplex_iter_limit)
      break;
    }

    dual_status_t lp_status = solve_node_lp(&node, submip_settings, worker, stats, log, max_iter);
    if (lp_status != dual_status_t::OPTIMAL) {
      DEBUG_SUBMIP("{}Round {}: simplex returned {}",
                   submip_settings.log.log_prefix,
                   round,
                   simplex::dual_status_to_string(lp_status))
      break;
    }

    fractional.clear();
    num_frac = fractional_variables(submip_settings, current_sol, worker->var_types, fractional);

    f_t leaf_obj     = compute_objective(worker->leaf_problem, current_sol);
    node.lower_bound = leaf_obj;

    snap_to_lattice(worker->leaf_problem, &node, leaf_obj);
    if (leaf_obj > upper_bound_.load(std::memory_order::relaxed)) {
      DEBUG_SUBMIP("{}Round {}: reached cutoff point. obj={:.4g}. upper_bound={:.4g}",
                   submip_settings.log.log_prefix,
                   round,
                   leaf_obj,
                   upper_bound_.load(std::memory_order::relaxed))
      break;
    }

    if (num_frac == 0) {
      // We found a feasible solution when fixing the variables in RINS/RENS.
      add_feasible_solution(
        worker->leaf_problem, leaf_obj, current_sol, -1, worker->search_strategy);
      DEBUG_SUBMIP("{}Round {}: found a solution with obj={:.4g}. upper_bound={:.4g}",
                   submip_settings.log.log_prefix,
                   round,
                   leaf_obj,
                   upper_bound_.load(std::memory_order::relaxed))
      break;
    }

    worker->recompute_basis = false;
    ++round;
  }

  // Accumulate the iterations for sub-MIP so it stops when it reaches the allocated budget.
  if (submip_settings.inside_submip) {
    exploration_stats_.total_simplex_iters += stats.total_simplex_iters;
  }

  if (has_submip) {
    solve_submip(worker, submip_stats, fixrate, stats.total_simplex_iters, submip_settings);
  }

  DEBUG_SUBMIP(
    "{}success={}, infeasible={}, calls={}, fixrate={:.4g} ({:.0f}/{}), max_fixrate={:.4g}, "
    "min_fixrate={:.4g}\n",
    submip_settings.log.log_prefix,
    submip_stats.total_success.load(std::memory_order::relaxed),
    submip_stats.total_infeasible.load(std::memory_order::relaxed),
    submip_stats.total_calls.load(std::memory_order::relaxed),
    fixrate,
    fixrate * num_integers,
    num_integers,
    max_fixrate,
    min_fixrate);

  // If the pool is uninitialized (i.e., in the root node), then this just inactivate the worker.
  if (!submip_settings.inside_root_node) {
    submip_worker_pool_.return_worker_to_pool(worker);
  } else {
    worker->cleanup();
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::launch_root_heuristics(
  const lp_problem_t<i_t, f_t>& lp,
  const lp_solution_t<i_t, f_t>& lp_solution,
  const std::vector<i_t>& fractional,
  const std::vector<i_t>& basic_list,
  const std::vector<i_t>& nonbasic_list,
  basis_update_mpf_t<i_t, f_t>& basis_factor,
  i_t cut_pass,
  root_heuristics_t<i_t, f_t>& root_heuristics)
{
  if (settings_.deterministic) return;
  if (settings_.num_threads < 2) return;
  if (settings_.mip_hyper_params.bnb_root_heuristics == 0) return;

  // Using shared_ptr here, so the lifetime of the object is tied to the related task. This allows
  // the solver to send the stop signal and immediately continue the execution.
  auto current_heuristic = root_heuristics.create_new_cut_pass_heuristic(
    Arow_, var_types_, lp_solution.x, edge_norms_, new_slacks_, settings_);
  auto worker_count = root_heuristics.worker_count_;

  current_heuristic->initialize_pseudocost(
    lp, root_vstatus_, fractional, lp_solution, basic_list, nonbasic_list, basis_factor);

  const bool is_cpufj_enabled = omp_in_parallel();
  if (is_cpufj_enabled) {
    root_heuristics.stop_old_workers(cut_pass, 1);

    f_t work_limit = std::numeric_limits<f_t>::infinity();
    f_t time_limit = settings_.time_limit - toc(exploration_stats_.start_time);

    // Odd passes start from the incumbent, even ones from the relaxation. The size guard covers a
    // concurrent pass having grown the LP past the crush the incumbent was last taken through.
    std::vector<f_t> fj_seed;
    if (cut_pass % 2 == 1) {
      mutex_upper_.lock();
      if (incumbent_.has_incumbent && incumbent_.x.size() == (size_t)lp.num_cols) {
        fj_seed = incumbent_.x;
      }
      mutex_upper_.unlock();
    }
    if (fj_seed.empty()) { fj_seed = lp_solution.x; }

    current_heuristic->fj_cpu_worker_.improvement_callback =
      [this](f_t obj, const std::vector<f_t>& assignment, double work_units) {
        set_solution_from_cpu_fj(obj, assignment, work_units);
      };
    current_heuristic->fj_cpu_worker_.create_worker(
      lp,
      var_types_,
      original_problem_.num_cols,
      fj_seed,
      settings_,
      "[RootCut CPUFJ " + std::to_string(cut_pass) + "] ",
      root_heuristics.next_seed(),
      /*lane=*/cut_pass);
    ++(*worker_count);
    ++current_heuristic->active_workers_;

#pragma omp task priority(CUOPT_DEFAULT_TASK_PRIORITY)                                        \
  affinity(current_heuristic -> fj_cpu_worker_) firstprivate(current_heuristic, worker_count) \
  depend(out : current_heuristic->fj_cpu_worker_.fj_cpu)
    {
      current_heuristic->fj_cpu_worker_.run_sync(time_limit, work_limit);
      --(*worker_count);
      --current_heuristic->active_workers_;
    }
  }

  mutex_upper_.lock();
  bool has_incumbent = incumbent_.has_incumbent;
  mutex_upper_.unlock();

  bool use_rins = has_incumbent && settings_.mip_hyper_params.submip_rins != 0;
  if (use_rins || settings_.mip_hyper_params.submip_rens != 0) {
    root_heuristics.stop_old_workers(cut_pass, 1);

    search_strategy_t strategy = use_rins ? search_strategy_t::RINS : search_strategy_t::RENS;
    diving_worker_t<i_t, f_t>* worker =
      current_heuristic->create_submip_worker(cut_pass,
                                              lp,
                                              settings_,
                                              root_objective_,
                                              root_vstatus_,
                                              lp_solution.x,
                                              strategy,
                                              root_heuristics.seed_rng_);
    worker->domain_propagation.implied_bounds = &probing_implied_bound_;
    worker->domain_propagation.clique_table   = clique_table_.get();

    if (use_rins) {
      mutex_upper_.lock();
      worker->current_incumbent = incumbent_.x;
      mutex_upper_.unlock();
      assert(worker->current_incumbent.size() == worker->leaf_problem.num_cols);
    }

    simplex_solver_settings_t<i_t, f_t> submip_settings = settings_;
    submip_settings.concurrent_halt                     = &current_heuristic->halt_;
    submip_settings.inside_root_node                    = true;

    if (settings_.inside_submip) {
      // LLVM libomp's GOMP compatibility path skips GCC's firstprivate copy
      // function for included tasks.
      recursive_submip(worker, submip_settings);
    } else {
      ++current_heuristic->active_workers_;
      ++(*worker_count);
#pragma omp task priority(CUOPT_DEFAULT_TASK_PRIORITY) affinity(worker) \
  firstprivate(current_heuristic, worker_count, submip_settings) depend(out : *worker)
      {
        recursive_submip(worker, submip_settings);
        --(*worker_count);
        --current_heuristic->active_workers_;
      }
    }
  }

  if (has_incumbent && settings_.mip_hyper_params.submip_mutation != 0) {
    root_heuristics.stop_old_workers(cut_pass, 1);
    diving_worker_t<i_t, f_t>* worker =
      current_heuristic->create_mutation_worker(cut_pass,
                                                lp,
                                                settings_,
                                                root_objective_,
                                                root_vstatus_,
                                                lp_solution.x,
                                                root_heuristics.seed_rng_);
    worker->domain_propagation.implied_bounds = &probing_implied_bound_;
    worker->domain_propagation.clique_table   = clique_table_.get();
    mutex_upper_.lock();
    worker->current_incumbent = incumbent_.x;
    mutex_upper_.unlock();

    simplex_solver_settings_t<i_t, f_t> submip_settings = settings_;
    submip_settings.concurrent_halt                     = &current_heuristic->halt_;
    submip_settings.inside_root_node                    = true;

    if (settings_.inside_submip) {
      // LLVM libomp's GOMP compatibility path skips GCC's firstprivate copy
      // function for included tasks.
      mutation(worker, submip_settings);
    } else {
      ++current_heuristic->active_workers_;
      ++(*worker_count);
#pragma omp task priority(CUOPT_DEFAULT_TASK_PRIORITY) affinity(worker) \
  firstprivate(current_heuristic, worker_count, submip_settings) depend(out : *worker)
      {
        mutation(worker, submip_settings);
        --(*worker_count);
        --current_heuristic->active_workers_;
      }
    }
  }

  constexpr bool use_diving = true;
  if (use_diving) {
    mip_hyper_params_t<i_t, f_t> diving_settings = settings_.mip_hyper_params;

    if (diving_settings.diving_guided != 0 && !has_solver_space_incumbent()) {
      diving_settings.diving_guided = 0;
    }

    if (diving_settings.diving_farkas != 0) {
      f_t obj_dyn;
      if (std::abs(lp.min_abs_obj_coeff) < settings_.zero_tol) {
        obj_dyn = std::abs(lp.max_abs_obj_coeff) < settings_.zero_tol
                    ? 0
                    : std::numeric_limits<f_t>::infinity();
      } else {
        obj_dyn = std::log10(lp.max_abs_obj_coeff / lp.min_abs_obj_coeff);
      }
      if (obj_dyn < diving_settings.diving_farkas_obj_dynamism_tol) {
        diving_settings.diving_farkas = 0;
      }
    }

    std::vector<search_strategy_t> diving_heuristics;
    get_diving_heuristic_list(diving_settings, diving_heuristics);

    const i_t available = root_heuristics.available_worker_slots(cut_pass);
    const i_t stopped_workers =
      root_heuristics.stop_old_workers(cut_pass, diving_heuristics.size());
    const i_t num_diving_workers =
      std::min<i_t>(diving_heuristics.size(), available + stopped_workers);

    mip_node_t<i_t, f_t> root_node(root_objective_, root_vstatus_);

    for (i_t k = 0; k < num_diving_workers; ++k) {
      i_t j = root_heuristics.next_diving_type_ % diving_heuristics.size();
      root_heuristics.next_diving_type_ = j + 1 % diving_heuristics.size();
      search_strategy_t strategy        = diving_heuristics[j];

      diving_worker_t<i_t, f_t>* worker = current_heuristic->create_diving_worker(
        cut_pass, lp, settings_, root_node, strategy, root_heuristics.seed_rng_);
      worker->domain_propagation.implied_bounds = &probing_implied_bound_;
      worker->domain_propagation.clique_table   = clique_table_.get();

      if (strategy == search_strategy_t::GUIDED_DIVING) {
        mutex_upper_.lock();
        worker->current_incumbent = incumbent_.x;
        mutex_upper_.unlock();
        assert(worker->current_incumbent.size() == worker->leaf_problem.num_cols);
      }

      ++current_heuristic->active_workers_;
      ++(*worker_count);
#pragma omp task affinity(*worker) priority(CUOPT_DEFAULT_TASK_PRIORITY) default(none) \
  firstprivate(worker, current_heuristic, worker_count) depend(out : *worker)
      {
        simplex_solver_settings_t<i_t, f_t> dive_settings     = settings_;
        dive_settings.concurrent_halt                         = &current_heuristic->halt_;
        dive_settings.inside_root_node                        = true;
        dive_settings.mip_hyper_params.diving_backtrack_limit = 1;
        dive_with(worker, dive_settings);
        --(*worker_count);
        --current_heuristic->active_workers_;
      }
    }
  }
}

template <typename i_t, typename f_t>
lp_status_t branch_and_bound_t<i_t, f_t>::solve_root_relaxation(
  simplex_solver_settings_t<i_t, f_t> const& lp_settings,
  lp_solution_t<i_t, f_t>& root_relax_soln,
  std::vector<variable_status_t>& root_vstatus,
  basis_update_mpf_t<i_t, f_t>& basis_update,
  std::vector<i_t>& basic_list,
  std::vector<i_t>& nonbasic_list,
  std::vector<f_t>& edge_norms,
  f_t& work_estimate)
{
  lp_status_t root_status;

// Launch a task for solving the root LP relaxation via dual simplex.
#pragma omp task default(shared) depend(out : root_status) priority(CUOPT_CRITICAL_TASK_PRIORITY)
  {
    root_status = solve_linear_program_with_advanced_basis(original_lp_,
                                                           exploration_stats_.start_time,
                                                           lp_settings,
                                                           root_relax_soln_,
                                                           basis_update,
                                                           basic_list,
                                                           nonbasic_list,
                                                           root_vstatus_,
                                                           edge_norms_,
                                                           work_estimate,
                                                           nullptr);
    if (root_status != lp_status_t::NUMERICAL_ISSUES) { set_root_concurrent_halt(1); }
  }

  // Wait for the root relaxation solution to be sent by the diversity manager or dual simplex
  while (!root_crossover_solution_set_.load(std::memory_order_acquire) &&
         *get_root_concurrent_halt() == 0) {
    if (settings_.received_halt_signal()) {
      root_concurrent_halt_.store(true, std::memory_order_release);
#pragma omp taskwait depend(in : root_status)
      return lp_status_t::CONCURRENT_LIMIT;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(1));
#pragma omp taskyield
  }

  if (root_crossover_solution_set_.load(std::memory_order_acquire)) {
    // Crush the root relaxation solution on converted user problem
    std::vector<f_t> crushed_root_x;
    crush_primal_solution(
      original_problem_, original_lp_, root_crossover_soln_.x, new_slacks_, crushed_root_x);
    std::vector<f_t> crushed_root_y;
    std::vector<f_t> crushed_root_z;

    f_t dual_res_inf = simplex::crush_dual_solution(original_problem_,
                                                    original_lp_,
                                                    new_slacks_,
                                                    root_crossover_soln_.y,
                                                    root_crossover_soln_.z,
                                                    crushed_root_y,
                                                    crushed_root_z);

    root_crossover_soln_.x = crushed_root_x;
    root_crossover_soln_.y = crushed_root_y;
    root_crossover_soln_.z = crushed_root_z;

    // Call crossover on the crushed solution
    auto root_crossover_settings            = settings_;
    root_crossover_settings.log.log         = false;
    root_crossover_settings.concurrent_halt = get_root_concurrent_halt();
    crossover_status_t crossover_status     = crossover(original_lp_,
                                                    root_crossover_settings,
                                                    root_crossover_soln_,
                                                    exploration_stats_.start_time,
                                                    root_crossover_soln_,
                                                    crossover_vstatus_);

    // Check if crossover was stopped by dual simplex
    if (crossover_status == crossover_status_t::OPTIMAL) {
      // Stop dual simplex and then wait it to finish
      set_root_concurrent_halt(1);
#pragma omp taskwait depend(in : root_status)

      set_root_concurrent_halt(0);  // Clear the concurrent halt flag

      // Since Barrier/PDLP iterations are not comparable with the simplex iterations
      // used in the remaining of the B&B, use the iterations of dual simplex before it
      // being stopped as an approximation.
      exploration_stats_.total_simplex_iters = root_relax_soln_.iterations;

      // Override the root relaxation solution with the crossover solution
      root_relax_soln = root_crossover_soln_;
      root_vstatus    = crossover_vstatus_;
      root_status     = lp_status_t::OPTIMAL;
      basic_list.clear();
      nonbasic_list.reserve(original_lp_.num_cols - original_lp_.num_rows);
      nonbasic_list.clear();
      // Get the basic list and nonbasic list from the vstatus
      for (i_t j = 0; j < original_lp_.num_cols; j++) {
        if (crossover_vstatus_[j] == variable_status_t::BASIC) {
          basic_list.push_back(j);
        } else {
          nonbasic_list.push_back(j);
        }
      }
      if (basic_list.size() != original_lp_.num_rows) {
        settings_.log.printf(
          "basic_list size %d != m %d\n", basic_list.size(), original_lp_.num_rows);
        assert(basic_list.size() == original_lp_.num_rows);
      }
      if (nonbasic_list.size() != original_lp_.num_cols - original_lp_.num_rows) {
        settings_.log.printf("nonbasic_list size %d != n - m %d\n",
                             nonbasic_list.size(),
                             original_lp_.num_cols - original_lp_.num_rows);
        assert(nonbasic_list.size() == original_lp_.num_cols - original_lp_.num_rows);
      }
      // Populate the basis_update from the crossover vstatus
      i_t deficient_repaired = 0;
      i_t refactor_status    = basis_update.refactor_basis(original_lp_.A,
                                                        root_crossover_settings,
                                                        original_lp_.lower,
                                                        original_lp_.upper,
                                                        exploration_stats_.start_time,
                                                        basic_list,
                                                        nonbasic_list,
                                                        crossover_vstatus_,
                                                        deficient_repaired);
      if (refactor_status == TIME_LIMIT_RETURN) {
        root_status = lp_status_t::TIME_LIMIT;
      } else if (refactor_status != 0 || deficient_repaired > 0) {
        settings_.log.printf("Failed to refactor basis. %d deficient columns.\n",
                             deficient_repaired);
        assert(refactor_status == 0);
        root_status = lp_status_t::NUMERICAL_ISSUES;
      }

      // Set the edge norms to a default value
      edge_norms.resize(original_lp_.num_cols, -1.0);
      set_uninitialized_steepest_edge_norms<i_t, f_t>(original_lp_, basic_list, edge_norms);

    } else {
// Wait for the dual simplex to finish (after telling PDLP/Barrier to stop)
#pragma omp taskwait depend(in : root_status)
      root_relax_solved_by                   = DualSimplex;
      exploration_stats_.total_simplex_iters = root_relax_soln_.iterations;
    }
  } else {
    // Wait for the dual simplex to finish (crossover do not produced a solution)
#pragma omp taskwait depend(in : root_status)
    root_relax_solved_by                   = DualSimplex;
    exploration_stats_.total_simplex_iters = root_relax_soln_.iterations;
  }

  is_root_solution_set = true;

  return root_status;
}

template <typename i_t, typename f_t>
typename branch_and_bound_t<i_t, f_t>::cut_pass_action_t branch_and_bound_t<i_t, f_t>::do_cut_pass(
  [[maybe_unused]] i_t cut_pass,
  mip_solution_t<i_t, f_t>& solution,
  i_t& num_fractional,
  std::vector<i_t>& fractional,
  cut_generation_t<i_t, f_t>& cut_generation,
  basis_update_mpf_t<i_t, f_t>& basis_update,
  std::vector<i_t>& basic_list,
  std::vector<i_t>& nonbasic_list,
  variable_bounds_t<i_t, f_t>& variable_bounds,
  cut_pool_t<i_t, f_t>& cut_pool,
  cut_info_t<i_t, f_t>& cut_info,
  simplex_solver_settings_t<i_t, f_t>& lp_settings,
  i_t original_rows,
  f_t& last_upper_bound,
  f_t& last_objective,
  f_t root_relax_objective,
  reduced_cost_bounds_t<i_t, f_t>& reduced_cost_bounds,
  i_t& cut_pool_size,
  [[maybe_unused]] const std::vector<f_t>& saved_solution)
{
#ifdef PRINT_FRACTIONAL_INFO
  settings_.log.printf("Found %d fractional variables on cut pass %d\n", num_fractional, cut_pass);
  for (i_t j : fractional) {
    settings_.log.printf("Fractional variable %d lower %e value %e upper %e\n",
                         j,
                         original_lp_.lower[j],
                         root_relax_soln_.x[j],
                         original_lp_.upper[j]);
  }
#endif

  f_t cut_start_time    = tic();
  bool problem_feasible = cut_generation.generate_cuts(original_lp_,
                                                       settings_,
                                                       Arow_,
                                                       new_slacks_,
                                                       var_types_,
                                                       basis_update,
                                                       root_relax_soln_.x,
                                                       root_relax_soln_.y,
                                                       root_relax_soln_.z,
                                                       basic_list,
                                                       nonbasic_list,
                                                       variable_bounds,
                                                       exploration_stats_.start_time);
  if (!problem_feasible) {
    solver_status_ = mip_status_t::INFEASIBLE;
    return cut_pass_action_t::RETURN;
  }
  if (toc(exploration_stats_.start_time) >= settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return cut_pass_action_t::RETURN;
  }
  f_t cut_generation_time = toc(cut_start_time);
  if (cut_generation_time > 1.0) {
    settings_.log.debug("Cut generation time %.2f seconds\n", cut_generation_time);
  }

  num_fractional = fractional_variables(settings_, root_relax_soln_.x, var_types_, fractional);

  f_t pivot_out_integer_variables_start_time = tic();
  i_t num_integer_increased                  = 0;
  const f_t integer_pivot_work_limit =
    root_relax_work_estimate_ > 0 && std::isfinite(root_relax_work_estimate_)
      ? 0.25 * root_relax_work_estimate_
      : 0.0;
  if (settings_.dual_degenerate_pivots != 0 &&
      root_integer_pivot_work_ < integer_pivot_work_limit) {
    f_t integer_pivot_work = 0.0;
    num_integer_increased =
      pivot_out_integer_variables(original_lp_,
                                  lp_settings,
                                  new_slacks_,
                                  var_types_,
                                  exploration_stats_.start_time,
                                  root_relax_work_estimate_,
                                  integer_pivot_work_limit - root_integer_pivot_work_,
                                  basic_list,
                                  nonbasic_list,
                                  root_vstatus_,
                                  root_relax_soln_,
                                  basis_update,
                                  num_fractional,
                                  fractional,
                                  integer_pivot_work);
    root_integer_pivot_work_ += integer_pivot_work;
    if (num_integer_increased > 0) {
      integer_pivots_.fetch_add(num_integer_increased, std::memory_order::relaxed);
    }
  }
  if (num_integer_increased > 0) {
    settings_.log.printf("Pivoted out %d integer variables in %.2f seconds\n",
                         num_integer_increased,
                         toc(pivot_out_integer_variables_start_time));
  }
  if (settings_.dual_degenerate_feasibility_pump != 0) {
    const bool saved_logging = lp_settings.log.log;
    lp_settings.log.log      = settings_.log.log;
    dual_degenerate_feasibility_pump(original_lp_,
                                     lp_settings,
                                     var_types_,
                                     edge_norms_,
                                     root_relax_work_estimate_,
                                     exploration_stats_.start_time,
                                     basic_list,
                                     nonbasic_list,
                                     root_vstatus_,
                                     root_relax_soln_,
                                     basis_update,
                                     num_fractional,
                                     fractional);
    lp_settings.log.log = saved_logging;
  }
  if (settings_.received_halt_signal()) {
    solver_status_ = mip_status_t::HALT;
    return cut_pass_action_t::RETURN;
  }
  if (toc(exploration_stats_.start_time) >= settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return cut_pass_action_t::RETURN;
  }

  // Score the cuts
  f_t score_start_time = tic();
  cut_pool.score_cuts(root_relax_soln_.x);
  f_t score_time = toc(score_start_time);
  if (score_time > 1.0) { settings_.log.debug("Cut scoring time %.2f seconds\n", score_time); }
  // Get the best cuts from the cut pool
  csr_matrix_t<i_t, f_t> cuts_to_add(0, original_lp_.num_cols, 0);
  std::vector<f_t> cut_rhs;
  std::vector<cut_type_t> cut_types;
  i_t num_cuts = cut_pool.get_best_cuts(cuts_to_add, cut_rhs, cut_types);
  if (num_cuts == 0) { return cut_pass_action_t::BREAK; }
  cut_info.record_cut_types(cut_types);
#ifdef PRINT_CUT_POOL_TYPES
  cut_pool.print_cutpool_types();
  print_cut_types("In LP      ", cut_types, settings_);
  printf("Cut pool size: %d\n", cut_pool.pool_size());
#endif

#ifdef CHECK_CUT_MATRIX
  if (cuts_to_add.check_matrix() != 0) {
    settings_.log.printf("Bad cuts matrix\n");
    for (i_t i = 0; i < static_cast<i_t>(cut_types.size()); ++i) {
      settings_.log.printf("row %d cut type %d\n", i, cut_types[i]);
    }
    solver_status_ = mip_status_t::NUMERICAL;
    return cut_pass_action_t::RETURN;
  }
#endif
#ifdef CHECK_CUTS_AGAINST_SAVED_SOLUTION
  verify_cuts_against_saved_solution(cuts_to_add, cut_rhs, saved_solution);
#endif
  cut_pool_size = cut_pool.pool_size();

  // Resolve the LP with the new cuts
  settings_.log.debug(
    "Solving LP with %d cuts (%d cut nonzeros). Cuts in pool %d. Total constraints %d\n",
    num_cuts,
    cuts_to_add.row_start[cuts_to_add.m],
    cut_pool.pool_size(),
    cuts_to_add.m + original_lp_.num_rows);
  lp_settings.log.log = false;

  f_t add_cuts_start_time = tic();
  mutex_original_lp_.lock();
  i_t add_cuts_status = add_cuts(settings_,
                                 cuts_to_add,
                                 cut_rhs,
                                 original_lp_,
                                 new_slacks_,
                                 root_relax_soln_,
                                 basis_update,
                                 basic_list,
                                 nonbasic_list,
                                 root_vstatus_,
                                 edge_norms_);
  var_types_.resize(original_lp_.num_cols, variable_type_t::CONTINUOUS);
  variable_bounds.resize(original_lp_.num_cols);
  mutex_original_lp_.unlock();
  f_t add_cuts_time = toc(add_cuts_start_time);
  if (add_cuts_time > 1.0) { settings_.log.debug("Add cuts time %.2f seconds\n", add_cuts_time); }
  if (add_cuts_status != 0) {
    settings_.log.printf("Failed to add cuts\n");
    solver_status_ = mip_status_t::NUMERICAL;
    return cut_pass_action_t::RETURN;
  }

  if (settings_.reduced_cost_strengthening >= 1 &&
      (upper_bound_.load(std::memory_order::relaxed) < last_upper_bound ||
       upper_bound_.load(std::memory_order::relaxed) <= reduced_cost_bounds.get_max_objective())) {
    mutex_upper_.lock();
    last_upper_bound              = upper_bound_.load(std::memory_order::relaxed);
    std::vector<f_t> lower_bounds = original_lp_.lower;
    std::vector<f_t> upper_bounds = original_lp_.upper;
    i_t new_bounds                = reduced_cost_bounds.update_bounds_from_new_incumbent(
      original_lp_,
      settings_,
      root_relax_soln_,
      root_objective_,
      upper_bound_.load(std::memory_order::relaxed),
      var_types_,
      lower_bounds,
      upper_bounds);
    mutex_upper_.unlock();
    mutex_original_lp_.lock();
    original_lp_.lower = lower_bounds;
    original_lp_.upper = upper_bounds;
    mutex_original_lp_.unlock();
    if (new_bounds > 0) {
      settings_.log.printf("Updated %d integer bounds using reduced cost strengthening\n",
                           new_bounds);
    }
  }

  // Try to do bound strengthening
#ifdef CHECK_MATRICES
  settings_.log.printf("Before A check\n");
  original_lp_.A.check_matrix();
#endif
  original_lp_.A.to_compressed_row(Arow_);

  f_t node_presolve_start_time = tic();
  mutex_original_lp_.lock();
  bool feasible = full_bound_strengthening(Arow_, var_types_, settings_, original_lp_);
  mutex_original_lp_.unlock();
  f_t node_presolve_time = toc(node_presolve_start_time);
  if (node_presolve_time > 1.0) {
    settings_.log.debug("Node presolve time %.2f seconds\n", node_presolve_time);
  }
  if (!feasible) {
    settings_.log.printf("Bound strengthening detected infeasibility\n");
#ifdef WRITE_BOUND_STRENGTHENING_INFEASIBLE_MPS
    original_lp_.write_mps("bound_strengthening_infeasible.mps");
#endif
    solver_status_ = mip_status_t::INFEASIBLE;
    return cut_pass_action_t::RETURN;
  }

  if (toc(exploration_stats_.start_time) >= settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return cut_pass_action_t::RETURN;
  }

  i_t iter                   = 0;
  bool initialize_basis      = false;
  f_t dual_phase2_start_time = tic();
  f_t cut_work_estimate      = 0.0;
  dual_status_t cut_status   = dual_phase2_with_advanced_basis(2,
                                                             0,
                                                             initialize_basis,
                                                             exploration_stats_.start_time,
                                                             original_lp_,
                                                             lp_settings,
                                                             root_vstatus_,
                                                             basis_update,
                                                             basic_list,
                                                             nonbasic_list,
                                                             root_relax_soln_,
                                                             iter,
                                                             edge_norms_,
                                                             cut_work_estimate);
  exploration_stats_.total_simplex_iters += iter;
  f_t dual_phase2_time = toc(dual_phase2_start_time);
  if (dual_phase2_time > 1.0) {
    settings_.log.debug("Dual phase2 time %.2f seconds\n", dual_phase2_time);
  }
  if (cut_status == dual_status_t::TIME_LIMIT) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return cut_pass_action_t::RETURN;
  }

  if (cut_status == dual_status_t::CONCURRENT_LIMIT) {
    solver_status_ = mip_status_t::HALT;
    return cut_pass_action_t::RETURN;
  }

  if (cut_status != dual_status_t::OPTIMAL) {
    settings_.log.printf("Numerical issue at root node. Resolving from scratch\n");
    lp_status_t scratch_status =
      solve_linear_program_with_advanced_basis(original_lp_,
                                               exploration_stats_.start_time,
                                               lp_settings,
                                               root_relax_soln_,
                                               basis_update,
                                               basic_list,
                                               nonbasic_list,
                                               root_vstatus_,
                                               edge_norms_,
                                               cut_work_estimate);
    if (scratch_status == lp_status_t::OPTIMAL) {
      // We recovered
      cut_status = convert_lp_status_to_dual_status(scratch_status);
      exploration_stats_.total_simplex_iters += root_relax_soln_.iterations;
      root_objective_ = compute_objective(original_lp_, root_relax_soln_.x);

    } else if (scratch_status == lp_status_t::CONCURRENT_LIMIT) {
      cut_status     = convert_lp_status_to_dual_status(scratch_status);
      solver_status_ = mip_status_t::HALT;
      return cut_pass_action_t::RETURN;
    } else {
      settings_.log.printf("Cut status %s\n", simplex::dual_status_to_string(cut_status).c_str());
#ifdef WRITE_CUT_INFEASIBLE_MPS
      original_lp_.write_mps("cut_infeasible.mps");
#endif
      solver_status_ = mip_status_t::NUMERICAL;
      return cut_pass_action_t::RETURN;
    }
  }
  root_objective_ = compute_objective(original_lp_, root_relax_soln_.x);

  if (settings_.reduced_cost_strengthening >= 1) {
    reduced_cost_bounds.update_reduced_cost_bounds(
      original_lp_, settings_, var_types_, root_objective_, root_relax_soln_.z, root_vstatus_);
    settings_.log.debug("New reduced cost objective %e (current %e)\n",
                        reduced_cost_bounds.get_max_objective(),
                        upper_bound_.load(std::memory_order::relaxed));
    if (settings_.primal_degenerate_pivots != 0) {
      pivot_to_improve_reduced_cost_strengthening(original_lp_,
                                                  lp_settings,
                                                  basic_list,
                                                  nonbasic_list,
                                                  root_vstatus_,
                                                  root_relax_soln_,
                                                  basis_update,
                                                  var_types_,
                                                  Arow_,
                                                  exploration_stats_.start_time,
                                                  root_objective_,
                                                  root_relax_work_estimate_,
                                                  reduced_cost_bounds);
    }
    settings_.log.debug("After pivoting: new reduced cost objective %e (current %e)\n",
                        reduced_cost_bounds.get_max_objective(),
                        upper_bound_.load(std::memory_order::relaxed));
  }

  // Refresh fractional info after re-solving with cuts; the pre-cut count is stale.
  num_fractional = fractional_variables(settings_, root_relax_soln_.x, var_types_, fractional);

  if (settings_.benchmark_info_ptr != nullptr) {
    settings_.benchmark_info_ptr->root_lp_with_cuts =
      compute_user_objective(original_lp_, root_objective_);
  }

  f_t remove_cuts_start_time = tic();
  mutex_original_lp_.lock();
  i_t remove_cuts_status = remove_cuts(original_lp_,
                                       lp_settings,
                                       exploration_stats_.start_time,
                                       Arow_,
                                       new_slacks_,
                                       original_rows,
                                       var_types_,
                                       root_vstatus_,
                                       edge_norms_,
                                       root_relax_soln_.x,
                                       root_relax_soln_.y,
                                       root_relax_soln_.z,
                                       basic_list,
                                       nonbasic_list,
                                       basis_update);
  variable_bounds.resize(original_lp_.num_cols);
  mutex_original_lp_.unlock();

  if (remove_cuts_status == TIME_LIMIT_RETURN) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    return cut_pass_action_t::RETURN;
  }

  if (remove_cuts_status == CONCURRENT_HALT_RETURN) {
    solver_status_ = mip_status_t::HALT;
    return cut_pass_action_t::RETURN;
  }
  if (remove_cuts_status != 0) {
    solver_status_ = mip_status_t::NUMERICAL;
    return cut_pass_action_t::RETURN;
  }

  f_t remove_cuts_time = toc(remove_cuts_start_time);
  if (remove_cuts_time > 1.0) {
    settings_.log.debug("Remove cuts time %.2f seconds\n", remove_cuts_time);
  }
  fractional.clear();
  num_fractional = fractional_variables(settings_, root_relax_soln_.x, var_types_, fractional);

  if (num_fractional == 0) {
    mutex_upper_.lock();
    upper_bound_ = root_objective_;
    incumbent_.set_incumbent_solution(root_objective_, root_relax_soln_.x);
    mutex_upper_.unlock();
  }
  f_t obj = upper_bound_.load(std::memory_order::relaxed);
  report(original_lp_, ' ', obj, root_objective_, 0, num_fractional);

  f_t user_obj =
    compute_user_objective(original_lp_, upper_bound_.load(std::memory_order::relaxed));
  f_t user_lower = compute_user_objective(original_lp_, root_objective_);
  f_t rel_gap    = user_relative_gap(user_obj, user_lower);
  f_t abs_gap    = compute_user_abs_gap(
    original_lp_, upper_bound_.load(std::memory_order::relaxed), root_objective_);
  if (rel_gap < settings_.relative_mip_gap_tol || abs_gap < settings_.absolute_mip_gap_tol) {
    solver_status_ = mip_status_t::OPTIMAL;
    return cut_pass_action_t::RETURN;
  }

  f_t change_in_objective = root_objective_ - last_objective;
  const f_t factor        = settings_.cut_change_threshold;
  const f_t min_objective = 1e-3;
  if (factor > 0.0 &&
      change_in_objective <= factor * std::max(min_objective, std::abs(root_relax_objective))) {
    settings_.log.printf(
      "Change in objective %.16e is less than 1e-3 of root relax objective %.16e\n",
      change_in_objective,
      root_relax_objective);
    return cut_pass_action_t::BREAK;
  }
  last_objective = root_objective_;
  return cut_pass_action_t::CONTINUE;
}

template <typename i_t, typename f_t>
mip_status_t branch_and_bound_t<i_t, f_t>::solve(mip_solution_t<i_t, f_t>& solution)
{
  raft::common::nvtx::range scope("BB::solve");
  root_integer_pivot_work_ = 0.0;

  logger_t log;
  log.log                             = false;
  log.log_prefix                      = settings_.log.log_prefix;
  solver_status_                      = mip_status_t::UNSET;
  is_running_                         = false;
  exploration_stats_.nodes_unexplored = 0;
  exploration_stats_.nodes_explored   = 0;
  lower_bound_numerical_              = inf;
  original_lp_.A.to_compressed_row(Arow_);

  active_submip_solvers_mutex_.lock();
  active_submip_solvers_.assign(settings_.max_cut_passes, nullptr);
  active_submip_solvers_mutex_.unlock();

  settings_.log.debug("Reduced cost strengthening enabled: %d\n",
                      settings_.reduced_cost_strengthening);

  variable_bounds_t<i_t, f_t> variable_bounds(
    original_lp_, settings_, var_types_, Arow_, new_slacks_);

  if (guess_.size() != 0) {
    raft::common::nvtx::range scope_guess("BB::check_initial_guess");
    std::vector<f_t> crushed_guess;
    crush_primal_solution(original_problem_, original_lp_, guess_, new_slacks_, crushed_guess);
    f_t primal_err;
    f_t bound_err;
    i_t num_fractional;
    f_t integral_err;
    const bool feasible = check_guess(original_lp_,
                                      settings_,
                                      var_types_,
                                      crushed_guess,
                                      primal_err,
                                      bound_err,
                                      num_fractional,
                                      integral_err);
    if (feasible) {
      const f_t computed_obj = compute_objective(original_lp_, crushed_guess);
      mutex_upper_.lock();
      const f_t upper_bound = upper_bound_.load(std::memory_order::relaxed);

      // Populate the incumbent when its objective is equal or better than the current upper bound.
      // This is quite common in sub-MIP (it is initialized with the current incumbent).
      const bool accept_guess = computed_obj <= upper_bound + settings_.primal_tol;

      if (accept_guess) {
        incumbent_.set_incumbent_solution(computed_obj, crushed_guess);
        upper_bound_ = std::min(upper_bound, computed_obj);
      }
      mutex_upper_.unlock();

      if (accept_guess) {
        settings_.log.print_format("Setting initial MIP start. Objective={:+.6e}",
                                   compute_user_objective(original_lp_, computed_obj));
      } else {
        settings_.log.print_format(
          "Ignoring initial MIP start with objective {:+.6e}, worse than the upper bound {:+.6e}",
          compute_user_objective(original_lp_, computed_obj),
          compute_user_objective(original_lp_, upper_bound));
      }
    }
  }

  root_relax_soln_.resize(original_lp_.num_rows, original_lp_.num_cols);

  omp_atomic_t<bool>* clique_signal = &signal_extend_cliques_;

  if ((settings_.clique_cuts != 0 || settings_.zero_half_cuts != 0) && clique_table_ == nullptr &&
      omp_get_num_threads() >= CUOPT_MIP_CLIQUE_CUTS_REQUIRED_THREAD_COUNT &&
      !settings_.deterministic) {
    signal_extend_cliques_.store(false, std::memory_order_release);
    mip::clique_config_t clique_config;
    clique_table_ =
      std::make_shared<mip::clique_table_t<i_t, f_t>>(2 * original_problem_.num_cols,
                                                      clique_config.min_clique_size,
                                                      clique_config.max_clique_size_for_extension);
    auto* initial_clique_table = clique_table_.get();
    typename mip_solver_settings_t<i_t, f_t>::tolerances_t tolerances_for_clique{};
    tolerances_for_clique.presolve_absolute_tolerance = settings_.primal_tol;
    tolerances_for_clique.absolute_tolerance          = settings_.primal_tol;
    tolerances_for_clique.relative_tolerance          = settings_.zero_tol;
    tolerances_for_clique.integrality_tolerance       = settings_.integer_tol;
    tolerances_for_clique.absolute_mip_gap            = settings_.absolute_mip_gap_tol;
    tolerances_for_clique.relative_mip_gap            = settings_.relative_mip_gap_tol;

#pragma omp task priority(CUOPT_DEFAULT_TASK_PRIORITY) depend(out : *clique_signal) \
  firstprivate(tolerances_for_clique, initial_clique_table)
    {
      user_problem_t<i_t, f_t> problem_copy = original_problem_;
      timer_t timer(std::numeric_limits<double>::infinity());
      mip::find_initial_cliques(
        problem_copy, tolerances_for_clique, *initial_clique_table, timer, clique_signal);
    }
  }

  i_t original_rows                           = original_lp_.num_rows;
  simplex_solver_settings_t lp_settings       = settings_;
  lp_settings.inside_mip                      = 1;
  lp_settings.scale_columns                   = false;
  lp_settings.inside_root_node                = true;
  lp_settings.concurrent_halt                 = get_root_concurrent_halt();
  lp_settings.dual_simplex_objective_callback = [this](f_t solver_obj) {
    set_root_lower_bound(solver_obj, false);
  };
  std::vector<i_t> basic_list(original_lp_.num_rows);
  std::vector<i_t> nonbasic_list;
  basis_update_mpf_t<i_t, f_t> basis_update(original_lp_.num_rows, settings_.refactor_frequency);
  lp_status_t root_status  = lp_status_t::UNSET;
  solving_root_relaxation_ = true;

  // Started here so the lanes run through the root LP and every cut pass. Their start assignments
  // are fixed before launch.
  root_heuristics_t<i_t, f_t> root_heuristics(settings_.num_threads, settings_.random_seed);
  const f_t root_fj_time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
  if (!settings_.deterministic && omp_in_parallel() && root_fj_time_limit > 0 &&
      settings_.mip_hyper_params.bnb_root_heuristics != 0) {
    std::vector<f_t> root_fj_incumbent;
    mutex_upper_.lock();
    if (incumbent_.has_incumbent && incumbent_.x.size() == (size_t)original_lp_.num_cols) {
      root_fj_incumbent = incumbent_.x;
    }
    mutex_upper_.unlock();
    root_heuristics.start_persistent_lanes(
      original_lp_,
      var_types_,
      original_problem_.num_cols,
      root_fj_incumbent,
      settings_,
      root_fj_time_limit,
      [this](f_t obj, const std::vector<f_t>& assignment, double work_units) {
        cuopt_assert(assignment.size() == (size_t)original_problem_.num_cols,
                     "root CPU FJ lanes must report a slack-free assignment");
        set_solution_from_cpu_fj(obj, assignment, work_units);
      });
  }

  f_t root_relax_start_time = tic();
  root_relax_work_estimate_ = 0.0;
  if (!enable_concurrent_lp_root_solve()) {
    // RINS/SUBMIP path
    settings_.log.printf("\n");
    settings_.log.printf("Solving LP root relaxation with dual simplex\n");
    lp_settings.concurrent_halt            = settings_.concurrent_halt;
    lp_settings.inside_mip                 = 2;
    root_status                            = solve_linear_program_with_advanced_basis(original_lp_,
                                                           exploration_stats_.start_time,
                                                           lp_settings,
                                                           root_relax_soln_,
                                                           basis_update,
                                                           basic_list,
                                                           nonbasic_list,
                                                           root_vstatus_,
                                                           edge_norms_,
                                                           root_relax_work_estimate_);
    root_relax_solved_by                   = DualSimplex;
    exploration_stats_.total_simplex_iters = root_relax_soln_.iterations;

  } else {
    settings_.log.printf("\n");
    settings_.log.printf("Solving LP root relaxation in concurrent mode\n");
    root_status = solve_root_relaxation(lp_settings,
                                        root_relax_soln_,
                                        root_vstatus_,
                                        basis_update,
                                        basic_list,
                                        nonbasic_list,
                                        edge_norms_,
                                        root_relax_work_estimate_);
  }
  settings_.log.printf("\n");

  solving_root_relaxation_               = false;
  f_t root_relax_elapsed_time            = toc(root_relax_start_time);
  exploration_stats_.total_lp_solve_time = root_relax_elapsed_time;
  i_t root_iterations                    = exploration_stats_.total_simplex_iters;

  // This stops the clique table generation when the solve exit early. Note that we cannot
  // do this in the destructor since we store the clique_table as a pointer.
  scope_guard cliques_scope([&]() {
    signal_extend_cliques_.store(true, std::memory_order_release);
#pragma omp taskwait depend(in : *clique_signal)
  });

  if (root_status == lp_status_t::CONCURRENT_LIMIT) {
    solver_status_ = mip_status_t::HALT;
    // the best valid bound a root solver reported before it stopped
    set_final_solution(solution, root_lp_current_lower_bound_.load(std::memory_order::relaxed));
    return mip_status_t::HALT;
  }

  if (root_status == lp_status_t::INFEASIBLE) {
    settings_.log.printf("The root LP relaxation is infeasible\n",
                         lp_status_to_string(root_status).c_str());
    solver_status_ = mip_status_t::INFEASIBLE;
    set_final_solution(solution, inf);
    return mip_status_t::INFEASIBLE;
  }

  if (root_status == lp_status_t::UNBOUNDED ||
      root_status == lp_status_t::UNBOUNDED_OR_INFEASIBLE) {
    settings_.log.printf(root_status == lp_status_t::UNBOUNDED
                           ? "The root relaxation is unbounded\n"
                           : "The root relaxation is unbounded or infeasible\n");
    // TODO: properly handle UNBOUNDED_OR_INFEASIBLE (primal feasibility check?)
    solver_status_ = mip_status_t::UNBOUNDED;
    set_final_solution(solution, -inf);
    return mip_status_t::UNBOUNDED;
  }

  if (root_status == lp_status_t::TIME_LIMIT) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    // the best valid bound a root solver reported before it stopped
    set_final_solution(solution, root_lp_current_lower_bound_.load(std::memory_order::relaxed));
    return solver_status_;
  }

  if (root_status == lp_status_t::WORK_LIMIT) {
    solver_status_ = mip_status_t::WORK_LIMIT;
    // the best valid bound a root solver reported before it stopped
    set_final_solution(solution, root_lp_current_lower_bound_.load(std::memory_order::relaxed));
    return solver_status_;
  }

  if (root_status == lp_status_t::ITERATION_LIMIT) {
    solver_status_ = mip_status_t::ITERATION_LIMIT;
    set_final_solution(solution, root_lp_current_lower_bound_.load(std::memory_order::relaxed));
    return solver_status_;
  }

  if (root_status == lp_status_t::NUMERICAL_ISSUES) {
    solver_status_ = mip_status_t::NUMERICAL;
    set_final_solution(solution, -inf);
    return solver_status_;
  }

  assert(root_status == lp_status_t::OPTIMAL);
  settings_.log.print_format("Root relaxation solution found in {} iterations and {:.2f}s by {}\n",
                             root_relax_soln_.iterations,
                             root_relax_elapsed_time,
                             method_to_string(root_relax_solved_by));
  settings_.log.printf("Root relaxation objective %+.8e\n\n", root_relax_soln_.user_objective);
  settings_.log.print_format("Integer objective coefficient range [{:.6g}, {:.6g}]\n\n",
                             original_lp_.min_abs_obj_coeff,
                             original_lp_.max_abs_obj_coeff);

  assert(root_vstatus_.size() == original_lp_.num_cols);
  set_uninitialized_steepest_edge_norms<i_t, f_t>(original_lp_, basic_list, edge_norms_);

  root_objective_ = compute_objective(original_lp_, root_relax_soln_.x);

  if (settings_.set_simplex_solution_callback != nullptr) {
    std::vector<f_t> original_x;
    uncrush_primal_solution(original_problem_, original_lp_, root_relax_soln_.x, original_x);
    std::vector<f_t> original_dual;
    std::vector<f_t> original_z;
    simplex::uncrush_dual_solution(original_problem_,
                                   original_lp_,
                                   root_relax_soln_.y,
                                   root_relax_soln_.z,
                                   original_dual,
                                   original_z);
    settings_.set_simplex_solution_callback(
      original_x, original_dual, compute_user_objective(original_lp_, root_objective_));
  }

  std::vector<i_t> fractional;
  i_t num_fractional = fractional_variables(settings_, root_relax_soln_.x, var_types_, fractional);

  cut_info_t<i_t, f_t> cut_info;

  if (num_fractional == 0) {
    if (settings_.benchmark_info_ptr != nullptr) {
      f_t v = compute_user_objective(original_lp_, root_objective_);
      settings_.benchmark_info_ptr->root_lp_no_cuts   = v;
      settings_.benchmark_info_ptr->root_lp_with_cuts = v;
    }
    set_solution_at_root(solution, cut_info);
    return mip_status_t::OPTIMAL;
  }

  lp_settings.concurrent_halt =
    settings_.concurrent_halt ? settings_.concurrent_halt : &node_concurrent_halt_;
  reduced_cost_bounds_t<i_t, f_t> reduced_cost_bounds(original_lp_.num_cols);
  reduced_cost_bounds.update_reduced_cost_bounds(
    original_lp_, settings_, var_types_, root_objective_, root_relax_soln_.z, root_vstatus_);
  settings_.log.debug("New reduced cost objective %e (current %e)\n",
                      reduced_cost_bounds.get_max_objective(),
                      upper_bound_.load(std::memory_order::relaxed));
  if (settings_.primal_degenerate_pivots != 0) {
    pivot_to_improve_reduced_cost_strengthening(original_lp_,
                                                lp_settings,
                                                basic_list,
                                                nonbasic_list,
                                                root_vstatus_,
                                                root_relax_soln_,
                                                basis_update,
                                                var_types_,
                                                Arow_,
                                                exploration_stats_.start_time,
                                                root_objective_,
                                                root_relax_work_estimate_,
                                                reduced_cost_bounds);
  }
  settings_.log.debug("After pivoting: new reduced cost objective %e (current %e)\n",
                      reduced_cost_bounds.get_max_objective(),
                      upper_bound_.load(std::memory_order::relaxed));

  f_t pivot_out_integer_variables_start_time = tic();
  i_t num_integer_increased                  = 0;
  const f_t integer_pivot_work_limit =
    root_relax_work_estimate_ > 0 && std::isfinite(root_relax_work_estimate_)
      ? 0.25 * root_relax_work_estimate_
      : 0.0;
  if (settings_.dual_degenerate_pivots != 0 &&
      root_integer_pivot_work_ < integer_pivot_work_limit) {
    f_t integer_pivot_work = 0.0;
    num_integer_increased =
      pivot_out_integer_variables(original_lp_,
                                  lp_settings,
                                  new_slacks_,
                                  var_types_,
                                  exploration_stats_.start_time,
                                  root_relax_work_estimate_,
                                  integer_pivot_work_limit - root_integer_pivot_work_,
                                  basic_list,
                                  nonbasic_list,
                                  root_vstatus_,
                                  root_relax_soln_,
                                  basis_update,
                                  num_fractional,
                                  fractional,
                                  integer_pivot_work);
    root_integer_pivot_work_ += integer_pivot_work;
    if (num_integer_increased > 0) {
      integer_pivots_.fetch_add(num_integer_increased, std::memory_order::relaxed);
    }
  }
  if (num_integer_increased > 0) {
    settings_.log.printf("Pivoted out %d integer variables in %.2f seconds\n",
                         num_integer_increased,
                         toc(pivot_out_integer_variables_start_time));
  }

  if (settings_.dual_degenerate_feasibility_pump != 0) {
    const bool saved_logging = lp_settings.log.log;
    lp_settings.log.log      = settings_.log.log;
    dual_degenerate_feasibility_pump(original_lp_,
                                     lp_settings,
                                     var_types_,
                                     edge_norms_,
                                     root_relax_work_estimate_,
                                     exploration_stats_.start_time,
                                     basic_list,
                                     nonbasic_list,
                                     root_vstatus_,
                                     root_relax_soln_,
                                     basis_update,
                                     num_fractional,
                                     fractional);
    lp_settings.log.log = saved_logging;
  }

  if (settings_.received_halt_signal()) {
    solver_status_ = mip_status_t::HALT;
    set_final_solution(solution, root_objective_);
    return solver_status_;
  }

  if (toc(exploration_stats_.start_time) >= settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    set_final_solution(solution, root_objective_);
    return solver_status_;
  }

  if (num_fractional != 0 && settings_.max_cut_passes > 0) { print_table_header(); }
  is_running_ = true;

  cut_pool_t<i_t, f_t> cut_pool(original_lp_.num_cols, settings_);
  cut_generation_t<i_t, f_t> cut_generation(cut_pool,
                                            original_lp_,
                                            settings_,
                                            Arow_,
                                            new_slacks_,
                                            var_types_,
                                            original_problem_,
                                            probing_implied_bound_,
                                            clique_table_,
                                            clique_signal);

  std::vector<f_t> saved_solution;
#ifdef CHECK_CUTS_AGAINST_SAVED_SOLUTION
  read_saved_solution_for_cut_verification(original_lp_, settings_, saved_solution);
#endif

  f_t last_upper_bound     = std::numeric_limits<f_t>::infinity();
  f_t last_objective       = root_objective_;
  f_t root_relax_objective = root_objective_;

  // Publish the no-cuts root LP value once. The with-cuts companion is
  // published below after the cut loop terminates. Both go to the
  // benchmark_info_t so callers (run_mip.cpp) can compute
  // gap-closed-by-cuts without instrumenting the cut loop directly.
  if (settings_.benchmark_info_ptr != nullptr) {
    settings_.benchmark_info_ptr->root_lp_no_cuts =
      compute_user_objective(original_lp_, root_relax_objective);
  }

  f_t cut_generation_start_time = tic();
  i_t cut_pool_size             = 0;
  lp_settings.inside_mip        = 1;

  for (i_t cut_pass = 0; cut_pass < settings_.max_cut_passes; cut_pass++) {
    if (toc(exploration_stats_.start_time) >= settings_.time_limit) {
      solver_status_ = mip_status_t::TIME_LIMIT;
      set_final_solution(solution, root_objective_);
      if (settings_.benchmark_info_ptr != nullptr) {
        settings_.benchmark_info_ptr->cut_generation_time_sec = toc(cut_generation_start_time);
      }
      return solver_status_;
    }

    if (num_fractional == 0) {
      if (settings_.benchmark_info_ptr != nullptr) {
        settings_.benchmark_info_ptr->root_lp_with_cuts =
          compute_user_objective(original_lp_, root_objective_);
      }

      set_solution_at_root(solution, cut_info);

      if (settings_.benchmark_info_ptr != nullptr) {
        settings_.benchmark_info_ptr->cut_generation_time_sec = toc(cut_generation_start_time);
      }
      return mip_status_t::OPTIMAL;
    }

    f_t user_obj =
      compute_user_objective(original_lp_, upper_bound_.load(std::memory_order::relaxed));
    f_t user_lower = compute_user_objective(original_lp_, root_objective_);
    f_t abs_gap    = compute_user_abs_gap(
      original_lp_, upper_bound_.load(std::memory_order::relaxed), root_objective_);
    f_t rel_gap = user_relative_gap(user_obj, user_lower);

    if (abs_gap <= settings_.absolute_mip_gap_tol || rel_gap <= settings_.relative_mip_gap_tol) {
      if (settings_.benchmark_info_ptr != nullptr) {
        settings_.benchmark_info_ptr->root_lp_with_cuts =
          compute_user_objective(original_lp_, root_objective_);
      }

      solver_status_ = mip_status_t::OPTIMAL;
      set_final_solution(solution, root_objective_);

      if (settings_.benchmark_info_ptr != nullptr) {
        settings_.benchmark_info_ptr->cut_generation_time_sec = toc(cut_generation_start_time);
      }
      return mip_status_t::OPTIMAL;
    }

    launch_root_heuristics(original_lp_,
                           root_relax_soln_,
                           fractional,
                           basic_list,
                           nonbasic_list,
                           basis_update,
                           cut_pass,
                           root_heuristics);

    cut_pass_action_t cut_pass_action = do_cut_pass(cut_pass,
                                                    solution,
                                                    num_fractional,
                                                    fractional,
                                                    cut_generation,
                                                    basis_update,
                                                    basic_list,
                                                    nonbasic_list,
                                                    variable_bounds,
                                                    cut_pool,
                                                    cut_info,
                                                    lp_settings,
                                                    original_rows,
                                                    last_upper_bound,
                                                    last_objective,
                                                    root_relax_objective,
                                                    reduced_cost_bounds,
                                                    cut_pool_size,
                                                    saved_solution);

    mutex_upper_.lock();
    if (incumbent_.has_incumbent && incumbent_.x.size() != original_lp_.num_cols) {
      std::vector<f_t> uncrushed_incumbent;
      uncrush_primal_solution(original_problem_, original_lp_, incumbent_.x, uncrushed_incumbent);
      crush_primal_solution(
        original_problem_, original_lp_, uncrushed_incumbent, new_slacks_, incumbent_.x);
    }
    mutex_upper_.unlock();

    if (cut_pass_action == cut_pass_action_t::RETURN) {
      if (settings_.benchmark_info_ptr != nullptr) {
        settings_.benchmark_info_ptr->cut_generation_time_sec = toc(cut_generation_start_time);
      }
      assert(solver_status_ != mip_status_t::UNSET);

      root_heuristics.stop_and_sync();
      mutex_upper_.lock();
      if (incumbent_.has_incumbent && incumbent_.x.size() != original_lp_.num_cols) {
        std::vector<f_t> uncrushed_incumbent;
        uncrush_primal_solution(original_problem_, original_lp_, incumbent_.x, uncrushed_incumbent);
        crush_primal_solution(
          original_problem_, original_lp_, uncrushed_incumbent, new_slacks_, incumbent_.x);
      }
      mutex_upper_.unlock();

      if (solver_status_ == mip_status_t::OPTIMAL && num_fractional == 0) {
        set_solution_at_root(solution, cut_info);
      }
      f_t lower_bound = solver_status_ == mip_status_t::INFEASIBLE ? inf : root_objective_;
      set_final_solution(solution, lower_bound);

      return solver_status_;
    }

    if (cut_pass_action == cut_pass_action_t::BREAK) { break; }
  }

  // Publish the post-cuts root LP value.
  if (settings_.benchmark_info_ptr != nullptr) {
    settings_.benchmark_info_ptr->root_lp_with_cuts =
      compute_user_objective(original_lp_, root_objective_);
  }

  print_cut_info(settings_, cut_info);
  f_t cut_generation_time = toc(cut_generation_start_time);
  // Publish cut-generation time for reporting.
  if (settings_.benchmark_info_ptr != nullptr) {
    settings_.benchmark_info_ptr->cut_generation_time_sec = cut_generation_time;
  }
  if (cut_info.has_cuts()) {
    settings_.log.printf("Root cut passes time: %.2f seconds\n", cut_generation_time);
    settings_.log.printf("Cut pool size  : %d\n", cut_pool_size);
    settings_.log.printf("Size with cuts : %d constraints, %d variables, %d nonzeros\n",
                         original_lp_.num_rows,
                         original_lp_.num_cols,
                         original_lp_.A.col_start[original_lp_.A.n]);
  } else {
    settings_.log.printf("\n");
  }

  // Stops the root heuristics and clear the associated data
  root_heuristics.stop_and_sync();

  if (toc(exploration_stats_.start_time) > settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    set_final_solution(solution, root_objective_);
    return solver_status_;
  }

  set_uninitialized_steepest_edge_norms(original_lp_, basic_list, edge_norms_);

  pc_.resize(original_lp_.num_cols);
  pc_.Arow = Arow_;

  // Stop extending the cliques, so the table is ready to be used in bound propagation
  if (clique_table_ != nullptr && !clique_table_->ready.load(std::memory_order_acquire)) {
    signal_extend_cliques_.store(true, std::memory_order_release);
  }

  if (!has_initial_pseudocost_) {
    raft::common::nvtx::range scope_sb("BB::strong_branching");
    strong_branching<i_t, f_t>(original_lp_,
                               settings_,
                               exploration_stats_.start_time,
                               new_slacks_,
                               var_types_,
                               root_relax_soln_,
                               fractional,
                               root_objective_,
                               upper_bound_,
                               root_vstatus_,
                               edge_norms_,
                               basic_list,
                               nonbasic_list,
                               basis_update,
                               symmetry_,
                               pc_);
  }

  if (settings_.received_halt_signal()) {
    solver_status_ = mip_status_t::HALT;
    set_final_solution(solution, root_objective_);
    return solver_status_;
  }

  if (toc(exploration_stats_.start_time) > settings_.time_limit) {
    solver_status_ = mip_status_t::TIME_LIMIT;
    set_final_solution(solution, root_objective_);
    return solver_status_;
  }

  if (settings_.reduced_cost_strengthening >= 2 &&
      (upper_bound_.load(std::memory_order::relaxed) < last_upper_bound ||
       upper_bound_.load(std::memory_order::relaxed) <= reduced_cost_bounds.get_max_objective())) {
    std::vector<f_t> lower_bounds = original_lp_.lower;
    std::vector<f_t> upper_bounds = original_lp_.upper;
    i_t num_changed               = reduced_cost_bounds.update_bounds_from_new_incumbent(
      original_lp_,
      settings_,
      root_relax_soln_,
      root_objective_,
      upper_bound_.load(std::memory_order::relaxed),
      var_types_,
      lower_bounds,
      upper_bounds);
    if (num_changed > 0) {
      settings_.log.printf("Updated %d integer bounds using reduced cost strengthening\n",
                           num_changed);
    }
    mutex_original_lp_.lock();
    original_lp_.lower = lower_bounds;
    original_lp_.upper = upper_bounds;
    mutex_original_lp_.unlock();
    if (num_changed > 0) {
      mutex_original_lp_.lock();
      original_lp_.lower = lower_bounds;
      original_lp_.upper = upper_bounds;
      bool feasible      = full_bound_strengthening(Arow_, var_types_, settings_, original_lp_);
      mutex_original_lp_.unlock();
      if (!feasible) {
        settings_.log.printf("Bound strengthening failed\n");
        // We had a feasible integer solution, but bound strengthening thinks we are infeasible.
        solver_status_ = mip_status_t::NUMERICAL;
        set_final_solution(solution, root_objective_);
        return solver_status_;
      }
      // Go through and check the fractional variables and remove any that are now fixed to their
      // bounds
      std::vector<i_t> to_remove(fractional.size(), 0);
      i_t num_to_remove = 0;
      for (i_t k = 0; k < fractional.size(); k++) {
        const i_t j = fractional[k];
        if (std::abs(original_lp_.upper[j] - original_lp_.lower[j]) < settings_.fixed_tol) {
          to_remove[k] = 1;
          num_to_remove++;
        }
      }
      if (num_to_remove > 0) {
        std::vector<i_t> new_fractional;
        new_fractional.reserve(fractional.size() - num_to_remove);
        for (i_t k = 0; k < fractional.size(); k++) {
          if (!to_remove[k]) { new_fractional.push_back(fractional[k]); }
        }
        fractional     = new_fractional;
        num_fractional = fractional.size();
      }
    }
  }

  // Choose variable to branch on
  i_t branch_var = pc_.variable_selection(fractional, root_relax_soln_.x);

  search_tree_.root      = std::move(mip_node_t<i_t, f_t>(root_objective_, root_vstatus_));
  search_tree_.num_nodes = 0;
  search_tree_.graphviz_node(settings_.log, &search_tree_.root, "lower bound", root_objective_);
  search_tree_.branch(&search_tree_.root,
                      branch_var,
                      root_relax_soln_.x[branch_var],
                      num_fractional,
                      root_vstatus_,
                      original_lp_,
                      log);

  if (symmetry_ != nullptr) {
    i_t removed =
      symmetry_->generators.template prune_by_bounds<f_t>(original_lp_.lower, original_lp_.upper);
    if (removed > 0) {
      symmetry_->num_generators = symmetry_->generators.num_generators();
      settings_.log.printf(
        "Pruned %d generators invalidated by root-level bound tightening, %d remain\n",
        removed,
        symmetry_->num_generators);
    }
  }

  settings_.log.printf("Exploring the B&B tree using %d threads\n\n", settings_.num_threads);

  exploration_stats_.nodes_explored         = 0;
  exploration_stats_.nodes_unexplored       = 2;
  exploration_stats_.nodes_since_last_log   = 0;
  exploration_stats_.last_log               = tic();
  exploration_stats_.report_solver_progress = true;
  min_node_queue_size_                      = 20;

  print_table_header();

#pragma omp taskgroup
  {
    if (settings_.deterministic) {
      run_deterministic_coordinator(Arow_);
    } else {
      const auto& params = settings_.mip_hyper_params;

      const i_t num_workers        = settings_.num_threads;
      const i_t num_bfs_workers    = std::max(num_workers * params.bnb_bfs_workers_ratio, 1.0);
      const i_t num_submip_workers = std::max(num_workers * params.bnb_submip_workers_ratio, 1.0);
      const i_t num_diving_workers = std::max(num_workers * params.bnb_diving_workers_ratio, 1.0);
      bfs_worker_pool_.init(num_bfs_workers,
                            original_lp_,
                            Arow_,
                            var_types_,
                            symmetry_,
                            &probing_implied_bound_,
                            clique_table_.get(),
                            settings_,
                            pc_,
                            root_relax_soln_.x,
                            edge_norms_,
                            new_slacks_,
                            seed_generator_);
      submip_worker_pool_.init(num_submip_workers,
                               original_lp_,
                               Arow_,
                               var_types_,
                               symmetry_,
                               &probing_implied_bound_,
                               clique_table_.get(),
                               settings_,
                               pc_,
                               root_relax_soln_.x,
                               edge_norms_,
                               new_slacks_,
                               seed_generator_);

      diving_worker_pool_.init(num_diving_workers,
                               original_lp_,
                               Arow_,
                               var_types_,
                               symmetry_,
                               &probing_implied_bound_,
                               clique_table_.get(),
                               settings_,
                               pc_,
                               root_relax_soln_.x,
                               edge_norms_,
                               new_slacks_,
                               seed_generator_);

      active_submip_solvers_mutex_.lock();
      active_submip_solvers_.assign(num_submip_workers, nullptr);
      active_submip_solvers_mutex_.unlock();

      bfs_worker_t<i_t, f_t>* initial_worker = bfs_worker_pool_.pop_idle_worker();
      node_queue_t<i_t, f_t>& node_queue     = initial_worker->node_queue;
      node_queue.push_lockfree(search_tree_.root.get_down_child());
      node_queue.push_lockfree(search_tree_.root.get_up_child());
      initial_worker->lower_bound = initial_worker->node_queue.get_lower_bound();
      initial_worker->set_active();
      best_first_search_with(initial_worker);
    }
  }  // Implicit barrier for all tasks created within the group (RINS, B&B workers)

  is_running_ = false;
  settings_.log.printf("\n");

  // Compute final lower bound
  f_t lower_bound;
  if (deterministic_mode_enabled_) {
    lower_bound    = deterministic_compute_lower_bound();
    solver_status_ = deterministic_global_termination_status_;
  } else {
    lower_bound = lower_bound_numerical_;

    for (int i = 0; i < bfs_worker_pool_.size(); ++i) {
      bfs_worker_t<i_t, f_t>* worker = bfs_worker_pool_[i];

      // We need to clear the queue and use the info in the search tree for the lower bound
      while (worker->node_queue.best_first_queue_size() > 0 &&
             worker->node_queue.get_lower_bound() > upper_bound_.load(std::memory_order::relaxed)) {
        mip_node_t<i_t, f_t>* start_node = worker->node_queue.pop();
        // This node was put on the heap earlier but its lower bound is now greater than the
        // current upper bound
        search_tree_.graphviz_node(settings_.log, start_node, "cutoff", start_node->lower_bound);
        start_node->set_status(node_status_t::FATHOMED);
        --exploration_stats_.nodes_unexplored;
      }

      lower_bound = std::min(lower_bound, worker->node_queue.get_lower_bound());
    }

    if (!std::isfinite(lower_bound)) { lower_bound = search_tree_.root.lower_bound; }
  }

  DEBUG_SUBMIP("RINS: success={}, infeasible={}, empty={}, calls={}",
               rins_stats_.total_success.load(std::memory_order::relaxed),
               rins_stats_.total_infeasible.load(std::memory_order::relaxed),
               rins_stats_.total_empty.load(std::memory_order::relaxed),
               rins_stats_.total_calls.load(std::memory_order::relaxed));

  DEBUG_SUBMIP("RENS: success={}, infeasible={}, empty={}, calls={}",
               rens_stats_.total_success.load(std::memory_order::relaxed),
               rens_stats_.total_infeasible.load(std::memory_order::relaxed),
               rens_stats_.total_empty.load(std::memory_order::relaxed),
               rens_stats_.total_calls.load(std::memory_order::relaxed));

  set_final_solution(solution, lower_bound);
  return solver_status_;
}

// ============================================================================
//  Deterministic implementation
// ============================================================================

// The deterministic BSP model is based on letting independent workers execute during virtual time
// intervals, and exchange data during serialized interval sync points.
/*

Work Units:   0                              0.5                              1.0
              │                               │                                │
              │◄──────── Horizon 0 ──────────►│◄───────── Horizon 1 ──────────►│
              │                               │                                │
══════════════╪═══════════════════════════════╪════════════════════════════════╪════
              │                               │                                │
              │                        ┌──────────────┐                  ┌──────────────┐
 BFS Worker 0 │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │              │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │              │
 ├ plunge     │  explore nodes         │              │  explore nodes   │              │
 │  stack     │  emit events (wut)     │              │  emit events     │              │
 ├ backlog    │                        │   SYNC S1    │                  │   SYNC S2    │
 │  heap      │                        │              │                  │              │
 ├ PC snap    │                        │ • Sort by    │                  │ • Sort by    │
 ├ events[]   │                        │   (wut, w,   │                  │   (wut, w,   │
 └ solutions[]│                        │    seq)      │                  │    seq)      │
──────────────┼────────────────────────│ • Replay     │──────────────────│ • Replay     │
              │                        │ • Merge PC   │                  │ • Merge PC   │
 BFS Worker 1 │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │ • Merge sols │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │ • Merge sols │
 ├ plunge     │  explore nodes         │ • Prune      │  explore nodes   │ • Prune      │
 │  stack     │  emit events (wut)     │ • Balance    │  emit events     │ • Balance    │
 ├ backlog    │                        │ • Assign     │                  │ • Assign     │
 │  heap      │                        │ • Snapshot   │                  │ • Snapshot   │
 ├ PC snap    │                        │              │                  │              │
 ├ events[]   │                        │ [38779ebd]   │                  │ [2ad65699]   │
 └ solutions[]│                        │              │                  │              │
──────────────┼────────────────────────│              │──────────────────│              │
              │                        │              │                  │              │
 Diving D0    │ ░░░░░░░░░░░░░░░░░░░░░░ │              │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │              │
 ├ dive_queue │  (waiting)             │              │  dive, find sols │              │
 ├ PC snap    │                        │              │                  │              │
 ├ incumbent  │                        │              │                  │              │
 │  snap      │                        │              │                  │              │
 ├ pc_updates │                        │              │                  │              │
 └ solutions[]│                        │              │                  │              │
──────────────┼────────────────────────│              │──────────────────│              │
              │                        │              │                  │              │
 Diving D1    │ ░░░░░░░░░░░░░░░░░░░░░░ │              │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │              │
 ├ dive_queue │  (waiting)             │              │  dive, find sols │              │
 ├ PC snap    │                        │              │                  │              │
 ├ incumbent  │                        └──────────────┘                  └──────────────┘
 │  snap      │
 ├ pc_updates │
 └ solutions[]│
══════════════╪═══════════════════════════════════════════════════════════════════════════
              │
              ▼
──────────────────────────────────────────────────────────────────────────────────────────►
                                                                        Work Unit Time

Legend:  ▓▓▓ = actively working    ░░░ = waiting at barrier    [hash] = state hash for
verification wut = work unit timestamp    PC = pseudo-costs    snap = snapshot (local copy)

*/

/* Glossary for B&B Determinism:

Tree Update Policy:
  Class implementing the determinism_base_policy_t interface,
  specifying operations to be executed based on the outcomes of the current node
  in order to unify the deterministic and nondeterministic codepaths.
Worker Pool:
  Static structure containing worker types for deterministic B&B,
  with a 1thread:1worker mapping.
Work Unit Scheduler:
  Class orchestrating the deterministic workers, handling periodic synchronization
  after a set amount of work unit time is elapsed.
Snapshots:
  Local copy of the global state of the solver (incumbent, pseudocosts, upper bound)
  renewed after every sync step in the deterministic codepath
  in order to ensure deterministic playback
  Local snapshots are updated by their respective worker within a horizon,
  and then merged during the sync step, and broadcast to workers for the next horizon.
Producer:
  Independent thread which produces heuristic solutions without depending on the B&B state.
  Therefore, its synchronization requirements are more lax: it can run "ahead" of B&B safely.
Determinism Sync Callback:
  Function that is executed serially (by a single thread) at each synchronization point
  of the determinism codepath. Equivalent to the OpenMP 'single' directive.
Event / BB Event:
  Event susceptible of modifying the global state, recorded within each horizon to be
  sorted and replayed at the sync callback in order to update the global state serially.
Packed Id:
  Unique representation of a node from its <worker_id, seq_id> tuple, packed as a 64bit integer.
Producer Sync:
  Synchronization point ensuring the produced is never running "in the past" wrt B&B.
  Producing solutions in the past would break determinism, therefore this unidirectional sync
ensures no such thing can occur. Instrumentation Aggregator: Collects multiple instrument vectors
into a single aggregation point for estimating work from memory operations. Worker Context: Object
representing the "context" (e.g.: the worker) that should register the amount of work recorded There
is a 1context:1worker mapping. The Work Unit Scheduler registers such contexts and ensure they
remained synchronized together. Queued Integer Solutions: New integer solutions found within
horizons are queued with a work unit timestamp, in order to be sorted and played in order during the
sync callback. Creation Sequence: In nondeterministic mode, a single global atomic integer is used
to generate sequential IDs for the nodes. Since this is a global atomic, it is inherently
nondeterministic. To fix this, in deterministic mode, nodes are addressed by a tuple <worker_id,
seq_id>
  where "worker_id" is the ID of the worker that created this node, and "seq_id" is a sequential ID
local to the worker.\ This sequential ID is similar in principle to the global atomic ID sequence of
the nondeterminsitic mode but since it is local to each worker, it is updated serially and thus is
deterministic. worker IDs are unique, and sequence IDs are unique to their workers, therefor
  <worker_id, seq_id> is a globally unique node identifier.
Pseudocost Update:
  Each worker updates its local pseudocosts when branching. These updates are queued within
horizons. During the horizon sync, these updates are all played in order, and the newly updated
global pseudocosts are broadcast to the worker's pseudocost snapshots for the coming horizon.

*/

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::run_deterministic_coordinator(const csr_matrix_t<i_t, f_t>& Arow)
{
  raft::common::nvtx::range scope("BB::deterministic_coordinator");

  deterministic_horizon_step_ = 0.50;

  // Compute worker counts using the same formula as reliability-branching scheduler
  const i_t num_workers        = settings_.num_threads;
  const i_t num_bfs_workers    = std::max(num_workers / 2, 1);
  const i_t num_diving_workers = num_workers - num_bfs_workers;

  deterministic_mode_enabled_              = true;
  deterministic_current_horizon_           = deterministic_horizon_step_;
  deterministic_horizon_number_            = 0;
  deterministic_global_termination_status_ = mip_status_t::UNSET;

  deterministic_workers_ =
    std::make_unique<deterministic_bfs_worker_pool_t<i_t, f_t>>(num_bfs_workers,
                                                                original_lp_,
                                                                Arow,
                                                                var_types_,
                                                                settings_,
                                                                pc_,
                                                                root_relax_soln_.x,
                                                                edge_norms_,
                                                                new_slacks_,
                                                                seed_generator_);

  if (num_diving_workers > 0) {
    // Extract diving types from search_strategies (skip BEST_FIRST at index 0)
    std::vector<search_strategy_t> diving_types;
    get_diving_heuristic_list(settings_.mip_hyper_params, diving_types);

    if (!diving_types.empty()) {
      deterministic_diving_workers_ =
        std::make_unique<deterministic_diving_worker_pool_t<i_t, f_t>>(num_diving_workers,
                                                                       diving_types,
                                                                       original_lp_,
                                                                       Arow,
                                                                       var_types_,
                                                                       settings_,
                                                                       pc_,
                                                                       root_relax_soln_.x,
                                                                       edge_norms_,
                                                                       new_slacks_,
                                                                       seed_generator_);
    }
  }

  deterministic_scheduler_ = std::make_unique<work_unit_scheduler_t>(deterministic_horizon_step_);

  scoped_context_registrations_t context_registrations(*deterministic_scheduler_);
  for (auto& worker : *deterministic_workers_) {
    context_registrations.add(worker.work_context);
    worker.domain_propagation.implied_bounds = &probing_implied_bound_;
    worker.domain_propagation.clique_table   = clique_table_.get();
  }
  if (deterministic_diving_workers_) {
    for (auto& worker : *deterministic_diving_workers_) {
      context_registrations.add(worker.work_context);
      worker.domain_propagation.implied_bounds = &probing_implied_bound_;
      worker.domain_propagation.clique_table   = clique_table_.get();
    }
  }

  int actual_diving_workers =
    deterministic_diving_workers_ ? (int)deterministic_diving_workers_->size() : 0;
  settings_.log.printf(
    "Deterministic Mode: %d BFS workers + %d diving workers, horizon step = %.2f work "
    "units\n",
    num_bfs_workers,
    actual_diving_workers,
    deterministic_horizon_step_);

  search_tree_.root.get_down_child()->origin_worker_id = -1;
  search_tree_.root.get_down_child()->creation_seq     = 0;
  search_tree_.root.get_up_child()->origin_worker_id   = -1;
  search_tree_.root.get_up_child()->creation_seq       = 1;

  (*deterministic_workers_)[0].enqueue_node(search_tree_.root.get_down_child());
  (*deterministic_workers_)[1 % num_bfs_workers].enqueue_node(search_tree_.root.get_up_child());

  deterministic_scheduler_->set_sync_callback([this](double) { deterministic_sync_callback(); });

  std::vector<f_t> incumbent_snapshot;
  if (incumbent_.has_incumbent) { incumbent_snapshot = incumbent_.x; }

  deterministic_broadcast_snapshots(*deterministic_workers_, incumbent_snapshot);
  if (deterministic_diving_workers_) {
    deterministic_broadcast_snapshots(*deterministic_diving_workers_, incumbent_snapshot);
  }

  const int total_thread_count = num_bfs_workers + num_diving_workers;

#pragma omp parallel num_threads(total_thread_count)
  {
    int thread_id = omp_get_thread_num();
    if (thread_id < num_bfs_workers) {
      auto& worker          = (*deterministic_workers_)[thread_id];
      f_t worker_start_time = tic();
      run_deterministic_bfs_loop(worker, search_tree_);
      worker.total_runtime += toc(worker_start_time);
    } else {
      int diving_id         = thread_id - num_bfs_workers;
      auto& worker          = (*deterministic_diving_workers_)[diving_id];
      f_t worker_start_time = tic();
      run_deterministic_diving_loop(worker);
      worker.total_runtime += toc(worker_start_time);
    }
  }

  settings_.log.printf("\n");
  settings_.log.printf("BFS Worker Statistics:\n");
  settings_.log.printf(
    "  Worker |  Nodes  | Branched | Pruned | Infeas. | IntSol | Assigned |  Clock   | "
    "Sync%% | NoWork\n");
  settings_.log.printf(
    "  "
    "-------+---------+----------+--------+---------+--------+----------+----------+-------+-------"
    "\n");
  for (const auto& worker : *deterministic_workers_) {
    double sync_time    = worker.work_context.total_sync_time;
    double total_time   = worker.total_runtime;  // Already includes sync time
    double sync_percent = (total_time > 0) ? (100.0 * sync_time / total_time) : 0.0;
    settings_.log.printf("  %6d | %7d | %8d | %6d | %7d | %6d | %8d | %7.3fs | %4.1f%% | %5.2fs\n",
                         worker.worker_id,
                         worker.total_nodes_processed,
                         worker.total_nodes_branched,
                         worker.total_nodes_pruned,
                         worker.total_nodes_infeasible,
                         worker.total_integer_solutions,
                         worker.total_nodes_assigned,
                         total_time,
                         std::min(99.9, sync_percent),
                         worker.total_nowork_time);
  }

  // Print diving worker statistics
  if (deterministic_diving_workers_ && deterministic_diving_workers_->size() > 0) {
    settings_.log.printf("\n");
    settings_.log.printf("Diving Worker Statistics:\n");
    settings_.log.printf("  Worker |  Type  |  Dives  | Nodes  | IntSol |  Clock   | NoWork\n");
    settings_.log.printf("  -------+--------+---------+--------+--------+----------+-------\n");
    for (const auto& worker : *deterministic_diving_workers_) {
      const char* type_str = "???";
      switch (worker.diving_type) {
        case search_strategy_t::PSEUDOCOST_DIVING: type_str = "PC"; break;
        case search_strategy_t::LINE_SEARCH_DIVING: type_str = "LS"; break;
        case search_strategy_t::GUIDED_DIVING: type_str = "GD"; break;
        case search_strategy_t::COEFFICIENT_DIVING: type_str = "CD"; break;
        default: break;
      }
      settings_.log.printf("  %6d | %6s | %7d | %6d | %6d | %7.3fs | %5.2fs\n",
                           worker.worker_id,
                           type_str,
                           worker.total_dives,
                           worker.total_nodes_explored,
                           worker.total_integer_solutions,
                           worker.total_runtime,
                           worker.total_nowork_time);
    }
  }

  if (producer_sync_.num_producers() > 0 || producer_wait_count_ > 0) {
    double avg_wait =
      (producer_wait_count_ > 0) ? total_producer_wait_time_ / producer_wait_count_ : 0.0;
    settings_.log.printf("Producer Sync Statistics:\n");
    settings_.log.printf(
      "  Producers: %zu, Syncs: %d\n", producer_sync_.num_producers(), producer_wait_count_);
    settings_.log.printf("  Total wait: %.3fs, Avg: %.4fs, Max: %.4fs\n",
                         total_producer_wait_time_,
                         avg_wait,
                         max_producer_wait_time_);
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::run_deterministic_bfs_loop(
  deterministic_bfs_worker_t<i_t, f_t>& worker, search_tree_t<i_t, f_t>& search_tree)
{
  raft::common::nvtx::range scope("BB::worker_loop");

  while (deterministic_global_termination_status_ == mip_status_t::UNSET) {
    if (worker.has_work()) {
      mip_node_t<i_t, f_t>* node = worker.dequeue_node();
      if (node == nullptr) { continue; }

      worker.current_node = node;

      f_t upper_bound = worker.local_upper_bound;
      if (node->lower_bound > upper_bound) {
        worker.current_node = nullptr;
        worker.record_fathomed(node, node->lower_bound);
        node->set_status(node_status_t::FATHOMED);
        --exploration_stats_.nodes_unexplored;
        continue;
      }

      bool is_child             = (node->parent == worker.last_solved_node);
      worker.recompute_basis    = !is_child;
      const size_t domain_start = worker.domain_propagation.size();

      node_status_t status = solve_node_deterministic(worker, node, search_tree);

      if (status == node_status_t::PENDING) {
        // Undo the branching of this node, so the retry applies it again on the parent's domain.
        if (is_child && worker.domain_propagation.size() > domain_start) {
          worker.backtrack_bound_changes();
        }
        deterministic_scheduler_->wait_for_next_sync(worker.work_context);
        continue;
      }

      // A node without children is freed by the search tree, so it cannot be the parent of the next
      // node.
      worker.last_solved_node = status == node_status_t::HAS_CHILDREN ? node : nullptr;

      worker.current_node = nullptr;
      continue;
    }

    // No work - advance to sync point to participate in barrier
    f_t nowork_start = tic();
    deterministic_scheduler_->wait_for_next_sync(worker.work_context);
    worker.total_nowork_time += toc(nowork_start);
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_sync_callback()
{
  raft::common::nvtx::range scope("BB::deterministic_sync_callback");

  ++deterministic_horizon_number_;
  double horizon_end = deterministic_current_horizon_;

  double wait_start = tic();
  producer_sync_.wait_for_producers(horizon_end);
  double wait_time = toc(wait_start);
  total_producer_wait_time_ += wait_time;
  max_producer_wait_time_ = std::max(max_producer_wait_time_, wait_time);
  ++producer_wait_count_;

  work_unit_context_.global_work_units_elapsed = horizon_end;

  bb_event_batch_t<i_t, f_t> all_events = deterministic_workers_->collect_and_sort_events();

  deterministic_sort_replay_events(all_events);

  // deterministic_prune_worker_nodes_vs_incumbent();

  deterministic_collect_diving_solutions_and_update_pseudocosts();

  for (auto& worker : *deterministic_workers_) {
    worker.integer_solutions.clear();
  }
  if (deterministic_diving_workers_) {
    for (auto& worker : *deterministic_diving_workers_) {
      worker.integer_solutions.clear();
    }
  }

  deterministic_populate_diving_heap();

  deterministic_assign_diving_nodes();

  deterministic_balance_worker_loads();

  uint32_t state_hash = 0;
  {
    std::vector<uint64_t> state_data;
    state_data.push_back(static_cast<uint64_t>(exploration_stats_.nodes_explored));
    state_data.push_back(static_cast<uint64_t>(exploration_stats_.nodes_unexplored));
    f_t ub = upper_bound_.load(std::memory_order::relaxed);
    f_t lb = deterministic_compute_lower_bound();
    state_data.push_back(std::bit_cast<uint64_t>(ub));
    state_data.push_back(std::bit_cast<uint64_t>(lb));

    for (auto& worker : *deterministic_workers_) {
      if (worker.current_node != nullptr) {
        state_data.push_back(worker.current_node->get_id_packed());
      }
      for (auto* node : worker.plunge_stack) {
        state_data.push_back(node->get_id_packed());
      }
      for (auto* node : worker.backlog.data()) {
        state_data.push_back(node->get_id_packed());
      }
    }

    if (deterministic_diving_workers_) {
      for (auto& diving_worker : *deterministic_diving_workers_) {
        for (const auto& dive_entry : diving_worker.dive_queue) {
          state_data.push_back(dive_entry.node.get_id_packed());
        }
      }
    }

    state_hash = cuopt::compute_hash(state_data);
    state_hash ^= pc_.compute_state_hash();
  }

  deterministic_current_horizon_ += deterministic_horizon_step_;

  std::vector<f_t> incumbent_snapshot;
  if (incumbent_.has_incumbent) { incumbent_snapshot = incumbent_.x; }

  deterministic_broadcast_snapshots(*deterministic_workers_, incumbent_snapshot);
  if (deterministic_diving_workers_) {
    deterministic_broadcast_snapshots(*deterministic_diving_workers_, incumbent_snapshot);
  }

  f_t lower_bound = deterministic_compute_lower_bound();
  f_t upper_bound = upper_bound_.load(std::memory_order::relaxed);
  f_t user_obj    = compute_user_objective(original_lp_, upper_bound);
  f_t user_lower  = compute_user_objective(original_lp_, lower_bound);
  f_t abs_gap     = compute_user_abs_gap(original_lp_, upper_bound, lower_bound);
  f_t rel_gap     = user_relative_gap(user_obj, user_lower);

  // Apply limit-based statuses first so a definitive answer (gap closure or tree exhaustion)
  // detected in the same callback can override them. Otherwise a long producer wait that
  // pushes the wall clock past time_limit would clobber a true INFEASIBLE/OPTIMAL conclusion
  // and the solver would report TIME_LIMIT for an already-solved instance.
  if (toc(exploration_stats_.start_time) > settings_.time_limit) {
    deterministic_global_termination_status_ = mip_status_t::TIME_LIMIT;
  }

  // Stop early if next horizon exceeds work limit
  if (deterministic_current_horizon_ > settings_.work_limit) {
    deterministic_global_termination_status_ = mip_status_t::WORK_LIMIT;
  }

  if (abs_gap <= settings_.absolute_mip_gap_tol || rel_gap <= settings_.relative_mip_gap_tol) {
    deterministic_global_termination_status_ = mip_status_t::OPTIMAL;
  }

  if (!deterministic_workers_->any_has_work()) {
    // Tree exhausted - check if we found a solution
    if (upper_bound == std::numeric_limits<f_t>::infinity()) {
      deterministic_global_termination_status_ = mip_status_t::INFEASIBLE;
    } else {
      deterministic_global_termination_status_ = mip_status_t::OPTIMAL;
    }
  }

  // Signal shutdown to prevent threads from entering barriers after termination
  if (deterministic_global_termination_status_ != mip_status_t::UNSET) {
    deterministic_scheduler_->signal_shutdown();
  }

  f_t time_since_last_log =
    exploration_stats_.last_log == 0 ? 1.0 : toc(exploration_stats_.last_log);
  if (time_since_last_log >= 1) {
    report(original_lp_, ' ', upper_bound, lower_bound, 0, 0, deterministic_current_horizon_);
    exploration_stats_.last_log = tic();
  }

  f_t user_gap              = user_relative_gap(user_obj, user_lower);
  std::string user_gap_text = to_percentage(user_gap);

  std::string idle_workers;
  i_t idle_count = 0;
  for (const auto& w : *deterministic_workers_) {
    if (!w.has_work() && w.current_node == nullptr) { ++idle_count; }
  }
  idle_workers = idle_count > 0 ? std::to_string(idle_count) + " idle" : "";

#ifdef DETERMINISM_LOG_SYNCS
  settings_.log.printf("W%-5g %8d   %8lu    %+13.6e    %+10.6e    %s %8.2f  [%08x]%s%s\n",
                       deterministic_current_horizon_,
                       exploration_stats_.nodes_explored,
                       exploration_stats_.nodes_unexplored,
                       user_obj,
                       user_lower,
                       user_gap_text.c_str(),
                       toc(exploration_stats_.start_time),
                       state_hash,
                       idle_workers.empty() ? "" : " ",
                       idle_workers.c_str());
#endif
}

template <typename i_t, typename f_t>
node_status_t branch_and_bound_t<i_t, f_t>::solve_node_deterministic(
  deterministic_bfs_worker_t<i_t, f_t>& worker,
  mip_node_t<i_t, f_t>* node_ptr,
  search_tree_t<i_t, f_t>& search_tree)
{
  raft::common::nvtx::range scope("BB::solve_node_deterministic");

  double work_units_at_start = worker.work_context.global_work_units_elapsed;

  double remaining_time = settings_.time_limit - toc(exploration_stats_.start_time);

  // Bounds strengthening
  simplex_solver_settings_t<i_t, f_t> lp_settings = settings_;
  lp_settings.set_log(false);

  const f_t cutoff          = compute_node_cutoff(worker.leaf_problem, worker.local_upper_bound);
  lp_settings.cut_off       = cutoff + settings_.dual_tol;
  lp_settings.inside_mip    = 2;
  lp_settings.time_limit    = remaining_time;
  lp_settings.scale_columns = false;

  // A child of the last solved node only adds its own branching; any other node rebuilds the
  // domain from its path, like the start of a plunge.
  bool feasible = true;
  if (node_ptr->parent == worker.last_solved_node) {
    feasible = worker.update_variable_bounds(node_ptr, settings_);
  } else {
    worker.domain_propagation.rebuild_variable_bounds(node_ptr->get_path_to_root());
    feasible = worker.rebuild_bounds_from_stack(original_lp_, settings_);
  }

  const bool is_cutoff =
    feasible && !worker.domain_propagation.propagate_objective(
                  worker.Arow, worker.var_types, settings_, worker.leaf_problem, cutoff);

  if (settings_.deterministic) {
    // TEMP APPROXIMATION;
    worker.work_context.record_work_sync_on_horizon(worker.domain_propagation.last_nnz_processed /
                                                    1e8);
  }

  if (!feasible) {
    node_ptr->lower_bound = worker.local_upper_bound;
    worker.record_infeasible(node_ptr);
    node_ptr->set_status(node_status_t::INFEASIBLE);
    --exploration_stats_.nodes_unexplored;
    ++exploration_stats_.nodes_explored;
    worker.recompute_basis = true;
    return node_status_t::INFEASIBLE;
  }

  if (is_cutoff) {
    ++exploration_stats_.nodes_explored;
    --exploration_stats_.nodes_unexplored;
    deterministic_bfs_policy_t<i_t, f_t> policy{*this, worker};
    auto [status, round_dir] =
      update_tree_impl(node_ptr, search_tree, &worker, dual_status_t::CUTOFF, policy);
    return status;
  }

  // Solve LP relaxation
  worker.leaf_solution.resize(worker.leaf_problem.num_rows, worker.leaf_problem.num_cols);
  decompress_vstatus(node_ptr->packed_vstatus, worker.leaf_problem.num_cols, worker.leaf_vstatus);
  f_t lp_start_time      = tic();
  lp_settings.time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
  if (lp_settings.time_limit <= 0.0) { return node_status_t::PENDING; }
  i_t node_iter                    = 0;
  std::vector<f_t> leaf_edge_norms = edge_norms_;
  f_t dual_work_estimate           = 0.0;
  dual_status_t lp_status          = dual_phase2_with_advanced_basis(2,
                                                            0,
                                                            worker.recompute_basis,
                                                            lp_start_time,
                                                            worker.leaf_problem,
                                                            lp_settings,
                                                            worker.leaf_vstatus,
                                                            worker.basis_factors,
                                                            worker.basic_list,
                                                            worker.nonbasic_list,
                                                            worker.leaf_solution,
                                                            node_iter,
                                                            leaf_edge_norms,
                                                            dual_work_estimate,
                                                            &worker.work_context);

  if (lp_status == dual_status_t::NUMERICAL) {
    settings_.log.print_format("Numerical issue node {}. Resolving from scratch.\n",
                               node_ptr->node_id);
    lp_status_t second_status = solve_linear_program_with_advanced_basis(worker.leaf_problem,
                                                                         lp_start_time,
                                                                         lp_settings,
                                                                         worker.leaf_solution,
                                                                         worker.basis_factors,
                                                                         worker.basic_list,
                                                                         worker.nonbasic_list,
                                                                         worker.leaf_vstatus,
                                                                         leaf_edge_norms,
                                                                         dual_work_estimate,
                                                                         &worker.work_context);
    lp_status                 = convert_lp_status_to_dual_status(second_status);
  }

  double work_performed = worker.work_context.global_work_units_elapsed - work_units_at_start;
  worker.clock += work_performed;

  exploration_stats_.total_lp_solve_time += toc(lp_start_time);
  exploration_stats_.total_simplex_iters += node_iter;
  ++exploration_stats_.nodes_explored;
  --exploration_stats_.nodes_unexplored;

  deterministic_bfs_policy_t<i_t, f_t> policy{*this, worker};
  auto [status, round_dir] = update_tree_impl(node_ptr, search_tree, &worker, lp_status, policy);

  return status;
}

template <typename i_t, typename f_t>
template <typename PoolT, typename WorkerTypeGetter>
void branch_and_bound_t<i_t, f_t>::deterministic_process_worker_solutions(
  PoolT& pool, WorkerTypeGetter get_worker_type)
{
  std::vector<queued_integer_solution_t<i_t, f_t>*> all_solutions;
  for (auto& worker : pool) {
    for (auto& sol : worker.integer_solutions) {
      all_solutions.push_back(&sol);
    }
  }

  // relies on queued_integer_solution_t's operator<
  // sorts based on objective first, then the <worker_id, seq_id> tuple
  std::sort(all_solutions.begin(),
            all_solutions.end(),
            [](const queued_integer_solution_t<i_t, f_t>* a,
               const queued_integer_solution_t<i_t, f_t>* b) { return *a < *b; });

  f_t deterministic_lower = deterministic_compute_lower_bound();
  f_t current_upper       = upper_bound_.load(std::memory_order::relaxed);

  for (const auto* sol : all_solutions) {
    if (sol->objective < current_upper) {
      f_t user_obj         = compute_user_objective(original_lp_, sol->objective);
      f_t user_lower       = compute_user_objective(original_lp_, deterministic_lower);
      i_t nodes_explored   = exploration_stats_.nodes_explored.load(std::memory_order::relaxed);
      i_t nodes_unexplored = exploration_stats_.nodes_unexplored.load(std::memory_order::relaxed);

      search_strategy_t worker_type = get_worker_type(pool, sol->worker_id);
      report(original_lp_,
             feasible_solution_symbol(worker_type, settings_.mip_hyper_params.heuristic_show_type),
             sol->objective,
             deterministic_lower,
             sol->depth,
             0,
             deterministic_current_horizon_);

      bool improved = false;
      if (accept_new_incumbent(sol->objective)) {
        upper_bound_ = std::min(upper_bound_.load(std::memory_order::relaxed), sol->objective);
        incumbent_.set_incumbent_solution(sol->objective, sol->solution);
        current_upper = sol->objective;
        improved      = true;
      }

      if (improved && settings_.solution_callback != nullptr) {
        std::vector<f_t> original_x;
        uncrush_primal_solution(original_problem_, original_lp_, sol->solution, original_x);
        settings_.solution_callback(original_x, sol->objective);
      }
    }
  }

  for (auto& worker : pool) {
    worker.integer_solutions.clear();
  }
}

template <typename i_t, typename f_t>
template <typename PoolT>
void branch_and_bound_t<i_t, f_t>::deterministic_merge_pseudo_cost_updates(PoolT& pool)
{
  std::vector<pseudo_cost_update_t<i_t, f_t>> all_pc_updates;
  for (auto& worker : pool) {
    auto updates = worker.pc_snapshot.take_updates();
    all_pc_updates.insert(all_pc_updates.end(), updates.begin(), updates.end());
  }
  std::sort(all_pc_updates.begin(), all_pc_updates.end());
  pc_.merge_updates(all_pc_updates);
}

template <typename i_t, typename f_t>
template <typename PoolT>
void branch_and_bound_t<i_t, f_t>::deterministic_broadcast_snapshots(
  PoolT& pool, const std::vector<f_t>& incumbent_snapshot)
{
  deterministic_snapshot_t<i_t, f_t> snap{
    .upper_bound         = upper_bound_,
    .pc_snapshot         = pc_,
    .incumbent           = incumbent_snapshot,
    .total_simplex_iters = exploration_stats_.total_simplex_iters,
  };

  for (auto& worker : pool) {
    worker.set_snapshots(snap);
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_sort_replay_events(
  const bb_event_batch_t<i_t, f_t>& events)
{
  // Infeasible solutions from GPU heuristics are queued for repair; process them now
  {
    std::vector<std::vector<f_t>> to_repair;
    // TODO: support repair queue in deterministic mode
    // mutex_repair_.lock();
    // if (repair_queue_.size() > 0) {
    //   to_repair = repair_queue_;
    //   repair_queue_.clear();
    // }
    // mutex_repair_.unlock();

    std::sort(to_repair.begin(),
              to_repair.end(),
              [](const std::vector<f_t>& a, const std::vector<f_t>& b) { return a < b; });

    if (to_repair.size() > 0) {
      settings_.log.debug("Deterministic sync: Attempting to repair %ld injected solutions\n",
                          to_repair.size());
      for (const std::vector<f_t>& uncrushed_solution : to_repair) {
        std::vector<f_t> crushed_solution;
        crush_primal_solution<i_t, f_t>(
          original_problem_, original_lp_, uncrushed_solution, new_slacks_, crushed_solution);
        std::vector<f_t> repaired_solution;
        f_t repaired_obj;
        bool success =
          repair_solution(edge_norms_, crushed_solution, repaired_obj, repaired_solution);
        if (success) {
          // Queue repaired solution with work unit timestamp (...workstamp?)
          mutex_heuristic_queue_.lock();
          heuristic_solution_queue_.push_back(
            {repaired_obj, std::move(repaired_solution), 0, -1, 0, deterministic_current_horizon_});
          mutex_heuristic_queue_.unlock();
        }
      }
    }
  }

  // Extract heuristic solutions, keeping future solutions for next horizon
  // Use deterministic_current_horizon_ as the upper bound (horizon_end)
  std::vector<queued_integer_solution_t<i_t, f_t>> heuristic_solutions;
  mutex_heuristic_queue_.lock();
  {
    std::vector<queued_integer_solution_t<i_t, f_t>> future_solutions;
    for (auto& sol : heuristic_solution_queue_) {
      if (sol.work_timestamp < deterministic_current_horizon_) {
        heuristic_solutions.push_back(std::move(sol));
      } else {
        future_solutions.push_back(std::move(sol));
      }
    }
    heuristic_solution_queue_ = std::move(future_solutions);
  }
  mutex_heuristic_queue_.unlock();

  // sort by work unit timestamp, with objective and solution values as tie-breakers
  std::sort(
    heuristic_solutions.begin(),
    heuristic_solutions.end(),
    [](const queued_integer_solution_t<i_t, f_t>& a, const queued_integer_solution_t<i_t, f_t>& b) {
      if (a.work_timestamp != b.work_timestamp) { return a.work_timestamp < b.work_timestamp; }
      if (a.objective != b.objective) { return a.objective < b.objective; }
      return a.solution < b.solution;  // edge-case - lexicographical comparison
    });

  // Merge B&B events and heuristic solutions for unified timeline replay
  size_t event_idx     = 0;
  size_t heuristic_idx = 0;

  while (event_idx < events.events.size() || heuristic_idx < heuristic_solutions.size()) {
    bool process_event     = false;
    bool process_heuristic = false;

    if (event_idx >= events.events.size()) {
      process_heuristic = true;
    } else if (heuristic_idx >= heuristic_solutions.size()) {
      process_event = true;
    } else {
      // Both have items - pick the one with smaller WUT
      if (events.events[event_idx].work_timestamp <=
          heuristic_solutions[heuristic_idx].work_timestamp) {
        process_event = true;
      } else {
        process_heuristic = true;
      }
    }

    if (process_event) {
      const auto& event = events.events[event_idx++];
      switch (event.type) {
        case bb_event_type_t::NODE_INTEGER:
        case bb_event_type_t::NODE_BRANCHED:
        case bb_event_type_t::NODE_FATHOMED:
        case bb_event_type_t::NODE_INFEASIBLE:
        case bb_event_type_t::NODE_NUMERICAL: break;
      }
    }

    if (process_heuristic) {
      const auto& hsol = heuristic_solutions[heuristic_idx++];

      CUOPT_LOG_TRACE(
        "Deterministic sync: Heuristic solution received at WUT %f with objective %g, current "
        "horizon %f",
        hsol.work_timestamp,
        hsol.objective,
        deterministic_current_horizon_);

      // Process heuristic solution at its correct work unit timestamp position
      f_t new_upper = std::numeric_limits<f_t>::infinity();
      if (accept_new_incumbent(hsol.objective)) {
        upper_bound_ = std::min(upper_bound_.load(std::memory_order::relaxed), hsol.objective);
        incumbent_.set_incumbent_solution(hsol.objective, hsol.solution);
        new_upper = hsol.objective;
      }

      if (new_upper < std::numeric_limits<f_t>::infinity()) {
        report_heuristic(new_upper, 'H');

        if (settings_.solution_callback != nullptr) {
          std::vector<f_t> original_x;
          uncrush_primal_solution(original_problem_, original_lp_, hsol.solution, original_x);
          settings_.solution_callback(original_x, hsol.objective);
        }
      }
    }
  }

  // Merge integer solutions from BFS workers and update global incumbent
  deterministic_process_worker_solutions(*deterministic_workers_,
                                         [](const deterministic_bfs_worker_pool_t<i_t, f_t>&, int) {
                                           return search_strategy_t::BEST_FIRST;
                                         });

  // Merge and apply pseudo-cost updates from BFS workers
  deterministic_merge_pseudo_cost_updates(*deterministic_workers_);

  for (const auto& worker : *deterministic_workers_) {
    lower_bound_numerical_.fetch_min(worker.local_lower_bound_ceiling, std::memory_order::relaxed);
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_prune_worker_nodes_vs_incumbent()
{
  f_t upper_bound = upper_bound_.load(std::memory_order::relaxed);

  for (auto& worker : *deterministic_workers_) {
    // Check nodes in plunge stack - filter in place
    {
      std::deque<mip_node_t<i_t, f_t>*> surviving;
      for (auto* node : worker.plunge_stack) {
        if (node->lower_bound >= upper_bound) {
          node->set_status(node_status_t::FATHOMED);
          --exploration_stats_.nodes_unexplored;
        } else {
          surviving.push_back(node);
        }
      }
      worker.plunge_stack = std::move(surviving);
    }

    // Check nodes in backlog heap - filter and rebuild
    {
      std::vector<mip_node_t<i_t, f_t>*> surviving;
      for (auto* node : worker.backlog.data()) {
        if (node->lower_bound >= upper_bound) {
          node->set_status(node_status_t::FATHOMED);
          --exploration_stats_.nodes_unexplored;
        } else {
          surviving.push_back(node);
        }
      }
      worker.backlog.clear();
      for (auto* node : surviving) {
        worker.backlog.push(node);
      }
    }
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_balance_worker_loads()
{
  const size_t num_workers = deterministic_workers_->size();
  if (num_workers <= 1) return;

  constexpr bool force_rebalance_every_sync = false;

  // Count work for each worker: current_node (if any) + plunge_stack + backlog
  std::vector<size_t> work_counts(num_workers);
  size_t total_work = 0;
  size_t max_work   = 0;
  size_t min_work   = std::numeric_limits<size_t>::max();

  for (size_t w = 0; w < num_workers; ++w) {
    auto& worker   = (*deterministic_workers_)[w];
    work_counts[w] = worker.queue_size();
    total_work += work_counts[w];
    max_work = std::max(max_work, work_counts[w]);
    min_work = std::min(min_work, work_counts[w]);
  }
  if (total_work == 0) return;

  bool needs_balance;
  if (force_rebalance_every_sync) {
    needs_balance = (total_work > 1);
  } else {
    needs_balance = (min_work == 0 && max_work >= 2) || (min_work > 0 && max_work > 4 * min_work);
  }

  if (!needs_balance) return;

  std::vector<mip_node_t<i_t, f_t>*> all_nodes;
  for (auto& worker : *deterministic_workers_) {
    for (auto* node : worker.backlog.data()) {
      all_nodes.push_back(node);
    }
    worker.backlog.clear();
  }

  if (all_nodes.empty()) return;

  auto deterministic_less = [](const mip_node_t<i_t, f_t>* a, const mip_node_t<i_t, f_t>* b) {
    if (a->origin_worker_id != b->origin_worker_id) {
      return a->origin_worker_id < b->origin_worker_id;
    }
    return a->creation_seq < b->creation_seq;
  };
  std::sort(all_nodes.begin(), all_nodes.end(), deterministic_less);

  // Distribute nodes
  for (size_t i = 0; i < all_nodes.size(); ++i) {
    size_t worker_idx = i % num_workers;
    (*deterministic_workers_)[worker_idx].enqueue_node(all_nodes[i]);
  }
}

template <typename i_t, typename f_t>
f_t branch_and_bound_t<i_t, f_t>::deterministic_compute_lower_bound()
{
  // Compute lower bound from BFS worker local structures only
  f_t lower_bound = lower_bound_numerical_.load(std::memory_order::relaxed);

  // Check all BFS worker queues
  for (const auto& worker : *deterministic_workers_) {
    // Check paused node (current_node)
    if (worker.current_node != nullptr) {
      lower_bound = std::min(worker.current_node->lower_bound, lower_bound);
    }

    // Check plunge stack nodes
    for (auto* node : worker.plunge_stack) {
      lower_bound = std::min(node->lower_bound, lower_bound);
    }

    // Check backlog heap nodes
    for (auto* node : worker.backlog.data()) {
      lower_bound = std::min(node->lower_bound, lower_bound);
    }
  }

  // Tree is exhausted
  if (lower_bound == std::numeric_limits<f_t>::infinity() && incumbent_.has_incumbent) {
    lower_bound = upper_bound_.load(std::memory_order::relaxed);
  }

  return lower_bound;
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_populate_diving_heap()
{
  // Clear diving heap from previous horizon
  diving_heap_.clear();

  if (!deterministic_diving_workers_ || deterministic_diving_workers_->size() == 0) return;

  const int num_diving                  = deterministic_diving_workers_->size();
  constexpr int target_nodes_per_worker = 10;
  const int target_total                = num_diving * target_nodes_per_worker;
  f_t cutoff                            = upper_bound_.load(std::memory_order::relaxed);

  // Collect candidate nodes from BFS worker backlog heaps
  std::vector<std::pair<mip_node_t<i_t, f_t>*, f_t>> candidates;

  for (auto& worker : *deterministic_workers_) {
    for (auto* node : worker.backlog.data()) {
      if (node->lower_bound < cutoff) {
        f_t score = node->objective_estimate;
        if (score >= inf) { score = node->lower_bound; }
        candidates.push_back({node, score});
      }
    }
  }

  if (candidates.empty()) return;

  // Technically not necessary as it stands since the worker assignments and ordering are
  // deterministic
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second < b.second;
    if (a.first->origin_worker_id != b.first->origin_worker_id) {
      return a.first->origin_worker_id < b.first->origin_worker_id;
    }
    return a.first->creation_seq < b.first->creation_seq;
  });

  int nodes_to_take = std::min(target_total, (int)candidates.size());

  for (int i = 0; i < nodes_to_take; ++i) {
    diving_heap_.push({candidates[i].first, candidates[i].second});
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_assign_diving_nodes()
{
  if (!deterministic_diving_workers_ || deterministic_diving_workers_->size() == 0) {
    diving_heap_.clear();
    return;
  }

  constexpr int target_nodes_per_worker = 10;

  // Round-robin assignment
  int worker_idx        = 0;
  const int num_workers = deterministic_diving_workers_->size();

  while (!diving_heap_.empty()) {
    auto& worker = (*deterministic_diving_workers_)[worker_idx];
    worker_idx   = (worker_idx + 1) % num_workers;

    // Skip workers that already have enough nodes
    if ((int)worker.dive_queue_size() >= target_nodes_per_worker) {
      bool all_full = true;
      for (auto& w : *deterministic_diving_workers_) {
        if ((int)w.dive_queue_size() < target_nodes_per_worker) {
          all_full = false;
          break;
        }
      }
      if (all_full) break;  // all workers have enough nodes, stop assigning
      continue;             // this worker is full, try next one
    }

    if (!diving_heap_.empty()) {
      auto entry = diving_heap_.pop();
      worker.enqueue_dive_node(entry.node, original_lp_);
    }
  }

  diving_heap_.clear();
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_collect_diving_solutions_and_update_pseudocosts()
{
  if (!deterministic_diving_workers_) return;

  // Collect integer solutions from diving workers and update global incumbent
  deterministic_process_worker_solutions(
    *deterministic_diving_workers_,
    [](const deterministic_diving_worker_pool_t<i_t, f_t>& pool, int worker_id) {
      return pool[worker_id].diving_type;
    });

  // Merge pseudo-cost updates from diving workers
  deterministic_merge_pseudo_cost_updates(*deterministic_diving_workers_);
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::run_deterministic_diving_loop(
  deterministic_diving_worker_t<i_t, f_t>& worker)
{
  raft::common::nvtx::range scope("BB::diving_worker_loop");

  while (deterministic_global_termination_status_ == mip_status_t::UNSET) {
    // Process dives from queue until empty or horizon exhausted
    auto entry_opt = worker.dequeue_dive_node();
    if (entry_opt.has_value()) {
      deterministic_dive(worker, std::move(entry_opt.value()));
      continue;
    }

    // Queue empty - wait for next sync point where we'll be assigned new nodes
    f_t nowork_start = tic();
    deterministic_scheduler_->wait_for_next_sync(worker.work_context);
    worker.total_nowork_time += toc(nowork_start);
    // Termination status is checked in loop condition
  }
}

template <typename i_t, typename f_t>
void branch_and_bound_t<i_t, f_t>::deterministic_dive(
  deterministic_diving_worker_t<i_t, f_t>& worker, dive_queue_entry_t<i_t, f_t> entry)
{
  raft::common::nvtx::range scope("BB::deterministic_dive");

  // The dive starts from the resolved bounds of its start node; the domain only records the changes
  // made during the dive.
  worker.leaf_problem.lower = std::move(entry.resolved_lower);
  worker.leaf_problem.upper = std::move(entry.resolved_upper);
  worker.domain_propagation.clear();
  bool feasible = worker.domain_propagation.propagate_full(
    worker.Arow, worker.var_types, settings_, worker.leaf_problem);

  if (settings_.deterministic) {
    worker.work_context.record_work_sync_on_horizon(worker.domain_propagation.last_nnz_processed /
                                                    1e8);
  }
  if (!feasible) { return; }

  const i_t max_nodes_per_dive  = settings_.mip_hyper_params.diving_node_limit;
  const i_t max_backtrack_depth = settings_.mip_hyper_params.diving_backtrack_limit;
  i_t nodes_this_dive           = 0;
  worker.lp_iters_this_dive     = 0;
  worker.recompute_basis        = true;

  // Create local search tree for the dive
  search_tree_t<i_t, f_t> dive_tree(std::move(entry.node));
  circular_deque_t<mip_node_t<i_t, f_t>*> stack(2 * max_backtrack_depth + 4);
  stack.push_front(&dive_tree.root);

  while (!stack.empty() && deterministic_global_termination_status_ == mip_status_t::UNSET &&
         nodes_this_dive < max_nodes_per_dive) {
    mip_node_t<i_t, f_t>* node_ptr = stack.front();
    stack.pop_front();

    // Prune check using snapshot upper bound. The node was never applied, so backtrack to the
    // parent of the next node.
    if (node_ptr->lower_bound > worker.local_upper_bound) {
      worker.recompute_basis = true;
      if (!stack.empty()) {
        for (i_t i = 0; i < node_ptr->depth - stack.front()->depth; ++i) {
          worker.backtrack_bound_changes();
        }
      }
      continue;
    }

    double remaining_time = settings_.time_limit - toc(exploration_stats_.start_time);
    if (remaining_time <= 0) { break; }

    // Setup LP settings
    simplex_solver_settings_t<i_t, f_t> lp_settings = settings_;
    lp_settings.set_log(false);
    const f_t cutoff          = compute_node_cutoff(worker.leaf_problem, worker.local_upper_bound);
    lp_settings.cut_off       = cutoff + settings_.dual_tol;
    lp_settings.inside_mip    = 2;
    lp_settings.time_limit    = remaining_time;
    lp_settings.scale_columns = false;

    feasible = worker.update_variable_bounds(node_ptr, settings_) &&
               worker.domain_propagation.propagate_objective(
                 worker.Arow, worker.var_types, settings_, worker.leaf_problem, cutoff);

    if (settings_.deterministic) {
      // TEMP APPROXIMATION;
      worker.work_context.record_work_sync_on_horizon(worker.domain_propagation.last_nnz_processed /
                                                      1e8);
    }

    if (!feasible) {
      worker.recompute_basis = true;
      if (!stack.empty()) {
        for (i_t i = 0; i < node_ptr->depth - stack.front()->depth + 1; ++i) {
          worker.backtrack_bound_changes();
        }
      }
      continue;
    }

    f_t factor                  = settings_.mip_hyper_params.diving_iteration_limit_factor;
    i_t max_iter                = (i_t)(factor * worker.total_lp_iters_snapshot);
    lp_settings.iteration_limit = max_iter - worker.lp_iters_this_dive;
    if (lp_settings.iteration_limit <= 0) { break; }

    // Solve LP relaxation
    worker.leaf_solution.resize(worker.leaf_problem.num_rows, worker.leaf_problem.num_cols);
    f_t lp_start_time      = tic();
    lp_settings.time_limit = settings_.time_limit - toc(exploration_stats_.start_time);
    if (lp_settings.time_limit <= 0.0) { break; }
    i_t node_iter                    = 0;
    f_t dual_work_estimate           = 0.0;
    std::vector<f_t> leaf_edge_norms = edge_norms_;

    decompress_vstatus(node_ptr->packed_vstatus, worker.leaf_problem.num_cols, worker.leaf_vstatus);
    dual_status_t lp_status = dual_phase2_with_advanced_basis(2,
                                                              0,
                                                              worker.recompute_basis,
                                                              lp_start_time,
                                                              worker.leaf_problem,
                                                              lp_settings,
                                                              worker.leaf_vstatus,
                                                              worker.basis_factors,
                                                              worker.basic_list,
                                                              worker.nonbasic_list,
                                                              worker.leaf_solution,
                                                              node_iter,
                                                              leaf_edge_norms,
                                                              dual_work_estimate,
                                                              &worker.work_context);

    if (lp_status == dual_status_t::NUMERICAL) {
      lp_status_t second_status = solve_linear_program_with_advanced_basis(worker.leaf_problem,
                                                                           lp_start_time,
                                                                           lp_settings,
                                                                           worker.leaf_solution,
                                                                           worker.basis_factors,
                                                                           worker.basic_list,
                                                                           worker.nonbasic_list,
                                                                           worker.leaf_vstatus,
                                                                           leaf_edge_norms,
                                                                           dual_work_estimate,
                                                                           &worker.work_context);
      lp_status                 = convert_lp_status_to_dual_status(second_status);
    }

    ++nodes_this_dive;
    ++worker.total_nodes_explored;
    worker.lp_iters_this_dive += node_iter;

    worker.clock = worker.work_context.global_work_units_elapsed;

    if (lp_status == dual_status_t::TIME_LIMIT || lp_status == dual_status_t::WORK_LIMIT ||
        lp_status == dual_status_t::ITERATION_LIMIT) {
      break;
    }

    deterministic_diving_policy_t<i_t, f_t> policy{*this, worker, stack, max_backtrack_depth};
    const i_t depth = node_ptr->depth;
    auto [node_status, round_dir] =
      update_tree_impl(node_ptr, dive_tree, &worker, lp_status, policy);

    // Backtrack to the parent of the next node, including the changes of this node.
    if (node_status != node_status_t::HAS_CHILDREN && !stack.empty()) {
      for (i_t i = 0; i < depth - stack.front()->depth + 1; ++i) {
        worker.backtrack_bound_changes();
      }
    }
  }
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE

template class branch_and_bound_t<int, double>;

#endif

}  // namespace cuopt::mathematical_optimization::mip
