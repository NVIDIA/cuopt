/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <branch_and_bound/solve_node.hpp>

#include <branch_and_bound/branch_and_bound.hpp>
#include <branch_and_bound/degenerate_pivots.hpp>
#include <branch_and_bound/fractional.hpp>

#include <raft/core/nvtx.hpp>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
void snap_to_lattice(const simplex::lp_problem_t<i_t, f_t>& lp,
                     const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                     mip_node_t<i_t, f_t>* node_ptr,
                     f_t leaf_obj)
{
  if (lp.objective_step.has_step()) {
    f_t step = lp.objective_step.step_size;
    f_t bias = lp.objective_step.bias;
    // Round up to next value on the lattice: k * step + bias >= leaf_obj
    f_t k                 = std::ceil((leaf_obj - bias) / step - settings.integer_tol);
    node_ptr->lower_bound = k * step + bias;
  } else if (lp.objective_is_integral) {
    node_ptr->lower_bound = std::ceil(leaf_obj - settings.integer_tol);
  }
}

template <typename i_t, typename f_t>
f_t compute_node_cutoff(const simplex::lp_problem_t<i_t, f_t>& lp,
                        const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                        f_t upper_bound)
{
  if (lp.objective_step.has_step()) {
    f_t step = lp.objective_step.step_size;
    f_t bias = lp.objective_step.bias;
    f_t k    = std::ceil((upper_bound - bias) / step - settings.integer_tol);
    return (k - 1) * step + bias + settings.dual_tol;
  } else if (lp.objective_is_integral) {
    return std::ceil(upper_bound - settings.integer_tol) - 1 + settings.dual_tol;
  }
  return upper_bound + settings.dual_tol;
}

template <typename i_t, typename f_t>
bool apply_symmetry_reductions(branch_and_bound_worker_t<i_t, f_t>* worker,
                               const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                               mip_node_t<i_t, f_t>* node_ptr,
                               branch_and_bound_stats_t<i_t, f_t>& stats)
{
  i_t start_stack_index = worker->domain_propagation.size();

  // Perform orbital fixing
  if (worker->orbital_fixing != nullptr && !worker->orbital_fixing->disabled()) {
    i_t prev_fix  = node_ptr->orbital_fix_zero.size() + node_ptr->orbital_fix_one.size();
    i_t conflicts = worker->orbital_fixing->orbital_fixing(worker->symmetry_ptr,
                                                           settings,
                                                           node_ptr,
                                                           worker->leaf_problem,
                                                           worker->root_lp.lower,
                                                           worker->root_lp.upper,
                                                           worker->domain_propagation);
    i_t new_fix   = node_ptr->orbital_fix_zero.size() + node_ptr->orbital_fix_one.size();
    if (new_fix > prev_fix) {
      ++stats.orbital_fixing_nodes;
      stats.orbital_fixings_applied += (new_fix - prev_fix);
    }
    if (conflicts > 0) { ++stats.orbital_conflict_nodes; }
  } else if (worker->orbital_fixing != nullptr) {
    worker->orbital_fixing->propagate_cumulative_fixings(node_ptr);
  }

  if (settings.symmetry == 2 && worker->lexical_reduction != nullptr) {
    i_t lexical_reductions_info = worker->lexical_reduction->lexical_reduce(
      worker->symmetry_ptr, node_ptr, worker->leaf_problem, worker->domain_propagation);
    if (lexical_reductions_info > 0) {
      ++stats.lexical_reduction_nodes;
      stats.lexical_reduction_fixings_applied += lexical_reductions_info;
    }
    if (lexical_reductions_info == -1) {
      ++stats.lexical_reduction_pruned_nodes;
      return false;
    }
  }

  return worker->domain_propagation.propagate_from_stack(
    worker->Arow, worker->var_types, settings, worker->leaf_problem, start_stack_index);
}

template <typename i_t, typename f_t>
simplex::dual_status_t solve_node_lp(branch_and_bound_worker_t<i_t, f_t>* worker,
                                     const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                                     mip_node_t<i_t, f_t>* node_ptr,
                                     branch_and_bound_stats_t<i_t, f_t>& stats,
                                     simplex::logger_t& log,
                                     int64_t iter_limit,
                                     f_t start_time,
                                     f_t upper_bound)
{
  raft::common::nvtx::range scope("BB::solve_node");
  simplex::lp_problem_t<i_t, f_t>& leaf_problem = worker->leaf_problem;
  const auto& var_types                         = worker->var_types;
#ifdef DEBUG_BRANCHING
  const simplex::lp_problem_t<i_t, f_t>& root_lp = worker->root_lp;
  i_t num_integer_variables                      = 0;
  for (i_t j = 0; j < root_lp.num_cols; j++) {
    if (var_types[j] == simplex::variable_type_t::INTEGER) { num_integer_variables++; }
  }
  if (node_ptr->depth > num_integer_variables) {
    std::vector<i_t> branched_variables(root_lp.num_cols, 0);
    std::vector<f_t> branched_lower(root_lp.num_cols, std::numeric_limits<f_t>::quiet_NaN());
    std::vector<f_t> branched_upper(root_lp.num_cols, std::numeric_limits<f_t>::quiet_NaN());
    mip_node_t<i_t, f_t>* parent = node_ptr->parent;
    while (parent != nullptr) {
      if (root_lp.lower[parent->branch_var] != 0.0 || root_lp.upper[parent->branch_var] != 1.0) {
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

  simplex::simplex_solver_settings_t lp_settings = settings;
  if (lp_settings.concurrent_halt == nullptr) {
    lp_settings.concurrent_halt = worker->branch_and_bound_ptr->get_node_halt_flag();
  }
  lp_settings.set_log(false);
  lp_settings.cut_off    = compute_node_cutoff(leaf_problem, settings, upper_bound);
  lp_settings.inside_mip = 2;
  lp_settings.time_limit = settings.time_limit - toc(start_time);
  if (lp_settings.time_limit <= 0.0) { return simplex::dual_status_t::TIME_LIMIT; }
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
    settings.log.log_prefix.c_str(),
    node_ptr->node_id,
    node_ptr->depth,
    node_ptr->branch_var,
    node_ptr->branch_dir == branch_direction_t::DOWN ? "DOWN" : "UP",
    node_ptr->fractional_val,
    node_ptr->branch_var_lower,
    node_ptr->branch_var_upper,
    node_ptr->vstatus[node_ptr->branch_var]);
#endif

  bool feasible                    = worker->update_variable_bounds(node_ptr, lp_settings);
  simplex::dual_status_t lp_status = simplex::dual_status_t::DUAL_UNBOUNDED;
  worker->leaf_edge_norms          = worker->root_edge_norm;
  if (worker->recompute_basis && worker->orbital_fixing &&
      worker->search_strategy == search_strategy_t::BEST_FIRST) {
    worker->orbital_fixing->reset(worker->symmetry_ptr, node_ptr);
  }

  if (feasible) {
    feasible = apply_symmetry_reductions(worker, settings, node_ptr, stats);

    if (feasible) {
      lp_settings.time_limit = settings.time_limit - toc(start_time);
      if (lp_settings.time_limit <= 0.0) { return simplex::dual_status_t::TIME_LIMIT; }

      if (worker->search_strategy == search_strategy_t::BEST_FIRST) {
        if (!worker->domain_propagation.propagate_objective(
              worker->Arow, var_types, settings, leaf_problem, lp_settings.cut_off)) {
          return simplex::dual_status_t::CUTOFF;
        }
      }

      i_t node_iter          = 0;
      f_t lp_start_time      = tic();
      f_t node_work_estimate = 0.0;

      lp_status = dual_phase2_with_advanced_basis(2,
                                                  0,
                                                  worker->recompute_basis,
                                                  lp_start_time,
                                                  leaf_problem,
                                                  lp_settings,
                                                  worker->leaf_vstatus,
                                                  worker->basis_factors,
                                                  worker->basic_list,
                                                  worker->nonbasic_list,
                                                  worker->leaf_solution,
                                                  node_iter,
                                                  worker->leaf_edge_norms,
                                                  node_work_estimate);

      if (lp_status == simplex::dual_status_t::NUMERICAL) {
        log.debug_format("Numerical issue node {}. Resolving from scratch.\n", node_ptr->node_id);
        simplex::lp_status_t second_status =
          solve_linear_program_with_advanced_basis(leaf_problem,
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

      if (lp_status == simplex::dual_status_t::OPTIMAL) {
        if (settings.dual_degenerate_pivots == 2 ||
            (settings.dual_degenerate_pivots == 1 &&
             worker->search_strategy != search_strategy_t::BEST_FIRST)) {
          std::vector<i_t> fractional;
          i_t num_fractional =
            fractional_variables(settings, worker->leaf_solution.x, var_types, fractional);
          f_t integer_pivot_work = 0.0;  // Diagnostic only; do not charge node LP work.
          i_t num_integer_increased =
            pivot_out_integer_variables(leaf_problem,
                                        lp_settings,
                                        worker->new_slacks,
                                        var_types,
                                        lp_start_time,
                                        worker->work_estimate,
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
            worker->branch_and_bound_ptr->get_integer_pivots().fetch_add(
              num_integer_increased, std::memory_order::relaxed);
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

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE
template void snap_to_lattice(const simplex::lp_problem_t<int, double>& lp,
                              const simplex::simplex_solver_settings_t<int, double>& settings,
                              mip_node_t<int, double>* node_ptr,
                              double leaf_obj);

template double compute_node_cutoff(const simplex::lp_problem_t<int, double>& lp,
                                    const simplex::simplex_solver_settings_t<int, double>& settings,
                                    double upper_bound);

template bool apply_symmetry_reductions(
  branch_and_bound_worker_t<int, double>* worker,
  const simplex::simplex_solver_settings_t<int, double>& settings,
  mip_node_t<int, double>* node_ptr,
  branch_and_bound_stats_t<int, double>& stats);

template simplex::dual_status_t solve_node_lp(
  branch_and_bound_worker_t<int, double>* worker,
  const simplex::simplex_solver_settings_t<int, double>& settings,
  mip_node_t<int, double>* node_ptr,
  branch_and_bound_stats_t<int, double>& stats,
  simplex::logger_t& log,
  int64_t iter_limit,
  double start_time,
  double upper_bound);
#endif

}  // namespace cuopt::mathematical_optimization::mip
