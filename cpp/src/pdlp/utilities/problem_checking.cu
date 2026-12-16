/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "problem_checking.cuh"

#include <cuopt/error.hpp>
#include <mip_heuristics/mip_constants.hpp>
#include <utilities/copy_helpers.hpp>

#include <mip_heuristics/problem/problem.cuh>

#include <thrust/logical.h>
#include <thrust/replace.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <limits>

namespace cuopt::mathematical_optimization {

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_csr_representation(
  const optimization_problem_t<i_t, f_t>& op_problem)
{
  cuopt_expects(op_problem.get_constraint_matrix_indices().size() ==
                  op_problem.get_constraint_matrix_values().size(),
                error_type_t::ValidationError,
                "A_index and A_values must have same sizes.");

  // Check offset values
  const i_t first_value = op_problem.get_constraint_matrix_offsets().front_element(
    op_problem.get_handle_ptr()->get_stream());
  cuopt_expects(
    first_value == 0, error_type_t::ValidationError, "A_offsets first value should be 0.");

  cuopt_expects(thrust::is_sorted(op_problem.get_handle_ptr()->get_thrust_policy(),
                                  op_problem.get_constraint_matrix_offsets().cbegin(),
                                  op_problem.get_constraint_matrix_offsets().cend()),
                error_type_t::ValidationError,
                "A_offsets values must in an increasing order.");

  // Check indices
  cuopt_expects(thrust::all_of(op_problem.get_handle_ptr()->get_thrust_policy(),
                               op_problem.get_constraint_matrix_indices().cbegin(),
                               op_problem.get_constraint_matrix_indices().cend(),
                               [n_variables = op_problem.get_n_variables()] __device__(
                                 i_t val) -> bool { return val >= 0 && val < n_variables; }),
                error_type_t::ValidationError,
                "A_indices values must positive lower than the number of variables (c size).");
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_initial_primal_representation(
  const optimization_problem_t<i_t, f_t>& op_problem,
  const rmm::device_uvector<f_t>& primal_initial_solution)
{
  // Inital solution check if set
  if (!primal_initial_solution.is_empty()) {
    cuopt_expects(
      (primal_initial_solution.size() == op_problem.get_objective_coefficients().size()),
      error_type_t::ValidationError,
      "Sizes for vectors related to the variables are not the same. The initial primal variable "
      "has size %zu, while objective vector has size %zu.",
      primal_initial_solution.size(),
      op_problem.get_objective_coefficients().size());
    cuopt_expects(
      !thrust::any_of(
        op_problem.get_handle_ptr()->get_thrust_policy(),
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(0) + op_problem.get_n_variables(),
        [lower_bounds    = make_span(op_problem.get_variable_lower_bounds()),
         upper_bounds    = make_span(op_problem.get_variable_upper_bounds()),
         variable_types  = make_span(op_problem.get_variable_types()),
         assignment_span = make_span(primal_initial_solution),
         int_tol         = 1e-8] __device__(i_t idx) -> bool {
          // variable_types may be unset (e.g. an LP built without
          // them, or a presolved problem), meaning all continuous.
          if (variable_types.size() > 0 && variable_types[idx] == var_t::SEMI_CONTINUOUS) {
            const bool is_off = assignment_span[idx] >= -int_tol && assignment_span[idx] <= int_tol;
            const bool is_on  = assignment_span[idx] >= lower_bounds[idx] - int_tol &&
                               assignment_span[idx] <= upper_bounds[idx] + int_tol;
            return !is_off && !is_on;
          }
          return assignment_span[idx] < lower_bounds[idx] - int_tol ||
                 assignment_span[idx] > upper_bounds[idx] + int_tol;
        }),
      error_type_t::ValidationError,
      "Initial solution violates variable bounds.");
  }
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_initial_dual_representation(
  const optimization_problem_t<i_t, f_t>& op_problem,
  const rmm::device_uvector<f_t>& dual_initial_solution)
{
  if (!dual_initial_solution.is_empty()) {
    const std::size_t n_constraints = (op_problem.get_constraint_lower_bounds().is_empty())
                                        ? op_problem.get_constraint_bounds().size()
                                        : op_problem.get_constraint_lower_bounds().size();
    cuopt_expects(
      (dual_initial_solution.size() == n_constraints),
      error_type_t::ValidationError,
      "Sizes for vectors related to the variables are not the same. The initial dual variable "
      "has size %zu, while constraint vector has size %zu.",
      dual_initial_solution.size(),
      n_constraints);
  }
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_initial_solution_representation(
  const optimization_problem_t<i_t, f_t>& op_problem,
  const pdlp_solver_settings_t<i_t, f_t>& settings)
{
  if (settings.initial_primal_solution_.get() != nullptr) {
    check_initial_primal_representation(op_problem, settings.get_initial_primal_solution());
  }
  if (settings.initial_dual_solution_.get() != nullptr) {
    check_initial_dual_representation(op_problem, settings.get_initial_dual_solution());
  }
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_initial_solution_representation(
  const optimization_problem_t<i_t, f_t>& op_problem,
  const mip_solver_settings_t<i_t, f_t>& settings)
{
  for (const auto& initial_solution : settings.initial_solutions) {
    check_initial_primal_representation(op_problem, *initial_solution);
  }
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_problem_representation(
  const optimization_problem_t<i_t, f_t>& op_problem)
{
  bool empty_problem = op_problem.get_constraint_matrix_values().is_empty();

  // Check for empty fields
  cuopt_expects(empty_problem || !op_problem.get_constraint_matrix_values().is_empty(),
                error_type_t::ValidationError,
                "A_values must be set before calling the solver.");
  cuopt_expects(empty_problem || !op_problem.get_constraint_matrix_indices().is_empty(),
                error_type_t::ValidationError,
                "A_indices must be set before calling the solver.");
  // There should always be at least one offset in the constraint matrix offsets, even if the
  // problem is empty
  cuopt_expects(!op_problem.get_constraint_matrix_offsets().is_empty(),
                error_type_t::ValidationError,
                "A_offsets must be set before calling the solver.");
  cuopt_expects(empty_problem || !op_problem.get_objective_coefficients().is_empty(),
                error_type_t::ValidationError,
                "c must be set before calling the solver.");

  // Check CSR validity
  check_csr_representation(op_problem);

  // Check if bounds are set, that they are both set
  cuopt_expects(!(op_problem.get_constraint_lower_bounds().is_empty() &&
                  !op_problem.get_constraint_upper_bounds().is_empty()),
                error_type_t::ValidationError,
                "Constraints lower bounds must be set along with constraints upper bounds.");

  cuopt_expects(!(!op_problem.get_constraint_lower_bounds().is_empty() &&
                  op_problem.get_constraint_upper_bounds().is_empty()),
                error_type_t::ValidationError,
                "Constraints upper bounds must be set along with constraints lower bounds.");

  // Check constraint bounds
  cuopt_expects(
    empty_problem ||
      (!op_problem.get_constraint_lower_bounds().is_empty() &&
       !op_problem.get_constraint_upper_bounds().is_empty()) ||
      (!op_problem.get_row_types().is_empty() && !op_problem.get_constraint_bounds().is_empty()),
    error_type_t::ValidationError,
    "Either constraints lower/upper bounds or row types and constraints bounds needs to be set "
    "before calling the solver.");

  // Check row type if set
  if (!op_problem.get_row_types().is_empty()) {
    cuopt_expects(thrust::all_of(op_problem.get_handle_ptr()->get_thrust_policy(),
                                 op_problem.get_row_types().cbegin(),
                                 op_problem.get_row_types().cend(),
                                 [] __device__(char val) -> bool {
                                   return val == 'E' || val == 'G' || val == 'L';
                                 }),
                  error_type_t::ValidationError,
                  "row_types values must equal to 'E', 'G' or 'L'.");

    cuopt_expects(
      op_problem.get_row_types().size() == op_problem.get_constraint_bounds().size(),
      error_type_t::ValidationError,
      "Sizes for vectors related to the constraints are not the same. The right hand side "
      "vector has size %zu and the row type has size %zu.",
      op_problem.get_constraint_bounds().size(),
      op_problem.get_row_types().size());

    cuopt_expects(
      (op_problem.get_constraint_matrix_offsets().size() - 1) ==
        op_problem.get_constraint_bounds().size(),
      error_type_t::ValidationError,
      "Sizes for vectors related to the constraints are not the same. The right hand side "
      "vector has size %zu and the number of rows (constraints) in the matrix is %zu.",
      op_problem.get_constraint_bounds().size(),
      op_problem.get_constraint_matrix_offsets().size());
  }

  // Check sizes only if user has set it (we can't compare lower/upper bounds size because one might
  // have not been set by the user)
  if (!op_problem.get_variable_lower_bounds().is_empty()) {
    cuopt_expects(op_problem.get_variable_lower_bounds().size() ==
                    op_problem.get_objective_coefficients().size(),
                  error_type_t::ValidationError,
                  "Sizes for vectors related to the variables are not the same. The objective "
                  "vector has size %zu and the variable lower bounds vector has size %zu.",
                  op_problem.get_objective_coefficients().size(),
                  op_problem.get_variable_lower_bounds().size());
  }
  if (!op_problem.get_variable_upper_bounds().is_empty()) {
    cuopt_expects(op_problem.get_variable_upper_bounds().size() ==
                    op_problem.get_objective_coefficients().size(),
                  error_type_t::ValidationError,
                  "Sizes for vectors related to the variables are not the same. The objective "
                  "vector has size %zu and the variable upper bounds vector has size %zu.",
                  op_problem.get_objective_coefficients().size(),
                  op_problem.get_variable_upper_bounds().size());
  }
  if (!op_problem.get_variable_types().is_empty()) {
    cuopt_expects(
      op_problem.get_variable_types().size() == op_problem.get_objective_coefficients().size(),
      error_type_t::ValidationError,
      "Sizes for vectors related to the variables are not the same. The objective "
      "vector has size %zu and the variable types vector has size %zu.",
      op_problem.get_objective_coefficients().size(),
      op_problem.get_variable_types().size());

    if (!op_problem.get_variable_lower_bounds().is_empty() &&
        !op_problem.get_variable_upper_bounds().is_empty()) {
      const bool sc_bounds_valid = thrust::all_of(
        op_problem.get_handle_ptr()->get_thrust_policy(),
        thrust::make_counting_iterator<i_t>(0),
        thrust::make_counting_iterator<i_t>(
          static_cast<i_t>(op_problem.get_variable_types().size())),
        [var_types = make_span(op_problem.get_variable_types()),
         var_lb    = make_span(op_problem.get_variable_lower_bounds()),
         var_ub    = make_span(op_problem.get_variable_upper_bounds())] __device__(i_t i) -> bool {
          return var_types[i] != var_t::SEMI_CONTINUOUS ||
                 (var_lb[i] >= f_t(0) && var_lb[i] <= var_ub[i]);
        });
      cuopt_expects(sc_bounds_valid,
                    error_type_t::ValidationError,
                    "Semi-continuous variable must satisfy 0 <= lower bound <= upper bound.");
    }
  }

  // Check constraints sizes
  cuopt_expects(
    op_problem.get_constraint_lower_bounds().size() ==
      op_problem.get_constraint_upper_bounds().size(),
    error_type_t::ValidationError,
    "Sizes for vectors related to the constraints are not the same. The constraint lower bounds "
    "vector has size %zu and the constraint upper bounds vector has size %zu.",
    op_problem.get_constraint_lower_bounds().size(),
    op_problem.get_constraint_upper_bounds().size());

  // If constraint are set by user, check size
  if (!op_problem.get_constraint_lower_bounds().is_empty()) {
    cuopt_expects(
      (op_problem.get_constraint_matrix_offsets().size() - 1) ==
        op_problem.get_constraint_lower_bounds().size(),
      error_type_t::ValidationError,
      "Sizes for vectors related to the constraints are not the same. The constraint lower bounds "
      "vector has size %zu and the number of rows (constraints) in the matrix is %zu.",
      op_problem.get_constraint_lower_bounds().size(),
      op_problem.get_constraint_matrix_offsets().size());
  }
  if (!op_problem.get_constraint_upper_bounds().is_empty()) {
    cuopt_expects(
      (op_problem.get_constraint_matrix_offsets().size() - 1) ==
        op_problem.get_constraint_upper_bounds().size(),
      error_type_t::ValidationError,
      "Sizes for vectors related to the constraints are not the same. The constraint upper bounds "
      "vector has size %zu and the number of rows (constraints) in the matrix is %zu.",
      op_problem.get_constraint_upper_bounds().size(),
      op_problem.get_constraint_matrix_offsets().size());
  }
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_scaled_problem(
  mip::problem_t<i_t, f_t> const& scaled_problem, mip::problem_t<i_t, f_t> const& op_problem)
{
  using f_t2 = typename type_2<f_t>::type;
  // original problem to host
  auto& d_variable_bounds = op_problem.variable_bounds;
  auto& d_variable_types  = op_problem.variable_types;
  std::vector<f_t2> variable_bounds(d_variable_bounds.size());
  std::vector<var_t> variable_types(d_variable_types.size());

  raft::copy(variable_bounds.data(),
             d_variable_bounds.data(),
             d_variable_bounds.size(),
             op_problem.handle_ptr->get_stream());
  raft::copy(variable_types.data(),
             d_variable_types.data(),
             d_variable_types.size(),
             op_problem.handle_ptr->get_stream());

  // scaled problem to host
  std::vector<f_t2> scaled_variable_bounds(scaled_problem.variable_bounds.size());

  raft::copy(scaled_variable_bounds.data(),
             scaled_problem.variable_bounds.data(),
             scaled_problem.variable_bounds.size(),
             op_problem.handle_ptr->get_stream());
  for (size_t i = 0; i < variable_types.size(); ++i) {
    auto var_type = variable_types[i];
    if (var_type == var_t::INTEGER) {
      // Integers should be untouched
      cuopt_assert(get_lower(variable_bounds[i]) == get_lower(scaled_variable_bounds[i]),
                   "Mismatch lower scaling");
      cuopt_assert(get_upper(variable_bounds[i]) == get_upper(scaled_variable_bounds[i]),
                   "Mismatch upper scaling");
    }
  }
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::check_unscaled_solution(
  mip::problem_t<i_t, f_t>& op_problem, rmm::device_uvector<f_t> const& assignment)
{
  using f_t2              = typename type_2<f_t>::type;
  auto& d_variable_bounds = op_problem.variable_bounds;
  std::vector<f_t2> variable_bounds(d_variable_bounds.size());
  std::vector<f_t> h_assignment(assignment.size());

  raft::copy(variable_bounds.data(),
             d_variable_bounds.data(),
             d_variable_bounds.size(),
             op_problem.handle_ptr->get_stream());
  raft::copy(
    h_assignment.data(), assignment.data(), assignment.size(), op_problem.handle_ptr->get_stream());
  const f_t int_tol = op_problem.tolerances.integrality_tolerance;
  for (size_t i = 0; i < variable_bounds.size(); ++i) {
    cuopt_assert(h_assignment[i] >= get_lower(variable_bounds[i]) - int_tol, "Excess lower bound");
    cuopt_assert(h_assignment[i] <= get_upper(variable_bounds[i]) + int_tol, "Excess upper bound");
  }
}

template <typename i_t, typename f_t>
bool problem_checking_t<i_t, f_t>::has_crossing_bounds(
  const optimization_problem_t<i_t, f_t>& op_problem)
{
  // Check if all variable bounds are valid (upper >= lower)
  bool all_variable_bounds_valid = thrust::all_of(
    op_problem.get_handle_ptr()->get_thrust_policy(),
    thrust::make_counting_iterator(0),
    thrust::make_counting_iterator(0) + op_problem.get_variable_upper_bounds().size(),
    [upper_bounds = make_span(op_problem.get_variable_upper_bounds()),
     lower_bounds = make_span(op_problem.get_variable_lower_bounds())] __device__(size_t i)
      -> bool { return upper_bounds[i] >= lower_bounds[i]; });

  // Check if all constraint bounds are valid (upper >= lower)
  bool all_constraint_bounds_valid = thrust::all_of(
    op_problem.get_handle_ptr()->get_thrust_policy(),
    thrust::make_counting_iterator(0),
    thrust::make_counting_iterator(0) + op_problem.get_constraint_upper_bounds().size(),
    [upper_bounds = make_span(op_problem.get_constraint_upper_bounds()),
     lower_bounds = make_span(op_problem.get_constraint_lower_bounds())] __device__(size_t i)
      -> bool { return upper_bounds[i] >= lower_bounds[i]; });

  // Return true if any bounds are invalid (crossing)
  return !all_variable_bounds_valid || !all_constraint_bounds_valid;
}

template <typename i_t, typename f_t>
void problem_checking_t<i_t, f_t>::round_huge_bounds_to_infinity(
  optimization_problem_t<i_t, f_t>& op_problem, f_t infinite_bound)
{
  cuopt_expects(infinite_bound >= f_t(1),
                error_type_t::ValidationError,
                "infinite_bound must be at least 1 (+inf disables the conversion).");
  if (infinite_bound == std::numeric_limits<f_t>::infinity()) { return; }

  auto is_huge_lower = [infinite_bound] __device__(f_t v) -> bool {
    return v <= -infinite_bound && v != -std::numeric_limits<f_t>::infinity();
  };
  auto is_huge_upper = [infinite_bound] __device__(f_t v) -> bool {
    return v >= infinite_bound && v != std::numeric_limits<f_t>::infinity();
  };

  thrust::replace_if(op_problem.get_handle_ptr()->get_thrust_policy(),
                     op_problem.get_variable_lower_bounds().begin(),
                     op_problem.get_variable_lower_bounds().end(),
                     is_huge_lower,
                     -std::numeric_limits<f_t>::infinity());

  thrust::replace_if(op_problem.get_handle_ptr()->get_thrust_policy(),
                     op_problem.get_constraint_lower_bounds().begin(),
                     op_problem.get_constraint_lower_bounds().end(),
                     is_huge_lower,
                     -std::numeric_limits<f_t>::infinity());

  thrust::replace_if(op_problem.get_handle_ptr()->get_thrust_policy(),
                     op_problem.get_variable_upper_bounds().begin(),
                     op_problem.get_variable_upper_bounds().end(),
                     is_huge_upper,
                     std::numeric_limits<f_t>::infinity());

  thrust::replace_if(op_problem.get_handle_ptr()->get_thrust_policy(),
                     op_problem.get_constraint_upper_bounds().begin(),
                     op_problem.get_constraint_upper_bounds().end(),
                     is_huge_upper,
                     std::numeric_limits<f_t>::infinity());

  // Constraints given as row types + right-hand side
  if (op_problem.get_row_types().size() == op_problem.get_constraint_bounds().size()) {
    thrust::transform(op_problem.get_handle_ptr()->get_thrust_policy(),
                      op_problem.get_row_types().cbegin(),
                      op_problem.get_row_types().cend(),
                      op_problem.get_constraint_bounds().begin(),
                      op_problem.get_constraint_bounds().begin(),
                      [infinite_bound] __device__(char row_type, f_t b) -> f_t {
                        if (row_type == 'L' && b >= infinite_bound) {
                          return std::numeric_limits<f_t>::infinity();
                        }
                        if (row_type == 'G' && b <= -infinite_bound) {
                          return -std::numeric_limits<f_t>::infinity();
                        }
                        return b;
                      });
  }
}

#define INSTANTIATE(F_TYPE) template class problem_checking_t<int, F_TYPE>;

#if MIP_INSTANTIATE_FLOAT || PDLP_INSTANTIATE_FLOAT
INSTANTIATE(float)
#endif

#if MIP_INSTANTIATE_DOUBLE
INSTANTIATE(double)
#endif

#undef INSTANTIATE

}  // namespace cuopt::mathematical_optimization
