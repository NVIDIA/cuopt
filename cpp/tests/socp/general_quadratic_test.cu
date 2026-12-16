/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <barrier/translate_soc.hpp>
#include <cuopt/error.hpp>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/optimization_problem_interface.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <dual_simplex/solve.hpp>
#include <dual_simplex/user_problem.hpp>
#include <linear_algebra/sparse_matrix.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/cusparse_macros.hpp>

#include <cmath>
#include <vector>

namespace cuopt::mathematical_optimization::barrier::test {

using simplex::lp_solution_t;
using simplex::lp_status_t;
using simplex::simplex_solver_settings_t;
using simplex::solve_linear_program_with_barrier;
using simplex::user_problem_t;
using simplex::variable_type_t;

using i_t  = int;
using f_t  = double;
using qc_t = optimization_problem_interface_t<i_t, f_t>::quadratic_constraint_t;

static void init_handler(const raft::handle_t* handle_ptr)
{
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublassetpointermode(
    handle_ptr->get_cublas_handle(), CUBLAS_POINTER_MODE_DEVICE, handle_ptr->get_stream().get()));
  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsesetpointermode(handle_ptr->get_cusparse_handle(),
                                                                 CUSPARSE_POINTER_MODE_DEVICE,
                                                                 handle_ptr->get_stream().get()));
}

// Test: general convex quadratic constraint with dense PD Q matrix.
// minimize x0 + x1
// subject to x^T Q x <= 1   where Q = [2 1; 1 2] (PD, eigenvalues 1 and 3)
// The feasible set is an ellipse centered at origin.
// Optimal should be at the boundary of the ellipse along direction (-1, -1).
// For Q = [2 1; 1 2], the minimum of (x0+x1) on x^T Q x <= 1 is:
//   c = (1,1), Q^{-1} c = (1/3)(1,1), c^T Q^{-1} c = 2/3
//   min c^T x = -sqrt(c^T Q^{-1} c) = -sqrt(2/3)
TEST(general_quadratic, dense_pd_2x2_solve)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  // Need at least one linear constraint for the barrier solver.
  // Use equality x0 - x1 = 0 to force x0 = x1.
  // With x0=x1=t: x^T[2 1;1 2]x = 6t^2 <= 1, obj = 2t.
  // Optimal: t = -1/sqrt(6), obj = -2/sqrt(6) = -sqrt(2/3).
  constexpr int m  = 1;
  constexpr int n  = 2;
  constexpr int nz = 2;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 1.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 1, 2};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;
  user_problem.A.i[1]      = 0;
  user_problem.A.x[1]      = -1.0;

  user_problem.rhs            = {0.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf};
  user_problem.upper          = {inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Build quadratic constraint: x^T [2 1; 1 2] x <= 1
  // Q in COO:
  // (0,0,2), (1,0,1), (1,1,2)
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "ellipse";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 1.0;
  qc.rows                 = {0, 1, 1};
  qc.cols                 = {0, 0, 1};
  qc.vals                 = {2.0, 1.0, 2.0};

  // Convert to CSR for translation (must include the linear constraint row)
  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 2};
  csr_A.j         = {0, 1};
  csr_A.x         = {1.0, -1.0};

  std::vector<qc_t> qcs = {qc};
  convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem);

  // Convert CSR back to CSC for the barrier solver
  csr_A.to_compressed_col(user_problem.A);

  // Verify a cone was created
  EXPECT_GT(user_problem.second_order_cone_dims.size(), 0u);
  EXPECT_GT(user_problem.cone_var_start, 0);

  // Debug: verify user_problem dimensions are consistent
  EXPECT_EQ(user_problem.A.m, user_problem.num_rows);
  EXPECT_EQ(user_problem.A.n, user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.objective.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.lower.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.upper.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.var_types.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.rhs.size()), user_problem.num_rows);
  EXPECT_EQ(static_cast<int>(user_problem.row_sense.size()), user_problem.num_rows);

  // Verify cone layout: cone vars should be a trailing block
  i_t cone_end = user_problem.cone_var_start;
  for (i_t d : user_problem.second_order_cone_dims) {
    cone_end += d;
  }
  EXPECT_EQ(cone_end, user_problem.num_cols)
    << "cone_var_start=" << user_problem.cone_var_start
    << " cone_dims sum=" << (cone_end - user_problem.cone_var_start)
    << " num_cols=" << user_problem.num_cols;

  // Debug: verify row senses are all 'E' (no inequality rows that would generate slacks)
  int n_L_rows = 0;
  for (int i = 0; i < user_problem.num_rows; ++i) {
    if (user_problem.row_sense[i] == 'L') n_L_rows++;
  }
  EXPECT_EQ(n_L_rows, 0) << "Expected all rows to be equality after conversion, but found "
                         << n_L_rows << " 'L' rows out of " << user_problem.num_rows;

  // Now solve via barrier
  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
  auto status = solve_linear_program_with_barrier(user_problem, settings, solution);

  EXPECT_EQ(status, lp_status_t::OPTIMAL);
  // min (x0+x1) s.t. (1/2)*x^T*[4,1;1,4]*x <= 1 with x0=x1
  // With x0=x1=t: (1/2)*(4t^2+t^2+t^2+4t^2) = 5t^2 <= 1
  // Min 2t at t = -1/sqrt(5), obj = -2/sqrt(5)
  EXPECT_NEAR(solution.objective, -2.0 / std::sqrt(5.0), 1e-4);
}

// Test: non-convex quadratic constraint should be rejected.
// Q = [1 2; 2 1] has eigenvalues 3 and -1 (indefinite).
TEST(general_quadratic, rejects_non_convex)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  constexpr int m  = 0;
  constexpr int n  = 2;
  constexpr int nz = 0;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 0.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 0, 0};

  user_problem.rhs.clear();
  user_problem.row_sense.clear();
  user_problem.lower          = {-inf, -inf};
  user_problem.upper          = {inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q COO: (0,0,1), (1,0,4), (1,1,1) → H(0,0)=2, H(1,0)=4, H(1,1)=2
  // Full H = [2 4; 4 2], eigenvalues 6 and -2 → indefinite
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "non_convex";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 1.0;
  qc.rows                 = {0, 1, 1};
  qc.cols                 = {0, 0, 1};
  qc.vals                 = {1.0, 4.0, 1.0};

  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0};

  std::vector<qc_t> qcs = {qc};

  // Should throw validation error for non-convex Q
  EXPECT_THROW(
    (convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem)),
    cuopt::logic_error);
}

// End-to-end: cross-only indefinite Q (issue #1434). H = [[0, 2]; [2, 0]] has zero diagonals so
// LDLT returns rank 0 without a negative pivot; must still be rejected as non-convex via
// solve_qcqp.
TEST(general_quadratic, rejects_cross_only_indefinite)
{
  raft::handle_t handle{};
  init_handler(&handle);

  // H = [[0, 2]; [2, 0]] from [ 4 x * y ] in LP bracket notation.
  auto lp = io::read_lp_from_string<i_t, f_t>(R"LP(
Minimize
  obj: x + y
Subject To
  q0: [ 4 x * y ] <= 0.5
Bounds
  -1 <= x <= 1
  -1 <= y <= 1
End
)LP");

  ASSERT_TRUE(lp.has_quadratic_constraints());
  ASSERT_EQ(lp.get_quadratic_constraints().size(), 1u);

  const i_t n = lp.get_n_variables();
  const i_t m = lp.get_n_constraints();
  EXPECT_EQ(n, 2);
  EXPECT_EQ(m, 0);

  user_problem_t<i_t, f_t> user_problem(&handle);
  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = lp.get_objective_coefficients();

  // Initialize the empty A matrix
  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = 0;
  user_problem.A.reallocate(0);
  user_problem.A.col_start.assign(n + 1, 0);

  user_problem.rhs.clear();
  user_problem.row_sense.clear();
  user_problem.lower          = lp.get_variable_lower_bounds();
  user_problem.upper          = lp.get_variable_upper_bounds();
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  const auto& src_qc = lp.get_quadratic_constraints()[0];
  qc_t qc;
  qc.constraint_row_index = src_qc.constraint_row_index;
  qc.constraint_row_name  = src_qc.constraint_row_name;
  qc.constraint_row_type  = src_qc.constraint_row_type;
  qc.linear_values        = src_qc.linear_values;
  qc.linear_indices       = src_qc.linear_indices;
  qc.rhs_value            = src_qc.rhs_value;
  qc.rows                 = src_qc.rows;
  qc.cols                 = src_qc.cols;
  qc.vals                 = src_qc.vals;

  csr_matrix_t<i_t, f_t> csr_A(m, n, 0);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0};

  std::vector<qc_t> qcs = {qc};

  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  try {
    convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem);
    csr_A.to_compressed_col(user_problem.A);
    lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
    (void)solve_linear_program_with_barrier(user_problem, settings, solution);
    FAIL() << "Expected ValidationError for cross-only indefinite Q";
  } catch (const cuopt::logic_error& e) {
    EXPECT_EQ(e.get_error_type(), cuopt::error_type_t::ValidationError);
    EXPECT_THAT(e.what(), testing::HasSubstr("non-convex"));
    EXPECT_THAT(e.what(), testing::HasSubstr("q0"));
  }
}

// Test: rank-deficient PSD Q (e.g., Q = v*v^T with v = [1, 1])
// minimize x0 + x1
// subject to (x0 + x1)^2 <= 4   (i.e., |x0 + x1| <= 2)
// Q = [1 1; 1 1] has rank 1, eigenvalues 0 and 2.
// Optimal: x0 + x1 = -2, objective = -2
TEST(general_quadratic, rank_deficient_psd_solve)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  constexpr int m  = 1;
  constexpr int n  = 2;
  constexpr int nz = 2;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 0.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 1, 2};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;
  user_problem.A.i[1]      = 0;
  user_problem.A.x[1]      = -1.0;

  user_problem.rhs            = {0.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf};
  user_problem.upper          = {inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q = [1 2; 2 1] gives H = [2 2; 2 2] (rank 1), rhs = 4
  // (1/2)*x^T*[2,2;2,2]*x = (x0+x1)^2 <= 4
  // With x0=x1=t: (2t)^2 <= 4 → t >= -1, obj = 2t = -2
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "rank1_cone";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 4.0;
  qc.rows                 = {0, 1, 1};
  qc.cols                 = {0, 0, 1};
  qc.vals                 = {1.0, 2.0, 1.0};

  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 2};
  csr_A.j         = {0, 1};
  csr_A.x         = {1.0, -1.0};

  std::vector<qc_t> qcs = {qc};
  convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem);

  // Convert CSR back to CSC for the barrier solver
  csr_A.to_compressed_col(user_problem.A);

  // The cone dimension should be rank + 2 = 1 + 2 = 3
  ASSERT_EQ(user_problem.second_order_cone_dims.size(), 1u);
  EXPECT_EQ(user_problem.second_order_cone_dims[0], 3);

  // Solve
  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
  auto status = solve_linear_program_with_barrier(user_problem, settings, solution);

  EXPECT_EQ(status, lp_status_t::OPTIMAL);
  // x0=x1=t from equality. Objective = x0 = t.
  // Quadratic form from COO (0,0,1),(1,0,2),(1,1,1): H=[2,2;2,2].
  // (1/2)*x^T*H*x = (1/2)*(2t^2+2t^2+2t^2+2t^2) = 4t^2 <= 4, so t >= -1.
  // min x0 = min t = -1.
  EXPECT_NEAR(solution.objective, -1.0, 1e-4);
}

TEST(general_quadratic, mixed_general_and_affine_soc_conversion)
{
  raft::handle_t handle{};
  init_handler(&handle);

  // qc_general: [ x ^ 2 + 2 x * y + y ^ 2 ] <= 4  (nonzero rhs -> general LDLT path)
  // affine:  - z + [ 2 x ^ 2 + 2 y ^ 2 ] <= 0 (linear part -> general LDLT path)
  // Order matters: general first reproduces the hub1 failure mode before the fix.
  auto lp = io::read_lp_from_string<i_t, f_t>(R"LP(
Minimize
  obj: x + y
Subject To
  qc_general: [ x ^ 2 + 2 x * y + y ^ 2 ] <= 4
  affine: - z + [ 2 x ^ 2 + 2 y ^ 2 ] <= 0
Bounds
  x free
  y free
  z free
End
)LP");

  ASSERT_TRUE(lp.has_quadratic_constraints());
  ASSERT_EQ(lp.get_quadratic_constraints().size(), 2u);
  EXPECT_EQ(lp.get_quadratic_constraints()[0].constraint_row_name, "qc_general");
  EXPECT_EQ(lp.get_quadratic_constraints()[1].constraint_row_name, "affine");

  const i_t n = lp.get_n_variables();
  const i_t m = lp.get_n_constraints();
  EXPECT_EQ(n, 3);
  EXPECT_EQ(m, 0);

  user_problem_t<i_t, f_t> user_problem(&handle);
  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = lp.get_objective_coefficients();

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = 0;
  user_problem.A.reallocate(0);
  user_problem.A.col_start.assign(n + 1, 0);

  user_problem.rhs.clear();
  user_problem.row_sense.clear();
  user_problem.lower          = lp.get_variable_lower_bounds();
  user_problem.upper          = lp.get_variable_upper_bounds();
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  csr_matrix_t<i_t, f_t> csr_A(m, n, 0);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0};

  std::vector<qc_t> qcs;
  qcs.reserve(lp.get_quadratic_constraints().size());
  for (const auto& src_qc : lp.get_quadratic_constraints()) {
    qc_t qc;
    qc.constraint_row_index = src_qc.constraint_row_index;
    qc.constraint_row_name  = src_qc.constraint_row_name;
    qc.constraint_row_type  = src_qc.constraint_row_type;
    qc.linear_values        = src_qc.linear_values;
    qc.linear_indices       = src_qc.linear_indices;
    qc.rhs_value            = src_qc.rhs_value;
    qc.rows                 = src_qc.rows;
    qc.cols                 = src_qc.cols;
    qc.vals                 = src_qc.vals;
    qcs.push_back(std::move(qc));
  }
  EXPECT_NO_THROW(
    (convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem)));

  csr_A.to_compressed_col(user_problem.A);

  EXPECT_EQ(user_problem.A.n, user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.objective.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.lower.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.upper.size()), user_problem.num_cols);
  EXPECT_EQ(static_cast<int>(user_problem.var_types.size()), user_problem.num_cols);
  EXPECT_GE(user_problem.num_cols, n + 2);
  EXPECT_GT(user_problem.second_order_cone_dims.size(), 0u);
  EXPECT_GT(user_problem.cone_var_start, 0);

  i_t cone_end = user_problem.cone_var_start;
  for (i_t d : user_problem.second_order_cone_dims) {
    cone_end += d;
  }
  EXPECT_EQ(cone_end, user_problem.num_cols);

  // Solve and verify optimum: min (x+y) s.t. (x+y)^2 <= 4 and 2(x^2+y^2) - z <= 0.
  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
  auto status = solve_linear_program_with_barrier(user_problem, settings, solution);

  EXPECT_EQ(status, lp_status_t::OPTIMAL);
  EXPECT_NEAR(solution.objective, -2.0, 1e-4);

  project_barrier_solution_to_model_variables(user_problem, solution);
  ASSERT_EQ(static_cast<int>(solution.x.size()), n);

  const f_t x = solution.x[0];
  const f_t y = solution.x[1];
  const f_t z = solution.x[2];
  EXPECT_NEAR(x + y, -2.0, 1e-3);
  EXPECT_LE(x * x + 2.0 * x * y + y * y - 4.0, 1e-6);
  EXPECT_LE(-z + 2.0 * x * x + 2.0 * y * y, 1e-6);
}

// Test: general quadratic constraint WITH an inequality linear constraint.
// minimize x0 + x1
// subject to x^T [2 1; 1 2] x <= 1   (quadratic, via general path)
//            x0 + x1 <= 10            (linear inequality)
//            x0 - x1 = 0             (linear equality)
// The inequality is inactive at optimum, so same answer as dense_pd_2x2_solve.
TEST(general_quadratic, with_inequality_constraint)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  // 2 constraints: one equality, one inequality
  constexpr int m  = 2;
  constexpr int n  = 2;
  constexpr int nz = 4;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 1.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  // Col 0: rows 0 and 1. Col 1: rows 0 and 1.
  user_problem.A.col_start = {0, 2, 4};
  user_problem.A.i[0]      = 0;  // row 0: x0 - x1 = 0
  user_problem.A.x[0]      = 1.0;
  user_problem.A.i[1]      = 1;  // row 1: x0 + x1 <= 10
  user_problem.A.x[1]      = 1.0;
  user_problem.A.i[2]      = 0;  // row 0: x0 - x1 = 0
  user_problem.A.x[2]      = -1.0;
  user_problem.A.i[3]      = 1;  // row 1: x0 + x1 <= 10
  user_problem.A.x[3]      = 1.0;

  user_problem.rhs            = {0.0, 10.0};
  user_problem.row_sense      = {'E', 'L'};
  user_problem.lower          = {-inf, -inf};
  user_problem.upper          = {inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q COO: (0,0,2), (1,0,1), (1,1,2) → H = [4,1;1,4]
  // (1/2) x^T [4,1;1,4] x <= 1
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "ellipse_ineq";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 1.0;
  qc.rows                 = {0, 1, 1};
  qc.cols                 = {0, 0, 1};
  qc.vals                 = {2.0, 1.0, 2.0};

  // Build CSR matching the A matrix
  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 2, 4};
  csr_A.j         = {0, 1, 0, 1};
  csr_A.x         = {1.0, -1.0, 1.0, 1.0};

  std::vector<qc_t> qcs = {qc};
  convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem);

  // Convert CSR back to CSC for the barrier solver
  csr_A.to_compressed_col(user_problem.A);

  // Verify cone layout
  EXPECT_GT(user_problem.second_order_cone_dims.size(), 0u);
  i_t cone_end = user_problem.cone_var_start;
  for (i_t d : user_problem.second_order_cone_dims) {
    cone_end += d;
  }
  EXPECT_EQ(cone_end, user_problem.num_cols)
    << "Cone must be trailing block: cone_var_start=" << user_problem.cone_var_start
    << " cone_end=" << cone_end << " num_cols=" << user_problem.num_cols;

  // Solve
  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
  auto status = solve_linear_program_with_barrier(user_problem, settings, solution);

  EXPECT_EQ(status, lp_status_t::OPTIMAL);
  // Same as dense_pd_2x2 test: -2/sqrt(5)
  EXPECT_NEAR(solution.objective, -2.0 / std::sqrt(5.0), 1e-4);
}

// Test: minimize t subject to ||A*x - b||^2 <= t, with b = A*e (b in range of A).
// Since b is achievable, optimal t* = 0 (at x = e).
//
// A = [1 1; 1 -1; 0 1] (3x2), e = [1, 1], b = A*e = [2, 0, 1]
// A^T*A = [2 0; 0 3], A^T*b = [2, 3], b^T*b = 5
// Variables: z = (x0, x1, t). Objective: min t → c_obj = (0, 0, 1).
// Quadratic constraint: x^T*(A^T*A)*x - 2*(A^T*b)^T*x - t <= -b^T*b
//   Q COO (3x3, only x-block): (0,0,2), (1,1,3)
//   linear: (-4, -6, -1)
//   rhs: -5
TEST(general_quadratic, least_squares_b_in_range)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  // Variables: x0, x1, u (u = t - b^T*b = t - 5).
  // Linear constraint: x0 + x1 = 2 (one row of Ax = b, helps bound x)
  constexpr int m  = 1;
  constexpr int n  = 3;  // x0, x1, u
  constexpr int nz = 2;

  user_problem.num_rows     = m;
  user_problem.num_cols     = n;
  user_problem.objective    = {0.0, 0.0, 1.0};  // minimize u (obj = u + 5 = t)
  user_problem.obj_constant = 5.0;

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 1, 2, 2};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;
  user_problem.A.i[1]      = 0;
  user_problem.A.x[1]      = 1.0;

  user_problem.rhs            = {2.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf, -5.0};  // u >= -5 (since u = t-5, t >= 0)
  user_problem.upper          = {inf, inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Quadratic constraint: x^T*(A^T*A)*x - 2*(A^T*b)^T*x - u <= 0
  // This is equivalent to ||Ax - b||^2 <= t (with t = s + b^T*b, but we use t directly).
  // Reformulated with rhs = 0: x^T*Q*x + c^T*z <= 0
  // Q COO: (0,0,2), (1,1,3) — diagonal of A^T*A
  // linear: (-4, -6, -1)  — (-2*A^T*b on x, -1 on t)
  // rhs: 0
  // Note: ||Ax-b||^2 = x^T*Q*x - 2*(A^T*b)^T*x + b^T*b, so constraint is
  //   ||Ax-b||^2 - t <= 0 ⟺ x^T*Q*x - 2*(A^T*b)^T*x + b^T*b - t <= 0
  // We absorb b^T*b into the objective: min t, with t = s + b^T*b where s is our variable.
  // Simpler: just use variables (x0, x1, s) where s = t - b^T*b, minimize s (obj* = -b^T*b + t*).
  // Actually simplest: since b=A*e, optimal is t*=0, just verify obj near 0.
  // Let's use rhs = 0 formulation: x^T*Q*x - 2*(A^T*b)^T*x + 5 - t <= 0
  // i.e. x^T*Q*x - 2*(A^T*b)^T*x - t <= -5 ... that's negative rhs again.
  //
  // Alternative: use variable substitution. Let u = t - 5. Then constraint:
  //   x^T*Q*x - 4*x0 - 6*x1 - u <= 0 (rhs = 0), and objective = min(u + 5).
  // At optimum x=(1,1), constraint: 2+3-4-6-u<=0 → -5-u<=0 → u>=-5, so min u=-5, obj=0.
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "least_squares";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 0.0;
  qc.rows                 = {0, 1};
  qc.cols                 = {0, 1};
  qc.vals                 = {2.0, 3.0};
  qc.linear_values        = {-4.0, -6.0, -1.0};
  qc.linear_indices       = {0, 1, 2};

  // Build CSR with the linear constraint: x0 + x1 = 2
  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 2};
  csr_A.j         = {0, 1};
  csr_A.x         = {1.0, 1.0};

  std::vector<qc_t> qcs = {qc};
  convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem);
  csr_A.to_compressed_col(user_problem.A);

  // Verify cone layout
  i_t cone_end_ls = user_problem.cone_var_start;
  for (i_t d : user_problem.second_order_cone_dims) {
    cone_end_ls += d;
  }
  EXPECT_EQ(cone_end_ls, user_problem.num_cols)
    << "cone_var_start=" << user_problem.cone_var_start << " cone_end=" << cone_end_ls
    << " num_cols=" << user_problem.num_cols;

  // Check that cone variables have valid bounds for barrier
  for (i_t j = user_problem.cone_var_start; j < user_problem.num_cols; ++j) {
    EXPECT_TRUE(user_problem.lower[j] == 0.0 || user_problem.lower[j] <= -1e30)
      << "cone var " << j << " has invalid lower=" << user_problem.lower[j];
    EXPECT_TRUE(user_problem.upper[j] >= 1e30)
      << "cone var " << j << " has invalid upper=" << user_problem.upper[j];
  }

  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
  auto status = solve_linear_program_with_barrier(user_problem, settings, solution);

  EXPECT_EQ(status, lp_status_t::OPTIMAL);
  // b is in range(A) so optimal t* = 0.
  // solution.objective = u* = -5; total objective = u* + obj_constant = -5 + 5 = 0
  EXPECT_NEAR(solution.objective + user_problem.obj_constant, 0.0, 1e-3);
}

// Test: minimize t subject to ||A*x - b||^2 <= t, with b NOT in range(A).
// Optimal t* = ||A*x* - b||^2 > 0 where x* is the least-squares solution.
//
// A = [1 0; 0 1; 0 0] (3x2), b = [1, 1, 1]
// A^T*A = I_2, A^T*b = [1, 1], b^T*b = 3
// Least-squares solution: x* = A^T*b = [1, 1], residual = b - A*x* = [0, 0, 1]
// Optimal t* = ||residual||^2 = 1
//
// Variables: z = (x0, x1, t). Objective: min t.
// Q COO: (0,0,1), (1,1,1) — identity A^T*A
// linear: (-2, -2, -1) — i.e. -2*A^T*b and -1 for t
// rhs: -3 — i.e. -b^T*b
TEST(general_quadratic, least_squares_b_not_in_range)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  constexpr int m  = 1;
  constexpr int n  = 3;  // x0, x1, t
  constexpr int nz = 2;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {0.0, 0.0, 1.0};  // minimize t

  // Equality: x0 + x1 = 2 (bounds x, but the LS solution x*=[1,1] satisfies this)
  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 1, 2, 2};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;
  user_problem.A.i[1]      = 0;
  user_problem.A.x[1]      = 1.0;

  user_problem.rhs            = {2.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf, 0.0};  // t >= 0
  user_problem.upper          = {inf, inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Quadratic constraint: x^T*I*x - 2*[1,1]*x - t <= -3
  // i.e. x0^2 + x1^2 - 2*x0 - 2*x1 - t <= -3
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "least_squares_nofit";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = -3.0;
  qc.rows                 = {0, 1};
  qc.cols                 = {0, 1};
  qc.vals                 = {1.0, 1.0};
  qc.linear_values        = {-2.0, -2.0, -1.0};
  qc.linear_indices       = {0, 1, 2};

  // Build CSR: x0 + x1 = 2
  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 2};
  csr_A.j         = {0, 1};
  csr_A.x         = {1.0, 1.0};

  std::vector<qc_t> qcs = {qc};
  convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem);
  csr_A.to_compressed_col(user_problem.A);

  simplex_solver_settings_t<i_t, f_t> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  settings.dualize          = 0;

  lp_solution_t<i_t, f_t> solution(user_problem.num_rows, user_problem.num_cols);
  auto status = solve_linear_program_with_barrier(user_problem, settings, solution);

  EXPECT_EQ(status, lp_status_t::OPTIMAL);
  // b is NOT in range(A), optimal t* = ||residual||^2 = 1
  EXPECT_NEAR(solution.objective, 1.0, 1e-3);
}

// Test: x0^2 + x1^2 - t^2 <= 0 with t >= 0 should be accepted (valid SOC: ||x|| <= t).
TEST(general_quadratic, soc_head_nonneg_accepted)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  // Variables: x0, x1, t. Constraint: x0^2 + x1^2 - t^2 <= 0
  constexpr int m  = 1;
  constexpr int n  = 3;
  constexpr int nz = 2;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 0.0, 0.0};  // minimize x0

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 0, 0, 2};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;  // dummy row for barrier: t <= 10
  user_problem.A.i[1]      = 0;
  user_problem.A.x[1]      = 0.0;  // placeholder

  // Actually just use: x1 = 1 as a simple equality
  user_problem.A.col_start = {0, 0, 1, 1};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;

  user_problem.rhs            = {1.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf, 0.0};  // t >= 0
  user_problem.upper          = {inf, inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q COO: x0^2 + x1^2 - t^2 <= 0
  // (0,0,1), (1,1,1), (2,2,-1)
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "soc_valid";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 0.0;
  qc.rows                 = {0, 1, 2};
  qc.cols                 = {0, 1, 2};
  qc.vals                 = {1.0, 1.0, -1.0};

  csr_matrix_t<i_t, f_t> csr_A(m, n, 1);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 1};
  csr_A.j         = {1};
  csr_A.x         = {1.0};

  std::vector<qc_t> qcs = {qc};
  // Should NOT throw — head variable t has lower >= 0
  EXPECT_NO_THROW(
    (convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem)));

  // Verify it produced a cone
  EXPECT_GT(user_problem.second_order_cone_dims.size(), 0u);
}

// Test: x0^2 + x1^2 - t^2 <= 0 with t free should be rejected (non-convex without t >= 0).
TEST(general_quadratic, soc_head_free_rejected)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  constexpr int m  = 1;
  constexpr int n  = 3;
  constexpr int nz = 1;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 0.0, 0.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 0, 1, 1};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;

  user_problem.rhs            = {1.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf, -inf};  // t is FREE — no lower bound
  user_problem.upper          = {inf, inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q COO: x0^2 + x1^2 - t^2 <= 0 (same Q, but t is free)
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "soc_invalid";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 0.0;
  qc.rows                 = {0, 1, 2};
  qc.cols                 = {0, 1, 2};
  qc.vals                 = {1.0, 1.0, -1.0};

  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 1};
  csr_A.j         = {1};
  csr_A.x         = {1.0};

  std::vector<qc_t> qcs = {qc};
  // Head variable t is free with no constraint implying t >= 0, so this is non-convex.
  EXPECT_THROW(
    (convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem)),
    cuopt::logic_error);
}

// Test: x0^2 + x1^2 - 2*y*z <= 0 with y >= 0, z >= 0 should be accepted (valid rotated SOC).
TEST(general_quadratic, rotated_soc_heads_nonneg_accepted)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  // Variables: x0, x1, y, z. Constraint: x0^2 + x1^2 - 2*y*z <= 0
  constexpr int m  = 1;
  constexpr int n  = 4;
  constexpr int nz = 1;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 0.0, 0.0, 0.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 0, 1, 1, 1};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;

  user_problem.rhs            = {1.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf, 0.0, 0.0};  // y >= 0, z >= 0
  user_problem.upper          = {inf, inf, inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q COO: x0^2 + x1^2 - 2*y*z <= 0 (canonical single cross term)
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "rsoc_valid";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 0.0;
  qc.rows                 = {0, 1, 2};
  qc.cols                 = {0, 1, 3};
  qc.vals                 = {1.0, 1.0, -2.0};

  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 1};
  csr_A.j         = {1};
  csr_A.x         = {1.0};

  std::vector<qc_t> qcs = {qc};
  // Should NOT throw — both head variables y and z have lower >= 0
  EXPECT_NO_THROW(
    (convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem)));

  EXPECT_GT(user_problem.second_order_cone_dims.size(), 0u);
}

// Test: x0^2 + x1^2 - 2*y*z <= 0 with y free, z free should be rejected (non-convex).
TEST(general_quadratic, rotated_soc_heads_free_rejected)
{
  raft::handle_t handle{};
  init_handler(&handle);

  user_problem_t<i_t, f_t> user_problem(&handle);

  constexpr int m  = 1;
  constexpr int n  = 4;
  constexpr int nz = 1;

  user_problem.num_rows  = m;
  user_problem.num_cols  = n;
  user_problem.objective = {1.0, 0.0, 0.0, 0.0};

  user_problem.A.m      = m;
  user_problem.A.n      = n;
  user_problem.A.nz_max = nz;
  user_problem.A.reallocate(nz);
  user_problem.A.col_start = {0, 0, 1, 1, 1};
  user_problem.A.i[0]      = 0;
  user_problem.A.x[0]      = 1.0;

  user_problem.rhs            = {1.0};
  user_problem.row_sense      = {'E'};
  user_problem.lower          = {-inf, -inf, -inf, -inf};  // y and z are FREE
  user_problem.upper          = {inf, inf, inf, inf};
  user_problem.num_range_rows = 0;
  user_problem.var_types.assign(n, variable_type_t::CONTINUOUS);

  // Q COO: same as above
  qc_t qc;
  qc.constraint_row_index = 0;
  qc.constraint_row_name  = "rsoc_invalid";
  qc.constraint_row_type  = 'L';
  qc.rhs_value            = 0.0;
  qc.rows                 = {0, 1, 2};
  qc.cols                 = {0, 1, 3};
  qc.vals                 = {1.0, 1.0, -2.0};

  csr_matrix_t<i_t, f_t> csr_A(m, n, nz);
  csr_A.m         = m;
  csr_A.n         = n;
  csr_A.row_start = {0, 1};
  csr_A.j         = {1};
  csr_A.x         = {1.0};

  std::vector<qc_t> qcs = {qc};
  // Head variables y and z are free with no constraints implying non-negativity.
  EXPECT_THROW(
    (convert_quadratic_constraints_to_second_order_cones<i_t, f_t>(n, qcs, csr_A, user_problem)),
    cuopt::logic_error);
}

// Test QCQP with rotated SOC constraint and quadratic objective using high-level API.
// This is the recommended way to solve QCQP problems.
// minimize (1/2)*x^2 - x   (quadratic objective)
// subject to x^2 - 2*t*u <= 0  (rotated SOC)
//            t = 1, u = 0.5
// Optimal: x = 1, objective = -0.5
TEST(general_quadratic, qcqp_rotated_soc)
{
  raft::handle_t handle{};

  auto problem = io::read_lp_from_string<i_t, f_t>(R"LP(
Minimize
  - x + [ x ^2 ] / 2
Subject To
  t_eq: t = 1
  u_eq: u = 0.5
  rsoc: [ x ^2 - 2 t * u ] <= 0
Bounds
  x free
  t >= 0
  u >= 0
End
)LP");

  ASSERT_TRUE(problem.has_quadratic_objective());
  ASSERT_TRUE(problem.has_quadratic_constraints());
  ASSERT_EQ(problem.get_quadratic_constraints().size(), 1u);

  pdlp_solver_settings_t<i_t, f_t> settings;
  auto solution = solve_lp(&handle, problem, settings);

  EXPECT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  // Optimal: x=1, objective = (1/2)*1 - 1 = -0.5
  EXPECT_NEAR(solution.get_objective_value(), -0.5, 1e-4);
}

// A rotated SOC head without a non-negative lower bound is thrown, not returned as NoTermination.
TEST(general_quadratic, qcqp_rotated_soc_free_head_throws)
{
  raft::handle_t handle{};

  auto problem = io::read_lp_from_string<i_t, f_t>(R"LP(
Minimize
  - x
Subject To
  c: t + u <= 2
  rsoc: [ x ^2 - 2 t * u ] <= 0
Bounds
  x free
  t free
  u >= 0
End
)LP");

  pdlp_solver_settings_t<i_t, f_t> settings;
  try {
    solve_lp(&handle, problem, settings);
    FAIL() << "Expected a rotated second-order cone validation error";
  } catch (const cuopt::logic_error& error) {
    EXPECT_EQ(error.get_error_type(), cuopt::error_type_t::ValidationError);
    EXPECT_NE(std::string(error.what()).find("non-negative lower bound"), std::string::npos);
  }
}

// Test: verify that the solver returns a solution of the correct size when hitting time or
// iteration limits.
TEST(general_quadratic, socp_limits_return_model_sized_primal)
{
  raft::handle_t handle{};
  auto problem = io::read_lp_from_string<i_t, f_t>(R"LP(
Minimize
  - x + impact + [ 2 x ^2 ] / 2
Subject To
  abs_hi: x - absolute <= 0.5
  abs_lo: x + absolute >= 0.5
  q_root: - absolute + [ root ^2 ] <= 0
  q_impact: [ absolute ^2 - impact * root ] <= 0
Bounds
  0 <= x <= 1
End
)LP");
  const i_t n  = problem.get_n_variables();

  auto expect_model_sized = [&](pdlp_solver_settings_t<i_t, f_t> settings,
                                pdlp_termination_status_t expected_status) {
    settings.method = method_t::Barrier;
    auto solution   = solve_lp(&handle, problem, settings);
    EXPECT_EQ(solution.get_termination_status(), expected_status);
    EXPECT_EQ(solution.get_primal_solution().size(), n);
    EXPECT_EQ(solution.get_reduced_cost().size(), n);
  };

  {
    SCOPED_TRACE("time limit");
    pdlp_solver_settings_t<i_t, f_t> settings;
    settings.time_limit = 0.0;
    expect_model_sized(settings, pdlp_termination_status_t::TimeLimit);
  }
  {
    SCOPED_TRACE("iteration limit");
    pdlp_solver_settings_t<i_t, f_t> settings;
    settings.iteration_limit = 3;
    expect_model_sized(settings, pdlp_termination_status_t::IterationLimit);
  }
}

}  // namespace cuopt::mathematical_optimization::barrier::test
