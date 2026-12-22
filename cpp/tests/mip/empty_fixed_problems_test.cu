/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "../linear_programming/utilities/pdlp_test_utilities.cuh"
#include "mip_utils.cuh"

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <mip_heuristics/relaxed_lp/relaxed_lp.cuh>
#include <pdlp/pdlp.cuh>
#include <pdlp/utilities/problem_checking.cuh>
#include <presolve/trivial_presolve.cuh>
#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>
#include <utilities/error.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <thrust/count.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::test {

TEST(mip_solve, fixed_problem_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/fixed-problem.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 65, 1e-5);
}

TEST(mip_solve, fixed_problem_infeasible_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/fixed-problem-infeas.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Infeasible);
}
// Papilo proves this infeasible while the early heuristics may still be queued; the hang this
// guards against is a race, so solve repeatedly.
TEST(mip_solve, presolve_infeasible_repeated_solves)
{
  for (int i = 0; i < 100; ++i) {
    auto [termination_status, obj_val, lb] = test_mps_file("mip/presolve-infeasible-small.mps");
    ASSERT_EQ(termination_status, mip_termination_status_t::Infeasible) << "solve " << i;
  }
}

TEST(mip_solve, empty_problem_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/empty-problem-obj.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 81, 1e-5);
}

TEST(mip_solve, empty_problem_with_objective_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/empty-problem-objective-vars.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, -2, 1e-5);
}

TEST(mip_solve, empty_max_problem_with_objective_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/empty-max-problem-objective-vars.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 11, 1e-5);
}

struct fully_presolved_mip_case_t {
  bool decimal_offset;
  bool deterministic;
  const char* name;
};

class FullyPresolvedMipTest : public testing::TestWithParam<fully_presolved_mip_case_t> {};

TEST_P(FullyPresolvedMipTest, RecoversAssignmentAndBound)
{
  const auto& params = GetParam();
  const raft::handle_t handle{};
  io::mps_data_model_t<int, double> problem;

  // Pick one column in each of two rows, with at most one pick per column.
  const std::vector<int> indices{0, 1, 2, 3, 4, 5, 0, 3, 1, 4, 2, 5};
  const std::vector<int> offsets{0, 3, 6, 8, 10, 12};
  problem.set_csr_constraint_matrix(std::vector<double>(indices.size(), 1.0), indices, offsets);
  problem.set_row_types(std::vector<char>{'E', 'E', 'L', 'L', 'L'});
  problem.set_constraint_bounds(std::vector<double>(5, 1.0));
  problem.set_maximize(true);

  std::vector<double> lower_bounds(6, 0.0);
  std::vector<double> expected_assignment{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  double expected_objective = 2.0;
  if (params.decimal_offset) {
    // Keep the fixed variable so postsolve has to reconstruct the decimal objective.
    lower_bounds.push_back(1.0);
    expected_assignment.push_back(1.0);
    problem.set_objective_coefficients(std::vector<double>{0.3, 0.0, 0.0, 0.0, 0.6, 0.0, 0.7});
    problem.set_objective_offset(-0.1);
    expected_objective = 1.5;
  } else {
    problem.set_objective_coefficients(std::vector<double>{1.0, 0.0, 0.0, 0.0, 1.0, 0.0});
  }
  problem.set_variable_lower_bounds(lower_bounds);
  problem.set_variable_upper_bounds(std::vector<double>(lower_bounds.size(), 1.0));
  problem.set_variable_types(std::vector<char>(lower_bounds.size(), 'I'));

  mip_solver_settings_t<int, double> settings;
  if (params.deterministic) { settings.determinism_mode = CUOPT_MODE_DETERMINISTIC; }
  const auto solution = solve_mip(&handle, problem, settings);

  const auto& error = solution.get_error_status();
  ASSERT_EQ(error.get_error_type(), cuopt::error_type_t::Success) << error.what();
  EXPECT_EQ(cuopt::host_copy(solution.get_solution(), handle.get_stream()), expected_assignment);
  EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal);
  EXPECT_NEAR(solution.get_objective_value(), expected_objective, 1e-12);
  EXPECT_EQ(solution.get_solution_bound(), solution.get_objective_value());
  EXPECT_EQ(solution.get_mip_gap(), 0.0);
}

INSTANTIATE_TEST_SUITE_P(Presolve,
                         FullyPresolvedMipTest,
                         testing::Values(fully_presolved_mip_case_t{false, false, "IntegerDefault"},
                                         fully_presolved_mip_case_t{
                                           false, true, "IntegerDeterministic"},
                                         fully_presolved_mip_case_t{true, true, "DecimalOffset"}),
                         [](const auto& info) { return info.param.name; });

// A column in no constraint with zero cost may take any value in its bounds. It must get a finite
// one: an infinite value makes the objective 0 * inf = NaN (issue #2450).
struct empty_zero_cost_column_case_t {
  double lower;
  double upper;
  double expected;
  const char* name;
};

class EmptyZeroCostColumnTest : public testing::TestWithParam<empty_zero_cost_column_case_t> {};

static void expect_finite_optimal(const mip_solution_t<int, double>& solution,
                                  const raft::handle_t& handle,
                                  double expected_objective,
                                  double expected_empty_column_value)
{
  const auto& error = solution.get_error_status();
  ASSERT_EQ(error.get_error_type(), cuopt::error_type_t::Success) << error.what();
  EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal);
  const auto x = cuopt::host_copy(solution.get_solution(), handle.get_stream());
  ASSERT_FALSE(x.empty());
  for (double value : x) {
    EXPECT_TRUE(std::isfinite(value)) << value;
  }
  EXPECT_EQ(x.back(), expected_empty_column_value);
  EXPECT_NEAR(solution.get_objective_value(), expected_objective, 1e-6);
  EXPECT_NEAR(solution.get_mip_gap(), 0.0, 1e-6);
}

TEST_P(EmptyZeroCostColumnTest, GetsFiniteValueWithoutPresolve)
{
  const auto& params = GetParam();
  const raft::handle_t handle{};
  io::mps_data_model_t<int, double> problem;
  const double inf = std::numeric_limits<double>::infinity();

  // min x + y + 0 z  s.t.  2x + y >= 3,  x <= 5,  x integer in [0, 5],  y >= 0; z is in no row.
  problem.set_csr_constraint_matrix(
    std::vector<double>{2.0, 1.0, 1.0}, std::vector<int>{0, 1, 0}, std::vector<int>{0, 2, 3});
  problem.set_row_types(std::vector<char>{'G', 'L'});
  problem.set_constraint_bounds(std::vector<double>{3.0, 5.0});
  problem.set_objective_coefficients(std::vector<double>{1.0, 1.0, 0.0});
  problem.set_variable_lower_bounds(std::vector<double>{0.0, 0.0, params.lower});
  problem.set_variable_upper_bounds(std::vector<double>{5.0, inf, params.upper});
  problem.set_variable_types(std::vector<char>{'I', 'C', 'C'});

  mip_solver_settings_t<int, double> settings;
  settings.time_limit = 10;
  settings.presolver  = presolver_t::None;
  expect_finite_optimal(solve_mip(&handle, problem, settings), handle, 2.0, params.expected);
}

// Same columns, but with no constraints at all, which takes the solver's empty-problem shortcut.
TEST_P(EmptyZeroCostColumnTest, GetsFiniteValueInEmptyProblem)
{
  const auto& params = GetParam();
  const raft::handle_t handle{};
  io::mps_data_model_t<int, double> problem;

  // min -2x + 0 z  with x integer in [0, 1] and no constraints.
  problem.set_csr_constraint_matrix(std::vector<double>{}, std::vector<int>{}, std::vector<int>{0});
  problem.set_objective_coefficients(std::vector<double>{-2.0, 0.0});
  problem.set_variable_lower_bounds(std::vector<double>{0.0, params.lower});
  problem.set_variable_upper_bounds(std::vector<double>{1.0, params.upper});
  problem.set_variable_types(std::vector<char>{'I', 'C'});

  mip_solver_settings_t<int, double> settings;
  settings.time_limit = 10;
  settings.presolver  = presolver_t::None;
  expect_finite_optimal(solve_mip(&handle, problem, settings), handle, -2.0, params.expected);
}

INSTANTIATE_TEST_SUITE_P(
  TrivialPresolve,
  EmptyZeroCostColumnTest,
  testing::Values(
    empty_zero_cost_column_case_t{0.0, std::numeric_limits<double>::infinity(), 0.0, "LowerOnly"},
    empty_zero_cost_column_case_t{
      2.5, std::numeric_limits<double>::infinity(), 2.5, "NonzeroLowerOnly"},
    empty_zero_cost_column_case_t{-std::numeric_limits<double>::infinity(), 4.0, 4.0, "UpperOnly"},
    empty_zero_cost_column_case_t{-std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity(),
                                  0.0,
                                  "Free"},
    empty_zero_cost_column_case_t{-2.0, 3.0, 3.0, "Boxed"}),
  [](const auto& info) { return info.param.name; });

TEST(mip_solve, mip_presolved_to_lp)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/mip-presolved-to-lp.mps", 5);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 0, 1e-5);
}

}  // namespace cuopt::mathematical_optimization::test
