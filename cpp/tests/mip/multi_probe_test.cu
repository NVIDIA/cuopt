/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "../linear_programming/utilities/pdlp_test_utilities.cuh"
#include "mip_utils.cuh"

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <mip_heuristics/mip_scaling_strategy.cuh>
#include <pdlp/utilities/problem_checking.cuh>
#include <presolve/bounds_presolve.cuh>
#include <presolve/multi_probe.cuh>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>
#include <utilities/common_utils.hpp>
#include <utilities/error.hpp>
#include <utilities/timer.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::test {

inline auto make_async() { return rmm::mr::cuda_async_memory_resource(); }

static void init_handler(const raft::handle_t* handle_ptr)
{
  // Init cuBlas / cuSparse context here to avoid having it during solving time
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublassetpointermode(
    handle_ptr->get_cublas_handle(), CUBLAS_POINTER_MODE_DEVICE, handle_ptr->get_stream().get()));
  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsesetpointermode(handle_ptr->get_cusparse_handle(),
                                                                 CUSPARSE_POINTER_MODE_DEVICE,
                                                                 handle_ptr->get_stream().get()));
}

std::tuple<std::vector<int>, std::vector<double>, std::vector<double>> select_k_random(
  mip::problem_t<int, double>& problem, int sample_size)
{
  auto seed = std::random_device{}();
  std::cerr << "Tested with seed " << seed << "\n";
  problem.compute_n_integer_vars();
  auto [v_lb, v_ub] = extract_host_bounds<double>(problem.variable_bounds, problem.handle_ptr);
  auto int_var_id   = host_copy(problem.integer_indices, problem.handle_ptr->get_stream());
  int_var_id.erase(
    std::remove_if(int_var_id.begin(),
                   int_var_id.end(),
                   [v_lb_sp = v_lb, v_ub_sp = v_ub](auto id) {
                     return !(std::isfinite(v_lb_sp[id]) && std::isfinite(v_ub_sp[id]));
                   }),
    int_var_id.end());
  sample_size = std::min(sample_size, static_cast<int>(int_var_id.size()));
  std::vector<int> random_int_vars;
  std::mt19937 m{seed};
  std::sample(
    int_var_id.begin(), int_var_id.end(), std::back_inserter(random_int_vars), sample_size, m);
  std::vector<double> probe_0(sample_size);
  std::vector<double> probe_1(sample_size);
  for (int i = 0; i < static_cast<int>(random_int_vars.size()); ++i) {
    if (i % 2) {
      probe_0[i] = v_lb[random_int_vars[i]];
      probe_1[i] = v_ub[random_int_vars[i]];
    } else {
      probe_1[i] = v_lb[random_int_vars[i]];
      probe_0[i] = v_ub[random_int_vars[i]];
    }
  }
  return std::make_tuple(std::move(random_int_vars), std::move(probe_0), std::move(probe_1));
}

std::pair<std::vector<thrust::pair<int, double>>, std::vector<thrust::pair<int, double>>>
convert_probe_tuple(std::tuple<std::vector<int>, std::vector<double>, std::vector<double>>& probe)
{
  std::vector<thrust::pair<int, double>> probe_first;
  std::vector<thrust::pair<int, double>> probe_second;
  for (size_t i = 0; i < std::get<0>(probe).size(); ++i) {
    probe_first.emplace_back(thrust::make_pair(std::get<0>(probe)[i], std::get<1>(probe)[i]));
    probe_second.emplace_back(thrust::make_pair(std::get<0>(probe)[i], std::get<2>(probe)[i]));
  }
  return std::make_pair(std::move(probe_first), std::move(probe_second));
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>
bounds_probe_results(mip::bound_presolve_t<int, double>& bnd_prb_0,
                     mip::bound_presolve_t<int, double>& bnd_prb_1,
                     mip::problem_t<int, double>& problem,
                     const std::pair<std::vector<thrust::pair<int, double>>,
                                     std::vector<thrust::pair<int, double>>>& probe)
{
  auto& probe_first  = std::get<0>(probe);
  auto& probe_second = std::get<1>(probe);
  rmm::device_uvector<double> b_lb_0(problem.n_variables, problem.handle_ptr->get_stream());
  rmm::device_uvector<double> b_ub_0(problem.n_variables, problem.handle_ptr->get_stream());
  rmm::device_uvector<double> b_lb_1(problem.n_variables, problem.handle_ptr->get_stream());
  rmm::device_uvector<double> b_ub_1(problem.n_variables, problem.handle_ptr->get_stream());
  bnd_prb_0.solve(problem, probe_first);
  bnd_prb_0.set_updated_bounds(problem.handle_ptr, make_span(b_lb_0), make_span(b_ub_0));
  bnd_prb_1.solve(problem, probe_second);
  bnd_prb_1.set_updated_bounds(problem.handle_ptr, make_span(b_lb_1), make_span(b_ub_1));

  auto stream = problem.handle_ptr->get_stream();
  auto h_lb_0 = host_copy(b_lb_0, stream);
  auto h_ub_0 = host_copy(b_ub_0, stream);
  auto h_lb_1 = host_copy(b_lb_1, stream);
  auto h_ub_1 = host_copy(b_ub_1, stream);
  return std::make_tuple(
    std::move(h_lb_0), std::move(h_ub_0), std::move(h_lb_1), std::move(h_ub_1));
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>
multi_probe_results(
  mip::multi_probe_t<int, double>& prb,
  mip::problem_t<int, double>& problem,
  const std::tuple<std::vector<int>, std::vector<double>, std::vector<double>>& probe_tuple)
{
  prb.solve(problem, probe_tuple);
  auto stream = problem.handle_ptr->get_stream();
  rmm::device_uvector<double> m_lb_0(problem.n_variables, stream);
  rmm::device_uvector<double> m_ub_0(problem.n_variables, stream);
  rmm::device_uvector<double> m_lb_1(problem.n_variables, stream);
  rmm::device_uvector<double> m_ub_1(problem.n_variables, stream);
  prb.set_updated_bounds(problem.handle_ptr, make_span(m_lb_0), make_span(m_ub_0), 0);
  prb.set_updated_bounds(problem.handle_ptr, make_span(m_lb_1), make_span(m_ub_1), 1);

  auto h_lb_0 = host_copy(m_lb_0, stream);
  auto h_ub_0 = host_copy(m_ub_0, stream);
  auto h_lb_1 = host_copy(m_lb_1, stream);
  auto h_ub_1 = host_copy(m_ub_1, stream);
  return std::make_tuple(
    std::move(h_lb_0), std::move(h_ub_0), std::move(h_lb_1), std::move(h_ub_1));
}

void test_multi_probe(std::string path)
{
  auto memory_resource = make_async();
  rmm::mr::set_current_device_resource(memory_resource);
  const raft::handle_t handle_{};
  cuopt::mathematical_optimization::io::mps_data_model_t<int, double> mps_problem =
    cuopt::mathematical_optimization::io::read_mps<int, double>(path, false);
  handle_.sync_stream();
  auto op_problem = mps_data_model_to_optimization_problem(&handle_, mps_problem);
  problem_checking_t<int, double>::check_problem_representation(op_problem);
  mip::problem_t<int, double> problem(op_problem);
  mip_solver_settings_t<int, double> default_settings{};
  mip::mip_solver_t<int, double> solver(problem, default_settings, cuopt::timer_t(0));
  mip::bound_presolve_t<int, double> bnd_prb_0(solver.context);
  mip::bound_presolve_t<int, double> bnd_prb_1(solver.context);
  mip::multi_probe_t<int, double> multi_probe_prs(solver.context);

  auto probe_tuple       = select_k_random(problem, 100);
  auto bounds_probe_vals = convert_probe_tuple(probe_tuple);

  auto [bnd_lb_0, bnd_ub_0, bnd_lb_1, bnd_ub_1] =
    bounds_probe_results(bnd_prb_0, bnd_prb_1, problem, bounds_probe_vals);
  auto [m_lb_0, m_ub_0, m_lb_1, m_ub_1] =
    multi_probe_results(multi_probe_prs, problem, probe_tuple);

  auto stream        = problem.handle_ptr->get_stream();
  auto bnd_min_act_0 = host_copy(bnd_prb_0.upd.min_activity, stream);
  auto bnd_max_act_0 = host_copy(bnd_prb_0.upd.max_activity, stream);
  auto bnd_min_act_1 = host_copy(bnd_prb_1.upd.min_activity, stream);
  auto bnd_max_act_1 = host_copy(bnd_prb_1.upd.max_activity, stream);

  auto mlp_min_act_0 = host_copy(multi_probe_prs.upd_0.min_activity, stream);
  auto mlp_max_act_0 = host_copy(multi_probe_prs.upd_0.max_activity, stream);
  auto mlp_min_act_1 = host_copy(multi_probe_prs.upd_1.min_activity, stream);
  auto mlp_max_act_1 = host_copy(multi_probe_prs.upd_1.max_activity, stream);

  for (int i = 0; i < (int)bnd_min_act_0.size(); ++i) {
    EXPECT_DOUBLE_EQ(bnd_min_act_0[i], mlp_min_act_0[i]);
    EXPECT_DOUBLE_EQ(bnd_max_act_0[i], mlp_max_act_0[i]);
    EXPECT_DOUBLE_EQ(bnd_min_act_1[i], mlp_min_act_1[i]);
    EXPECT_DOUBLE_EQ(bnd_max_act_1[i], mlp_max_act_1[i]);
  }
  EXPECT_EQ(host_copy(bnd_prb_0.upd.min_activity_infinite_count, stream),
            host_copy(multi_probe_prs.upd_0.min_activity_infinite_count, stream));
  EXPECT_EQ(host_copy(bnd_prb_0.upd.max_activity_infinite_count, stream),
            host_copy(multi_probe_prs.upd_0.max_activity_infinite_count, stream));
  EXPECT_EQ(host_copy(bnd_prb_1.upd.min_activity_infinite_count, stream),
            host_copy(multi_probe_prs.upd_1.min_activity_infinite_count, stream));
  EXPECT_EQ(host_copy(bnd_prb_1.upd.max_activity_infinite_count, stream),
            host_copy(multi_probe_prs.upd_1.max_activity_infinite_count, stream));

  for (int i = 0; i < (int)bnd_lb_0.size(); ++i) {
    EXPECT_DOUBLE_EQ(bnd_lb_0[i], m_lb_0[i]);
    EXPECT_DOUBLE_EQ(bnd_ub_0[i], m_ub_0[i]);
    EXPECT_DOUBLE_EQ(bnd_lb_1[i], m_lb_1[i]);
    EXPECT_DOUBLE_EQ(bnd_ub_1[i], m_ub_1[i]);
  }
}

TEST(presolve, multi_probe)
{
  std::vector<std::string> test_instances = {
    "mip/50v-10-free-bound.mps", "mip/neos5-free-bound.mps", "mip/neos5.mps"};
  for (const auto& test_instance : test_instances) {
    std::cout << "Running: " << test_instance << std::endl;
    auto path = make_path_absolute(test_instance);
    test_multi_probe(path);
  }
}

// Propagates sum_j coefficients[j] * x_j <= row_upper with bound_presolve_t and returns the
// resulting {lower, upper} bounds. At least one variable should be INTEGER so the problem is a MIP.
static std::pair<std::vector<double>, std::vector<double>> propagate_single_row(
  const std::vector<double>& coefficients,
  double row_upper,
  const std::vector<double>& lower,
  const std::vector<double>& upper,
  const std::vector<var_t>& types)
{
  const raft::handle_t handle_{};
  const double inf = std::numeric_limits<double>::infinity();
  const int n      = static_cast<int>(coefficients.size());
  optimization_problem_t<int, double> op_problem(&handle_);
  std::vector<int> variables(n), offsets{0, n};
  std::iota(variables.begin(), variables.end(), 0);
  const std::vector<double> row_lower{-inf}, row_uppers{row_upper};
  const std::vector<double> objective(n, 0);
  op_problem.set_csr_constraint_matrix(coefficients.data(),
                                       coefficients.size(),
                                       variables.data(),
                                       variables.size(),
                                       offsets.data(),
                                       offsets.size());
  op_problem.set_constraint_lower_bounds(row_lower.data(), row_lower.size());
  op_problem.set_constraint_upper_bounds(row_uppers.data(), row_uppers.size());
  op_problem.set_variable_lower_bounds(lower.data(), lower.size());
  op_problem.set_variable_upper_bounds(upper.data(), upper.size());
  op_problem.set_variable_types(types.data(), types.size());
  op_problem.set_objective_coefficients(objective.data(), objective.size());

  mip::problem_t<int, double> problem(op_problem);
  mip_solver_settings_t<int, double> settings{};
  mip::mip_solver_t<int, double> solver(problem, settings, cuopt::timer_t(0));
  mip::bound_presolve_t<int, double> bound_presolve(solver.context);
  bound_presolve.solve(problem);
  EXPECT_EQ(bound_presolve.infeas_constraints_count, 0);

  auto stream = problem.handle_ptr->get_stream();
  return {host_copy(bound_presolve.upd.lb, stream), host_copy(bound_presolve.upd.ub, stream)};
}

// x1 + x2 + x3 <= 10 with integer x1 = 2, x2 = 3 fixed and continuous x3 free. x3's own term is the
// only infinite one in the minimum activity, so propagation must derive x3 <= 5.
TEST(presolve, bound_presolve_tightens_single_free_variable)
{
  const double inf    = std::numeric_limits<double>::infinity();
  const auto [lb, ub] = propagate_single_row(
    {1, 1, 1}, 10, {2, 3, -inf}, {2, 3, inf}, {var_t::INTEGER, var_t::INTEGER, var_t::CONTINUOUS});
  EXPECT_EQ(lb, (std::vector<double>{2, 3, -inf}));
  EXPECT_EQ(ub, (std::vector<double>{2, 3, 5}));
}

// x + y <= 1 with continuous x in [-2^54, 10] and integer y in [0, 1]. The minimum activity is
// dominated by x's own term, so x <= 1 must not lose the 1 to rounding (1 + 2^54 - 2^54 would give
// x <= 0).
TEST(presolve, bound_presolve_keeps_residual_precision_with_dominant_own_term)
{
  const double big = std::ldexp(1.0, 54);
  const auto [lb, ub] =
    propagate_single_row({1, 1}, 1, {-big, 0}, {10, 1}, {var_t::CONTINUOUS, var_t::INTEGER});
  EXPECT_EQ(lb, (std::vector<double>{-big, 0}));
  EXPECT_EQ(ub, (std::vector<double>{1, 1}));
}

// Builds the MIP -inf <= rows * x <= row_upper, with rows given densely, and calls
// body(problem, solver).
template <typename body_t>
static void with_rows_problem(const std::vector<std::vector<double>>& rows,
                              const std::vector<double>& row_upper,
                              const std::vector<double>& lower,
                              const std::vector<double>& upper,
                              const std::vector<var_t>& types,
                              body_t body)
{
  const raft::handle_t handle_{};
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> coefficients;
  std::vector<int> variables, offsets{0};
  for (const auto& row : rows) {
    for (int var = 0; var < (int)row.size(); ++var) {
      if (row[var] == 0) { continue; }
      coefficients.push_back(row[var]);
      variables.push_back(var);
    }
    offsets.push_back((int)coefficients.size());
  }
  const std::vector<double> row_lower(rows.size(), -inf);
  const std::vector<double> objective(lower.size(), 0);
  optimization_problem_t<int, double> op_problem(&handle_);
  op_problem.set_csr_constraint_matrix(coefficients.data(),
                                       coefficients.size(),
                                       variables.data(),
                                       variables.size(),
                                       offsets.data(),
                                       offsets.size());
  op_problem.set_constraint_lower_bounds(row_lower.data(), row_lower.size());
  op_problem.set_constraint_upper_bounds(row_upper.data(), row_upper.size());
  op_problem.set_variable_lower_bounds(lower.data(), lower.size());
  op_problem.set_variable_upper_bounds(upper.data(), upper.size());
  op_problem.set_variable_types(types.data(), types.size());
  op_problem.set_objective_coefficients(objective.data(), objective.size());

  mip::problem_t<int, double> problem(op_problem);
  mip_solver_settings_t<int, double> settings{};
  mip::mip_solver_t<int, double> solver(problem, settings, cuopt::timer_t(0));
  body(problem, solver);
}

// x + z <= 4 and -x + y <= 0 with x free, y >= 0 and integer z in [0, 10]. Round 0 bounds x to
// [0, 4]; only with both of x's infinite terms removed from the counts can round 1 derive
// y <= 4 and z <= 4.
TEST(presolve, bound_presolve_uses_terms_that_became_finite)
{
  const double inf = std::numeric_limits<double>::infinity();
  with_rows_problem(
    {{1, 0, 1}, {-1, 1, 0}},
    {4, 0},
    {-inf, 0, 0},
    {inf, inf, 10},
    {var_t::CONTINUOUS, var_t::CONTINUOUS, var_t::INTEGER},
    [](auto& problem, auto& solver) {
      mip::bound_presolve_t<int, double> bound_presolve(solver.context);
      bound_presolve.solve(problem);
      EXPECT_EQ(bound_presolve.infeas_constraints_count, 0);
      auto stream = problem.handle_ptr->get_stream();
      EXPECT_EQ(host_copy(bound_presolve.upd.lb, stream), (std::vector<double>{0, 0, 0}));
      EXPECT_EQ(host_copy(bound_presolve.upd.ub, stream), (std::vector<double>{4, 4, 4}));
    });
}

// Integer p <= 1, binaries q and v, x free, y >= 0; rows x + p <= 0, q + v <= 1, v - x + y <= 0.
// Fixing p bounds x, so the last row ends with no infinite term. Probing q then reaches that row
// only through v, and must count x's infinite term again: y stays unbounded.
TEST(presolve, multi_probe_restores_infinite_counts_between_probes)
{
  const double inf = std::numeric_limits<double>::infinity();
  with_rows_problem(
    {{1, 0, 0, 1, 0}, {0, 1, 1, 0, 0}, {0, 0, 1, -1, 1}},
    {0, 1, 0},
    {-inf, 0, 0, -inf, 0},
    {1, 1, 1, inf, inf},
    {var_t::INTEGER, var_t::INTEGER, var_t::INTEGER, var_t::CONTINUOUS, var_t::CONTINUOUS},
    [inf](auto& problem, auto& solver) {
      mip::bound_presolve_t<int, double> bound_presolve(solver.context);
      bound_presolve.calculate_activity_on_problem_bounds(problem);
      mip::multi_probe_t<int, double> multi_probe(solver.context);
      multi_probe.root_min_activity_infinite_count =
        make_span(bound_presolve.upd.min_activity_infinite_count);
      multi_probe.root_max_activity_infinite_count =
        make_span(bound_presolve.upd.max_activity_infinite_count);
      const int p = 0, q = 1, y = 4;
      multi_probe.solve_for_interval(problem, {p, {0.0, 0.0}, {0.0, 0.0}}, problem.handle_ptr);
      multi_probe.solve_for_interval(problem, {q, {1.0, 1.0}, {1.0, 1.0}}, problem.handle_ptr);
      auto stream = problem.handle_ptr->get_stream();
      EXPECT_EQ(host_copy(multi_probe.upd_0.ub, stream)[y], inf);
      EXPECT_EQ(host_copy(multi_probe.upd_1.ub, stream)[y], inf);
    });
}

}  // namespace cuopt::mathematical_optimization::test
