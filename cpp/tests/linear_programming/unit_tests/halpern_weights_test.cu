/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <pdlp/halpern_weights.cuh>
#include <pdlp/ordinary_iteration_graph_observer.hpp>
#include <pdlp/pdlp_constants.hpp>
#include <pdlp/reflected_projection_direct.cuh>
#include <utilities/manual_cuda_graph.cuh>

#include <cub/device/device_transform.cuh>
#include <raft/core/handle.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp::test {
namespace {

template <typename t>
void upload(rmm::device_uvector<t>& target, const std::vector<t>& values, cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    target.data(), values.data(), values.size() * sizeof(t), cudaMemcpyHostToDevice, stream.get()));
}

template <typename t>
std::vector<t> download(const rmm::device_uvector<t>& source, cuda::stream_ref stream)
{
  std::vector<t> result(source.size());
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    result.data(), source.data(), source.size() * sizeof(t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return result;
}

void expect_same_bits(const std::vector<double>& expected, const std::vector<double>& actual)
{
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(std::bit_cast<uint64_t>(expected[i]), std::bit_cast<uint64_t>(actual[i])) << i;
  }
}

struct scalar_state {
  explicit scalar_state(int iterations_per_graph)
    : stream{handle.get_stream()},
      iterations_per_graph{iterations_per_graph},
      age_reference{1, stream},
      age_graph{1, stream},
      weights_reference{static_cast<size_t>(iterations_per_graph + 2), stream},
      graph_weights{static_cast<size_t>(iterations_per_graph + 2), stream},
      final_weight{1, stream}
  {
  }

  void reset(int age)
  {
    const std::vector<int> ages{age};
    const std::vector<double> guards(iterations_per_graph + 2, -123.25);
    const std::vector<double> final_guard{-456.5};
    upload(age_reference, ages, stream);
    upload(age_graph, ages, stream);
    upload(weights_reference, guards, stream);
    upload(graph_weights, guards, stream);
    upload(final_weight, final_guard, stream);
    stream.sync();
  }

  void reference_step(int step)
  {
    RAFT_CUDA_TRY(cub::DeviceTransform::Transform(age_reference.data(),
                                                  weights_reference.data() + step,
                                                  1,
                                                  halpern_weight_from_iteration<int, double>{},
                                                  stream.get()));
    RAFT_CUDA_TRY(cub::DeviceTransform::Transform(
      age_reference.data(),
      age_reference.data(),
      1,
      [] __device__(int k) { return k + int(1); },
      stream.get()));
  }

  void reference()
  {
    for (int step = 0; step < iterations_per_graph; ++step) {
      reference_step(step);
    }
  }

  void prepare()
  {
    detail::prepare_graph_halpern_weights(
      age_graph.data(), graph_weights.data(), iterations_per_graph, stream);
  }

  void finish()
  {
    detail::finish_graph_halpern(
      age_graph.data(), final_weight.data(), graph_weights.data(), iterations_per_graph, stream);
  }

  void check(int expected_age)
  {
    const auto expected = download(weights_reference, stream);
    const auto observed = download(graph_weights, stream);
    expect_same_bits(expected, observed);
    EXPECT_EQ(download(age_reference, stream).at(0), expected_age);
    EXPECT_EQ(download(age_graph, stream).at(0), expected_age);
    EXPECT_EQ(std::bit_cast<uint64_t>(download(final_weight, stream).at(0)),
              std::bit_cast<uint64_t>(expected.at(iterations_per_graph - 1)));
  }

  raft::handle_t handle;
  cuda::stream_ref stream;
  int iterations_per_graph;
  rmm::device_uvector<int> age_reference, age_graph;
  rmm::device_uvector<double> weights_reference, graph_weights, final_weight;
};

TEST(GraphHalpernWeights, WeightsMatchSequentialDeviceArithmetic)
{
  for (int iterations_per_graph : {1, 3, 4, 8, 12, 16, 24, 33}) {
    scalar_state state(iterations_per_graph);
    for (int age :
         {0, 1, 51, 199, 99999, std::numeric_limits<int>::max() - iterations_per_graph - 2}) {
      state.reset(age);
      state.reference();
      state.prepare();
      EXPECT_EQ(download(state.age_graph, state.stream).at(0), age);
      EXPECT_EQ(download(state.final_weight, state.stream).at(0), -456.5);
      state.finish();
      state.check(age + iterations_per_graph);
    }
  }
}

TEST(GraphHalpernWeights, CapturedReplayReadsLiveRestartAge)
{
  scalar_state state(24);
  state.reset(0);
  state.reference();
  state.prepare();
  state.finish();
  state.check(24);  // Warm the exact operations before capture.
  state.reset(0);
  manual_cuda_graph_t graph;
  const auto body = [&]() {
    state.reference();
    state.prepare();
    state.finish();
  };
  for (int age : {24, 48, 72}) {
    graph.run(state.stream, body);
    state.check(age);
    EXPECT_TRUE(graph.is_initialized());
  }
  for (int restart_age : {0, 199, 100000}) {
    state.reset(restart_age);
    graph.run(state.stream, body);
    state.check(restart_age + 24);
  }
}

TEST(GraphHalpernWeights, CaptureRecoveryAdvancesAgeOnce)
{
  scalar_state state(24);
  state.reset(0);
  state.reference();
  state.prepare();
  state.finish();
  state.check(24);
  state.reset(0);
  manual_cuda_graph_t graph;
  int calls       = 0;
  const auto body = [&]() {
    ++calls;  // Test-only injection bookkeeping, not production solver state.
    state.prepare();
    if (calls == 1) {
      // Synchronizing the captured stream deliberately invalidates this capture.
      RAFT_CUDA_TRY(cudaStreamSynchronize(state.stream.get()));
    }
    state.reference();
    state.finish();
  };
  graph.run(state.stream, body);
  EXPECT_EQ(calls, 2);
  EXPECT_FALSE(graph.is_initialized());
  state.check(24);
  graph.run(state.stream, body);
  EXPECT_TRUE(graph.is_initialized());
  state.check(48);
}

template <template <typename> class projection_t, typename bound_t>
void compare_projection_sequence(const std::vector<bound_t>& bounds)
{
  scalar_state state(24);
  state.reset(0);
  const size_t size = bounds.size();
  std::vector<double> current(size), initial(size), input3(size), input4(size);
  for (size_t i = 0; i < size; ++i) {
    current[i] = 0.31 * (static_cast<int>(i % 17) - 8);
    initial[i] = -0.2 * current[i];
    input3[i]  = 0.1 * (static_cast<int>(i % 7) - 3);
    input4[i]  = 0.01 * (static_cast<int>(i % 11) - 5);
  }
  rmm::device_uvector<double> reference(size, state.stream), candidate(size, state.stream);
  rmm::device_uvector<double> ref_reflected(size, state.stream), new_reflected(size, state.stream);
  rmm::device_uvector<double> d_initial(size, state.stream), d_input3(size, state.stream),
    d_input4(size, state.stream), step_size(1, state.stream);
  rmm::device_uvector<bound_t> d_bounds(size, state.stream);
  const std::vector<double> step{0.125};
  upload(reference, current, state.stream);
  upload(candidate, current, state.stream);
  upload(d_initial, initial, state.stream);
  upload(d_input3, input3, state.stream);
  upload(d_input4, input4, state.stream);
  upload(d_bounds, bounds, state.stream);
  upload(step_size, step, state.stream);
  state.stream.sync();
  state.prepare();
  for (int iteration = 0; iteration < 24; ++iteration) {
    state.reference_step(iteration);
    detail::launch_direct_reflected_projection(
      reference.data(),
      d_initial.data(),
      d_input3.data(),
      d_input4.data(),
      d_bounds.data(),
      ref_reflected.data(),
      size,
      projection_t<double>(step_size.data(), state.weights_reference.data() + iteration, 1.5),
      state.stream);
    detail::launch_direct_reflected_projection(
      candidate.data(),
      d_initial.data(),
      d_input3.data(),
      d_input4.data(),
      d_bounds.data(),
      new_reflected.data(),
      size,
      projection_t<double>(step_size.data(), state.graph_weights.data() + iteration, 1.5),
      state.stream);
  }
  state.finish();
  state.check(24);
  expect_same_bits(download(reference, state.stream), download(candidate, state.stream));
  expect_same_bits(download(ref_reflected, state.stream), download(new_reflected, state.stream));
}

TEST(GraphHalpernWeights, DirectProjectionSequencePreservesBits)
{
  std::vector<double2> primal_bounds(257, double2{-1.0, 1.0});
  std::vector<double> dual_upper_bounds(257, 2.0);
  compare_projection_sequence<primal_reflected_projection>(primal_bounds);
  compare_projection_sequence<dual_reflected_projection>(dual_upper_bounds);
}

class OrdinaryIterationGraphs : public testing::Test {
 protected:
  static io::mps_data_model_t<int, double> make_model()
  {
    // Nearly parallel equality constraints keep this solve active beyond the initial
    // frequent-checkpoint phase, so the default path must actually replay graphs with multiple
    // iterations.
    io::mps_data_model_t<int, double> model;
    model.set_maximize(false);
    model.set_csr_constraint_matrix(std::vector<double>{1, 1, 1, 1.0001},
                                    std::vector<int>{0, 1, 0, 1},
                                    std::vector<int>{0, 2, 4});
    model.set_objective_coefficients(std::vector<double>{1, 2.0001});
    model.set_variable_lower_bounds(std::vector<double>{0, 0});
    model.set_variable_upper_bounds(std::vector<double>{10, 10});
    model.set_constraint_lower_bounds(std::vector<double>{5, 5.0002});
    model.set_constraint_upper_bounds(std::vector<double>{5, 5.0002});
    return model;
  }

  static pdlp_solver_settings_t<int, double> make_settings()
  {
    pdlp_solver_settings_t<int, double> settings;
    settings.method          = method_t::PDLP;
    settings.presolver       = presolver_t::None;
    settings.log_to_console  = false;
    settings.iteration_limit = 1400;
    settings.time_limit      = 30;
    settings.set_optimality_tolerance(1e-14);
    return settings;
  }

  static optimization_problem_solution_t<int, double> solve_observed(
    raft::handle_t const* handle,
    const io::mps_data_model_t<int, double>& model,
    const pdlp_solver_settings_t<int, double>& settings,
    detail::ordinary_iteration_graph_stats_t& stats,
    bool use_solver_mode = true)
  {
    detail::scoped_ordinary_iteration_graph_observer_t observer{stats};
    return solve_lp(handle, model, settings, true, use_solver_mode);
  }

  static void expect_dispatch(const detail::ordinary_iteration_graph_stats_t& stats,
                              int expected_iterations_per_graph)
  {
#ifdef PDLP_DEBUG_MODE
    expected_iterations_per_graph = 1;
#endif
    EXPECT_GT(stats.reports, 0);
    EXPECT_EQ(stats.recoveries, 0);
    if (expected_iterations_per_graph > 1) {
      EXPECT_GT(stats.launches, 0);
      EXPECT_EQ(stats.iterations, stats.launches * expected_iterations_per_graph);
    } else {
      EXPECT_EQ(stats.launches, 0);
      EXPECT_EQ(stats.iterations, 0);
    }
  }
};

TEST_F(OrdinaryIterationGraphs, DefaultExecutionMatchesSingleIterationGraphs)
{
  raft::handle_t handle;
  auto model                                            = make_model();
  auto settings                                         = make_settings();
  auto sequential_settings                              = settings;
  sequential_settings.hyper_params.iterations_per_graph = 1;
  detail::ordinary_iteration_graph_stats_t sequential_stats, graph_stats;
  auto sequential     = solve_observed(&handle, model, sequential_settings, sequential_stats);
  auto graph_solution = solve_observed(&handle, model, settings, graph_stats);
  expect_dispatch(sequential_stats, 1);
  expect_dispatch(graph_stats, settings.hyper_params.iterations_per_graph);
  ASSERT_EQ(sequential.get_termination_status(), pdlp_termination_status_t::IterationLimit);
  EXPECT_EQ(graph_solution.get_termination_status(), sequential.get_termination_status());
  EXPECT_EQ(graph_solution.get_additional_termination_information().number_of_steps_taken,
            sequential.get_additional_termination_information().number_of_steps_taken);
  expect_same_bits(download(sequential.get_primal_solution(), handle.get_stream()),
                   download(graph_solution.get_primal_solution(), handle.get_stream()));
  expect_same_bits(download(sequential.get_dual_solution(), handle.get_stream()),
                   download(graph_solution.get_dual_solution(), handle.get_stream()));
}

TEST_F(OrdinaryIterationGraphs, AutomaticColumnReductionPreservesSolutionAndIterationLimit)
{
  raft::handle_t handle;
  auto model                   = make_model();
  auto settings                = make_settings();
  settings.large_nnz_threshold = 0;

  auto sequential_settings                              = settings;
  sequential_settings.hyper_params.iterations_per_graph = 1;
  detail::ordinary_iteration_graph_stats_t sequential_stats, automatic_stats;
  auto sequential = solve_observed(&handle, model, sequential_settings, sequential_stats);
  auto automatic  = solve_observed(&handle, model, settings, automatic_stats);
  expect_dispatch(sequential_stats, 1);
  expect_dispatch(automatic_stats, 1);
  ASSERT_EQ(sequential.get_termination_status(), pdlp_termination_status_t::IterationLimit);
  EXPECT_EQ(automatic.get_termination_status(), sequential.get_termination_status());
  EXPECT_EQ(automatic.get_additional_termination_information().number_of_steps_taken,
            sequential.get_additional_termination_information().number_of_steps_taken);
  expect_same_bits(download(sequential.get_primal_solution(), handle.get_stream()),
                   download(automatic.get_primal_solution(), handle.get_stream()));
  expect_same_bits(download(sequential.get_dual_solution(), handle.get_stream()),
                   download(automatic.get_dual_solution(), handle.get_stream()));
}

class OrdinaryIterationGraphsCheckpoints
  : public OrdinaryIterationGraphs,
    public testing::WithParamInterface<std::tuple<int, int, bool, std::optional<int>, bool>> {};

TEST_P(OrdinaryIterationGraphsCheckpoints, PreservesCheckpointAndIterationLimitResults)
{
  raft::handle_t handle;
  auto model                                  = make_model();
  auto settings                               = make_settings();
  settings.iteration_limit                    = std::get<0>(GetParam());
  settings.hyper_params.major_iteration       = std::get<1>(GetParam());
  settings.hyper_params.use_conditional_major = std::get<2>(GetParam());

  if (const auto requested = std::get<3>(GetParam()); requested.has_value()) {
    settings.hyper_params.iterations_per_graph = *requested;
  }
  auto sequential_settings                              = settings;
  sequential_settings.hyper_params.iterations_per_graph = 1;
  // Preserve the test's checkpoint schedule instead of replacing it with a solver-mode preset.
  detail::ordinary_iteration_graph_stats_t sequential_stats, graph_stats;
  auto sequential = solve_observed(&handle, model, sequential_settings, sequential_stats, false);
  auto graph_solution = solve_observed(&handle, model, settings, graph_stats, false);
  expect_dispatch(sequential_stats, 1);
  expect_dispatch(graph_stats,
                  std::get<4>(GetParam()) ? settings.hyper_params.iterations_per_graph : 1);

  ASSERT_EQ(sequential.get_termination_status(), pdlp_termination_status_t::IterationLimit);
  EXPECT_EQ(graph_solution.get_termination_status(), sequential.get_termination_status());
  EXPECT_EQ(graph_solution.get_additional_termination_information().number_of_steps_taken,
            sequential.get_additional_termination_information().number_of_steps_taken);
  expect_same_bits(download(sequential.get_primal_solution(), handle.get_stream()),
                   download(graph_solution.get_primal_solution(), handle.get_stream()));
  expect_same_bits(download(sequential.get_dual_solution(), handle.get_stream()),
                   download(graph_solution.get_dual_solution(), handle.get_stream()));
}

INSTANTIATE_TEST_SUITE_P(
  CheckpointBoundaries,
  OrdinaryIterationGraphsCheckpoints,
  testing::Values(std::tuple{1407, 200, true, std::nullopt, true},
                  std::tuple{1407, 211, true, std::nullopt, true},
                  std::tuple{1407, 211, false, std::nullopt, true},
                  std::tuple{10007, 200, true, std::nullopt, true},
                  std::tuple{1407, 211, true, 3, true},
                  std::tuple{1407, 211, false, 12, true},
                  std::tuple{10007, 211, true, 33, true},
                  std::tuple{1407, 13, false, 11, true},
                  std::tuple{1407, 13, false, 12, false},
                  std::tuple{7, 200, true, 12, false},
                  std::tuple{1407, 200, true, std::numeric_limits<int>::max() - 2, false},
                  std::tuple{7, 200, true, std::numeric_limits<int>::max(), false},
                  std::tuple{7, 200, true, 0, false},
                  std::tuple{7, 200, true, -1, false}));

}  // namespace
}  // namespace cuopt::mathematical_optimization::pdlp::test
