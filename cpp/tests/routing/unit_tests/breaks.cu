/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <routing/node/break_node.cuh>
#include <routing/utilities/check_constraints.hpp>
#include <routing/utilities/test_utilities.hpp>

#include <cuopt/routing/solve.hpp>
#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <gtest/gtest.h>
#include <algorithm>
#include <initializer_list>
#include <string>
#include <vector>

namespace cuopt {
namespace routing {
namespace test {

static std::vector<float> cost_matrix   = {0, 1, 1, 1, 0, 1, 1, 1, 0};
static std::vector<int> break_earliest  = {0, 1};
static std::vector<int> break_latest    = {2, 3};
static std::vector<int> break_service   = {1, 1};
static std::vector<int> break_locations = {1, 2};

namespace {

enum class stop_t { depot, task, load_break, time_break };

void expect_break_ordering_scores(std::initializer_list<stop_t> stops, int expected_excess)
{
  using break_node = detail::break_node_t<int, float>;
  const std::vector<stop_t> route(stops);
  std::vector<break_node> nodes(route.size());
  const auto is_break = [](stop_t stop) {
    return stop == stop_t::load_break || stop == stop_t::time_break;
  };
  const auto num_breaks = std::count_if(route.begin(), route.end(), is_break);
  const std::vector<int> durations(num_breaks, 1);
  detail::VehicleInfo<float, false> vehicle_info;
  vehicle_info.break_durations = raft::span<const int, false>{durations.data(), durations.size()};

  for (size_t i = 1; i < route.size(); ++i) {
    nodes[i].load_window_active[0] = route[i] == stop_t::load_break;
    nodes[i - 1].calculate_forward(nodes[i], is_break(route[i - 1]));
    nodes[i - 1].calculate_forward_order(nodes[i], route[i] == stop_t::task, is_break(route[i]));
  }
  for (size_t i = route.size() - 1; i > 0; --i) {
    nodes[i].calculate_backward(nodes[i - 1], is_break(route[i - 1]));
    nodes[i].calculate_backward_order(
      nodes[i - 1], route[i - 1] == stop_t::task, is_break(route[i - 1]));
  }

  EXPECT_EQ(nodes.back().order_forward.excess(), expected_excess);
  for (size_t i = 0; i + 1 < route.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_DOUBLE_EQ(break_node::combine(nodes[i], nodes[i + 1], vehicle_info, is_break(route[i])),
                     expected_excess);

    detail::objective_cost_t objective_cost;
    detail::infeasible_cost_t infeasibility_cost;
    nodes[i + 1].get_cost(nodes[i], vehicle_info, {}, objective_cost, infeasibility_cost);
    EXPECT_DOUBLE_EQ(infeasibility_cost[detail::dim_t::BREAK], expected_excess);
  }
}

class load_constrained_break_test : public ::testing::TestWithParam<bool> {
 protected:
  void solve_one_task(int latest_break, bool constrain_load, bool expect_success, int fleet_size)
  {
    raft::handle_t handle;
    auto stream = handle.get_stream();

    const auto matrix         = cuopt::device_copy(cost_matrix, stream);
    const auto order_location = cuopt::device_copy(std::vector<int>{1}, stream);
    const auto break_location = cuopt::device_copy(std::vector<int>{0}, stream);
    const auto order_earliest = cuopt::device_copy(std::vector<int>{10}, stream);
    const auto order_latest   = cuopt::device_copy(std::vector<int>{30}, stream);
    const auto service_time   = cuopt::device_copy(std::vector<int>{5}, stream);
    const auto demand         = cuopt::device_copy(std::vector<int>{0}, stream);
    const auto capacity       = cuopt::device_copy(std::vector<int>(fleet_size, 1), stream);
    const auto active         = cuopt::device_copy(std::vector<uint8_t>{constrain_load}, stream);
    const auto load_bounds    = cuopt::device_copy(std::vector<int>(fleet_size, 0), stream);

    data_model_view_t<int, float> data_model(&handle, 3, fleet_size, 1);
    data_model.add_cost_matrix(matrix.data());
    data_model.add_transit_time_matrix(matrix.data());
    data_model.set_order_locations(order_location.data());
    data_model.set_order_time_windows(order_earliest.data(), order_latest.data());
    data_model.set_order_service_times(service_time.data());
    data_model.add_capacity_dimension("load", demand.data(), capacity.data());

    const auto earliest = cuopt::device_copy(std::vector<int>(fleet_size, 0), stream);
    const auto latest   = cuopt::device_copy(std::vector<int>(fleet_size, latest_break), stream);
    const auto duration = cuopt::device_copy(std::vector<int>(fleet_size, 1), stream);
    if (GetParam()) {
      for (int vehicle = 0; vehicle < fleet_size; ++vehicle) {
        data_model.add_vehicle_break(vehicle,
                                     0,
                                     latest_break,
                                     1,
                                     break_location.data(),
                                     break_location.size(),
                                     true,
                                     active.data(),
                                     load_bounds.data(),
                                     load_bounds.data(),
                                     1);
      }
    } else {
      data_model.set_break_locations(break_location.data(), break_location.size());
      data_model.add_break_dimension(earliest.data(),
                                     latest.data(),
                                     duration.data(),
                                     true,
                                     active.data(),
                                     load_bounds.data(),
                                     load_bounds.data(),
                                     1);
    }

    solver_settings_t<int, float> settings;
    settings.set_time_limit(2);
    const auto solution = solve(data_model, settings);
    if (!expect_success) {
      EXPECT_NE(solution.get_status(), solution_status_t::SUCCESS);
      return;
    }

    ASSERT_EQ(solution.get_status(), solution_status_t::SUCCESS);
    const host_assignment_t<int> assignment(solution);
    const auto task = std::find(assignment.node_types.begin(),
                                assignment.node_types.end(),
                                static_cast<int>(node_type_t::DELIVERY));
    const auto rest = std::find(assignment.node_types.begin(),
                                assignment.node_types.end(),
                                static_cast<int>(node_type_t::BREAK));
    ASSERT_NE(task, assignment.node_types.end());
    ASSERT_NE(rest, assignment.node_types.end());
    EXPECT_EQ(std::count(assignment.node_types.begin(), assignment.node_types.end(), *rest), 1);
    if (constrain_load) {
      EXPECT_LT(task, rest);
      EXPECT_GE(assignment.stamp[rest - assignment.node_types.begin()],
                assignment.stamp[task - assignment.node_types.begin()] + 5);
    } else {
      EXPECT_LT(rest, task);
    }
  }
};

}  // namespace

TEST(vehicle_breaks, ordering_cost_matches_at_every_route_split)
{
  using enum stop_t;
  expect_break_ordering_scores({depot, time_break, load_break, load_break, task, load_break, depot},
                               2);
  expect_break_ordering_scores({depot, time_break, task, load_break, load_break, load_break, depot},
                               0);
  expect_break_ordering_scores({depot, time_break, load_break, load_break, load_break, depot}, 0);
}

TEST_P(load_constrained_break_test, follows_zero_demand_task_with_an_unused_vehicle)
{
  solve_one_task(25, true, true, 2);
}

TEST_P(load_constrained_break_test, window_before_task_completion_is_infeasible)
{
  solve_one_task(5, true, false, 1);
}

TEST_P(load_constrained_break_test, time_only_break_can_precede_first_task)
{
  solve_one_task(5, false, true, 1);
}

INSTANTIATE_TEST_SUITE_P(vehicle_breaks,
                         load_constrained_break_test,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "PerVehicle" : "FleetWide";
                         });

TEST(vehicle_breaks, pickup_qualifies_multiple_load_constrained_breaks)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  const auto matrix         = cuopt::device_copy(cost_matrix, stream);
  const auto locations      = cuopt::device_copy(std::vector<int>{1, 2}, stream);
  const auto pickup         = cuopt::device_copy(std::vector<int>{0}, stream);
  const auto delivery       = cuopt::device_copy(std::vector<int>{1}, stream);
  const auto order_earliest = cuopt::device_copy(std::vector<int>{2, 20}, stream);
  const auto order_latest   = cuopt::device_copy(std::vector<int>{3, 30}, stream);
  const auto service_times  = cuopt::device_copy(std::vector<int>{2, 0}, stream);
  const auto demand         = cuopt::device_copy(std::vector<int>{1, -1}, stream);
  const auto capacity       = cuopt::device_copy(std::vector<int>{1}, stream);
  const auto active         = cuopt::device_copy(std::vector<uint8_t>{1}, stream);

  data_model_view_t<int, float> data_model(&handle, 3, 1, 2);
  data_model.add_cost_matrix(matrix.data());
  data_model.add_transit_time_matrix(matrix.data());
  data_model.set_order_locations(locations.data());
  data_model.set_order_time_windows(order_earliest.data(), order_latest.data());
  data_model.set_order_service_times(service_times.data());
  data_model.set_pickup_delivery_pairs(pickup.data(), delivery.data());
  data_model.add_capacity_dimension("load", demand.data(), capacity.data());
  for (const int earliest : {5, 9}) {
    data_model.add_vehicle_break(0,
                                 earliest,
                                 earliest + 3,
                                 1,
                                 locations.data(),
                                 1,
                                 true,
                                 active.data(),
                                 capacity.data(),
                                 capacity.data(),
                                 1);
  }

  solver_settings_t<int, float> settings;
  settings.set_time_limit(2);
  const auto solution = solve(data_model, settings);
  ASSERT_EQ(solution.get_status(), solution_status_t::SUCCESS);
  const host_assignment_t<int> assignment(solution);
  using enum node_type_t;
  EXPECT_EQ(assignment.node_types,
            (std::vector<int>{static_cast<int>(DEPOT),
                              static_cast<int>(PICKUP),
                              static_cast<int>(BREAK),
                              static_cast<int>(BREAK),
                              static_cast<int>(DELIVERY),
                              static_cast<int>(DEPOT)}));
}

TEST(vehicle_breaks, default_case)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  auto v_cost_matrix     = cuopt::device_copy(cost_matrix, stream);
  auto v_break_earliest  = cuopt::device_copy(break_earliest, stream);
  auto v_break_latest    = cuopt::device_copy(break_latest, stream);
  auto v_break_service   = cuopt::device_copy(break_service, stream);
  auto v_break_locations = cuopt::device_copy(break_locations, stream);
  cuopt::routing::data_model_view_t<int, float> data_model(&handle, 3, 2);
  data_model.add_cost_matrix(v_cost_matrix.data());
  data_model.add_transit_time_matrix(v_cost_matrix.data());
  data_model.add_break_dimension(
    v_break_earliest.data(), v_break_latest.data(), v_break_service.data());
  data_model.set_break_locations(v_break_locations.data(), v_break_locations.size());
  data_model.set_min_vehicles(2);

  auto routing_solution = cuopt::routing::solve(data_model);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);
  ASSERT_LT(abs(routing_solution.get_total_objective() - 4.0f), 0.001);
  host_assignment_t<int> h_routing_solution(routing_solution);
  check_route(data_model, h_routing_solution);
}

TEST(vehicle_breaks, non_default_case)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  auto v_cost_matrix     = cuopt::device_copy(cost_matrix, stream);
  auto v_break_earliest  = cuopt::device_copy(break_earliest, stream);
  auto v_break_latest    = cuopt::device_copy(break_latest, stream);
  auto v_break_service   = cuopt::device_copy(break_service, stream);
  auto v_break_locations = cuopt::device_copy(break_locations, stream);

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, 3, 2);
  data_model.add_cost_matrix(v_cost_matrix.data());
  data_model.add_transit_time_matrix(v_cost_matrix.data());
  data_model.add_break_dimension(
    v_break_earliest.data(), v_break_latest.data(), v_break_service.data());
  data_model.set_break_locations(v_break_locations.data(), v_break_locations.size());
  data_model.set_min_vehicles(2);

  auto settings = cuopt::routing::solver_settings_t<int, float>{};
  settings.set_time_limit(2);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);
  ASSERT_LT(abs(routing_solution.get_total_objective() - 4.0f), 0.001);
  host_assignment_t<int> h_routing_solution(routing_solution);
  check_route(data_model, h_routing_solution);
}

TEST(vehicle_breaks, only_one_feasible_vehicle)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  int nlocations = 3;
  int norders    = 1;
  int nvehicles  = 10;

  std::vector<float> cost_matrix   = {0., 1., 1., 1., 0., 1., 1., 1., 0.};
  std::vector<int> order_locations = {2};
  std::vector<int> order_earliest  = {780};
  std::vector<int> order_latest    = {1000};
  std::vector<int> order_service   = {420};

  std::vector<int> break_earliest(nvehicles, 1020);
  std::vector<int> break_latest(nvehicles, 1080);
  std::vector<int> break_duration(nvehicles, 0);

  // Make sure just one vehicle can serve
  int vehicle_that_can_serve             = (int)(0.7 * nvehicles);
  break_earliest[vehicle_that_can_serve] = 0;
  break_latest[vehicle_that_can_serve]   = 1440;

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, nlocations, nvehicles, norders);

  auto v_cost_matrix     = cuopt::device_copy(cost_matrix, stream);
  auto v_order_locations = cuopt::device_copy(order_locations, stream);
  auto v_order_earliest  = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest    = cuopt::device_copy(order_latest, stream);
  auto v_order_service   = cuopt::device_copy(order_service, stream);

  auto v_break_earliest = cuopt::device_copy(break_earliest, stream);
  auto v_break_latest   = cuopt::device_copy(break_latest, stream);
  auto v_break_duration = cuopt::device_copy(break_duration, stream);

  data_model.add_cost_matrix(v_cost_matrix.data());
  data_model.set_order_locations(v_order_locations.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());
  data_model.set_order_service_times(v_order_service.data());

  data_model.add_break_dimension(
    v_break_earliest.data(), v_break_latest.data(), v_break_duration.data());

  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(10);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);
  host_assignment_t<int> h_routing_solution(routing_solution);
  check_route(data_model, h_routing_solution);

  for (auto& vehicle_id : h_routing_solution.truck_id) {
    ASSERT_EQ(vehicle_id, vehicle_that_can_serve);
  }
}

TEST(vehicle_breaks, vehicle_time_windows)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  int nlocations = 4;
  int norders    = 1;
  int nvehicles  = 24;

  std::vector<float> cost_matrix = {
    0., 10., 10., 10., 10., 0., 10., 10., 10., 10., 0., 10., 10., 10., 10., 0.};

  std::vector<float> time_matrix = {
    0., 15., 15., 15., 15., 0., 15., 15., 15., 15., 0., 15., 15., 15., 15., 0.};

  std::vector<int> order_vehicle_match = {0, 14, 9, 17, 22, 23, 1, 8};

  std::vector<int> order_locations = {0};
  std::vector<int> order_earliest  = {930};
  std::vector<int> order_latest    = {1080};
  std::vector<int> order_service   = {180};

  std::vector<int> vehicle_start_locations(nvehicles, 3);
  std::vector<int> vehicle_return_locations(nvehicles, 3);

  std::vector<int> vehicle_earliest(nvehicles, 735);
  std::vector<int> vehicle_latest(nvehicles, 1260);
  vehicle_earliest[nvehicles - 1] = 0;
  vehicle_latest[nvehicles - 1]   = 30001;

  std::vector<int> break_earliest(nvehicles, 1020);
  std::vector<int> break_latest(nvehicles, 1080);
  std::vector<int> break_duration(nvehicles, 60);

  break_earliest[nvehicles - 1] = 1;
  break_latest[nvehicles - 1]   = 3000;
  break_duration[nvehicles - 1] = 0;

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, nlocations, nvehicles, norders);

  auto v_cost_matrix = cuopt::device_copy(cost_matrix, stream);
  auto v_time_matrix = cuopt::device_copy(time_matrix, stream);

  auto v_order_locations = cuopt::device_copy(order_locations, stream);
  auto v_order_earliest  = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest    = cuopt::device_copy(order_latest, stream);
  auto v_order_service   = cuopt::device_copy(order_service, stream);

  auto v_vehicle_earliest         = cuopt::device_copy(vehicle_earliest, stream);
  auto v_vehicle_latest           = cuopt::device_copy(vehicle_latest, stream);
  auto v_vehicle_start_locations  = cuopt::device_copy(vehicle_start_locations, stream);
  auto v_vehicle_return_locations = cuopt::device_copy(vehicle_return_locations, stream);

  auto v_order_vehicle_match = cuopt::device_copy(order_vehicle_match, stream);

  auto v_break_earliest = cuopt::device_copy(break_earliest, stream);
  auto v_break_latest   = cuopt::device_copy(break_latest, stream);
  auto v_break_duration = cuopt::device_copy(break_duration, stream);

  data_model.add_cost_matrix(v_cost_matrix.data());
  data_model.add_transit_time_matrix(v_time_matrix.data());

  data_model.set_order_locations(v_order_locations.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());
  data_model.set_order_service_times(v_order_service.data());

  data_model.set_vehicle_locations(v_vehicle_start_locations.data(),
                                   v_vehicle_return_locations.data());
  data_model.set_vehicle_time_windows(v_vehicle_earliest.data(), v_vehicle_latest.data());

  data_model.add_order_vehicle_match(
    0, v_order_vehicle_match.data(), (int)v_order_vehicle_match.size());

  data_model.add_break_dimension(
    v_break_earliest.data(), v_break_latest.data(), v_break_duration.data());

  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(10);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();
  host_assignment_t<int> h_routing_solution(routing_solution);

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);
  check_route(data_model, h_routing_solution);

  // h_routing_solution.print();

  for (auto& vehicle_id : h_routing_solution.truck_id) {
    ASSERT_EQ(vehicle_id, nvehicles - 1);
  }
}

// Test uniform breaks (Solomon 100 nodes)
TEST(vehicle_breaks, uniform_breaks)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  std::string path = cuopt::test::get_rapids_dataset_root_dir() + "/solomon/In/r107.txt";
  Route<int, float> route;
  load_solomon(path, route, 101);

  int nodes       = route.n_locations;
  int n_orders    = nodes - 1;
  int vehicle_num = 25;

  std::vector<float> cost_matrix(nodes * nodes);
  build_dense_matrix(cost_matrix.data(), route.x_h, route.y_h);

  std::vector<int> order_locations(n_orders), order_earliest(n_orders), order_latest(n_orders),
    order_service(n_orders);
  for (int i = 0; i < n_orders; ++i) {
    order_locations[i] = i + 1;
    order_earliest[i]  = route.earliest_time_h[i + 1];
    order_latest[i]    = route.latest_time_h[i + 1];
    order_service[i]   = route.service_time_h[i + 1];
  }
  int num_breaks = 2;
  std::vector<int> break_earliest(vehicle_num * num_breaks);
  std::vector<int> break_latest(vehicle_num * num_breaks);
  std::vector<int> break_duration(vehicle_num * num_breaks);
  for (int v = 0; v < vehicle_num; ++v) {
    break_earliest[v * num_breaks + 0] = 40;
    break_latest[v * num_breaks + 0]   = 50;
    break_duration[v * num_breaks + 0] = 10;
    break_earliest[v * num_breaks + 1] = 170;
    break_latest[v * num_breaks + 1]   = 180;
    break_duration[v * num_breaks + 1] = 10;
  }

  std::vector<int> break_locations(nodes);
  for (int i = 0; i < nodes; ++i) {
    break_locations[i] = i;
  }

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, nodes, vehicle_num, n_orders);

  auto v_cost_matrix     = cuopt::device_copy(cost_matrix, stream);
  auto v_order_locations = cuopt::device_copy(order_locations, stream);
  auto v_order_earliest  = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest    = cuopt::device_copy(order_latest, stream);
  auto v_order_service   = cuopt::device_copy(order_service, stream);
  auto v_break_locations = cuopt::device_copy(break_locations, stream);

  data_model.add_cost_matrix(v_cost_matrix.data());
  data_model.add_transit_time_matrix(v_cost_matrix.data());
  data_model.set_order_locations(v_order_locations.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());
  data_model.set_order_service_times(v_order_service.data());
  data_model.set_break_locations(v_break_locations.data(), v_break_locations.size());

  std::vector<int> dim0_earliest(vehicle_num), dim0_latest(vehicle_num), dim0_duration(vehicle_num);
  std::vector<int> dim1_earliest(vehicle_num), dim1_latest(vehicle_num), dim1_duration(vehicle_num);
  for (int v = 0; v < vehicle_num; ++v) {
    dim0_earliest[v] = break_earliest[v * num_breaks + 0];
    dim0_latest[v]   = break_latest[v * num_breaks + 0];
    dim0_duration[v] = break_duration[v * num_breaks + 0];
    dim1_earliest[v] = break_earliest[v * num_breaks + 1];
    dim1_latest[v]   = break_latest[v * num_breaks + 1];
    dim1_duration[v] = break_duration[v * num_breaks + 1];
  }
  auto v_break_earliest_0 = cuopt::device_copy(dim0_earliest, stream);
  auto v_break_latest_0   = cuopt::device_copy(dim0_latest, stream);
  auto v_break_duration_0 = cuopt::device_copy(dim0_duration, stream);
  data_model.add_break_dimension(
    v_break_earliest_0.data(), v_break_latest_0.data(), v_break_duration_0.data());

  auto v_break_earliest_1 = cuopt::device_copy(dim1_earliest, stream);
  auto v_break_latest_1   = cuopt::device_copy(dim1_latest, stream);
  auto v_break_duration_1 = cuopt::device_copy(dim1_duration, stream);
  data_model.add_break_dimension(
    v_break_earliest_1.data(), v_break_latest_1.data(), v_break_duration_1.data());

  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(30);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);
  host_assignment_t<int> h_routing_solution(routing_solution);
  check_route(data_model, h_routing_solution);
}

// Test non-uniform breaks (Solomon 100 nodes)
TEST(vehicle_breaks, non_uniform_breaks)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  std::string path = cuopt::test::get_rapids_dataset_root_dir() + "/solomon/In/r107.txt";
  Route<int, float> route;
  load_solomon(path, route, 101);

  int nodes       = route.n_locations;
  int n_orders    = nodes - 1;
  int vehicle_num = 30;

  std::vector<float> cost_matrix(nodes * nodes);
  build_dense_matrix(cost_matrix.data(), route.x_h, route.y_h);

  std::vector<int> order_locations(n_orders), order_earliest(n_orders), order_latest(n_orders),
    order_service(n_orders);
  for (int i = 0; i < n_orders; ++i) {
    order_locations[i] = i + 1;
    order_earliest[i]  = route.earliest_time_h[i + 1];
    order_latest[i]    = route.latest_time_h[i + 1];
    order_service[i]   = route.service_time_h[i + 1];
  }
  int num_v_type_1 = vehicle_num / 2;
  int num_breaks   = 3;

  // Type 1: [40,50]/5, [100,120]/20, [170,180]/10
  // Type 2: [60,90]/20, [110,120]/10, [200,210]/5
  std::vector<int> break_earliest(vehicle_num * num_breaks);
  std::vector<int> break_latest(vehicle_num * num_breaks);
  std::vector<int> break_duration(vehicle_num * num_breaks);
  for (int v = 0; v < num_v_type_1; ++v) {
    break_earliest[v * num_breaks + 0] = 40;
    break_latest[v * num_breaks + 0]   = 50;
    break_duration[v * num_breaks + 0] = 5;
    break_earliest[v * num_breaks + 1] = 100;
    break_latest[v * num_breaks + 1]   = 120;
    break_duration[v * num_breaks + 1] = 20;
    break_earliest[v * num_breaks + 2] = 170;
    break_latest[v * num_breaks + 2]   = 180;
    break_duration[v * num_breaks + 2] = 10;
  }
  for (int v = num_v_type_1; v < vehicle_num; ++v) {
    break_earliest[v * num_breaks + 0] = 60;
    break_latest[v * num_breaks + 0]   = 90;
    break_duration[v * num_breaks + 0] = 20;
    break_earliest[v * num_breaks + 1] = 110;
    break_latest[v * num_breaks + 1]   = 120;
    break_duration[v * num_breaks + 1] = 10;
    break_earliest[v * num_breaks + 2] = 200;
    break_latest[v * num_breaks + 2]   = 210;
    break_duration[v * num_breaks + 2] = 5;
  }

  // Depot (0) excluded from break locations
  std::vector<int> break_locations(nodes - 1);
  for (int i = 0; i < nodes - 1; ++i) {
    break_locations[i] = i + 1;
  }

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, nodes, vehicle_num, n_orders);

  auto v_cost_matrix     = cuopt::device_copy(cost_matrix, stream);
  auto v_order_locations = cuopt::device_copy(order_locations, stream);
  auto v_order_earliest  = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest    = cuopt::device_copy(order_latest, stream);
  auto v_order_service   = cuopt::device_copy(order_service, stream);
  auto v_break_locations = cuopt::device_copy(break_locations, stream);

  data_model.add_cost_matrix(v_cost_matrix.data());
  data_model.add_transit_time_matrix(v_cost_matrix.data());
  data_model.set_order_locations(v_order_locations.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());
  data_model.set_order_service_times(v_order_service.data());
  data_model.set_break_locations(v_break_locations.data(), v_break_locations.size());

  std::vector<rmm::device_uvector<int>> v_e_vec, v_l_vec, v_d_vec;
  for (int b = 0; b < num_breaks; ++b) {
    std::vector<int> e(vehicle_num), l(vehicle_num), d(vehicle_num);
    for (int v = 0; v < vehicle_num; ++v) {
      e[v] = break_earliest[v * num_breaks + b];
      l[v] = break_latest[v * num_breaks + b];
      d[v] = break_duration[v * num_breaks + b];
    }
    v_e_vec.push_back(cuopt::device_copy(e, stream));
    v_l_vec.push_back(cuopt::device_copy(l, stream));
    v_d_vec.push_back(cuopt::device_copy(d, stream));
    data_model.add_break_dimension(
      v_e_vec.back().data(), v_l_vec.back().data(), v_d_vec.back().data());
  }

  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(30);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);
  host_assignment_t<int> h_routing_solution(routing_solution);
  check_route(data_model, h_routing_solution);
}

}  // namespace test
}  // namespace routing
}  // namespace cuopt
