/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <routing/local_search/local_search.cuh>
#include <routing/problem/problem.cuh>
#include <routing/solution/solution_handle.cuh>
#include <routing/utilities/check_constraints.hpp>
#include <routing/utilities/test_utilities.hpp>

#include <cuopt/routing/solve.hpp>
#include <utilities/copy_helpers.hpp>

#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>
#include <vector>

namespace cuopt {
namespace routing {
namespace test {

TEST(prize_collection, simple)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  std::vector<float> cost_matrix = {0, 1, 1, 1, 0, 1, 1, 1, 0};

  std::vector<int> cap = {1};

  std::vector<int> order_locations = {1, 2};
  std::vector<float> order_prizes  = {1.f, 10.f};
  std::vector<int> demand          = {1, 1};
  std::vector<int> order_earliest  = {0, 0};
  std::vector<int> order_latest    = {1000, 1000};

  auto v_cost_matrix = cuopt::device_copy(cost_matrix, stream);

  auto v_cap = cuopt::device_copy(cap, stream);

  auto v_order_locations = cuopt::device_copy(order_locations, stream);
  auto v_order_prizes    = cuopt::device_copy(order_prizes, stream);

  auto v_demand         = cuopt::device_copy(demand, stream);
  auto v_order_earliest = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest   = cuopt::device_copy(order_latest, stream);

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, 3, 1, 2);
  data_model.add_cost_matrix(v_cost_matrix.data());

  data_model.set_order_locations(v_order_locations.data());
  data_model.set_order_prizes(v_order_prizes.data());
  data_model.add_capacity_dimension("dim", v_demand.data(), v_cap.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());

  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(1);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);

  host_assignment_t<int> h_routing_solution(routing_solution);

  check_route(data_model, h_routing_solution);

  // h_routing_solution.print();

  // only order 1 should be served, order 0 will not be served because of constraints
  ASSERT_EQ(h_routing_solution.route[1], 1);
}

TEST(prize_collection, simple_pdp)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  std::vector<float> cost_matrix = {0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0,
                                    1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0};

  std::vector<int> order_locations  = {1, 2, 3, 4};
  std::vector<int> pickup_indices   = {0, 2};
  std::vector<int> delivery_indices = {1, 3};

  std::vector<float> order_prizes = {1.f, 1.f, 10.f, 10.f};

  std::vector<int> order_earliest = {0, 0, 0, 0};
  std::vector<int> order_latest   = {1000, 1000, 1000, 1000};

  std::vector<float> vehicle_max_costs = {4.f};

  auto v_cost_matrix = cuopt::device_copy(cost_matrix, stream);

  auto v_order_locations  = cuopt::device_copy(order_locations, stream);
  auto v_pickup_indices   = cuopt::device_copy(pickup_indices, stream);
  auto v_delivery_indices = cuopt::device_copy(delivery_indices, stream);

  auto v_order_prizes = cuopt::device_copy(order_prizes, stream);

  auto v_order_earliest = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest   = cuopt::device_copy(order_latest, stream);

  auto v_vehicle_max_costs = cuopt::device_copy(vehicle_max_costs, stream);

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, 5, 1, 4);
  data_model.add_cost_matrix(v_cost_matrix.data());

  data_model.set_order_locations(v_order_locations.data());
  data_model.set_pickup_delivery_pairs(v_pickup_indices.data(), v_delivery_indices.data());
  data_model.set_order_prizes(v_order_prizes.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());

  data_model.set_vehicle_max_costs(v_vehicle_max_costs.data());

  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(1);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);

  host_assignment_t<int> h_routing_solution(routing_solution);

  check_route(data_model, h_routing_solution);

  // h_routing_solution.print();

  // only order 1 should be served, order 0 will not be served because of constraints
  ASSERT_EQ(h_routing_solution.route[1], 2);
  ASSERT_EQ(h_routing_solution.route[2], 3);
  // 2 nodes (i.e. one pdp request) is not served
  ASSERT_EQ(h_routing_solution.unserviced_nodes.size(), 2u);
}

TEST(prize_collection, two_vs_one)
{
  raft::handle_t handle;
  auto stream = handle.get_stream();

  std::vector<float> cost_matrix = {0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0};

  std::vector<int> cap = {2};

  std::vector<int> order_locations = {1, 2, 3};
  std::vector<float> order_prizes  = {5.f, 10.f, 5.f};
  std::vector<int> demand          = {1, 2, 1};

  std::vector<int> order_earliest = {0, 0, 0};
  std::vector<int> order_latest   = {1000, 1000, 1000};

  auto v_cost_matrix = cuopt::device_copy(cost_matrix, stream);

  auto v_cap = cuopt::device_copy(cap, stream);

  auto v_order_locations = cuopt::device_copy(order_locations, stream);
  auto v_order_prizes    = cuopt::device_copy(order_prizes, stream);

  auto v_demand         = cuopt::device_copy(demand, stream);
  auto v_order_earliest = cuopt::device_copy(order_earliest, stream);
  auto v_order_latest   = cuopt::device_copy(order_latest, stream);

  cuopt::routing::data_model_view_t<int, float> data_model(&handle, 4, 1, 3);
  data_model.add_cost_matrix(v_cost_matrix.data());

  data_model.set_order_locations(v_order_locations.data());
  data_model.set_order_prizes(v_order_prizes.data());
  data_model.add_capacity_dimension("dim", v_demand.data(), v_cap.data());
  data_model.set_order_time_windows(v_order_earliest.data(), v_order_latest.data());
  cuopt::routing::solver_settings_t<int, float> settings;
  settings.set_time_limit(1);

  auto routing_solution = cuopt::routing::solve(data_model, settings);
  handle.sync_stream();

  ASSERT_EQ(routing_solution.get_status(), cuopt::routing::solution_status_t::SUCCESS);

  host_assignment_t<int> h_routing_solution(routing_solution);

  check_route(data_model, h_routing_solution);

  // h_routing_solution.print();

  // only order 1 should be served, serving order 0 & 2 will have  more cost
  ASSERT_EQ(h_routing_solution.route[1], 1);
}

class SingletonExchangeBeyondCandidateLimit : public testing::TestWithParam<int> {};

TEST_P(SingletonExchangeBeyondCandidateLimit, FindsBestReplacement)
{
  constexpr int candidate_limit = 64;
  constexpr int n_requests      = 2 * candidate_limit + 4;
  constexpr int n_orders        = 2 * n_requests;
  constexpr int n_locations     = n_orders + 1;
  constexpr int winning_pickup  = 2;
  const int winning_candidate   = GetParam();
  std::vector<float> h_costs(n_locations * n_locations, 1);
  for (int location = 0; location < n_locations; ++location) {
    h_costs[location * n_locations + location] = 0;
  }
  std::vector<int> h_locations(n_orders);
  for (int order = 0; order < n_orders; ++order) {
    h_locations[order] = order + 1;
  }
  std::vector<int> h_pickups{0}, h_deliveries{1};
  for (int request = 2; request < n_requests; ++request) {
    h_pickups.push_back(2 * request);
    h_deliveries.push_back(2 * request + 1);
  }
  h_pickups.insert(h_pickups.begin() + winning_candidate + 1, winning_pickup);
  h_deliveries.insert(h_deliveries.begin() + winning_candidate + 1, winning_pickup + 1);
  std::vector<float> h_prizes(n_orders, 1);
  h_prizes[0]                  = 2;
  h_prizes[1]                  = 2;
  h_prizes[winning_pickup]     = 5;
  h_prizes[winning_pickup + 1] = 5;

  raft::handle_t handle;
  const auto stream = handle.get_stream();
  auto d_costs      = device_copy(h_costs, stream);
  auto d_locations  = device_copy(h_locations, stream);
  auto d_pickups    = device_copy(h_pickups, stream);
  auto d_deliveries = device_copy(h_deliveries, stream);
  auto d_prizes     = device_copy(h_prizes, stream);
  auto d_max_costs  = device_copy(std::vector<float>{4}, stream);
  data_model_view_t<int, float> data_model(&handle, n_locations, 1, n_orders);
  data_model.add_cost_matrix(d_costs.data());
  data_model.set_order_locations(d_locations.data());
  data_model.set_pickup_delivery_pairs(d_pickups.data(), d_deliveries.data());
  data_model.set_order_prizes(d_prizes.data());
  // Every singleton costs 3; any two requests cost 5 and cannot share the route.
  data_model.set_vehicle_max_costs(d_max_costs.data());

  solver_settings_t<int, float> settings;
  detail::problem_t<int, float> problem(data_model, settings);
  detail::solution_handle_t<int, float> sol_handle(stream);
  detail::solution_t<int, float, request_t::PDP> solution(problem, 0, &sol_handle);
  solution.add_routes({{0, {problem.get_node_info_of_node(0), problem.get_node_info_of_node(1)}}});
  solution.compute_backward_forward();
  solution.compute_cost();
  handle.sync_stream();
  const detail::infeasible_cost_t weights(detail::default_weights);
  const double original_cost = solution.get_total_cost(weights);
  ASSERT_TRUE(solution.is_feasible());
  ASSERT_EQ(problem.get_num_requests(), n_requests);
  ASSERT_EQ(solution.get_n_routes(), 1);
  ASSERT_EQ(solution.get_route(0).n_nodes.value(stream), 3);
  ASSERT_DOUBLE_EQ(original_cost, -1.);

  // Candidate positions exercise multiple iterations per thread and preserve
  // the selected request ID when a later candidate is worse.
  const auto h_request_pickups =
    host_copy(problem.view().pickup_indices.data(), n_requests, stream);
  const auto h_original_routes = host_copy(solution.route_node_map.route_id_per_node, stream);
  ASSERT_EQ(h_request_pickups, h_pickups);
  for (int order = 0; order < n_orders; ++order) {
    ASSERT_EQ(h_original_routes[order], order < 2 ? 0 : -1);
  }
  std::vector<int> h_unserved_pickups;
  for (const int pickup : h_request_pickups) {
    if (h_original_routes[pickup] == -1) { h_unserved_pickups.push_back(pickup); }
  }
  ASSERT_EQ(h_unserved_pickups.size(), n_requests - 1);
  ASSERT_EQ(h_unserved_pickups[winning_candidate], winning_pickup);
  for (int candidate = 0; candidate < n_requests - 1; ++candidate) {
    if (candidate == winning_candidate) { continue; }
    const int pickup = h_unserved_pickups[candidate];
    ASSERT_NE(pickup, winning_pickup);
    ASSERT_GT(3 - h_prizes[pickup] - h_prizes[pickup + 1], original_cost);
  }

  detail::local_search_t<int, float, request_t::PDP> local_search(
    &sol_handle, n_orders, 1, problem.order_info.depot_included_, problem.viables);
  local_search.set_active_weights(weights, true);
  ASSERT_TRUE(local_search.perform_prize_collection(solution));
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  handle.sync_stream();

  ASSERT_EQ(solution.get_n_routes(), 1);
  const auto& route = solution.get_route(0);
  ASSERT_EQ(route.n_nodes.value(stream), 3);
  const auto h_nodes = host_copy(route.dimensions.requests.node_info.data() + 1, 2, stream);
  EXPECT_EQ(h_nodes[0], problem.get_node_info_of_node(winning_pickup));
  EXPECT_EQ(h_nodes[1], problem.get_node_info_of_node(winning_pickup + 1));
  const auto h_routes = host_copy(solution.route_node_map.route_id_per_node, stream);
  for (int order = 0; order < n_orders; ++order) {
    const int expected_route = order == winning_pickup || order == winning_pickup + 1 ? 0 : -1;
    EXPECT_EQ(h_routes[order], expected_route);
  }
  solution.compute_backward_forward();
  solution.compute_cost();
  handle.sync_stream();
  EXPECT_TRUE(solution.is_feasible());
  EXPECT_DOUBLE_EQ(solution.get_total_cost(weights), -7.);
}

INSTANTIATE_TEST_SUITE_P(prize_collection,
                         SingletonExchangeBeyondCandidateLimit,
                         testing::Values(0, 64, 128, 130));

}  // namespace test
}  // namespace routing
}  // namespace cuopt
