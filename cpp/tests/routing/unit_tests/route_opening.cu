/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/routing/data_model_view.hpp>
#include <cuopt/routing/solver_settings.hpp>
#include <routing/adapters/adapted_sol.cuh>
#include <routing/crossovers/route_open.hpp>
#include <utilities/copy_helpers.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <random>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cuopt::routing::test {
namespace {

std::vector<float> unit_cost_matrix(int size)
{
  std::vector<float> matrix(size * size, 1);
  for (int i = 0; i < size; ++i) {
    matrix[i * size + i] = 0;
  }
  return matrix;
}

template <typename request_type_t>
class RouteOpening : public ::testing::Test {
 public:
  static constexpr request_t request_type = request_type_t::value;
  static constexpr int request_size       = request_type == request_t::PDP ? 2 : 1;
  using problem_t                         = detail::problem_t<int, float>;
  using solution_t                        = detail::adapted_sol_t<int, float, request_type>;
  using allocator_t =
    detail::pool_allocator_t<int, float, detail::solution_t<int, float, request_type>, problem_t>;

  RouteOpening()
    : d_costs(device_copy(unit_cost_matrix(7), handle.get_stream())),
      d_locations(device_copy(std::vector<int>{1, 2, 3, 4, 5, 6}, handle.get_stream())),
      d_pickups(device_copy(std::vector<int>{0, 2, 4}, handle.get_stream())),
      d_deliveries(device_copy(std::vector<int>{1, 3, 5}, handle.get_stream())),
      d_prizes(device_copy(std::vector<float>(6, 10), handle.get_stream())),
      data_model(&handle, 7, 2, 6)
  {
    data_model.add_cost_matrix(d_costs.data());
    data_model.set_order_locations(d_locations.data());
    if constexpr (request_type == request_t::PDP) {
      data_model.set_pickup_delivery_pairs(d_pickups.data(), d_deliveries.data());
    }
  }

  void initialize(bool enable_prizes = true)
  {
    if (enable_prizes) { data_model.set_order_prizes(d_prizes.data()); }
    problem   = std::make_unique<problem_t>(data_model, settings);
    allocator = std::make_unique<allocator_t>(*problem, 2, handle.get_stream());
    first     = std::make_unique<solution_t>(problem.get(), allocator->sol_handles[0].get());
    second    = std::make_unique<solution_t>(problem.get(), allocator->sol_handles[1].get());
  }

  std::vector<detail::NodeInfo<>> request_nodes(int request_index) const
  {
    std::vector<detail::NodeInfo<>> nodes;
    for (int i = 0; i < request_size; ++i) {
      nodes.push_back(problem->get_node_info_of_node(request_index * request_size + i));
    }
    return nodes;
  }

  void serve_all(solution_t& solution)
  {
    std::vector<detail::NodeInfo<>> nodes;
    for (int i = 0; i < problem->get_num_orders(); ++i) {
      nodes.push_back(problem->get_node_info_of_node(i));
    }
    solution.add_new_routes({{0, nodes}});
  }

  auto snapshot(solution_t& solution)
  {
    std::vector<std::vector<detail::NodeInfo<>>> device_routes;
    for (int id = 0; id < solution.sol.get_n_routes(); ++id) {
      const auto& route = solution.sol.get_route(id);
      const auto count  = route.n_nodes.value(handle.get_stream());
      device_routes.push_back(
        host_copy(route.dimensions.requests.node_info.data(), count, handle.get_stream()));
    }
    return std::make_tuple(solution.routes,
                           solution.nodes,
                           solution.pred,
                           solution.succ,
                           solution.has_unserviced_nodes,
                           solution.sol.get_unused_vehicles(),
                           device_routes);
  }

  void expect_no_open()
  {
    const auto previous_first  = snapshot(*first);
    const auto previous_second = snapshot(*second);
    const auto previous_rng    = rng;
    EXPECT_FALSE(recombiner.recombine(*first, rng));
    handle.sync_stream();
    EXPECT_TRUE(snapshot(*first) == previous_first);
    EXPECT_TRUE(snapshot(*second) == previous_second);
    EXPECT_TRUE(rng == previous_rng);
  }

  void open_and_check_route(solution_t& offspring, solution_t& untouched)
  {
    const auto previous_untouched   = snapshot(untouched);
    const auto previous_first_route = offspring.routes.front();
    std::vector<bool> previously_unserviced(problem->get_num_orders());
    for (int node = 0; node < problem->get_num_orders(); ++node) {
      previously_unserviced[node] = offspring.unserviced(node);
    }

    ASSERT_TRUE(recombiner.recombine(offspring, rng));
    handle.sync_stream();

    EXPECT_TRUE(snapshot(untouched) == previous_untouched);
    ASSERT_EQ(offspring.routes.size(), 2);
    EXPECT_TRUE(offspring.routes.front() == previous_first_route);
    const auto& route = offspring.routes.back();
    EXPECT_EQ(route.vehicle_id, 1);
    EXPECT_EQ(route.length, request_size + 1);
    const auto& device_route = offspring.sol.get_route(1);
    ASSERT_EQ(device_route.n_nodes.value(handle.get_stream()), request_size + 1);
    const auto nodes = host_copy(
      device_route.dimensions.requests.node_info.data() + 1, request_size, handle.get_stream());
    EXPECT_EQ(nodes.front(), route.start);
    EXPECT_TRUE(previously_unserviced[nodes.front().node()]);
    EXPECT_FALSE(offspring.unserviced(nodes.front().node()));
    EXPECT_EQ(offspring.sol.route_node_map.get_route_id(nodes.front()), 1);
    if constexpr (request_type == request_t::PDP) {
      EXPECT_TRUE(nodes.front().is_pickup());
      EXPECT_EQ(nodes.back(), problem->get_brother_node_info(nodes.front()));
      EXPECT_TRUE(nodes.back().is_delivery());
      EXPECT_TRUE(previously_unserviced[nodes.back().node()]);
      EXPECT_FALSE(offspring.unserviced(nodes.back().node()));
      EXPECT_EQ(offspring.sol.route_node_map.get_route_id(nodes.back()), 1);
    }
    EXPECT_TRUE(offspring.is_feasible());
  }

  raft::handle_t handle;
  rmm::device_uvector<float> d_costs;
  rmm::device_uvector<int> d_locations;
  rmm::device_uvector<int> d_pickups;
  rmm::device_uvector<int> d_deliveries;
  rmm::device_uvector<float> d_prizes;
  data_model_view_t<int, float> data_model;
  solver_settings_t<int, float> settings;
  std::unique_ptr<problem_t> problem;
  std::unique_ptr<allocator_t> allocator;
  std::unique_ptr<solution_t> first;
  std::unique_ptr<solution_t> second;
  route_open<solution_t> recombiner;
  std::mt19937 rng{4};
};

using request_types = ::testing::Types<std::integral_constant<request_t, request_t::VRP>,
                                       std::integral_constant<request_t, request_t::PDP>>;
TYPED_TEST_SUITE(RouteOpening, request_types);

TYPED_TEST(RouteOpening, SeedsOneCompleteRequestOnUnusedVehicle)
{
  this->initialize();
  this->first->add_new_routes({{0, this->request_nodes(0)}});
  this->serve_all(*this->second);
  ASSERT_EQ(this->first->routes.size(), 1);
  this->open_and_check_route(*this->first, *this->second);
}

TYPED_TEST(RouteOpening, ReusesAllocatedEmptyRoute)
{
  this->initialize();
  this->first->add_new_routes({{0, this->request_nodes(0)}, {1, {}}});
  this->serve_all(*this->second);
  ASSERT_EQ(this->first->routes.size(), 2);
  ASSERT_TRUE(this->first->routes.back().is_empty());
  ASSERT_TRUE(this->first->sol.get_unused_vehicles().empty());
  this->open_and_check_route(*this->first, *this->second);
}

TYPED_TEST(RouteOpening, ExcludesProblemsWithoutPrizes)
{
  this->initialize(false);
  ASSERT_FALSE(this->problem->has_prize_collection());
  ASSERT_TRUE(this->first->has_unserviced_nodes);
  ASSERT_FALSE(this->first->sol.get_unused_vehicles().empty());
  this->expect_no_open();
}

TYPED_TEST(RouteOpening, ExcludesSolutionsWithoutAvailableVehicles)
{
  this->initialize();
  this->first->add_new_routes({{0, this->request_nodes(0)}, {1, this->request_nodes(1)}});
  this->second->add_new_routes({{0, this->request_nodes(1)}});
  ASSERT_TRUE(this->first->has_unserviced_nodes);
  ASSERT_TRUE(this->second->has_unserviced_nodes);
  ASSERT_EQ(this->first->routes.size(), this->problem->get_fleet_size());
  ASSERT_TRUE(this->first->sol.get_unused_vehicles().empty());
  ASSERT_FALSE(this->second->sol.get_unused_vehicles().empty());
  this->expect_no_open();
}

TYPED_TEST(RouteOpening, ExcludesSolutionsWithoutUnservedRequests)
{
  this->initialize();
  this->serve_all(*this->first);
  this->second->add_new_routes({{0, this->request_nodes(0)}});
  ASSERT_FALSE(this->first->has_unserviced_nodes);
  ASSERT_TRUE(this->second->has_unserviced_nodes);
  ASSERT_FALSE(this->first->sol.get_unused_vehicles().empty());
  ASSERT_FALSE(this->second->sol.get_unused_vehicles().empty());
  this->expect_no_open();
}

TYPED_TEST(RouteOpening, SeedsOnlySelectedSolution)
{
  this->initialize();
  this->first->add_new_routes({{0, this->request_nodes(1)}});
  this->second->add_new_routes({{0, this->request_nodes(0)}});
  ASSERT_TRUE(this->first->has_unserviced_nodes);
  ASSERT_FALSE(this->first->sol.get_unused_vehicles().empty());
  ASSERT_EQ(this->second->routes.size(), 1);
  this->open_and_check_route(*this->second, *this->first);
}

using PdpRouteOpening = RouteOpening<std::integral_constant<request_t, request_t::PDP>>;

TEST_F(PdpRouteOpening, ExcludesPartiallyServedPair)
{
  initialize();
  first->add_new_routes({{0,
                          {problem->get_node_info_of_node(1),
                           problem->get_node_info_of_node(2),
                           problem->get_node_info_of_node(5)}}});
  second->add_new_routes({{0, request_nodes(0)}});
  ASSERT_TRUE(second->has_unserviced_nodes);
  ASSERT_FALSE(second->sol.get_unused_vehicles().empty());
  ASSERT_TRUE(first->unserviced(0));
  ASSERT_FALSE(first->unserviced(1));
  ASSERT_FALSE(first->unserviced(2));
  ASSERT_TRUE(first->unserviced(3));
  ASSERT_TRUE(first->unserviced(4));
  ASSERT_FALSE(first->unserviced(5));
  ASSERT_FALSE(first->sol.get_unused_vehicles().empty());
  expect_no_open();
}

}  // namespace
}  // namespace cuopt::routing::test
