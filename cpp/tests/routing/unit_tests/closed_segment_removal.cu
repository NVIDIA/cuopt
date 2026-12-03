/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/routing/data_model_view.hpp>
#include <cuopt/routing/solver_settings.hpp>
#include <routing/local_search/compute_segment_ejections.cuh>
#include <routing/local_search/local_search.cuh>
#include <routing/problem/problem.cuh>
#include <routing/solution/solution.cuh>
#include <routing/solution/solution_handle.cuh>
#include <utilities/copy_helpers.hpp>
#include <utilities/cuda_helpers.cuh>

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cuopt::routing::test {
namespace {

template <request_t REQUEST>
__global__ void insert_test_break(typename detail::solution_t<int, float, REQUEST>::view_t solution,
                                  int insertion_idx)
{
  auto& route            = solution.routes[0];
  const auto break_nodes = solution.problem.special_nodes.subset(route.get_vehicle_id(), 0);
  const auto node        = detail::create_break_node<int, float, REQUEST>(
    break_nodes, 0, solution.problem.dimensions_info);
  route.insert_node(insertion_idx, node, solution.route_node_map);
}

struct removal_case_t {
  static constexpr int n_locations = 9;
  std::vector<float> costs         = std::vector<float>(n_locations * n_locations, 40);
  std::vector<float> times         = std::vector<float>(n_locations * n_locations, 1);
  std::vector<int> locations;
  std::vector<int> route_orders;
  std::vector<int> demands;
  std::vector<float> prizes;
  int capacity{3};
  int delivery_latest{1000};
  int end_location{0};
  float fixed_cost{0};
  bool has_break{false};
  bool has_distance_break{false};
  float distance_min{0};

  removal_case_t()
  {
    for (int location = 0; location < n_locations; ++location) {
      cost(location, location) = 0;
      time(location, location) = 0;
    }
  }

  float& cost(int from, int to) { return costs[from * n_locations + to]; }
  float& time(int from, int to) { return times[from * n_locations + to]; }
};

removal_case_t make_removal_case(request_t request_type, bool interleaved = false)
{
  removal_case_t input;
  input.cost(0, 1) = 0;
  if (request_type == request_t::VRP) {
    input.locations    = {1, 2, 3};
    input.route_orders = {0, 1, 2};
    input.demands      = {1, 1, 1};
    input.prizes       = {100, 3, 3};
    input.cost(1, 2)   = 5;
    input.cost(2, 3)   = 0;
    input.cost(3, 0)   = 5;
    input.cost(1, 3)   = 8;
    input.cost(2, 0)   = 8;
    input.cost(1, 0)   = 0;
  } else {
    input.locations  = {1, 2, 3, 4, 5, 6};
    input.demands    = {1, -1, 1, -1, 1, -1};
    input.prizes     = {50, 50, 1.5, 1.5, 1.5, 1.5};
    input.cost(3, 4) = 0;
    input.cost(5, 6) = 0;
    input.cost(1, 2) = 0;
    input.cost(2, 0) = 0;
    if (interleaved) {
      input.route_orders = {0, 2, 4, 3, 5, 1};
      input.cost(1, 3)   = 5;
      input.cost(3, 5)   = 0;
      input.cost(5, 4)   = 0;
      input.cost(4, 6)   = 0;
      input.cost(6, 2)   = 5;
      input.cost(1, 5)   = 8;
      input.cost(4, 2)   = 8;
    } else {
      input.route_orders = {0, 1, 2, 3, 4, 5};
      input.cost(2, 3)   = 5;
      input.cost(4, 5)   = 0;
      input.cost(6, 0)   = 5;
      input.cost(2, 5)   = 8;
      input.cost(4, 0)   = 8;
    }
  }
  return input;
}

removal_case_t make_two_request_case(request_t request_type)
{
  auto input     = make_removal_case(request_type, true);
  input.capacity = 2;
  if (request_type == request_t::VRP) {
    input.locations    = {2, 3};
    input.route_orders = {0, 1};
    input.demands      = {1, 1};
    input.prizes       = {3, 3};
    input.cost(0, 2)   = 5;
    input.cost(0, 3)   = 8;
  } else {
    input.locations    = {3, 4, 5, 6};
    input.route_orders = {0, 2, 1, 3};
    input.demands      = {1, -1, 1, -1};
    input.prizes       = {1.5, 1.5, 1.5, 1.5};
    input.cost(0, 3)   = 5;
    input.cost(0, 5)   = 8;
    input.cost(4, 0)   = 8;
    input.cost(6, 0)   = 5;
  }
  return input;
}

removal_case_t make_three_request_segment(request_t request_type)
{
  removal_case_t input;
  for (int from = 1; from <= 5; ++from) {
    for (int to = 1; to <= 5; ++to) {
      input.cost(from, to) = from == to ? 0 : 10;
    }
  }
  input.cost(0, 1) = 0;
  input.cost(1, 2) = 0;
  input.cost(2, 0) = 0;
  if (request_type == request_t::PDP) {
    input.locations    = {1, 2, 3, 3, 4, 4, 5, 5};
    input.route_orders = {0, 2, 3, 4, 5, 6, 7, 1};
    input.demands      = {1, -1, 1, -1, 1, -1, 1, -1};
    input.prizes       = {50, 50, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5};
    input.capacity     = 2;
  } else {
    input.locations    = {1, 3, 4, 5};
    input.route_orders = {0, 1, 2, 3};
    input.demands      = {1, 1, 1, 1};
    input.prizes       = {100, 11, 11, 11};
    input.capacity     = 4;
    input.end_location = 2;
  }
  return input;
}

removal_case_t make_distance_break_case(float distance_min)
{
  auto input               = make_removal_case(request_t::PDP, true);
  input.has_distance_break = true;
  input.distance_min       = distance_min;
  input.route_orders.insert(input.route_orders.end() - 1, -1);
  input.cost(6, 7) = 5;
  input.cost(7, 2) = 0;
  input.cost(1, 7) = 0;
  return input;
}

template <typename request_type_t>
class ClosedSegmentRemoval : public ::testing::Test {
 public:
  static constexpr request_t request_type = request_type_t::value;
  static constexpr int request_size       = request_type == request_t::PDP ? 2 : 1;
  using problem_t                         = detail::problem_t<int, float>;
  using solution_t                        = detail::solution_t<int, float, request_type>;
  using local_search_t                    = detail::local_search_t<int, float, request_type>;

  ClosedSegmentRemoval() : sol_handle(handle.get_stream()) {}

  const int* copy_data(const std::vector<int>& values)
  {
    integer_data.push_back(device_copy(values, handle.get_stream()));
    return integer_data.back().data();
  }

  const float* copy_data(const std::vector<float>& values)
  {
    float_data.push_back(device_copy(values, handle.get_stream()));
    return float_data.back().data();
  }

  void initialize(const removal_case_t& input, int min_vehicles = 1)
  {
    model              = input;
    const int n_orders = input.locations.size();
    data_model =
      std::make_unique<data_model_view_t<int, float>>(&handle, input.n_locations, 1, n_orders);
    data_model->add_cost_matrix(copy_data(input.costs));
    data_model->add_transit_time_matrix(copy_data(input.times));
    data_model->set_order_locations(copy_data(input.locations));
    data_model->set_order_prizes(copy_data(input.prizes));
    data_model->add_capacity_dimension(
      "capacity", copy_data(input.demands), copy_data(std::vector<int>{input.capacity}));
    std::vector<int> earliest(n_orders, 0), latest(n_orders, 1000);
    if constexpr (request_type == request_t::PDP) { latest[1] = input.delivery_latest; }
    data_model->set_order_time_windows(copy_data(earliest), copy_data(latest));
    data_model->set_vehicle_locations(copy_data(std::vector<int>{0}),
                                      copy_data(std::vector<int>{input.end_location}));
    data_model->set_vehicle_fixed_costs(copy_data(std::vector<float>{input.fixed_cost}));
    data_model->set_min_vehicles(min_vehicles);
    if constexpr (request_type == request_t::PDP) {
      std::vector<int> pickups, deliveries;
      for (int order = 0; order < n_orders; order += 2) {
        pickups.push_back(order);
        deliveries.push_back(order + 1);
      }
      data_model->set_pickup_delivery_pairs(copy_data(pickups), copy_data(deliveries));
    }
    if (input.has_distance_break) {
      data_model->add_vehicle_distance_break(
        0, input.distance_min, 100, 2, copy_data(std::vector<int>{7}), 1);
    } else if (input.has_break) {
      data_model->add_break_dimension(copy_data(std::vector<int>{4}),
                                      copy_data(std::vector<int>{8}),
                                      copy_data(std::vector<int>{2}));
      data_model->set_break_locations(copy_data(std::vector<int>{7}), 1);
    }
    problem  = std::make_unique<problem_t>(*data_model, settings);
    solution = std::make_unique<solution_t>(*problem, 0, &sol_handle);
    std::vector<detail::NodeInfo<>> nodes;
    std::vector<int> break_positions;
    for (size_t position = 0; position < input.route_orders.size(); ++position) {
      const int order = input.route_orders[position];
      if (order < 0) {
        break_positions.push_back(position);
      } else {
        nodes.push_back(problem->get_node_info_of_node(order));
      }
    }
    // add_routes initializes service nodes; breaks need their own zero-prize data.
    solution->add_routes({{0, nodes}});
    for (const int position : break_positions) {
      solution->check_routes_can_insert_and_get_sh_size(1);
      insert_test_break<request_type>
        <<<1, 1, 0, handle.get_stream().get()>>>(solution->view(), position);
      RAFT_CHECK_CUDA(handle.get_stream().get());
    }
    solution->compute_backward_forward();
    solution->compute_cost();
    handle.sync_stream();
    local_search = std::make_unique<local_search_t>(&sol_handle,
                                                    problem->get_num_orders(),
                                                    problem->get_fleet_size(),
                                                    problem->order_info.depot_included_,
                                                    problem->viables);
    local_search->set_active_weights(weights, true);
  }

  double deletion_objective(const std::vector<int>& requests) const
  {
    int previous         = 0;
    double cost          = model.fixed_cost;
    double distance      = 0;
    double break_penalty = 0;
    for (const int order : model.route_orders) {
      if (order >= 0 &&
          std::find(requests.begin(), requests.end(), order / request_size) != requests.end()) {
        continue;
      }
      const int location  = order < 0 ? 7 : model.locations[order];
      const auto arc_cost = model.costs[previous * model.n_locations + location];
      cost += arc_cost;
      distance += arc_cost;
      if (order >= 0) {
        cost -= model.prizes[order];
      } else if (model.has_distance_break) {
        break_penalty = std::max(break_penalty, model.distance_min - distance);
      }
      previous = location;
    }
    return cost + break_penalty + model.costs[previous * model.n_locations + model.end_location];
  }

  void check_stalled_single_removals()
  {
    ASSERT_TRUE(solution->is_feasible());
    const auto original = solution->get_total_cost(weights);
    ASSERT_DOUBLE_EQ(original, deletion_objective({}));
    for (int request = 0; request < problem->get_num_requests(); ++request) {
      EXPECT_GT(deletion_objective({request}), original) << "request " << request;
    }
  }

  auto route_nodes() const
  {
    const auto& route = solution->get_route(0);
    return host_copy(route.dimensions.requests.node_info.data(),
                     route.n_nodes.value(handle.get_stream()) + 1,
                     handle.get_stream());
  }

  auto snapshot() const
  {
    std::vector<std::pair<int, int>> node_map;
    for (int order = 0; order < problem->get_num_orders(); ++order) {
      node_map.push_back(
        solution->route_node_map.get_route_id_and_intra_idx(problem->get_node_info_of_node(order)));
    }
    return std::make_tuple(
      route_nodes(), node_map, solution->get_used_vehicle_ids(), solution->get_total_cost(weights));
  }

  detail::segment_ejection_cand_t find_segment(int block_size)
  {
    auto& candidates = local_search->move_candidates;
    candidates.prize_move_candidates.reset_segments(&sol_handle);
    detail::find_closed_segment_ejections<int, float, request_type>
      <<<1, block_size, 0, handle.get_stream().get()>>>(solution->view(), candidates.view());
    RAFT_CHECK_CUDA(handle.get_stream().get());
    handle.sync_stream();
    return host_copy(
             candidates.prize_move_candidates.segment_candidates.data(), 1, handle.get_stream())
      .front();
  }

  void expect_segment(int first, int last, double delta)
  {
    const auto before = snapshot();
    for (const int block_size : {1, 32, 128}) {
      const auto candidate = find_segment(block_size);
      EXPECT_EQ(candidate.first_position, first);
      EXPECT_EQ(candidate.last_position, last);
      EXPECT_DOUBLE_EQ(candidate.cost, delta);
    }
    EXPECT_TRUE(snapshot() == before);
  }

  void expect_no_removal()
  {
    const auto before = snapshot();
    for (const int block_size : {1, 32, 128}) {
      const auto candidate = find_segment(block_size);
      EXPECT_EQ(candidate.first_position, -1);
      EXPECT_EQ(candidate.last_position, -1);
      EXPECT_GE(candidate.cost, 0);
    }
    EXPECT_FALSE(local_search->perform_prize_collection(*solution));
    handle.sync_stream();
    EXPECT_TRUE(snapshot() == before);
    EXPECT_TRUE(solution->is_feasible());
  }

  void remove_and_check_requests(const std::vector<int>& requests, double gain = 4)
  {
    check_stalled_single_removals();
    const auto original = solution->get_total_cost(weights);
    ASSERT_DOUBLE_EQ(deletion_objective(requests), original - gain);
    auto expected_nodes = route_nodes();
    int first = -1, last = -1;
    for (size_t position = 0; position < expected_nodes.size(); ++position) {
      const auto& node = expected_nodes[position];
      if (node.is_service_node() &&
          std::find(requests.begin(), requests.end(), node.node() / request_size) !=
            requests.end()) {
        if (first < 0) { first = position; }
        last = position;
      }
    }
    expect_segment(first, last, -gain);
    expected_nodes.erase(std::remove_if(expected_nodes.begin(),
                                        expected_nodes.end(),
                                        [&](const auto& node) {
                                          return node.is_service_node() &&
                                                 std::find(requests.begin(),
                                                           requests.end(),
                                                           node.node() / request_size) !=
                                                   requests.end();
                                        }),
                         expected_nodes.end());

    ASSERT_TRUE(local_search->perform_prize_collection(*solution));
    handle.sync_stream();
    EXPECT_EQ(local_search->move_candidates.prize_move_candidates.n_applied_segments.value(
                handle.get_stream()),
              1);
    ASSERT_EQ(solution->get_n_routes(), 1);
    EXPECT_EQ(solution->get_route(0).get_vehicle_id(), 0);
    EXPECT_EQ(solution->get_route(0).get_num_service_nodes(),
              problem->get_num_orders() - requests.size() * request_size);
    EXPECT_EQ(route_nodes(), expected_nodes);
    EXPECT_TRUE(solution->is_feasible());
    EXPECT_DOUBLE_EQ(solution->get_total_cost(weights), original - gain);
    for (int order = 0; order < problem->get_num_orders(); ++order) {
      const auto node                  = problem->get_node_info_of_node(order);
      const auto [route_id, intra_idx] = solution->route_node_map.get_route_id_and_intra_idx(node);
      if (std::find(requests.begin(), requests.end(), order / request_size) == requests.end()) {
        EXPECT_EQ(route_id, 0);
        ASSERT_GT(intra_idx, 0);
        ASSERT_LT(static_cast<size_t>(intra_idx), expected_nodes.size());
        EXPECT_EQ(expected_nodes[intra_idx], node);
      } else {
        EXPECT_EQ(route_id, -1);
        EXPECT_EQ(intra_idx, -1);
      }
    }
    solution->compute_backward_forward();
    solution->compute_cost();
    handle.sync_stream();
    EXPECT_DOUBLE_EQ(solution->get_total_cost(weights), original - gain);
    EXPECT_TRUE(solution->is_feasible());
  }

  raft::handle_t handle;
  detail::solution_handle_t<int, float> sol_handle;
  std::vector<rmm::device_uvector<int>> integer_data;
  std::vector<rmm::device_uvector<float>> float_data;
  solver_settings_t<int, float> settings;
  detail::infeasible_cost_t weights;
  removal_case_t model;
  std::unique_ptr<data_model_view_t<int, float>> data_model;
  std::unique_ptr<problem_t> problem;
  std::unique_ptr<solution_t> solution;
  std::unique_ptr<local_search_t> local_search;
};

using request_types = ::testing::Types<std::integral_constant<request_t, request_t::VRP>,
                                       std::integral_constant<request_t, request_t::PDP>>;
TYPED_TEST_SUITE(ClosedSegmentRemoval, request_types);

TYPED_TEST(ClosedSegmentRemoval, RemovesCompleteSegmentAtDifferentLocations)
{
  this->initialize(make_removal_case(this->request_type));
  this->remove_and_check_requests({1, 2});
}

TYPED_TEST(ClosedSegmentRemoval, PreservesSolutionWithoutImprovingSegment)
{
  auto input = make_removal_case(this->request_type);
  for (size_t order = this->request_size; order < input.prizes.size(); ++order) {
    input.prizes[order] = 10.f / this->request_size;
  }
  this->initialize(input);
  this->check_stalled_single_removals();
  EXPECT_GT(this->deletion_objective({1, 2}), this->deletion_objective({}));
  this->expect_no_removal();
}

TYPED_TEST(ClosedSegmentRemoval, DoesNotRemoveWholeRouteWithZeroMinimumVehicles)
{
  this->initialize(make_two_request_case(this->request_type), 0);
  this->check_stalled_single_removals();
  EXPECT_DOUBLE_EQ(this->deletion_objective({0, 1}), this->deletion_objective({}) - 4);
  this->expect_no_removal();
}

TYPED_TEST(ClosedSegmentRemoval, HonorsDisabledObjective)
{
  this->initialize(make_removal_case(this->request_type));
  this->local_search->set_active_weights(this->weights, false);
  this->expect_no_removal();
}

TYPED_TEST(ClosedSegmentRemoval, ContinuesPastLosingClosuresToRemoveThreeRequests)
{
  this->initialize(make_three_request_segment(this->request_type));
  ASSERT_DOUBLE_EQ(this->deletion_objective({}), -93);
  for (int first = 1; first <= 3; ++first) {
    for (int second = first + 1; second <= 3; ++second) {
      EXPECT_DOUBLE_EQ(this->deletion_objective({first, second}), -91);
    }
  }
  this->remove_and_check_requests({1, 2, 3}, 7);
}

TYPED_TEST(ClosedSegmentRemoval, PreservesSmallImprovementWithLargeFixedCost)
{
  auto input       = make_removal_case(this->request_type);
  input.fixed_cost = 1e20f;
  this->initialize(input);
  const auto original_cost      = this->solution->get_total_cost(this->weights);
  const auto original_objective = this->solution->get_objective_cost();
  auto expected_nodes           = this->route_nodes();
  expected_nodes.erase(expected_nodes.begin() + this->request_size + 1, expected_nodes.end() - 1);
  this->expect_segment(this->request_size + 1, 3 * this->request_size, -4);

  ASSERT_TRUE(this->local_search->perform_prize_collection(*this->solution));
  this->handle.sync_stream();
  EXPECT_EQ(this->local_search->move_candidates.prize_move_candidates.n_applied_segments.value(
              this->handle.get_stream()),
            1);
  EXPECT_EQ(this->route_nodes(), expected_nodes);
  EXPECT_EQ(this->solution->get_n_routes(), 1);
  EXPECT_EQ(this->solution->get_route(0).get_vehicle_id(), 0);
  EXPECT_TRUE(this->solution->is_feasible());
  const auto objective = this->solution->get_objective_cost();
  EXPECT_DOUBLE_EQ(objective[objective_t::VEHICLE_FIXED_COST], input.fixed_cost);
  EXPECT_DOUBLE_EQ(
    detail::objective_cost_t::dot(this->solution->get_route(0).dimensions_info().objective_weights,
                                  objective - original_objective),
    -4);
  // The unchanged fixed cost rounds away the improvement in the total objective.
  EXPECT_DOUBLE_EQ(this->solution->get_total_cost(this->weights), original_cost);
  for (int order = 0; order < this->problem->get_num_orders(); ++order) {
    const auto [route_id, intra_idx] = this->solution->route_node_map.get_route_id_and_intra_idx(
      this->problem->get_node_info_of_node(order));
    EXPECT_EQ(route_id, order < this->request_size ? 0 : -1);
    EXPECT_EQ(intra_idx, order < this->request_size ? order + 1 : -1);
  }
}

using PdpClosedSegmentRemoval =
  ClosedSegmentRemoval<std::integral_constant<request_t, request_t::PDP>>;
using VrpClosedSegmentRemoval =
  ClosedSegmentRemoval<std::integral_constant<request_t, request_t::VRP>>;

TEST_F(VrpClosedSegmentRemoval, BreaksEqualCostTiesByFirstPosition)
{
  removal_case_t input;
  input.locations    = {1, 2, 3, 4};
  input.route_orders = {0, 1, 2, 3};
  input.demands      = {1, 1, 1, 1};
  input.prizes       = {100, 3, 3, 3};
  input.capacity     = 4;
  input.cost(0, 1)   = 0;
  input.cost(1, 2)   = 10;
  input.cost(2, 3)   = 0;
  input.cost(3, 4)   = 0;
  input.cost(4, 0)   = 10;
  input.cost(1, 4)   = 0;
  input.cost(2, 0)   = 0;
  input.cost(1, 0)   = 8;
  input.cost(1, 3)   = 10;
  input.cost(2, 4)   = 0;
  input.cost(3, 0)   = 10;
  initialize(input);
  ASSERT_DOUBLE_EQ(deletion_objective({1, 2}), deletion_objective({2, 3}));
  EXPECT_GT(deletion_objective({1, 2, 3}), deletion_objective({1, 2}));
  remove_and_check_requests({1, 2});
}

TEST_F(PdpClosedSegmentRemoval, RemovesInterleavedCompleteRequests)
{
  initialize(make_removal_case(request_t::PDP, true));
  remove_and_check_requests({1, 2});
}

TEST_F(PdpClosedSegmentRemoval, RemovesNestedCompleteRequests)
{
  auto input         = make_removal_case(request_t::PDP, true);
  input.route_orders = {0, 2, 4, 5, 3, 1};
  input.cost(6, 4)   = 0;
  input.cost(4, 2)   = 5;
  initialize(input);
  remove_and_check_requests({1, 2});
}

TEST_F(PdpClosedSegmentRemoval, RepairsCapacityInfeasibility)
{
  auto input                  = make_removal_case(request_t::PDP, true);
  input.capacity              = 1;
  weights[detail::dim_t::CAP] = 10;
  initialize(input);
  ASSERT_FALSE(solution->is_feasible());
  ASSERT_GT(solution->get_infeasibility_cost()[detail::dim_t::CAP], 0);
  const auto original      = solution->get_total_cost(weights);
  const auto expected_cost = deletion_objective({1, 2});
  ASSERT_GT(original, deletion_objective({}));
  expect_segment(2, 5, expected_cost - original);

  const auto nodes = route_nodes();
  const std::vector<detail::NodeInfo<>> expected_nodes{nodes.front(),
                                                       problem->get_node_info_of_node(0),
                                                       problem->get_node_info_of_node(1),
                                                       nodes.back()};
  const auto shared_size = solution->check_routes_can_insert_and_get_sh_size(request_size);
  ASSERT_TRUE(set_shmem_of_kernel(
    detail::execute_closed_segment_ejections<int, float, request_type>, shared_size));
  detail::execute_closed_segment_ejections<int, float, request_type>
    <<<1, 128, shared_size, handle.get_stream().get()>>>(solution->view(),
                                                         local_search->move_candidates.view());
  RAFT_CHECK_CUDA(handle.get_stream().get());
  solution->compute_cost();
  handle.sync_stream();
  ASSERT_EQ(solution->get_n_routes(), 1);
  EXPECT_EQ(solution->get_route(0).get_vehicle_id(), 0);
  EXPECT_EQ(solution->get_route(0).get_num_service_nodes(), 2);
  EXPECT_EQ(route_nodes(), expected_nodes);
  EXPECT_TRUE(solution->is_feasible());
  EXPECT_DOUBLE_EQ(solution->get_total_cost(weights), expected_cost);
  EXPECT_DOUBLE_EQ(solution->get_infeasibility_cost()[detail::dim_t::CAP], 0);
  for (int order = 0; order < problem->get_num_orders(); ++order) {
    const auto [route_id, intra_idx] =
      solution->route_node_map.get_route_id_and_intra_idx(problem->get_node_info_of_node(order));
    EXPECT_EQ(route_id, order < request_size ? 0 : -1);
    EXPECT_EQ(intra_idx, order < request_size ? order + 1 : -1);
  }
  solution->compute_backward_forward();
  solution->compute_cost();
  handle.sync_stream();
  EXPECT_TRUE(solution->is_feasible());
  EXPECT_DOUBLE_EQ(solution->get_total_cost(weights), expected_cost);
}

TEST_F(PdpClosedSegmentRemoval, RejectsDirectedTimeWindowViolation)
{
  auto input            = make_removal_case(request_t::PDP, true);
  input.time(1, 2)      = 50;
  input.delivery_latest = 10;
  initialize(input);
  check_stalled_single_removals();
  EXPECT_DOUBLE_EQ(deletion_objective({1, 2}), deletion_objective({}) - 4);
  expect_no_removal();
}

TEST_F(PdpClosedSegmentRemoval, ReportsNoAppliedSegmentWhenExecutionRejectsEveryCandidate)
{
  auto input = make_removal_case(request_t::PDP, true);
  std::fill(input.times.begin(), input.times.end(), 0);
  input.time(1, 2)      = 0x1p-54f;
  input.delivery_latest = 0;
  initialize(input);
  check_stalled_single_removals();
  expect_no_removal();
  solution->unset_routes_to_copy();
  solution->unset_routes_to_search();
  const auto before          = snapshot();
  auto& candidates           = local_search->move_candidates.prize_move_candidates;
  const int previous_applied = 1;
  candidates.n_applied_segments.set_value_async(previous_applied, handle.get_stream());
  candidates.reset_segments(&sol_handle);
  EXPECT_EQ(candidates.n_applied_segments.value(handle.get_stream()), 0);

  // Recheck a scored candidate whose shortcut introduces a positive time excess.
  const detail::segment_ejection_cand_t candidate{2, 5, -4};
  raft::copy(candidates.segment_candidates.data(), &candidate, 1, handle.get_stream());
  ASSERT_TRUE(candidates.has_improving_segments(&sol_handle));
  const auto shared_size = solution->check_routes_can_insert_and_get_sh_size(request_size);
  ASSERT_TRUE(set_shmem_of_kernel(
    detail::execute_closed_segment_ejections<int, float, request_type>, shared_size));
  detail::execute_closed_segment_ejections<int, float, request_type>
    <<<1, 128, shared_size, handle.get_stream().get()>>>(solution->view(),
                                                         local_search->move_candidates.view());
  RAFT_CHECK_CUDA(handle.get_stream().get());
  handle.sync_stream();
  EXPECT_EQ(candidates.n_applied_segments.value(handle.get_stream()), 0);
  EXPECT_TRUE(snapshot() == before);
  EXPECT_EQ(host_copy(solution->routes_to_copy, handle.get_stream()).front(), 0);
  EXPECT_EQ(host_copy(solution->routes_to_search, handle.get_stream()).front(), 0);
}

TEST_F(PdpClosedSegmentRemoval, ChoosesFeasibleSegmentOverTiedTinyTimeExcess)
{
  removal_case_t input;
  input.locations       = {1, 5, 2, 2, 3, 3, 4, 4};
  input.route_orders    = {0, 2, 3, 4, 5, 6, 7, 1};
  input.demands         = {1, -1, 1, -1, 1, -1, 1, -1};
  input.prizes          = {50, 50, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5};
  input.capacity        = 2;
  input.delivery_latest = 0;
  input.cost(0, 1)      = 0;
  input.cost(5, 0)      = 0;
  input.cost(1, 2)      = 10;
  input.cost(2, 3)      = 0;
  input.cost(3, 4)      = 0;
  input.cost(4, 5)      = 10;
  input.cost(1, 4)      = 0;
  input.cost(2, 5)      = 0;
  input.cost(1, 5)      = 8;
  input.cost(1, 3)      = 10;
  input.cost(2, 4)      = 0;
  input.cost(3, 5)      = 10;
  std::fill(input.times.begin(), input.times.end(), 0);
  input.time(1, 4) = 0x1p-54f;
  initialize(input);
  ASSERT_DOUBLE_EQ(deletion_objective({1, 2}), deletion_objective({2, 3}));
  EXPECT_GT(deletion_objective({1, 2, 3}), deletion_objective({2, 3}));
  remove_and_check_requests({2, 3});
}

TEST_F(PdpClosedSegmentRemoval, PreservesBreakDepotsCapacityAndVehicleCost)
{
  auto input         = make_removal_case(request_t::PDP, true);
  input.has_break    = true;
  input.end_location = 8;
  input.fixed_cost   = 5;
  input.route_orders.insert(input.route_orders.begin() + 1, -1);
  input.cost(1, 7) = 0;
  input.cost(7, 3) = 5;
  input.cost(7, 5) = 8;
  input.cost(7, 2) = 0;
  input.cost(2, 8) = 0;
  initialize(input);
  ASSERT_DOUBLE_EQ(solution->get_total_cost(weights), -91);
  remove_and_check_requests({1, 2});
  const auto nodes = route_nodes();
  ASSERT_EQ(nodes.size(), 5);
  EXPECT_TRUE(nodes.front().is_depot());
  EXPECT_EQ(nodes.front().location(), 0);
  EXPECT_TRUE(nodes[2].is_break());
  EXPECT_EQ(nodes[2].location(), 7);
  EXPECT_TRUE(nodes.back().is_depot());
  EXPECT_EQ(nodes.back().location(), 8);
}

TEST_F(PdpClosedSegmentRemoval, RejectsStartsCrossingAnExternalDelivery)
{
  removal_case_t input;
  input.locations    = {2, 2, 1, 1, 1, 1, 1, 1};
  input.route_orders = {2, 4, 0, 3, 6, 1, 5, 7};
  input.demands      = {1, -1, 1, -1, 1, -1, 1, -1};
  input.prizes       = {50, 50, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5};
  input.cost(0, 1) = input.cost(0, 2) = input.cost(1, 0) = input.cost(2, 0) = 0;
  input.cost(1, 2) = input.cost(2, 1) = 10;
  initialize(input);
  check_stalled_single_removals();
  ASSERT_DOUBLE_EQ(deletion_objective({}), -93);
  // This profitable noncontiguous deletion crosses a retained request.
  ASSERT_DOUBLE_EQ(deletion_objective({1, 2, 3}), -100);
  expect_no_removal();
}

TEST_F(PdpClosedSegmentRemoval, RejectsSegmentCrossingABreak)
{
  auto input         = make_removal_case(request_t::PDP, true);
  input.has_break    = true;
  input.end_location = 8;
  input.fixed_cost   = 5;
  input.route_orders = {0, 2, -1, 4, 3, 5, 1};
  input.cost(3, 7)   = 0;
  input.cost(7, 5)   = 0;
  input.cost(1, 7)   = 0;
  input.cost(7, 2)   = 0;
  input.cost(5, 6)   = 8;
  input.cost(7, 4)   = 8;
  input.cost(2, 8)   = 0;
  initialize(input);
  check_stalled_single_removals();
  ASSERT_DOUBLE_EQ(deletion_objective({}), -91);
  ASSERT_DOUBLE_EQ(deletion_objective({1, 2}), -95);
  expect_no_removal();
}

TEST_F(PdpClosedSegmentRemoval, IncludesRetainedDistanceBreakPenaltyInDelta)
{
  initialize(make_distance_break_case(2));
  remove_and_check_requests({1, 2}, 2);
  const auto nodes = route_nodes();
  ASSERT_EQ(nodes.size(), 5);
  EXPECT_TRUE(nodes[2].is_break());
  EXPECT_EQ(nodes[2].location(), 7);
}

TEST_F(PdpClosedSegmentRemoval, RejectsTravelGainThatLosesToDistanceBreakPenalty)
{
  initialize(make_distance_break_case(10));
  check_stalled_single_removals();
  ASSERT_DOUBLE_EQ(deletion_objective({1, 2}), deletion_objective({}) + 6);
  expect_no_removal();
}

}  // namespace
}  // namespace cuopt::routing::test
