/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <routing/node/onboard_conflict_node.cuh>
#include <routing/route/onboard_conflict_route.cuh>
#include <utilities/copy_helpers.hpp>

#include <gtest/gtest.h>
#include <raft/core/handle.hpp>

#include <cstdlib>
#include <map>
#include <vector>

namespace cuopt::routing::test {
namespace {

using group_node  = detail::onboard_conflict_node_t<int, float>;
using group_route = detail::onboard_conflict_route_t<int, float>;

int direct_score(const std::vector<int>& events)
{
  std::map<int, int> onboard;
  int violations = 0;
  for (int event : events) {
    if (event > 0) {
      ++onboard[event];
    } else if (event < 0) {
      auto it = onboard.find(-event);
      if (--it->second == 0) { onboard.erase(it); }
    }
    violations += event != 0 && onboard.size() > 1;
  }
  return violations;
}

__global__ void score_group_splits(const int* events, int size, double* scores, group_node* nodes)
{
  detail::VehicleInfo<float> vehicle{};
  nodes[0] = {};
  for (int i = 1; i < size; ++i) {
    group_node next{events[i]};
    nodes[i - 1].calculate_forward(next, 0.);
    nodes[i] = next;
  }

  for (int i = size - 1; i > 0; --i) {
    nodes[i].calculate_backward(nodes[i - 1], 0.);
    scores[2 * (i - 1)] = group_node::combine(nodes[i - 1], nodes[i], vehicle, 0.);
    detail::objective_cost_t objective;
    detail::infeasible_cost_t infeasibility;
    nodes[i].get_cost(nodes[i - 1], vehicle, {}, objective, infeasibility);
    scores[2 * (i - 1) + 1] = infeasibility[detail::dim_t::ONBOARD_CONFLICT];
  }
}

}  // namespace

TEST(OnboardGroups, DeviceScoresMatchDirectScanAtEverySplit)
{
  const std::vector<std::vector<int>> routes{
    {0, 0},
    {0, 1, 1, -1, -1, 9, -9, 0},
    {0, 1, 1, -1, 9, 0, -1, -9, 0},
    {0, 1, 16383, -16383, -1, 0},
    {0, 16383, -16383, 1, -1, 0},  // Relocate the second request before the first.
    {0, 1, -1, 0},                 // Eject the second request.
    {0, 1, 9, -1, -9, 0},          // Insert the second request across a delivery.
  };
  raft::handle_t handle;
  auto stream = handle.get_stream();
  for (const auto& route : routes) {
    auto events = cuopt::device_copy(route, stream);
    rmm::device_uvector<group_node> nodes(route.size(), stream);
    rmm::device_uvector<double> scores(2 * (route.size() - 1), stream);
    score_group_splits<<<1, 1, 0, stream.get()>>>(
      events.data(), route.size(), scores.data(), nodes.data());
    RAFT_CHECK_CUDA(cudaGetLastError());
    const auto actual = cuopt::host_copy(scores, stream);
    for (auto score : actual) {
      EXPECT_EQ(score, direct_score(route));
    }
  }
}

TEST(OnboardGroups, SharedStorageUsesFixedWordsPerPosition)
{
  detail::onboard_conflict_dimension_info_t enabled{true};
  EXPECT_EQ(group_route::get_shared_size(10, enabled), 10 * 11 * sizeof(int));
}

TEST(OnboardGroups, PackedPartialStatePreservesSignedMoments)
{
  using state_t = group_node::state_t;
  const state_t state{3, -2, -16383, -(int64_t{1} << 40) + 73};
  int words[state_t::words]{};
  state.write(words);
  const auto restored = state_t::read(words);
  EXPECT_EQ(restored.violations, state.violations);
  EXPECT_EQ(restored.count, state.count);
  EXPECT_EQ(restored.sum, state.sum);
  EXPECT_EQ(restored.squares, state.squares);
}

}  // namespace cuopt::routing::test
