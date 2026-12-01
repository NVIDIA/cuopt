/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include "../structures.hpp"

#include <raft/core/nvtx.hpp>

#include <random>
#include <vector>

namespace cuopt::routing {

template <class Solution>
struct route_open {
  using i_t = typename Solution::i_type;

  bool recombine(Solution& a, Solution& b, bool& guiding, std::mt19937& rng)
  {
    raft::common::nvtx::range fun_scope("route_open");
    guiding = false;
    if (!a.problem->has_prize_collection()) { return false; }

    const auto candidates_a = get_candidates(a);
    const auto candidates_b = get_candidates(b);
    if (candidates_a.empty() && candidates_b.empty()) { return false; }

    guiding = candidates_a.empty() ||
              (!candidates_b.empty() && std::uniform_int_distribution<int>(0, 1)(rng));
    auto& offspring         = guiding ? b : a;
    const auto& candidates  = guiding ? candidates_b : candidates_a;
    auto available_vehicles = offspring.sol.get_unused_vehicles();
    for (const auto& route : offspring.routes) {
      if (route.is_empty()) { available_vehicles.push_back(route.vehicle_id); }
    }
    if (available_vehicles.empty()) { return false; }
    const auto vehicle_id = available_vehicles[std::uniform_int_distribution<size_t>(
      0, available_vehicles.size() - 1)(rng)];
    const auto node =
      candidates[std::uniform_int_distribution<size_t>(0, candidates.size() - 1)(rng)];
    // Reuse an allocated empty route's vehicle if one was selected.
    for (size_t i = 0; i < offspring.routes.size(); ++i) {
      if (offspring.routes[i].vehicle_id == vehicle_id) {
        cuopt_assert(offspring.routes[i].is_empty(), "Seed vehicle must be unused");
        offspring.remove_routes({static_cast<i_t>(i)});
        break;
      }
    }
    // Allow the activation cost to be recovered by subsequent prize insertions.
    if constexpr (Solution::request_type == request_t::PDP) {
      const auto delivery = offspring.problem->get_brother_node_info(node);
      offspring.add_new_routes({{vehicle_id, {node, delivery}}});
    } else {
      offspring.add_new_routes({{vehicle_id, {node}}});
    }
    offspring.set_routes_to_search();
    return true;
  }

 private:
  std::vector<detail::NodeInfo<>> get_candidates(const Solution& sol) const
  {
    std::vector<detail::NodeInfo<>> candidates;
    if (!sol.has_unserviced_nodes) { return candidates; }
    bool available = sol.routes.size() < static_cast<size_t>(sol.problem->get_fleet_size());
    for (const auto& route : sol.routes) {
      available |= route.is_empty();
    }
    if (!available) { return candidates; }
    for (const auto& node : sol.nodes) {
      const auto node_info = node.node_info;
      if (!node_info.is_service_node() || !sol.unserviced(node_info.node())) { continue; }
      if constexpr (Solution::request_type == request_t::PDP) {
        if (!node_info.is_pickup()) { continue; }
        const auto delivery = sol.problem->get_brother_node_info(node_info);
        if (!delivery.is_service_node() || !delivery.is_delivery() ||
            !sol.unserviced(delivery.node())) {
          continue;
        }
      }
      candidates.push_back(node_info);
    }
    return candidates;
  }
};

}  // namespace cuopt::routing
