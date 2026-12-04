/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include "../solution/solution.cuh"
#include "../utilities/cuopt_utils.cuh"
#include "move_candidates/move_candidates.cuh"

namespace cuopt {
namespace routing {
namespace detail {

// Remove a contiguous segment only when it contains complete requests. The
// unchanged prefix and suffix provide the cached state for scoring the join.
template <typename i_t, typename f_t, request_t REQUEST>
__global__ void find_closed_segment_ejections(
  typename solution_t<i_t, f_t, REQUEST>::view_t solution,
  typename move_candidates_t<i_t, f_t>::view_t move_candidates)
{
  const i_t route_id         = blockIdx.x;
  const auto original_route  = solution.routes[route_id];
  constexpr i_t request_size = request_info_t<i_t, REQUEST>::size();
  const i_t service_nodes    = original_route.get_num_service_nodes();
  // Single-request removal is already covered by the ordinary prize moves.
  // Keep at least one request; whole-route removal is handled separately.
  if (service_nodes <= 2 * request_size) { return; }

  if constexpr (REQUEST == request_t::PDP) {
    __shared__ bool complete_pairs;
    if (threadIdx.x == 0) {
      complete_pairs = true;
      for (i_t p = 1; p < original_route.get_num_nodes(); ++p) {
        const auto info = original_route.node_info(p);
        if (!info.is_service_node()) { continue; }
        const i_t mate = solution.problem.order_info.pair_indices[info.node()];
        if (!solution.route_node_map.is_node_served(mate) ||
            solution.route_node_map.get_route_id(mate) != route_id) {
          complete_pairs = false;
          break;
        }
        const i_t mate_pos = solution.route_node_map.get_intra_route_idx(mate);
        if ((info.is_pickup() && mate_pos <= p) || (!info.is_pickup() && mate_pos >= p)) {
          complete_pairs = false;
          break;
        }
      }
    }
    __syncthreads();
    if (!complete_pairs) { return; }
  }

  const auto vehicle_info = original_route.vehicle_info();
  segment_ejection_cand_t best;
  for (i_t start = threadIdx.x + 1; start < original_route.get_num_nodes(); start += blockDim.x) {
    const auto first = original_route.node_info(start);
    if (!first.is_service_node()) { continue; }
    if constexpr (REQUEST == request_t::PDP) {
      if (!first.is_pickup()) { continue; }
    }
    const auto prefix = original_route.get_node(start - 1);
    i_t open_pairs    = 0;
    for (i_t end = start; end < original_route.get_num_nodes(); ++end) {
      const auto info = original_route.node_info(end);
      // A break inside the interval would require retaining another fragment.
      if (!info.is_service_node()) { break; }
      if constexpr (REQUEST == request_t::PDP) {
        if (info.is_pickup()) {
          ++open_pairs;
        } else {
          const i_t pickup = solution.problem.order_info.pair_indices[info.node()];
          if (solution.route_node_map.get_intra_route_idx(pickup) < start) { break; }
          --open_pairs;
        }
      }
      if (open_pairs != 0) { continue; }
      const i_t removed_nodes = end - start + 1;
      if (service_nodes - removed_nodes < request_size) { break; }
      if (removed_nodes < 2 * request_size) { continue; }

      const auto suffix = original_route.get_node(end + 1);
      if (!node_t<i_t, f_t, REQUEST>::combine(
            prefix, suffix, vehicle_info, d_default_weights, 0.)) {
        continue;
      }
      const double delta =
        node_t<i_t, f_t, REQUEST>::cost_combine(prefix,
                                                suffix,
                                                vehicle_info,
                                                move_candidates.include_objective,
                                                move_candidates.weights,
                                                original_route.get_objective_cost(),
                                                original_route.get_infeasibility_cost());
      if (!(delta > -std::numeric_limits<double>::max() && delta < -EPSILON)) { continue; }
      const segment_ejection_cand_t candidate{start, end, delta};
      if (candidate < best) { best = candidate; }
      // A later closed segment can improve even if an earlier one does not.
    }
  }

  if (best.cost < -EPSILON) {
    auto& candidates = move_candidates.prize_move_candidates.segment_candidates;
    auto& locks      = move_candidates.prize_move_candidates.locks_per_route;
    acquire_lock(&locks[route_id]);
    if (best < candidates[route_id]) { candidates[route_id] = best; }
    release_lock(&locks[route_id]);
  }
}

template <typename i_t, typename f_t, request_t REQUEST>
__global__ void execute_closed_segment_ejections(
  typename solution_t<i_t, f_t, REQUEST>::view_t solution,
  typename move_candidates_t<i_t, f_t>::view_t move_candidates)
{
  const i_t route_id   = blockIdx.x;
  const auto candidate = move_candidates.prize_move_candidates.segment_candidates[route_id];
  if (!(candidate.cost > -std::numeric_limits<double>::max() && candidate.cost < -EPSILON)) {
    return;
  }
  auto original_route = solution.routes[route_id];
  extern __shared__ i_t shmem[];
  auto sh_route = route_t<i_t, f_t, REQUEST>::view_t::create_shared_route(
    shmem, original_route, original_route.get_num_nodes() + request_info_t<i_t, REQUEST>::size());
  __syncthreads();

  const i_t removed_nodes = candidate.last_position - candidate.first_position + 1;
  const i_t new_num_nodes = original_route.get_num_nodes() - removed_nodes;
  for (i_t p = threadIdx.x; p <= new_num_nodes; p += blockDim.x) {
    const i_t original_pos = p < candidate.first_position ? p : p + removed_nodes;
    sh_route.set_node(p, original_route.get_node(original_pos));
  }
  __syncthreads();
  __shared__ bool apply;
  if (threadIdx.x == 0) {
    sh_route.set_num_nodes(new_num_nodes);
    route_t<i_t, f_t, REQUEST>::view_t::compute_forward(sh_route);
    route_t<i_t, f_t, REQUEST>::view_t::compute_backward(sh_route);
    sh_route.compute_cost();
    double delta = infeasible_cost_t::dot(
      move_candidates.weights,
      infeasible_cost_t::nominal_diff(sh_route.get_infeasibility_cost(),
                                      original_route.get_infeasibility_cost()));
    if (move_candidates.include_objective) {
      delta +=
        objective_cost_t::dot(original_route.dimensions_info().objective_weights,
                              sh_route.get_objective_cost() - original_route.get_objective_cost());
    }
    apply = sh_route.get_num_service_nodes() >= request_info_t<i_t, REQUEST>::size() &&
            sh_route.is_feasible() && delta > -std::numeric_limits<double>::max() &&
            delta < -EPSILON;
    cuopt_assert(abs(delta - candidate.cost) < EPSILON,
                 "Segment-ejection candidate cost changed before execution");
  }
  __syncthreads();
  if (!apply) { return; }

  for (i_t p = candidate.first_position + threadIdx.x; p <= candidate.last_position;
       p += blockDim.x) {
    solution.route_node_map.reset_node(original_route.node_id(p));
  }
  __syncthreads();
  sh_route.compute_intra_indices(solution.route_node_map);
  __syncthreads();
  original_route.copy_from(sh_route);
  __syncthreads();
  if (threadIdx.x == 0) {
    solution.routes_to_copy[route_id]   = 1;
    solution.routes_to_search[route_id] = 1;
    atomicAdd(move_candidates.prize_move_candidates.n_applied_segments, 1);
  }
}

}  // namespace detail
}  // namespace routing
}  // namespace cuopt
