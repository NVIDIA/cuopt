/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include "../dimensions.cuh"
#include "../vehicle_info.hpp"

#include <cstdint>

namespace cuopt::routing::detail {

template <typename i_t, typename f_t>
struct onboard_conflict_node_t {
  using info_t = onboard_conflict_dimension_info_t;

  struct state_t {
    // Dense group ordinals and the existing PDP request bound keep the sum
    // within 32 bits and the squared sum and products within 64 bits.
    static_assert(sizeof(i_t) == sizeof(uint32_t));
    static constexpr int words = 5;
    i_t violations             = 0;
    i_t count                  = 0;
    int64_t sum                = 0;
    int64_t squares            = 0;

    HDI static state_t read(const i_t* row)
    {
      constexpr auto word_base = int64_t{1} << 32;
      return {row[0], row[1], row[2], row[4] * word_base + static_cast<uint32_t>(row[3])};
    }

    HDI void write(i_t* row) const
    {
      row[0] = violations;
      row[1] = count;
      row[2] = static_cast<i_t>(sum);
      row[3] = static_cast<i_t>(static_cast<uint32_t>(squares));
      row[4] = static_cast<i_t>(squares >> 32);
    }
  };

  // Zero represents a depot or break. Service events encode ±(group + 1).
  i_t event = 0;
  state_t forward{};
  state_t backward{};

  HDI static bool has_conflict(const state_t& state) noexcept
  {
    // For a physical onboard multiset this is the sum of squared
    // differences between all unordered pairs of onboard orders.
    return state.count > 1 && state.count * state.squares != state.sum * state.sum;
  }

  HDI void apply_event(state_t& state, int direction) const noexcept
  {
    if (event == 0) { return; }
    const int64_t group = (event < 0 ? -event : event) - 1;
    const int delta     = event > 0 ? direction : -direction;
    state.count += delta;
    state.sum += delta * group;
    state.squares += delta * group * group;
  }

  HDI void calculate_forward(onboard_conflict_node_t& next, double) const noexcept
  {
    next.forward = forward;
    next.apply_event(next.forward, 1);
    if (next.event && next.has_conflict(next.forward)) { ++next.forward.violations; }
  }

  HDI void calculate_backward(onboard_conflict_node_t& prev, double) const noexcept
  {
    prev.backward = backward;
    // The incoming reverse count is the load just after the event being scored.
    if (prev.event && prev.has_conflict(prev.backward)) { ++prev.backward.violations; }
    prev.apply_event(prev.backward, -1);
  }

  static HDI double combine(const onboard_conflict_node_t& prev,
                            const onboard_conflict_node_t& next,
                            const VehicleInfo<f_t>&,
                            double) noexcept
  {
    // On a complete paired route the prefix and suffix score disjoint events.
    return prev.forward.violations + next.backward.violations;
  }

  HDI double forward_excess(const VehicleInfo<f_t>&) const noexcept { return forward.violations; }
  HDI double backward_excess(const VehicleInfo<f_t>&) const noexcept { return backward.violations; }

  HDI bool forward_feasible(const VehicleInfo<f_t>&,
                            double weight = 1.,
                            double limit  = 0.) const noexcept
  {
    return forward.violations * weight <= limit;
  }

  HDI bool backward_feasible(const VehicleInfo<f_t>&,
                             double weight = 1.,
                             double limit  = 0.) const noexcept
  {
    return backward.violations * weight <= limit;
  }

  template <bool is_device = true>
  HDI void get_cost(const onboard_conflict_node_t&,
                    const VehicleInfo<f_t, is_device>&,
                    const info_t&,
                    objective_cost_t&,
                    infeasible_cost_t& inf_cost) const noexcept
  {
    // Both states at this node score its event. A consistent split counts it once.
    inf_cost[dim_t::ONBOARD_CONFLICT] =
      forward.violations + backward.violations - (event && has_conflict(forward));
  }
};

}  // namespace cuopt::routing::detail
