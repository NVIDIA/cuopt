/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include "../node/onboard_conflict_node.cuh"
#include "../solution/solution_handle.cuh"

#include <utilities/cuda_helpers.cuh>

#include <thrust/tuple.h>
#include <cuda/stream>
#include <rmm/device_uvector.hpp>

namespace cuopt::routing::detail {

template <typename i_t, typename f_t>
class onboard_conflict_route_t {
  using node_t  = onboard_conflict_node_t<i_t, f_t>;
  using state_t = typename node_t::state_t;
  using info_t  = onboard_conflict_dimension_info_t;

 public:
  onboard_conflict_route_t(const solution_handle_t<i_t, f_t>* handle, info_t)
    : events_(0, handle->get_stream()),
      forward_(0, handle->get_stream()),
      backward_(0, handle->get_stream())
  {
  }

  onboard_conflict_route_t(const onboard_conflict_route_t& other,
                           const solution_handle_t<i_t, f_t>* handle)
    : events_(other.events_, handle->get_stream()),
      forward_(other.forward_, handle->get_stream()),
      backward_(other.backward_, handle->get_stream())
  {
  }

  onboard_conflict_route_t& operator=(onboard_conflict_route_t&&) = default;

  void resize(i_t size, cuda::stream_ref stream)
  {
    events_.resize(size, stream);
    forward_.resize(size * state_t::words, stream);
    backward_.resize(size * state_t::words, stream);
  }

  struct view_t {
    raft::device_span<i_t> events;
    raft::device_span<i_t> forward;
    raft::device_span<i_t> backward;

    HDI static constexpr i_t stride() { return state_t::words; }

    DI state_t read(raft::device_span<i_t> data, i_t idx) const
    {
      return state_t::read(data.data() + idx * stride());
    }

    DI void write(raft::device_span<i_t> data, i_t idx, const state_t& state)
    {
      state.write(data.data() + idx * stride());
    }

    DI node_t get_node(i_t idx) const
    {
      return {events[idx], read(forward, idx), read(backward, idx)};
    }

    DI void set_node(i_t idx, const node_t& node)
    {
      events[idx] = node.event;
      set_forward_data(idx, node);
      set_backward_data(idx, node);
    }

    DI void set_forward_data(i_t idx, const node_t& node) { write(forward, idx, node.forward); }
    DI void set_backward_data(i_t idx, const node_t& node) { write(backward, idx, node.backward); }

    DI void copy_fixed_route_data(const view_t& src, i_t start, i_t end, i_t dest)
    {
      block_copy(events.subspan(dest), src.events.subspan(start), end - start);
    }

    DI void copy_forward_data(const view_t& src, i_t start, i_t end, i_t dest)
    {
      block_copy(forward.subspan(dest * stride()),
                 src.forward.subspan(start * stride()),
                 (end - start) * stride());
    }

    DI void copy_backward_data(const view_t& src, i_t start, i_t end, i_t dest)
    {
      block_copy(backward.subspan(dest * stride()),
                 src.backward.subspan(start * stride()),
                 (end - start) * stride());
    }

    DI void compute_cost(const VehicleInfo<f_t>&,
                         i_t end,
                         objective_cost_t&,
                         infeasible_cost_t& inf_cost) const
    {
      inf_cost[dim_t::ONBOARD_CONFLICT] = forward[end * stride()];
    }

    static DI thrust::tuple<view_t, i_t*> create_shared_route(i_t* mem, info_t, i_t end)
    {
      const size_t size       = static_cast<size_t>(end) + 1;
      const size_t state_size = size * state_t::words;
      view_t view{{mem, size}, {mem + size, state_size}, {mem + size + state_size, state_size}};
      return thrust::make_tuple(view, mem + size + 2 * state_size);
    }
  };

  view_t view()
  {
    return {{events_.data(), events_.size()},
            {forward_.data(), forward_.size()},
            {backward_.data(), backward_.size()}};
  }

  HDI static size_t get_shared_size(i_t size, info_t)
  {
    return sizeof(i_t) * static_cast<size_t>(size) * (1 + 2 * state_t::words);
  }

 private:
  rmm::device_uvector<i_t> events_;
  rmm::device_uvector<i_t> forward_;
  rmm::device_uvector<i_t> backward_;
};

}  // namespace cuopt::routing::detail
