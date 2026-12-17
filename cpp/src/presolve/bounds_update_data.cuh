/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <mip_heuristics/problem/problem.cuh>
#include <utilities/type_2.hpp>

#include <limits>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
inline __host__ __device__ f_t min_activity_value(f_t finite_sum, i_t infinite_count)
{
  return infinite_count > 0 ? -std::numeric_limits<f_t>::infinity() : finite_sum;
}

template <typename i_t, typename f_t>
inline __host__ __device__ f_t max_activity_value(f_t finite_sum, i_t infinite_count)
{
  return infinite_count > 0 ? std::numeric_limits<f_t>::infinity() : finite_sum;
}

enum var_state_t : int {
  no_candidate       = 0,
  has_candidate      = 1,
  ub_became_finite   = 2,
  lb_became_finite   = 3,
  both_became_finite = 4,
};

template <typename i_t, typename f_t>
struct bounds_update_data_t {
  rmm::device_scalar<i_t> bounds_changed;
  rmm::device_uvector<f_t> min_activity;
  rmm::device_uvector<i_t> min_activity_infinite_count;
  rmm::device_uvector<f_t> max_activity;
  rmm::device_uvector<i_t> max_activity_infinite_count;
  rmm::device_uvector<f_t> lb;
  rmm::device_uvector<f_t> ub;
  rmm::device_uvector<i_t> changed_constraints;
  rmm::device_uvector<i_t> next_changed_constraints;
  rmm::device_uvector<i_t> changed_variables;
  rmm::device_uvector<i_t> var_state;
  f_t candidate_bound_scale;

  struct view_t {
    i_t* bounds_changed;
    raft::device_span<f_t> min_activity;
    raft::device_span<i_t> min_activity_infinite_count;
    raft::device_span<f_t> max_activity;
    raft::device_span<i_t> max_activity_infinite_count;
    raft::device_span<f_t> lb;
    raft::device_span<f_t> ub;
    raft::device_span<i_t> changed_constraints;
    raft::device_span<i_t> next_changed_constraints;
    raft::device_span<i_t> changed_variables;
    raft::device_span<i_t> var_state;  // a var_state_t
    f_t candidate_bound_scale;
  };

  bounds_update_data_t(problem_t<i_t, f_t>& pb);
  void resize(problem_t<i_t, f_t>& problem);
  void init_changed_constraints(const raft::handle_t* handle_ptr);
  void prepare_for_next_iteration(const raft::handle_t* handle_ptr);
  view_t view();
};

}  // namespace cuopt::mathematical_optimization::mip
