/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include "problem.cuh"

#include <cuda/atomic>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
__global__ void compute_new_offsets(const typename problem_t<i_t, f_t>::view_t orig_problem,
                                    typename problem_t<i_t, f_t>::view_t new_problem,
                                    raft::device_span<i_t> remaining_vars)
{
  i_t var_id                      = remaining_vars[blockIdx.x];
  auto [offset_begin, offset_end] = orig_problem.reverse_range_for_var(var_id);
  for (i_t i = threadIdx.x + offset_begin; i < offset_end; i += blockDim.x) {
    i_t cstr = orig_problem.reverse_constraints[i];
    cuda::atomic_ref<int64_t, cuda::thread_scope_device>(new_problem.offsets[cstr])
      .fetch_add(1, cuda::memory_order_relaxed);
  }
}

template <typename i_t, typename f_t>
__global__ void compute_new_csr(const typename problem_t<i_t, f_t>::view_t orig_problem,
                                typename problem_t<i_t, f_t>::view_t new_problem,
                                raft::device_span<i_t> remaining_vars,
                                raft::device_span<i_t> write_pos)
{
  i_t var_id                      = remaining_vars[blockIdx.x];
  i_t new_var_id                  = blockIdx.x;
  auto [offset_begin, offset_end] = orig_problem.reverse_range_for_var(var_id);
  for (i_t i = threadIdx.x + offset_begin; i < offset_end; i += blockDim.x) {
    i_t cstr                                              = orig_problem.reverse_constraints[i];
    f_t coeff                                             = orig_problem.reverse_coefficients[i];
    i_t write_offset                                      = atomicAdd(write_pos.data() + cstr, 1);
    i_t new_cstr_offset                                   = new_problem.offsets[cstr];
    new_problem.variables[write_offset + new_cstr_offset] = new_var_id;
    new_problem.coefficients[write_offset + new_cstr_offset] = coeff;
  }
}

// Used to compute the offsets and required memory for computing related vars
template <typename i_t, typename f_t>
__global__ void compute_related_vars_unique(const typename problem_t<i_t, f_t>::view_t problem,
                                            i_t slice_begin,
                                            i_t slice_end,
                                            raft::device_span<i_t> output_varmap)
{
  i_t num_slices = slice_end - slice_begin;
  cuopt_assert(output_varmap.size() >= num_slices * problem.n_variables, "invalid size");

  for (i_t v = slice_begin; v < slice_end; v += 1) {
    auto [cstr_range_begin, cstr_range_end] =
      std::make_pair(problem.reverse_offsets[v], problem.reverse_offsets[v + 1]);

    for (auto i = cstr_range_begin + blockIdx.x; i < cstr_range_end; i += gridDim.x) {
      auto cstr_idx = problem.reverse_constraints[i];
      auto [var_range_begin, var_range_end] =
        std::make_pair(problem.offsets[cstr_idx], problem.offsets[cstr_idx + 1]);

      for (auto j = threadIdx.x; j < var_range_end - var_range_begin; j += blockDim.x) {
        auto var_idx = problem.variables[var_range_begin + j];

        i_t varmap_idx    = var_idx;
        i_t varmap_offset = v - slice_begin;

        // atomicOr? is this necessary for constant byte stores?
        output_varmap[varmap_offset * problem.n_variables + varmap_idx] = 1;
      }
    }
  }
}

}  // namespace cuopt::mathematical_optimization::mip
