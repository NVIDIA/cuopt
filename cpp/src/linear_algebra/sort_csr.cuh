/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/error.hpp>
#include <cuopt/mathematical_optimization/optimization_problem.hpp>

#include <cub/device/device_segmented_sort.cuh>

#include <raft/core/nvtx.hpp>
#include <rmm/device_uvector.hpp>

#include <limits>

namespace cuopt {

namespace mathematical_optimization {

template <typename i_t, typename f_t>
void sort_csr(optimization_problem_t<i_t, f_t>& op_problem)
{
  raft::common::nvtx::range fun_scope("sort_csr");
  const auto nnz = op_problem.get_nnz();
  cuopt_expects(nnz <= std::numeric_limits<int>::max(),
                error_type_t::ValidationError,
                "The CSR sort requires a 32-bit nonzero count");
  auto stream_view = op_problem.get_handle_ptr()->get_stream();
  rmm::device_uvector<std::byte> d_tmp_storage_bytes(0, stream_view);
  size_t tmp_storage_bytes{0};
  auto num_segments = op_problem.get_n_constraints();
  auto num_items    = static_cast<int>(nnz);
  cub::DeviceSegmentedSort::SortPairs(static_cast<void*>(nullptr),
                                      tmp_storage_bytes,
                                      op_problem.get_constraint_matrix_indices().data(),
                                      op_problem.get_constraint_matrix_indices().data(),
                                      op_problem.get_constraint_matrix_values().data(),
                                      op_problem.get_constraint_matrix_values().data(),
                                      num_items,
                                      num_segments,
                                      op_problem.get_constraint_matrix_offsets().data(),
                                      op_problem.get_constraint_matrix_offsets().data() + 1,
                                      stream_view.get());
  d_tmp_storage_bytes.resize(tmp_storage_bytes, stream_view);
  cub::DeviceSegmentedSort::SortPairs(d_tmp_storage_bytes.data(),
                                      tmp_storage_bytes,
                                      op_problem.get_constraint_matrix_indices().data(),
                                      op_problem.get_constraint_matrix_indices().data(),
                                      op_problem.get_constraint_matrix_values().data(),
                                      op_problem.get_constraint_matrix_values().data(),
                                      num_items,
                                      num_segments,
                                      op_problem.get_constraint_matrix_offsets().data(),
                                      op_problem.get_constraint_matrix_offsets().data() + 1,
                                      stream_view.get());
  RAFT_CHECK_CUDA(stream_view.get());
  stream_view.sync();
}

}  // namespace mathematical_optimization
}  // namespace cuopt
