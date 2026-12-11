/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <cub/device/device_transform.cuh>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <raft/util/cudart_utils.hpp>

namespace cuopt::mathematical_optimization::pdlp {

template <typename i_t, typename f_t>
struct halpern_weight_from_iteration {
  __device__ __forceinline__ f_t operator()(i_t k) const { return f_t(k + 1) / f_t(k + 2); }
};

namespace detail {

template <typename i_t, typename f_t>
struct finish_graph_halpern_t {
  i_t iterations_per_graph;

  __device__ __forceinline__ thrust::tuple<i_t, f_t> operator()(i_t restart_age, f_t weight) const
  {
    return {restart_age + iterations_per_graph, weight};
  }
};

template <typename i_t, typename f_t>
void prepare_graph_halpern_weights(const i_t* restart_age,
                                   f_t* weights,
                                   i_t iterations_per_graph,
                                   cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(cub::DeviceTransform::Transform(
    thrust::make_counting_iterator<i_t>(0),
    weights,
    iterations_per_graph,
    [restart_age] __device__(i_t step) {
      return halpern_weight_from_iteration<i_t, f_t>{}(*restart_age + step);
    },
    stream.get()));
}

template <typename i_t, typename f_t>
void finish_graph_halpern(i_t* restart_age,
                          f_t* final_weight,
                          const f_t* weights,
                          i_t iterations_per_graph,
                          cuda::stream_ref stream)
{
  // Commit the final ordinary iteration's scalar state after all graph steps finish.
  RAFT_CUDA_TRY(cub::DeviceTransform::Transform(
    cuda::std::make_tuple(restart_age, weights + iterations_per_graph - 1),
    thrust::make_zip_iterator(restart_age, final_weight),
    1,
    finish_graph_halpern_t<i_t, f_t>{iterations_per_graph},
    stream.get()));
}

}  // namespace detail
}  // namespace cuopt::mathematical_optimization::pdlp
