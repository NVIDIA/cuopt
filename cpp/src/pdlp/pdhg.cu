/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#include <pdlp/distributed_pdlp/multi_gpu_engine.hpp>
#include <pdlp/halpern_weights.cuh>
#include <pdlp/pdhg.hpp>
#include <pdlp/pdlp.cuh>
#include <pdlp/pdlp_climber_strategy.hpp>
#include <pdlp/pdlp_constants.hpp>
#include <pdlp/primal_projection.cuh>
#include <pdlp/swap_and_resize_helper.cuh>
#include <pdlp/utilities/pdlp_debug.hpp>
#include <pdlp/utilities/ping_pong_graph.cuh>
#include <pdlp/utils.cuh>

#include <cuda/execution>
#include <cuda/stream>
#include <raft/core/device_span.hpp>

#include <mip_heuristics/mip_constants.hpp>

#include <cuopt/error.hpp>

#include <utilities/device_scalar_init.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/cusparse_macros.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/linalg/binary_op.cuh>
#include <raft/linalg/eltwise.cuh>
#include <raft/linalg/ternary_op.cuh>

#include <cub/device/device_for.cuh>
#include <cub/device/device_transform.cuh>

#include <thrust/iterator/zip_iterator.h>

#include <cusparse_v2.h>

#include <cstdint>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp {

namespace {

struct reflected_projection_policy_t {
  __host__ __device__ constexpr cub::ForPolicy operator()(cuda::compute_capability) const
  {
    return {128, 1};
  }
};

template <typename f_t, typename bounds_t, typename projection_t>
struct reflected_projection_bulk_op_t {
  f_t* current;
  const f_t* initial;
  const f_t* objective_or_primal_product;
  const f_t* dual_product_or_lower_bounds;
  const bounds_t* variable_or_upper_bounds;
  f_t* reflected;
  projection_t projection;

  HDI void operator()(size_t index)
  {
    const auto result = projection(current[index],
                                   initial[index],
                                   objective_or_primal_product[index],
                                   dual_product_or_lower_bounds[index],
                                   variable_or_upper_bounds[index]);
    reflected[index]  = thrust::get<0>(result);
    current[index]    = thrust::get<1>(result);
  }
};

template <typename f_t, typename bounds_t, typename projection_t>
bool try_reflected_projection_bulk(bool mixed_precision_enabled,
                                   bool reduced_matrix_active,
                                   const f_t* initial,
                                   const f_t* objective_or_primal_product,
                                   const f_t* dual_product_or_lower_bounds,
                                   const bounds_t* variable_or_upper_bounds,
                                   size_t count,
                                   projection_t projection,
                                   cuda::stream_ref stream,
                                   f_t* current,
                                   f_t* reflected)
{
  if constexpr (std::is_same_v<f_t, double>) {
    if (mixed_precision_enabled || reduced_matrix_active) { return false; }
    if (count != 0) {
      RAFT_CUDA_TRY(cub::DeviceFor::Bulk(
        count,
        reflected_projection_bulk_op_t<f_t, bounds_t, projection_t>{current,
                                                                    initial,
                                                                    objective_or_primal_product,
                                                                    dual_product_or_lower_bounds,
                                                                    variable_or_upper_bounds,
                                                                    reflected,
                                                                    projection},
        cuda::std::execution::env{stream, cuda::execution::tune(reflected_projection_policy_t{})}));
    }
    return true;
  }
  return false;
}

}  // namespace

template <typename i_t, typename f_t>
pdhg_solver_t<i_t, f_t>::pdhg_solver_t(
  raft::handle_t const* handle_ptr,
  mip::problem_t<i_t, f_t>& op_problem_scaled,
  bool is_legacy_batch_mode,  // Batch mode with streams
  const std::vector<pdlp_climber_strategy_t>& climber_strategies,
  const pdlp::pdlp_hyper_params_t& hyper_params,
  const std::vector<std::tuple<i_t, i_t, f_t, f_t>>& new_bounds,
  int reduced_matrix_nnz_cutoff,
  bool enable_mixed_precision_spmv,
  bool is_distributed)
  : batch_mode_(climber_strategies.size() > 1),
    handle_ptr_(handle_ptr),
    stream_view_(handle_ptr_->get_stream()),
    problem_ptr(&op_problem_scaled),
    primal_size_h_(problem_ptr->n_variables),
    dual_size_h_(problem_ptr->n_constraints),
    current_saddle_point_state_{handle_ptr_,
                                problem_ptr->n_variables,
                                problem_ptr->n_constraints,
                                climber_strategies.size(),
                                hyper_params},
    tmp_primal_{(climber_strategies.size() * problem_ptr->n_variables), stream_view_},
    tmp_dual_{(climber_strategies.size() * problem_ptr->n_constraints), stream_view_},
    potential_next_primal_solution_{(climber_strategies.size() * problem_ptr->n_variables),
                                    stream_view_},
    potential_next_dual_solution_{(climber_strategies.size() * problem_ptr->n_constraints),
                                  stream_view_},
    total_pdhg_iterations_{0},
    dual_slack_{static_cast<size_t>((hyper_params.use_reflected_primal_dual)
                                      ? problem_ptr->n_variables * climber_strategies.size()
                                      : 0),
                stream_view_},
    reflected_primal_{static_cast<size_t>((hyper_params.use_reflected_primal_dual)
                                            ? problem_ptr->n_variables * climber_strategies.size()
                                            : 0),
                      stream_view_},
    reflected_dual_{static_cast<size_t>((hyper_params.use_reflected_primal_dual)
                                          ? problem_ptr->n_constraints * climber_strategies.size()
                                          : 0),
                    stream_view_},
    cusparse_view_{handle_ptr_,
                   op_problem_scaled,
                   current_saddle_point_state_,
                   tmp_primal_,
                   tmp_dual_,
                   potential_next_dual_solution_,
                   reflected_primal_,
                   climber_strategies,
                   hyper_params,
                   enable_mixed_precision_spmv},
    reduced_matrix_{handle_ptr_,
                    op_problem_scaled,
                    reduced_matrix_enabled(hyper_params,
                                           op_problem_scaled.nnz,
                                           reduced_matrix_nnz_cutoff,
                                           is_legacy_batch_mode,
                                           batch_mode_,
                                           enable_mixed_precision_spmv,
                                           !op_problem_scaled.Q_values.empty(),
                                           is_distributed,
                                           !new_bounds.empty())},
    reusable_device_scalar_value_1_{one_v<f_t>, stream_view_},
    reusable_device_scalar_value_0_{zero_v<f_t>, stream_view_},
    reusable_device_scalar_value_neg_1_{neg_one_v<f_t>, stream_view_},
    reusable_device_scalar_1_{stream_view_},
    // In both multi stream and SpMM PDLP CUDA Graphs are causing issue
    // Currently graph capture is not supported for cuSparse SpMM
    // TODO enable once cuSparse SpMM supports graph capture
    graph_all{stream_view_, is_legacy_batch_mode || batch_mode_},
    graph_prim_proj_gradient_dual{stream_view_, is_legacy_batch_mode},
    d_total_pdhg_iterations_{zero_v<i_t>, stream_view_},
    d_halpern_weight_{half_v<f_t>, stream_view_},
    climber_strategies_(climber_strategies),
    hyper_params_(hyper_params),
    new_bounds_climber_id_{new_bounds.size(), stream_view_},
    new_bounds_idx_{new_bounds.size(), stream_view_},
    new_bounds_lower_{new_bounds.size(), stream_view_},
    new_bounds_upper_{new_bounds.size(), stream_view_},
    new_bounds_primal_{new_bounds.size(), stream_view_},
    batch_size_divisor_(climber_strategies_.size())
{
  if (!new_bounds.empty()) {
    std::set<std::pair<i_t, i_t>> seen_bounds;
    std::vector<i_t> climber_id(new_bounds.size());
    std::vector<i_t> idx(new_bounds.size());
    std::vector<f_t> lower(new_bounds.size());
    std::vector<f_t> upper(new_bounds.size());
    for (size_t i = 0; i < new_bounds.size(); ++i) {
      climber_id[i] = std::get<0>(new_bounds[i]);
      idx[i]        = std::get<1>(new_bounds[i]);
      lower[i]      = std::get<2>(new_bounds[i]);
      upper[i]      = std::get<3>(new_bounds[i]);
      cuopt_assert(climber_id[i] >= 0, "new_bounds climber_id must be non-negative");
      cuopt_assert(climber_id[i] < static_cast<i_t>(climber_strategies_.size()),
                   "new_bounds climber_id must be less than batch size");
      cuopt_assert(seen_bounds.insert({climber_id[i], idx[i]}).second,
                   "new_bounds cannot contain duplicate (climber_id, variable_index) entries");
    }
    raft::copy(new_bounds_climber_id_.data(), climber_id.data(), climber_id.size(), stream_view_);
    raft::copy(new_bounds_idx_.data(), idx.data(), idx.size(), stream_view_);
    raft::copy(new_bounds_lower_.data(), lower.data(), lower.size(), stream_view_);
    raft::copy(new_bounds_upper_.data(), upper.data(), upper.size(), stream_view_);
  }
  thrust::fill(handle_ptr->get_thrust_policy(), tmp_primal_.data(), tmp_primal_.end(), f_t(0));
  thrust::fill(handle_ptr->get_thrust_policy(), tmp_dual_.data(), tmp_dual_.end(), f_t(0));
  thrust::fill(handle_ptr->get_thrust_policy(),
               potential_next_primal_solution_.data(),
               potential_next_primal_solution_.end(),
               f_t(0));
  thrust::fill(handle_ptr->get_thrust_policy(),
               potential_next_dual_solution_.data(),
               potential_next_dual_solution_.end(),
               f_t(0));
  thrust::fill(
    handle_ptr->get_thrust_policy(), reflected_primal_.data(), reflected_primal_.end(), f_t(0));
  thrust::fill(
    handle_ptr->get_thrust_policy(), reflected_dual_.data(), reflected_dual_.end(), f_t(0));
  thrust::fill(handle_ptr->get_thrust_policy(), dual_slack_.data(), dual_slack_.end(), f_t(0));
}

template <typename i_t, typename f_t>
struct new_bound_entry_t {
  i_t var_idx;
  f_t lower;
  f_t upper;
};

template <typename i_t, typename f_t>
using new_bounds_groups_t = std::vector<std::vector<new_bound_entry_t<i_t, f_t>>>;

// new_bounds is stored as flat device arrays, but a climber can own any number of variable-bound
// overrides. During context swaps we need to swap whole climber payloads, and we cannot know from
// the flat device layout how many entries belong to each climber without first regrouping them.
// Bring the flat arrays to the host, put each entry into the group it belongs to, and return the
// groups. Then the group will be swapped before being copied back to the device.
template <typename i_t, typename f_t>
new_bounds_groups_t<i_t, f_t> copy_new_bounds_to_groups(
  const rmm::device_uvector<i_t>& new_bounds_climber_id,
  const rmm::device_uvector<i_t>& new_bounds_idx,
  const rmm::device_uvector<f_t>& new_bounds_lower,
  const rmm::device_uvector<f_t>& new_bounds_upper,
  i_t batch_size,
  cuda::stream_ref stream_view)
{
  cuopt_assert(new_bounds_climber_id.size() == new_bounds_idx.size(),
               "New bounds climber id and index sizes must match");
  cuopt_assert(new_bounds_lower.size() == new_bounds_idx.size(),
               "New bounds lower and index sizes must match");
  cuopt_assert(new_bounds_upper.size() == new_bounds_idx.size(),
               "New bounds upper and index sizes must match");

  const auto n_entries = new_bounds_idx.size();
  std::vector<i_t> h_climber_id(n_entries);
  std::vector<i_t> h_idx(n_entries);
  std::vector<f_t> h_lower(n_entries);
  std::vector<f_t> h_upper(n_entries);
  if (n_entries > 0) {
    raft::copy(h_climber_id.data(), new_bounds_climber_id.data(), n_entries, stream_view);
    raft::copy(h_idx.data(), new_bounds_idx.data(), n_entries, stream_view);
    raft::copy(h_lower.data(), new_bounds_lower.data(), n_entries, stream_view);
    raft::copy(h_upper.data(), new_bounds_upper.data(), n_entries, stream_view);
    stream_view.sync();
  }

  new_bounds_groups_t<i_t, f_t> groups(batch_size);
  for (size_t i = 0; i < n_entries; ++i) {
    cuopt_assert(h_climber_id[i] >= 0 && h_climber_id[i] < batch_size,
                 "new_bounds climber_id is out of active batch range");
    groups[h_climber_id[i]].push_back({h_idx[i], h_lower[i], h_upper[i]});
  }
  return groups;
}

template <typename i_t, typename f_t>
void copy_groups_to_new_bounds(const new_bounds_groups_t<i_t, f_t>& groups,
                               i_t group_count,
                               rmm::device_uvector<i_t>& new_bounds_climber_id,
                               rmm::device_uvector<i_t>& new_bounds_idx,
                               rmm::device_uvector<f_t>& new_bounds_lower,
                               rmm::device_uvector<f_t>& new_bounds_upper,
                               cuda::stream_ref stream_view)
{
  size_t n_entries = 0;
  for (i_t c = 0; c < group_count; ++c) {
    n_entries += groups[c].size();
  }

  cuopt_assert(n_entries == new_bounds_climber_id.size(),
               "New bounds climber id size must match number of entries");
  cuopt_assert(n_entries == new_bounds_idx.size(),
               "New bounds index size must match number of entries");
  cuopt_assert(n_entries == new_bounds_lower.size(),
               "New bounds lower size must match number of entries");
  cuopt_assert(n_entries == new_bounds_upper.size(),
               "New bounds upper size must match number of entries");

  std::vector<i_t> h_climber_id(n_entries);
  std::vector<i_t> h_idx(n_entries);
  std::vector<f_t> h_lower(n_entries);
  std::vector<f_t> h_upper(n_entries);

  size_t out_idx = 0;
  for (i_t c = 0; c < group_count; ++c) {
    for (const auto& entry : groups[c]) {
      h_climber_id[out_idx] = c;
      h_idx[out_idx]        = entry.var_idx;
      h_lower[out_idx]      = entry.lower;
      h_upper[out_idx]      = entry.upper;
      ++out_idx;
    }
  }

  if (n_entries > 0) {
    raft::copy(new_bounds_climber_id.data(), h_climber_id.data(), n_entries, stream_view);
    raft::copy(new_bounds_idx.data(), h_idx.data(), n_entries, stream_view);
    raft::copy(new_bounds_lower.data(), h_lower.data(), n_entries, stream_view);
    raft::copy(new_bounds_upper.data(), h_upper.data(), n_entries, stream_view);
  }
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::swap_context(
  const thrust::universal_host_pinned_vector<swap_pair_t<i_t>>& swap_pairs)
{
  if (swap_pairs.empty()) { return; }

  const auto batch_size = static_cast<i_t>(tmp_primal_.size() / primal_size_h_);
  cuopt_assert(batch_size > 0, "Batch size must be greater than 0");
  for (const auto& pair : swap_pairs) {
    cuopt_assert(pair.left < pair.right, "Left swap index must be less than right swap index");
    cuopt_assert(pair.right < batch_size, "Right swap index is out of bounds");
  }

  matrix_swap(tmp_primal_, primal_size_h_, swap_pairs);
  matrix_swap(tmp_dual_, dual_size_h_, swap_pairs);
  matrix_swap(potential_next_primal_solution_, primal_size_h_, swap_pairs);
  matrix_swap(potential_next_dual_solution_, dual_size_h_, swap_pairs);
  matrix_swap(reflected_primal_, primal_size_h_, swap_pairs);
  matrix_swap(reflected_dual_, dual_size_h_, swap_pairs);
  matrix_swap(dual_slack_, primal_size_h_, swap_pairs);
  current_saddle_point_state_.swap_context(swap_pairs);
  // Swap per-climber scaled problem fields (objectives, constraint bounds) — all in COL-major
  // during the convergence block when swap_context is invoked.
  if (problem_ptr->objective_coefficients.size() > static_cast<size_t>(primal_size_h_)) {
    matrix_swap(problem_ptr->objective_coefficients, primal_size_h_, swap_pairs);
  }
  if (problem_ptr->constraint_lower_bounds.size() > static_cast<size_t>(dual_size_h_)) {
    matrix_swap(problem_ptr->constraint_lower_bounds, dual_size_h_, swap_pairs);
    matrix_swap(problem_ptr->constraint_upper_bounds, dual_size_h_, swap_pairs);
  }

  PDLP_DEBUG_LOG("Swap context for pairs", swap_pairs.size());
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::resize_and_swap_new_bounds_context(
  const thrust::universal_host_pinned_vector<swap_pair_t<i_t>>& swap_pairs, i_t new_size)
{
  if (new_bounds_climber_id_.size() == 0) { return; }

  const auto batch_size = static_cast<i_t>(tmp_primal_.size() / primal_size_h_);
  cuopt_assert(batch_size > 0, "Batch size must be greater than 0");
  cuopt_assert(new_size > 0, "New size must be greater than 0");
  cuopt_assert(new_size < batch_size, "New size must be less than batch size");

  auto groups = copy_new_bounds_to_groups(new_bounds_climber_id_,
                                          new_bounds_idx_,
                                          new_bounds_lower_,
                                          new_bounds_upper_,
                                          batch_size,
                                          stream_view_);
  for (const auto& pair : swap_pairs) {
    std::swap(groups[pair.left], groups[pair.right]);
  }

  // We have just swapped the groups in the correct order and we know the new size
  // We can thus porperly compute on the first new_size climbers what we be the final number of
  // entries
  size_t n_entries = 0;
  for (i_t c = 0; c < new_size; ++c) {
    n_entries += groups[c].size();
  }

  new_bounds_climber_id_.resize(n_entries, stream_view_);
  new_bounds_idx_.resize(n_entries, stream_view_);
  new_bounds_lower_.resize(n_entries, stream_view_);
  new_bounds_upper_.resize(n_entries, stream_view_);
  new_bounds_primal_.resize(n_entries, stream_view_);

  copy_groups_to_new_bounds(groups,
                            new_size,
                            new_bounds_climber_id_,
                            new_bounds_idx_,
                            new_bounds_lower_,
                            new_bounds_upper_,
                            stream_view_);
  PDLP_DEBUG_LOG("new_bounds_climber_id_", new_bounds_climber_id_);
  PDLP_DEBUG_LOG("new_bounds_idx_", new_bounds_idx_);
  PDLP_DEBUG_LOG("new_bounds_lower_", new_bounds_lower_);
  PDLP_DEBUG_LOG("new_bounds_upper_", new_bounds_upper_);
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::resize_context(i_t new_size)
{
  [[maybe_unused]] const auto batch_size = static_cast<i_t>(tmp_primal_.size() / primal_size_h_);
  cuopt_assert(batch_size > 0, "Batch size must be greater than 0");
  cuopt_assert(new_size > 0, "New size must be greater than 0");
  cuopt_assert(new_size < batch_size, "New size must be less than batch size");

  tmp_primal_.resize(new_size * primal_size_h_, stream_view_);
  tmp_dual_.resize(new_size * dual_size_h_, stream_view_);
  potential_next_primal_solution_.resize(new_size * primal_size_h_, stream_view_);
  potential_next_dual_solution_.resize(new_size * dual_size_h_, stream_view_);
  reflected_primal_.resize(new_size * primal_size_h_, stream_view_);
  reflected_dual_.resize(new_size * dual_size_h_, stream_view_);
  dual_slack_.resize(new_size * primal_size_h_, stream_view_);
  current_saddle_point_state_.resize_context(new_size);
  if (problem_ptr->objective_coefficients.size() > static_cast<size_t>(primal_size_h_)) {
    problem_ptr->objective_coefficients.resize(new_size * primal_size_h_, stream_view_);
  }
  if (problem_ptr->constraint_lower_bounds.size() > static_cast<size_t>(dual_size_h_)) {
    problem_ptr->constraint_lower_bounds.resize(new_size * dual_size_h_, stream_view_);
    problem_ptr->constraint_upper_bounds.resize(new_size * dual_size_h_, stream_view_);
  }
  batch_size_divisor_ = cuda::fast_mod_div<size_t>(new_size);
}

template <typename i_t, typename f_t>
ping_pong_graph_t<i_t>& pdhg_solver_t<i_t, f_t>::get_graph_all()
{
  return graph_all;
}

template <typename i_t, typename f_t>
rmm::device_scalar<i_t>& pdhg_solver_t<i_t, f_t>::get_d_total_pdhg_iterations()
{
  return d_total_pdhg_iterations_;
}

template <typename i_t, typename f_t>
i_t pdhg_solver_t<i_t, f_t>::get_primal_size() const
{
  return primal_size_h_;
}

template <typename i_t, typename f_t>
i_t pdhg_solver_t<i_t, f_t>::get_dual_size() const
{
  return dual_size_h_;
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::compute_next_dual_solution(rmm::device_uvector<f_t>& dual_step_size)
{
  raft::common::nvtx::range fun_scope("compute_next_dual_solution");
  // proj(y+sigma(b-K(2x'-x)))
  // rewritten as proj(y+sigma(b-K(x'+delta_x)))
  // with the introduction of constraint lower and upper bounds the b
  // term no longer exists, but instead becomes
  // max(min(0, sigma*constraint_upper+primal_product),sigma*constraint_lower+primal_product)
  // where primal_product = y-sigma(K(x'+delta_x))

  // x+delta_x
  // Done in previous function

  // K(x'+delta_x)
  if constexpr (std::is_same_v<f_t, double>) {
    if (cusparse_view_.mixed_precision_enabled_) {
      mixed_precision_spmv(handle_ptr_->get_cusparse_handle(),
                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                           reusable_device_scalar_value_1_.data(),
                           cusparse_view_.A_mixed_.get(),
                           cusparse_view_.tmp_primal.get(),
                           reusable_device_scalar_value_0_.data(),
                           cusparse_view_.dual_gradient.get(),
                           CUSPARSE_SPMV_CSR_ALG2,
                           cusparse_view_.buffer_non_transpose_mixed_.data(),
                           stream_view_.get());
    }
  }
  if (!cusparse_view_.mixed_precision_enabled_) {
    RAFT_CUSPARSE_TRY(
      raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                         CUSPARSE_OPERATION_NON_TRANSPOSE,
                                         reusable_device_scalar_value_1_.data(),
                                         cusparse_view_.A.get(),
                                         cusparse_view_.tmp_primal.get(),
                                         reusable_device_scalar_value_0_.data(),
                                         cusparse_view_.dual_gradient.get(),
                                         CUSPARSE_SPMV_CSR_ALG2,
                                         (f_t*)cusparse_view_.buffer_non_transpose.data(),
                                         stream_view_.get()));
  }

  // y - (sigma*dual_gradient)
  // max(min(0, sigma*constraint_upper+primal_product), sigma*constraint_lower+primal_product)
  // Each element of y - (sigma*dual_gradient) of the min is the critical point
  // of the respective 1D minimization problem if it's negative.
  // Likewise the argument to the max is the critical point if
  // positive.

  // All is fused in a single call to limit number of read / write in memory
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(current_saddle_point_state_.get_dual_solution().data(),
                          current_saddle_point_state_.get_dual_gradient().data(),
                          problem_ptr->constraint_lower_bounds.data(),
                          problem_ptr->constraint_upper_bounds.data()),
    thrust::make_zip_iterator(potential_next_dual_solution_.data(),
                              current_saddle_point_state_.get_delta_dual().data()),
    dual_size_h_,
    dual_projection<f_t>(dual_step_size.data()),
    stream_view_.get());
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::spmvop_At_y()
{
#if CUOPT_CUSPARSE_VER_12_8_UP
  if (is_cusparse_runtime_spmvop_supported()) {
    cusparse_spmvop_run(handle_ptr_->get_cusparse_handle(),
                        cusparse_view_.spmv_op_plan_A_t_.get(),
                        reusable_device_scalar_value_1_.data(),
                        reusable_device_scalar_value_0_.data(),
                        cusparse_view_.dual_solution.get(),
                        cusparse_view_.current_AtY.get(),
                        cusparse_view_.current_AtY.get(),
                        stream_view_.get());
    return;
  }
#endif
  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                                       CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                       reusable_device_scalar_value_1_.data(),
                                                       cusparse_view_.A_T.get(),
                                                       cusparse_view_.dual_solution.get(),
                                                       reusable_device_scalar_value_0_.data(),
                                                       cusparse_view_.current_AtY.get(),
                                                       CUSPARSE_SPMV_CSR_ALG2,
                                                       (f_t*)cusparse_view_.buffer_transpose.data(),
                                                       stream_view_.get()));
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::spmvop_A_x()
{
#if CUOPT_CUSPARSE_VER_12_8_UP
  if (is_cusparse_runtime_spmvop_supported()) {
    cusparse_spmvop_run(handle_ptr_->get_cusparse_handle(),
                        cusparse_view_.spmv_op_plan_A_.get(),
                        reusable_device_scalar_value_1_.data(),
                        reusable_device_scalar_value_0_.data(),
                        cusparse_view_.reflected_primal_solution.get(),
                        cusparse_view_.dual_gradient.get(),
                        cusparse_view_.dual_gradient.get(),
                        stream_view_.get());
    return;
  }
#endif
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                       CUSPARSE_OPERATION_NON_TRANSPOSE,
                                       reusable_device_scalar_value_1_.data(),
                                       cusparse_view_.A.get(),
                                       cusparse_view_.reflected_primal_solution.get(),
                                       reusable_device_scalar_value_0_.data(),
                                       cusparse_view_.dual_gradient.get(),
                                       CUSPARSE_SPMV_CSR_ALG2,
                                       (f_t*)cusparse_view_.buffer_non_transpose.data(),
                                       stream_view_.get()));
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::compute_At_y()
{
  // A_t @ y

  // Multi-GPU dispatch: when the master pdhg has an engine, drive halo
  // exchange + per-shard SpMV via the engine.
  if (is_distributed_master()) {
    mgpu_engine_->distributed_compute_At_y();
    return;
  }

  if (reduced_matrix_.active()) {
    reduced_matrix_.compute_At_y(current_saddle_point_state_.get_dual_solution());
    return;
  }

  if (!batch_mode_) {
    if constexpr (std::is_same_v<f_t, double>) {
      if (cusparse_view_.mixed_precision_enabled_) {
        mixed_precision_spmv(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             reusable_device_scalar_value_1_.data(),
                             cusparse_view_.A_T_mixed_.get(),
                             cusparse_view_.dual_solution.get(),
                             reusable_device_scalar_value_0_.data(),
                             cusparse_view_.current_AtY.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             cusparse_view_.buffer_transpose_mixed_.data(),
                             stream_view_.get());
      } else {
        spmvop_At_y();
      }
    } else {
      RAFT_CUSPARSE_TRY(
        raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           reusable_device_scalar_value_1_.data(),
                                           cusparse_view_.A_T.get(),
                                           cusparse_view_.dual_solution.get(),
                                           reusable_device_scalar_value_0_.data(),
                                           cusparse_view_.current_AtY.get(),
                                           CUSPARSE_SPMV_CSR_ALG2,
                                           (f_t*)cusparse_view_.buffer_transpose.data(),
                                           stream_view_.get()));
    }
  } else {
    RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmm(
      handle_ptr_->get_cusparse_handle(),
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      reusable_device_scalar_value_1_.data(),
      cusparse_view_.A_T.get(),
      cusparse_view_.batch_dual_solutions.get(),
      reusable_device_scalar_value_0_.data(),
      cusparse_view_.batch_current_AtYs.get(),
      (deterministic_batch_pdlp) ? CUSPARSE_SPMM_CSR_ALG3 : CUSPARSE_SPMM_CSR_ALG2,
      (f_t*)cusparse_view_.buffer_transpose_batch_row_row_.data(),
      stream_view_.get()));
  }
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::compute_A_x()
{
  // A @ x

  // Multi-GPU dispatch: see compute_At_y. The engine halo-updates the
  // reflected_primal vector (the buffer this SpMV reads) and then drives
  // per-shard local cusparse SpMV.
  if (is_distributed_master()) {
    mgpu_engine_->distributed_compute_A_x();
    return;
  }

  if (reduced_matrix_.active()) {
    reduced_matrix_.compute_A_x(current_saddle_point_state_.get_dual_gradient(), d_halpern_weight_);
    return;
  }

  if (!batch_mode_) {
    if constexpr (std::is_same_v<f_t, double>) {
      if (cusparse_view_.mixed_precision_enabled_) {
        mixed_precision_spmv(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             reusable_device_scalar_value_1_.data(),
                             cusparse_view_.A_mixed_.get(),
                             cusparse_view_.reflected_primal_solution.get(),
                             reusable_device_scalar_value_0_.data(),
                             cusparse_view_.dual_gradient.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             cusparse_view_.buffer_non_transpose_mixed_.data(),
                             stream_view_.get());
      } else {
        spmvop_A_x();
      }
    } else {
      RAFT_CUSPARSE_TRY(
        raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           reusable_device_scalar_value_1_.data(),
                                           cusparse_view_.A.get(),
                                           cusparse_view_.reflected_primal_solution.get(),
                                           reusable_device_scalar_value_0_.data(),
                                           cusparse_view_.dual_gradient.get(),
                                           CUSPARSE_SPMV_CSR_ALG2,
                                           (f_t*)cusparse_view_.buffer_non_transpose.data(),
                                           stream_view_.get()));
    }
  } else {
    RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmm(
      handle_ptr_->get_cusparse_handle(),
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      reusable_device_scalar_value_1_.data(),
      cusparse_view_.A.get(),
      cusparse_view_.batch_reflected_primal_solutions.get(),
      reusable_device_scalar_value_0_.data(),
      cusparse_view_.batch_dual_gradients.get(),
      (deterministic_batch_pdlp) ? CUSPARSE_SPMM_CSR_ALG3 : CUSPARSE_SPMM_CSR_ALG2,
      (f_t*)cusparse_view_.buffer_non_transpose_batch_row_row_.data(),
      stream_view_.get()));
  }
}

// out_desc = A^T @ in_desc, on this shard's local matrix. Both descriptors are
// caller-owned and can point at arbitrary scratch buffers. Used by
// multi_gpu_engine_t::distributed_spmv_At.
template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::spmv_At_into(cusparseDnVecDescr_t in_desc,
                                           cusparseDnVecDescr_t out_desc)
{
  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                                       CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                       reusable_device_scalar_value_1_.data(),
                                                       cusparse_view_.A_T.get(),
                                                       in_desc,
                                                       reusable_device_scalar_value_0_.data(),
                                                       out_desc,
                                                       CUSPARSE_SPMV_CSR_ALG2,
                                                       (f_t*)cusparse_view_.buffer_transpose.data(),
                                                       stream_view_.get()));
}

// out_desc = A @ in_desc, the counterpart of spmv_At_into on this shard's local A.
template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::spmv_A_into(cusparseDnVecDescr_t in_desc,
                                          cusparseDnVecDescr_t out_desc)
{
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv(handle_ptr_->get_cusparse_handle(),
                                       CUSPARSE_OPERATION_NON_TRANSPOSE,
                                       reusable_device_scalar_value_1_.data(),
                                       cusparse_view_.A.get(),
                                       in_desc,
                                       reusable_device_scalar_value_0_.data(),
                                       out_desc,
                                       CUSPARSE_SPMV_CSR_ALG2,
                                       (f_t*)cusparse_view_.buffer_non_transpose.data(),
                                       stream_view_.get()));
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::compute_primal_projection_with_gradient(
  rmm::device_uvector<f_t>& primal_step_size)
{
  // Applying *c -* A_t @ y
  // x-(tau*primal_gradient)
  // project by max(min(x[i], upperbound[i]),lowerbound[i])
  // compute delta_primal x'-x

  using f_t2 = typename type_2<f_t>::type;
  // All is fused in a single call to limit number of read / write in memory
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(current_saddle_point_state_.get_primal_solution().data(),
                          problem_ptr->objective_coefficients.data(),
                          current_saddle_point_state_.get_current_AtY().data(),
                          problem_ptr->variable_bounds.data()),
    thrust::make_zip_iterator(potential_next_primal_solution_.data(),
                              current_saddle_point_state_.get_delta_primal().data(),
                              tmp_primal_.data()),
    primal_size_h_,
    primal_projection<f_t, f_t2>(primal_step_size.data()),
    stream_view_.get());
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::compute_next_primal_dual_solution(
  rmm::device_uvector<f_t>& primal_step_size,
  i_t iterations_since_last_restart,
  bool last_restart_was_average,
  rmm::device_uvector<f_t>& dual_step_size,
  i_t total_pdlp_iterations)
{
  raft::common::nvtx::range fun_scope("compute_next_primal_solution");
  PDLP_DEBUG_LOG("  compute_next_primal_solution:");

  // proj(x-(tau(c-K^Ty)))
  // K = A, tau = primal_step_size, x = primal_solution, y = dual_solution

  // QP if quadratic program: proj(x-(tau(Q*x + c-K^Ty)))

  // Computation should only take place during very first iteration or after each resart to
  // average (after a restart to average, previous A_t @ y is not valid anymore since it was on
  // current)
  // Indeed, adaptative_step_size has already computed what was next (now current) A_t @ y,
  // so we don't need to recompute it here
  if (total_pdhg_iterations_ == 0 ||
      (iterations_since_last_restart == 0 && last_restart_was_average)) {
    PDLP_DEBUG_LOG(
      "    Very first or first iteration since last restart and was average, "
      "recomputing A_t * Y");

    // Primal and dual steps are captured in a cuda graph since called very often
    graph_all.run(total_pdlp_iterations, [&]() {
      // First compute only A_t @ y, needed later in adaptative step size
      compute_At_y();
      // Compute fused primal gradient with projection
      compute_primal_projection_with_gradient(primal_step_size);
      // Compute next dual solution
      compute_next_dual_solution(dual_step_size);
    });
  } else {
    PDLP_DEBUG_LOG("    Not computing A_t * Y");
    // A_t * y was already computed in previous iteration
    graph_prim_proj_gradient_dual.run(total_pdlp_iterations, [&]() {
      compute_primal_projection_with_gradient(primal_step_size);
      compute_next_dual_solution(dual_step_size);
    });
  }
}

template <typename f_t>
struct primal_reflected_major_projection {
  using f_t2 = typename type_2<f_t>::type;
  primal_reflected_major_projection(const f_t* scalar,
                                    const f_t* halpern_weight,
                                    f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t, f_t, f_t> operator()(
    f_t current_primal, f_t initial_primal, f_t objective, f_t Aty, f_t2 bounds)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const f_t next         = current_primal - *scalar_ * (objective - Aty);
    const f_t next_clamped = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
    const f_t reflected    = f_t(2.0) * next_clamped - current_primal;
    return {
      next_clamped,
      (next_clamped - next) / *scalar_,
      reflected,
      halpern_blend(
        reflected, current_primal, initial_primal, *halpern_weight_, reflection_coefficient_)};
  }
  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::primal_reflected_major_projection_transform(
  rmm::device_uvector<f_t>& primal_step_size, rmm::device_uvector<f_t>& initial_primal)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(current_saddle_point_state_.get_primal_solution().data(),
                          initial_primal.data(),
                          problem_ptr->objective_coefficients.data(),
                          current_saddle_point_state_.get_current_AtY().data(),
                          problem_ptr->variable_bounds.data()),
    thrust::make_zip_iterator(potential_next_primal_solution_.data(),
                              dual_slack_.data(),
                              reflected_primal_.data(),
                              current_saddle_point_state_.get_primal_solution().data()),
    primal_size_h_,
    primal_reflected_major_projection<f_t>(
      primal_step_size.data(), d_halpern_weight_.data(), hyper_params_.reflection_coefficient),
    stream_view_.get());
}

template <typename f_t>
struct primal_reflected_major_projection_batch {
  using f_t2 = typename type_2<f_t>::type;
  HDI thrust::tuple<f_t, f_t, f_t> operator()(
    f_t current_primal, f_t objective, f_t Aty, f_t2 bounds, f_t primal_step_size)
  {
    cuopt_assert(primal_step_size != f_t(0.0), "Scalar can't be 0");
    const f_t next         = current_primal - primal_step_size * (objective - Aty);
    const f_t next_clamped = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
    return {next_clamped,
            (next_clamped - next) / primal_step_size,
            f_t(2.0) * next_clamped - current_primal};
  }
};

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::primal_reflected_projection_transform(
  rmm::device_uvector<f_t>& primal_step_size, rmm::device_uvector<f_t>& initial_primal)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(current_saddle_point_state_.get_primal_solution().data(),
                          initial_primal.data(),
                          problem_ptr->objective_coefficients.data(),
                          current_saddle_point_state_.get_current_AtY().data(),
                          problem_ptr->variable_bounds.data()),
    thrust::make_zip_iterator(reflected_primal_.data(),
                              current_saddle_point_state_.get_primal_solution().data()),
    primal_size_h_,
    primal_reflected_projection<f_t>(
      primal_step_size.data(), d_halpern_weight_.data(), hyper_params_.reflection_coefficient),
    stream_view_.get());
}

template <typename f_t>
struct primal_reflected_projection_batch {
  using f_t2 = typename type_2<f_t>::type;
  HDI f_t operator()(f_t current_primal, f_t objective, f_t Aty, f_t2 bounds, f_t primal_step_size)
  {
    const f_t next         = current_primal - primal_step_size * (objective - Aty);
    const f_t next_clamped = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
    return f_t(2.0) * next_clamped - current_primal;
  }
};

template <typename f_t>
struct dual_reflected_major_projection {
  dual_reflected_major_projection(const f_t* scalar,
                                  const f_t* halpern_weight,
                                  f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t, f_t> operator()(
    f_t current_dual, f_t initial_dual, f_t Ax, f_t lower_bound, f_t upper_bounds)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const f_t tmp       = current_dual / *scalar_ - Ax;
    const f_t tmp_proj  = raft::max<f_t>(-upper_bounds, raft::min<f_t>(tmp, -lower_bound));
    const f_t next_dual = (tmp - tmp_proj) * *scalar_;
    const f_t reflected = f_t(2.0) * next_dual - current_dual;
    return {next_dual,
            reflected,
            halpern_blend(
              reflected, current_dual, initial_dual, *halpern_weight_, reflection_coefficient_)};
  }

  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::dual_reflected_major_projection_transform(
  rmm::device_uvector<f_t>& dual_step_size, rmm::device_uvector<f_t>& initial_dual)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(current_saddle_point_state_.get_dual_solution().data(),
                          initial_dual.data(),
                          current_saddle_point_state_.get_dual_gradient().data(),
                          problem_ptr->constraint_lower_bounds.data(),
                          problem_ptr->constraint_upper_bounds.data()),
    thrust::make_zip_iterator(potential_next_dual_solution_.data(),
                              reflected_dual_.data(),
                              current_saddle_point_state_.get_dual_solution().data()),
    dual_size_h_,
    dual_reflected_major_projection<f_t>(
      dual_step_size.data(), d_halpern_weight_.data(), hyper_params_.reflection_coefficient),
    stream_view_.get());
}

template <typename f_t>
struct dual_reflected_major_projection_batch {
  HDI thrust::tuple<f_t, f_t> operator()(
    f_t current_dual, f_t Ax, f_t lower_bound, f_t upper_bounds, f_t dual_step_size)
  {
    cuopt_assert(dual_step_size != f_t(0.0), "Scalar can't be 0");
    const f_t tmp       = current_dual / dual_step_size - Ax;
    const f_t tmp_proj  = raft::max<f_t>(-upper_bounds, raft::min<f_t>(tmp, -lower_bound));
    const f_t next_dual = (tmp - tmp_proj) * dual_step_size;
    return {next_dual, f_t(2.0) * next_dual - current_dual};
  }
};

template <typename f_t>
struct dual_reflected_projection {
  dual_reflected_projection(const f_t* scalar,
                            const f_t* halpern_weight,
                            f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t> operator()(
    f_t current_dual, f_t initial_dual, f_t Ax, f_t lower_bound, f_t upper_bounds)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const f_t tmp       = current_dual / *scalar_ - Ax;
    const f_t tmp_proj  = raft::max<f_t>(-upper_bounds, raft::min<f_t>(tmp, -lower_bound));
    const f_t next_dual = (tmp - tmp_proj) * *scalar_;
    const f_t reflected = f_t(2.0) * next_dual - current_dual;
    return {reflected,
            halpern_blend(
              reflected, current_dual, initial_dual, *halpern_weight_, reflection_coefficient_)};
  }

  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::dual_reflected_projection_transform(
  rmm::device_uvector<f_t>& dual_step_size, rmm::device_uvector<f_t>& initial_dual)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(current_saddle_point_state_.get_dual_solution().data(),
                          initial_dual.data(),
                          current_saddle_point_state_.get_dual_gradient().data(),
                          problem_ptr->constraint_lower_bounds.data(),
                          problem_ptr->constraint_upper_bounds.data()),
    thrust::make_zip_iterator(reflected_dual_.data(),
                              current_saddle_point_state_.get_dual_solution().data()),
    dual_size_h_,
    dual_reflected_projection<f_t>(
      dual_step_size.data(), d_halpern_weight_.data(), hyper_params_.reflection_coefficient),
    stream_view_.get());
}

template <typename f_t>
struct dual_reflected_projection_batch {
  HDI f_t
  operator()(f_t current_dual, f_t Ax, f_t lower_bound, f_t upper_bounds, f_t dual_step_size)
  {
    cuopt_assert(dual_step_size != f_t(0.0), "Scalar can't be 0");
    const f_t tmp       = current_dual / dual_step_size - Ax;
    const f_t tmp_proj  = raft::max<f_t>(-upper_bounds, raft::min<f_t>(tmp, -lower_bound));
    const f_t next_dual = (tmp - tmp_proj) * dual_step_size;
    return f_t(2.0) * next_dual - current_dual;
  }
};

template <typename f_t>
struct primal_reflected_major_projection_bulk_op {
  using f_t2 = typename type_2<f_t>::type;
  f_t* primal_solution;
  const f_t* initial_primal;
  const f_t* objective_coefficients;  // ROW-major when per_climber, else single-problem
  const f_t* current_AtY;
  const f_t2* variable_bounds;
  const f_t* primal_step_size;
  const f_t* bound_rescaling;
  const f_t* halpern_weight;
  f_t reflection_coefficient;
  f_t* potential_next_primal;
  f_t* dual_slack;
  f_t* reflected_primal;
  cuda::fast_mod_div<size_t> batch_size;
  bool per_climber_objectives;

  HDI void operator()(size_t idx)
  {
    const int batch_idx = idx % batch_size;
    const int var_idx   = idx / batch_size;

    const f_t step_size  = primal_step_size[batch_idx];
    const f_t primal_val = primal_solution[idx];
    const f_t obj_coef =
      per_climber_objectives ? objective_coefficients[idx] : objective_coefficients[var_idx];
    const f_t aty_val = current_AtY[idx];

    cuopt_assert(!isnan(step_size), "primal_step_size is NaN in primal_reflected_major_projection");
    cuopt_assert(!isinf(step_size), "primal_step_size is Inf in primal_reflected_major_projection");
    cuopt_assert(step_size > f_t(0.0), "primal_step_size must be > 0");
    cuopt_assert(!isnan(primal_val), "primal_solution is NaN in primal_reflected_major_projection");
    cuopt_assert(!isnan(aty_val), "current_AtY is NaN in primal_reflected_major_projection");

    const f_t next = primal_val - step_size * (obj_coef - aty_val);

    // Variables bounds are common accross all climbers but their scaling factor changes.
    // Instead of creating a matrix of variable bounds, we scale the bounds here.
    const f_t bound_scale  = bound_rescaling[batch_idx];
    const f_t2 bounds      = variable_bounds[var_idx];
    const f_t next_clamped = cuda::std::max(cuda::std::min(next, get_upper(bounds) * bound_scale),
                                            get_lower(bounds) * bound_scale);
    const f_t reflected    = f_t(2.0) * next_clamped - primal_val;

    potential_next_primal[idx] = next_clamped;
    dual_slack[idx]            = (next_clamped - next) / step_size;
    reflected_primal[idx]      = reflected;
    primal_solution[idx]       = halpern_blend(
      reflected, primal_val, initial_primal[idx], *halpern_weight, reflection_coefficient);

    cuopt_assert(!isnan(reflected_primal[idx]),
                 "reflected_primal is NaN after primal_reflected_major_projection");
  }
};

template <typename f_t>
struct dual_reflected_major_projection_bulk_op {
  f_t* dual_solution;
  const f_t* initial_dual;
  const f_t* dual_gradient;
  const f_t* constraint_lower_bounds;  // ROW-major when per_climber, else single-problem
  const f_t* constraint_upper_bounds;
  const f_t* dual_step_size;
  const f_t* halpern_weight;
  f_t reflection_coefficient;
  f_t* potential_next_dual;
  f_t* reflected_dual;
  cuda::fast_mod_div<size_t> batch_size;
  bool per_climber_constraints;

  HDI void operator()(size_t idx)
  {
    const int batch_idx      = idx % batch_size;
    const int constraint_idx = idx / batch_size;

    const f_t step_size    = dual_step_size[batch_idx];
    const f_t current_dual = dual_solution[idx];
    const f_t Ax           = dual_gradient[idx];

    cuopt_assert(!isnan(step_size), "dual_step_size is NaN in dual_reflected_major_projection");
    cuopt_assert(!isinf(step_size), "dual_step_size is Inf in dual_reflected_major_projection");
    cuopt_assert(step_size > f_t(0.0), "dual_step_size must be > 0");
    cuopt_assert(!isnan(current_dual), "dual_solution is NaN in dual_reflected_major_projection");
    cuopt_assert(!isnan(Ax), "dual_gradient is NaN in dual_reflected_major_projection");

    const int bound_idx = per_climber_constraints ? idx : constraint_idx;
    const f_t tmp       = current_dual / step_size - Ax;
    const f_t tmp_proj =
      cuda::std::max<f_t>(-constraint_upper_bounds[bound_idx],
                          cuda::std::min<f_t>(tmp, -constraint_lower_bounds[bound_idx]));
    const f_t next_dual = (tmp - tmp_proj) * step_size;
    const f_t reflected = f_t(2.0) * next_dual - current_dual;

    potential_next_dual[idx] = next_dual;
    reflected_dual[idx]      = reflected;
    dual_solution[idx]       = halpern_blend(
      reflected, current_dual, initial_dual[idx], *halpern_weight, reflection_coefficient);

    cuopt_assert(!isnan(reflected_dual[idx]),
                 "reflected_dual is NaN after dual_reflected_major_projection");
  }
};

template <typename f_t>
struct primal_reflected_projection_bulk_op {
  using f_t2 = typename type_2<f_t>::type;
  f_t* primal_solution;
  const f_t* initial_primal;
  const f_t* objective_coefficients;  // ROW-major when per_climber, else single-problem
  const f_t* current_AtY;
  const f_t2* variable_bounds;
  const f_t* primal_step_size;
  const f_t* bound_rescaling;
  const f_t* halpern_weight;
  f_t reflection_coefficient;
  f_t* reflected_primal;
  int batch_size;
  bool per_climber_objectives;

  HDI void operator()(size_t idx)
  {
    const int batch_idx = idx % batch_size;
    const int var_idx   = idx / batch_size;

    const f_t step_size  = primal_step_size[batch_idx];
    const f_t primal_val = primal_solution[idx];
    const f_t obj_coef =
      per_climber_objectives ? objective_coefficients[idx] : objective_coefficients[var_idx];
    const f_t aty_val = current_AtY[idx];

    cuopt_assert(!isnan(step_size), "primal_step_size is NaN in primal_reflected_projection");
    cuopt_assert(!isnan(primal_val), "primal_solution is NaN in primal_reflected_projection");
    cuopt_assert(!isnan(aty_val), "current_AtY is NaN in primal_reflected_projection");
    cuopt_assert(!isinf(step_size), "primal_step_size is Inf in primal_reflected_projection");
    cuopt_assert(step_size > f_t(0.0), "primal_step_size must be > 0");

    f_t next = primal_val - step_size * (obj_coef - aty_val);

    // Variables bounds are common accross all climbers but their scaling factor changes.
    // Instead of creating a matrix of variable bounds, we scale the bounds here.
    const f_t bound_scale  = bound_rescaling[batch_idx];
    const f_t2 bounds      = variable_bounds[var_idx];
    const f_t next_clamped = cuda::std::max(cuda::std::min(next, get_upper(bounds) * bound_scale),
                                            get_lower(bounds) * bound_scale);
    const f_t reflected    = f_t(2.0) * next_clamped - primal_val;

    reflected_primal[idx] = reflected;
    primal_solution[idx]  = halpern_blend(
      reflected, primal_val, initial_primal[idx], *halpern_weight, reflection_coefficient);

    cuopt_assert(!isnan(reflected_primal[idx]),
                 "reflected_primal is NaN after primal_reflected_projection");
  }
};

template <typename f_t>
struct dual_reflected_projection_bulk_op {
  using f_t2 = typename type_2<f_t>::type;

  f_t* dual_solution;
  const f_t* initial_dual;
  const f_t* dual_gradient;
  const f_t* constraint_lower_bounds;  // ROW-major when per_climber, else single-problem
  const f_t* constraint_upper_bounds;
  const f_t* dual_step_size;
  const f_t* halpern_weight;
  f_t reflection_coefficient;
  f_t* reflected_dual;
  int batch_size;
  bool per_climber_constraints;

  HDI void operator()(size_t idx)
  {
    const int batch_idx      = idx % batch_size;
    const int constraint_idx = idx / batch_size;

    const f_t step_size    = dual_step_size[batch_idx];
    const f_t current_dual = dual_solution[idx];

    cuopt_assert(!isnan(step_size), "dual_step_size is NaN in dual_reflected_projection");
    cuopt_assert(!isnan(current_dual), "dual_solution is NaN in dual_reflected_projection");
    cuopt_assert(!isnan(dual_gradient[idx]), "dual_gradient is NaN in dual_reflected_projection");
    cuopt_assert(!isinf(step_size), "dual_step_size is Inf in dual_reflected_projection");
    cuopt_assert(step_size > f_t(0.0), "dual_step_size must be > 0");

    const int bound_idx = per_climber_constraints ? idx : constraint_idx;
    const f_t tmp       = current_dual / step_size - dual_gradient[idx];
    const f_t tmp_proj =
      cuda::std::max<f_t>(-constraint_upper_bounds[bound_idx],
                          cuda::std::min<f_t>(tmp, -constraint_lower_bounds[bound_idx]));
    const f_t next_dual = (tmp - tmp_proj) * step_size;
    const f_t reflected = f_t(2.0) * next_dual - current_dual;

    reflected_dual[idx] = reflected;
    dual_solution[idx]  = halpern_blend(
      reflected, current_dual, initial_dual[idx], *halpern_weight, reflection_coefficient);

    cuopt_assert(!isnan(reflected_dual[idx]),
                 "reflected_dual is NaN after dual_reflected_projection");
  }
};

template <typename i_t, typename f_t>
struct save_new_bounds_primal_bulk_op {
  raft::device_span<const i_t> climber_id;
  raft::device_span<const i_t> idx;
  raft::device_span<const f_t> current_primal;
  raft::device_span<f_t> saved_primal;
  int batch_size;

  HDI void operator()(size_t entry_idx)
  {
    const size_t global_idx = (size_t)idx[entry_idx] * batch_size + climber_id[entry_idx];
    saved_primal[entry_idx] = current_primal[global_idx];
  }
};

template <typename i_t, typename f_t>
struct refine_primal_projection_major_bulk_op {
  raft::device_span<const i_t> climber_id;
  raft::device_span<const i_t> idx;
  raft::device_span<const f_t> lower;
  raft::device_span<const f_t> upper;
  raft::device_span<f_t> current_primal;
  raft::device_span<const f_t> saved_primal;
  raft::device_span<const f_t> initial_primal;
  raft::device_span<const f_t> objective;
  raft::device_span<const f_t> Aty;
  raft::device_span<const f_t> primal_step_size;
  raft::device_span<const f_t> bound_rescaling;
  const f_t* halpern_weight;
  f_t reflection_coefficient;
  raft::device_span<f_t> potential_next;
  raft::device_span<f_t> dual_slack;
  raft::device_span<f_t> reflected_primal;
  int batch_size;
  bool per_climber_objectives;

  HDI void operator()(size_t entry_idx)
  {
    i_t c       = climber_id[entry_idx];
    i_t var_idx = idx[entry_idx];
    // Variables bounds are common accross all climbers but their scaling factor changes.
    // Instead of creating a matrix of variable bounds, we scale the bounds here.
    f_t l = lower[entry_idx] * bound_rescaling[c];
    f_t u = upper[entry_idx] * bound_rescaling[c];

    size_t global_idx = (size_t)var_idx * batch_size + c;

    f_t objective_coeff = per_climber_objectives ? objective[global_idx] : objective[var_idx];
    f_t y_aty           = Aty[global_idx];
    f_t tau             = primal_step_size[c];
    // z, saved before the projection folded the Halpern update into current_primal.
    f_t x = saved_primal[entry_idx];

    auto [next_clamped, delta_primal, reflected_primal_value] =
      primal_reflected_major_projection_batch<f_t>{}(x, objective_coeff, y_aty, {l, u}, tau);

    potential_next[global_idx]   = next_clamped;
    dual_slack[global_idx]       = delta_primal;
    reflected_primal[global_idx] = reflected_primal_value;
    current_primal[global_idx]   = halpern_blend(reflected_primal_value,
                                               x,
                                               initial_primal[global_idx],
                                               *halpern_weight,
                                               reflection_coefficient);
  }
};

template <typename i_t, typename f_t>
struct refine_primal_projection_bulk_op {
  raft::device_span<const i_t> climber_id;
  raft::device_span<const i_t> idx;
  raft::device_span<const f_t> lower;
  raft::device_span<const f_t> upper;
  raft::device_span<f_t> current_primal;
  raft::device_span<const f_t> saved_primal;
  raft::device_span<const f_t> initial_primal;
  raft::device_span<const f_t> objective;
  raft::device_span<const f_t> Aty;
  raft::device_span<const f_t> primal_step_size;
  raft::device_span<const f_t> bound_rescaling;
  const f_t* halpern_weight;
  f_t reflection_coefficient;
  raft::device_span<f_t> reflected_primal;
  int batch_size;
  bool per_climber_objectives;

  HDI void operator()(size_t entry_idx)
  {
    i_t c       = climber_id[entry_idx];
    i_t var_idx = idx[entry_idx];
    // Variables bounds are common accross all climbers but their scaling factor changes.
    // Instead of creating a matrix of variable bounds, we scale the bounds here.
    f_t l = lower[entry_idx] * bound_rescaling[c];
    f_t u = upper[entry_idx] * bound_rescaling[c];

    size_t global_idx = (size_t)var_idx * batch_size + c;

    f_t objective_coeff = per_climber_objectives ? objective[global_idx] : objective[var_idx];
    f_t y_aty           = Aty[global_idx];
    f_t tau             = primal_step_size[c];
    // z, saved before the projection folded the Halpern update into current_primal.
    f_t x = saved_primal[entry_idx];

    reflected_primal[global_idx] =
      primal_reflected_projection_batch<f_t>{}(x, objective_coeff, y_aty, {l, u}, tau);
    current_primal[global_idx] = halpern_blend(reflected_primal[global_idx],
                                               x,
                                               initial_primal[global_idx],
                                               *halpern_weight,
                                               reflection_coefficient);
  }
};

template <typename i_t, typename f_t>
struct refine_initial_primal_projection_bulk_op {
  raft::device_span<const i_t> climber_id;
  raft::device_span<const i_t> idx;
  raft::device_span<const f_t> lower;
  raft::device_span<const f_t> upper;
  raft::device_span<const f_t> bound_rescaling;
  raft::device_span<f_t> primal_solution;
  i_t n_variables;

  HDI void operator()(size_t entry_idx)
  {
    i_t c       = climber_id[entry_idx];
    i_t var_idx = idx[entry_idx];
    f_t l       = lower[entry_idx] * bound_rescaling[c];
    f_t u       = upper[entry_idx] * bound_rescaling[c];

    // When refining, the solution is not yet transposed
    size_t global_idx           = (size_t)c * n_variables + var_idx;
    using f_t2                  = typename type_2<f_t>::type;
    primal_solution[global_idx] = clamp<f_t, f_t2>{}(primal_solution[global_idx], {l, u});
  }
};

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::refine_initial_primal_projection(
  const rmm::device_uvector<f_t>& bound_rescaling)
{
  if (new_bounds_idx_.size() == 0) return;
  PDLP_DEBUG_LOG("new_bounds_climber_id_", new_bounds_climber_id_);
  PDLP_DEBUG_LOG("new_bounds_idx_", new_bounds_idx_);
  PDLP_DEBUG_LOG("new_bounds_lower_", new_bounds_lower_);
  PDLP_DEBUG_LOG("new_bounds_upper_", new_bounds_upper_);
  cuopt_assert(new_bounds_climber_id_.size() == new_bounds_idx_.size(),
               "New bounds climber id and index sizes must match");
  cuopt_assert(new_bounds_lower_.size() == new_bounds_idx_.size(),
               "New bounds lower and index sizes must match");
  cuopt_assert(new_bounds_upper_.size() == new_bounds_idx_.size(),
               "New bounds upper and index sizes must match");
  cub::DeviceFor::Bulk(new_bounds_idx_.size(),
                       refine_initial_primal_projection_bulk_op<i_t, f_t>{
                         make_span(new_bounds_climber_id_),
                         make_span(new_bounds_idx_),
                         make_span(new_bounds_lower_),
                         make_span(new_bounds_upper_),
                         make_span(bound_rescaling),
                         make_span(current_saddle_point_state_.get_primal_solution()),
                         problem_ptr->n_variables},
                       stream_view_.get());
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::save_new_bounds_primal()
{
  if (new_bounds_idx_.size() == 0) return;
  cuopt_assert(new_bounds_primal_.size() == new_bounds_idx_.size(),
               "New bounds primal and index sizes must match");
  cub::DeviceFor::Bulk(new_bounds_idx_.size(),
                       save_new_bounds_primal_bulk_op<i_t, f_t>{
                         make_span(new_bounds_climber_id_),
                         make_span(new_bounds_idx_),
                         make_span(current_saddle_point_state_.get_primal_solution()),
                         make_span(new_bounds_primal_),
                         (int)climber_strategies_.size()},
                       stream_view_.get());
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::refresh_halpern_weight(const i_t* d_iterations_since_last_restart)
{
  if (is_distributed_master()) {
    mgpu_engine_->for_each_shard([](auto& shard) {
      auto& sub_pdlp = *shard.sub_pdlp;
      sub_pdlp.pdhg_solver_.refresh_halpern_weight(
        sub_pdlp.get_restart_strategy().get_d_iterations_since_last_restart().data());
    });
  } else {
    cub::DeviceTransform::Transform(d_iterations_since_last_restart,
                                    d_halpern_weight_.data(),
                                    1,
                                    halpern_weight_from_iteration<i_t, f_t>{},
                                    stream_view_.get());
  }
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::compute_next_primal_dual_solution_reflected(
  rmm::device_uvector<f_t>& primal_step_size,
  rmm::device_uvector<f_t>& dual_step_size,
  const rmm::device_uvector<f_t>& bound_rescaling,
  rmm::device_uvector<f_t>& initial_primal,
  rmm::device_uvector<f_t>& initial_dual,
  const i_t* d_iterations_since_last_restart,
  bool should_major)
{
  raft::common::nvtx::range fun_scope("compute_next_primal_dual_solution_reflected");

  using f_t2 = typename type_2<f_t>::type;

  if (is_distributed_master()) { mgpu_engine_->sync_await_shards(stream_view_); }

  // Compute next primal solution reflected.

  if (should_major) {
    graph_all.run(should_major, [&]() {
      // Adds all the shards streams into the graph capture
      if (is_distributed_master()) { mgpu_engine_->graph_capture_fork_to_shards(stream_view_); }

      refresh_halpern_weight(d_iterations_since_last_restart);

      compute_At_y();

      save_new_bounds_primal();

      if (is_distributed_master()) {
        mgpu_engine_->for_each_shard([](auto& shard) {
          auto& sub_pdlp = *shard.sub_pdlp;
          sub_pdlp.pdhg_solver_.primal_reflected_major_projection_transform(
            sub_pdlp.get_primal_step_size(),
            sub_pdlp.get_restart_strategy().last_restart_duality_gap_.primal_solution_);
        });
      } else if (!batch_mode_) {
        primal_reflected_major_projection_transform(primal_step_size, initial_primal);
      } else {
        cub::DeviceFor::Bulk(
          potential_next_primal_solution_.size(),
          primal_reflected_major_projection_bulk_op<f_t>{
            current_saddle_point_state_.get_primal_solution().data(),
            initial_primal.data(),
            problem_ptr->objective_coefficients.data(),
            current_saddle_point_state_.get_current_AtY().data(),
            problem_ptr->variable_bounds.data(),
            primal_step_size.data(),
            bound_rescaling.data(),
            d_halpern_weight_.data(),
            static_cast<f_t>(hyper_params_.reflection_coefficient),
            potential_next_primal_solution_.data(),
            dual_slack_.data(),
            reflected_primal_.data(),
            batch_size_divisor_,
            problem_ptr->objective_coefficients.size() > static_cast<size_t>(primal_size_h_)},
          stream_view_.get());
      }
      if (new_bounds_idx_.size() != 0) {
        PDLP_DEBUG_LOG("new_bounds_climber_id_", new_bounds_climber_id_);
        PDLP_DEBUG_LOG("new_bounds_idx_", new_bounds_idx_);
        PDLP_DEBUG_LOG("new_bounds_lower_", new_bounds_lower_);
        PDLP_DEBUG_LOG("new_bounds_upper_", new_bounds_upper_);
        cuopt_assert(new_bounds_climber_id_.size() == new_bounds_idx_.size(),
                     "New bounds climber id and index sizes must match");
        cuopt_assert(new_bounds_lower_.size() == new_bounds_idx_.size(),
                     "New bounds lower and index sizes must match");
        cuopt_assert(new_bounds_upper_.size() == new_bounds_idx_.size(),
                     "New bounds upper and index sizes must match");
        cub::DeviceFor::Bulk(
          new_bounds_idx_.size(),
          refine_primal_projection_major_bulk_op<i_t, f_t>{
            make_span(new_bounds_climber_id_),
            make_span(new_bounds_idx_),
            make_span(new_bounds_lower_),
            make_span(new_bounds_upper_),
            make_span(current_saddle_point_state_.get_primal_solution()),
            make_span(new_bounds_primal_),
            make_span(initial_primal),
            make_span(problem_ptr->objective_coefficients),
            make_span(current_saddle_point_state_.get_current_AtY()),
            make_span(primal_step_size),
            make_span(bound_rescaling),
            d_halpern_weight_.data(),
            static_cast<f_t>(hyper_params_.reflection_coefficient),
            make_span(potential_next_primal_solution_),
            make_span(dual_slack_),
            make_span(reflected_primal_),
            (int)climber_strategies_.size(),
            problem_ptr->objective_coefficients.size() > static_cast<size_t>(primal_size_h_)},
          stream_view_.get());
      }
      PDLP_DEBUG_LOG("potential_next_primal_solution_", potential_next_primal_solution_);
      PDLP_DEBUG_LOG("reflected_primal_", reflected_primal_);
      PDLP_DEBUG_LOG("dual_slack_", dual_slack_);

      // Compute next dual
      compute_A_x();

      if (is_distributed_master()) {
        mgpu_engine_->for_each_shard([](auto& shard) {
          auto& sub_pdlp = *shard.sub_pdlp;
          sub_pdlp.pdhg_solver_.dual_reflected_major_projection_transform(
            sub_pdlp.get_dual_step_size(),
            sub_pdlp.get_restart_strategy().last_restart_duality_gap_.dual_solution_);
        });
      } else if (!batch_mode_) {
        dual_reflected_major_projection_transform(dual_step_size, initial_dual);
      } else {
        cub::DeviceFor::Bulk(
          potential_next_dual_solution_.size(),
          dual_reflected_major_projection_bulk_op<f_t>{
            current_saddle_point_state_.get_dual_solution().data(),
            initial_dual.data(),
            current_saddle_point_state_.get_dual_gradient().data(),
            problem_ptr->constraint_lower_bounds.data(),
            problem_ptr->constraint_upper_bounds.data(),
            dual_step_size.data(),
            d_halpern_weight_.data(),
            static_cast<f_t>(hyper_params_.reflection_coefficient),
            potential_next_dual_solution_.data(),
            reflected_dual_.data(),
            batch_size_divisor_,
            problem_ptr->constraint_lower_bounds.size() > static_cast<size_t>(dual_size_h_)},
          stream_view_.get());
      }

      PDLP_DEBUG_LOG("potential_next_dual_solution_", potential_next_dual_solution_);
      PDLP_DEBUG_LOG("reflected_dual_", reflected_dual_);

      // Multi-GPU: close the fork by joining every shard stream back into
      // the master stream so cudaStreamEndCapture sees a single graph
      // spanning all streams.
      if (is_distributed_master()) { mgpu_engine_->graph_capture_join_from_shards(stream_view_); }
    });

  } else {
    graph_all.run(should_major, [&]() {
      // Same reason as above, adds all the shards streams into the graph capture
      if (is_distributed_master()) { mgpu_engine_->graph_capture_fork_to_shards(stream_view_); }

      refresh_halpern_weight(d_iterations_since_last_restart);

      // Compute next primal
      compute_At_y();

      save_new_bounds_primal();

      PDLP_DEBUG_LOG("current_saddle_point_state_.get_primal_solution()",
                     current_saddle_point_state_.get_primal_solution());
      PDLP_DEBUG_LOG("problem_ptr->objective_coefficients", problem_ptr->objective_coefficients);
      PDLP_DEBUG_LOG("current_saddle_point_state_.get_current_AtY()",
                     current_saddle_point_state_.get_current_AtY());

      if (is_distributed_master()) {
        mgpu_engine_->for_each_shard([](auto& shard) {
          auto& sub_pdlp = *shard.sub_pdlp;
          sub_pdlp.pdhg_solver_.primal_reflected_projection_transform(
            sub_pdlp.get_primal_step_size(),
            sub_pdlp.get_restart_strategy().last_restart_duality_gap_.primal_solution_);
        });
      } else if (reduced_matrix_.active()) {
        reduced_matrix_.update_primal(primal_step_size, d_halpern_weight_);
      } else if (!batch_mode_) {
        if (!try_reflected_projection_bulk(
              cusparse_view_.mixed_precision_enabled_,
              reduced_matrix_.active(),
              initial_primal.data(),
              problem_ptr->objective_coefficients.data(),
              current_saddle_point_state_.get_current_AtY().data(),
              problem_ptr->variable_bounds.data(),
              primal_size_h_,
              primal_reflected_projection<f_t>(primal_step_size.data(),
                                               d_halpern_weight_.data(),
                                               hyper_params_.reflection_coefficient),
              stream_view_,
              current_saddle_point_state_.get_primal_solution().data(),
              reflected_primal_.data())) {
          primal_reflected_projection_transform(primal_step_size, initial_primal);
        }
      } else {
        cub::DeviceFor::Bulk(
          reflected_primal_.size(),
          primal_reflected_projection_bulk_op<f_t>{
            current_saddle_point_state_.get_primal_solution().data(),
            initial_primal.data(),
            problem_ptr->objective_coefficients.data(),
            current_saddle_point_state_.get_current_AtY().data(),
            problem_ptr->variable_bounds.data(),
            primal_step_size.data(),
            bound_rescaling.data(),
            d_halpern_weight_.data(),
            static_cast<f_t>(hyper_params_.reflection_coefficient),
            reflected_primal_.data(),
            (int)climber_strategies_.size(),
            problem_ptr->objective_coefficients.size() > static_cast<size_t>(primal_size_h_)},
          stream_view_.get());
      }
      if (new_bounds_idx_.size() != 0) {
        PDLP_DEBUG_LOG("new_bounds_climber_id_", new_bounds_climber_id_);
        PDLP_DEBUG_LOG("new_bounds_idx_", new_bounds_idx_);
        PDLP_DEBUG_LOG("new_bounds_lower_", new_bounds_lower_);
        PDLP_DEBUG_LOG("new_bounds_upper_", new_bounds_upper_);
        cuopt_assert(new_bounds_climber_id_.size() == new_bounds_idx_.size(),
                     "New bounds climber id and index sizes must match");
        cuopt_assert(new_bounds_lower_.size() == new_bounds_idx_.size(),
                     "New bounds lower and index sizes must match");
        cuopt_assert(new_bounds_upper_.size() == new_bounds_idx_.size(),
                     "New bounds upper and index sizes must match");
        cub::DeviceFor::Bulk(
          new_bounds_idx_.size(),
          refine_primal_projection_bulk_op<i_t, f_t>{
            make_span(new_bounds_climber_id_),
            make_span(new_bounds_idx_),
            make_span(new_bounds_lower_),
            make_span(new_bounds_upper_),
            make_span(current_saddle_point_state_.get_primal_solution()),
            make_span(new_bounds_primal_),
            make_span(initial_primal),
            make_span(problem_ptr->objective_coefficients),
            make_span(current_saddle_point_state_.get_current_AtY()),
            make_span(primal_step_size),
            make_span(bound_rescaling),
            d_halpern_weight_.data(),
            static_cast<f_t>(hyper_params_.reflection_coefficient),
            make_span(reflected_primal_),
            (int)climber_strategies_.size(),
            problem_ptr->objective_coefficients.size() > static_cast<size_t>(primal_size_h_)},
          stream_view_.get());
      }
      PDLP_DEBUG_LOG("reflected_primal_", reflected_primal_);
      PDLP_DEBUG_LOG("current_saddle_point_state_.get_dual_solution()",
                     current_saddle_point_state_.get_dual_solution());
      PDLP_DEBUG_LOG("current_saddle_point_state_.get_dual_gradient()",
                     current_saddle_point_state_.get_dual_gradient());
      PDLP_DEBUG_LOG("problem_ptr->constraint_lower_bounds", problem_ptr->constraint_lower_bounds);
      PDLP_DEBUG_LOG("problem_ptr->constraint_upper_bounds", problem_ptr->constraint_upper_bounds);
      PDLP_DEBUG_LOG("dual_step_size", dual_step_size);

      // Compute next dual
      compute_A_x();

      if (is_distributed_master()) {
        mgpu_engine_->for_each_shard([](auto& shard) {
          auto& sub_pdlp = *shard.sub_pdlp;
          sub_pdlp.pdhg_solver_.dual_reflected_projection_transform(
            sub_pdlp.get_dual_step_size(),
            sub_pdlp.get_restart_strategy().last_restart_duality_gap_.dual_solution_);
        });
      } else if (!batch_mode_) {
        if (!try_reflected_projection_bulk(
              cusparse_view_.mixed_precision_enabled_,
              reduced_matrix_.active(),
              initial_dual.data(),
              current_saddle_point_state_.get_dual_gradient().data(),
              problem_ptr->constraint_lower_bounds.data(),
              problem_ptr->constraint_upper_bounds.data(),
              dual_size_h_,
              dual_reflected_projection<f_t>(dual_step_size.data(),
                                             d_halpern_weight_.data(),
                                             hyper_params_.reflection_coefficient),
              stream_view_,
              current_saddle_point_state_.get_dual_solution().data(),
              reflected_dual_.data())) {
          dual_reflected_projection_transform(dual_step_size, initial_dual);
        }
      } else {
        cub::DeviceFor::Bulk(
          reflected_dual_.size(),
          dual_reflected_projection_bulk_op<f_t>{
            current_saddle_point_state_.get_dual_solution().data(),
            initial_dual.data(),
            current_saddle_point_state_.get_dual_gradient().data(),
            problem_ptr->constraint_lower_bounds.data(),
            problem_ptr->constraint_upper_bounds.data(),
            dual_step_size.data(),
            d_halpern_weight_.data(),
            static_cast<f_t>(hyper_params_.reflection_coefficient),
            reflected_dual_.data(),
            (int)climber_strategies_.size(),
            problem_ptr->constraint_lower_bounds.size() > static_cast<size_t>(dual_size_h_)},
          stream_view_.get());
      }
      PDLP_DEBUG_LOG("reflected_dual_", reflected_dual_);

      if (is_distributed_master()) { mgpu_engine_->graph_capture_join_from_shards(stream_view_); }
    });
  }

  // sync to master stream after the graph is captured
  if (is_distributed_master()) { mgpu_engine_->sync_await_master(stream_view_); }
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::take_step(rmm::device_uvector<f_t>& primal_step_size,
                                        rmm::device_uvector<f_t>& dual_step_size,
                                        const rmm::device_uvector<f_t>& bound_rescaling,
                                        rmm::device_uvector<f_t>& initial_primal,
                                        rmm::device_uvector<f_t>& initial_dual,
                                        i_t iterations_since_last_restart,
                                        const i_t* d_iterations_since_last_restart,
                                        bool last_restart_was_average,
                                        i_t total_pdlp_iterations,
                                        bool is_major_iteration)
{
  PDLP_DEBUG_LOG("Take Step:");

  const bool should_major =
    is_major_iteration ||
    ((total_pdlp_iterations + 2) % conditional_major<i_t>(total_pdlp_iterations + 2)) == 0;
  // Every externally observed step must use the full operators, including the first
  // step after a restart: fixed-point error consumes the full cached A^T*y.
  const bool need_full_problem =
    should_major || total_pdlp_iterations < hyper_params_.min_iteration_restart ||
    (hyper_params_.use_conditional_major &&
     (total_pdlp_iterations + 1) % conditional_major<i_t>(total_pdlp_iterations + 1) == 0);
  if (need_full_problem && reduced_matrix_.active()) {
    reduced_matrix_.request_refresh(
      true, current_saddle_point_state_.get_primal_solution(), initial_primal);
    reset_iteration_graphs();
  }
  const bool finish_reduced_refresh = reduced_matrix_.refresh_pending();
  if (!hyper_params_.use_reflected_primal_dual) {
    cuopt_expects(!batch_mode_,
                  error_type_t::ValidationError,
                  "Batch mode not supported for non reflected primal dual");
    compute_next_primal_dual_solution(primal_step_size,
                                      iterations_since_last_restart,
                                      last_restart_was_average,
                                      dual_step_size,
                                      total_pdlp_iterations);
  } else {
    compute_next_primal_dual_solution_reflected(primal_step_size,
                                                dual_step_size,
                                                bound_rescaling,
                                                initial_primal,
                                                initial_dual,
                                                d_iterations_since_last_restart,
                                                should_major || finish_reduced_refresh);
  }
  if (reduced_matrix_.refresh_pending()) {
    reduced_matrix_.finish_refresh(potential_next_primal_solution_,
                                   current_saddle_point_state_.get_primal_solution(),
                                   initial_primal,
                                   total_pdlp_iterations + 1);
    reset_iteration_graphs();
  }
  total_pdhg_iterations_ += 1;
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::run_iteration_graph(manual_cuda_graph_t& graph,
                                                  i_t iterations_per_graph,
                                                  rmm::device_uvector<f_t>& primal_step_size,
                                                  rmm::device_uvector<f_t>& dual_step_size,
                                                  rmm::device_uvector<f_t>& initial_primal,
                                                  rmm::device_uvector<f_t>& initial_dual,
                                                  i_t* d_iterations_since_last_restart,
                                                  rmm::device_uvector<f_t>& graph_halpern_weights)
{
  cuopt_assert(!batch_mode_ && !is_distributed_master() && !reduced_matrix_.active() &&
                 new_bounds_idx_.is_empty(),
               "Ordinary iteration graphs require the unchanged full single-problem operator");
  cuopt_assert(iterations_per_graph > 0 &&
                 graph_halpern_weights.size() >= static_cast<size_t>(iterations_per_graph),
               "Iteration graph requires one persistent Halpern weight per step");
  graph.run(stream_view_, [&]() {
    enqueue_ordinary_iteration_graph(iterations_per_graph,
                                     primal_step_size,
                                     dual_step_size,
                                     initial_primal,
                                     initial_dual,
                                     d_iterations_since_last_restart,
                                     graph_halpern_weights);
  });
  total_pdhg_iterations_ += iterations_per_graph;
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::enqueue_ordinary_iteration_graph(
  i_t iterations_per_graph,
  rmm::device_uvector<f_t>& primal_step_size,
  rmm::device_uvector<f_t>& dual_step_size,
  rmm::device_uvector<f_t>& initial_primal,
  rmm::device_uvector<f_t>& initial_dual,
  i_t* d_iterations_since_last_restart,
  rmm::device_uvector<f_t>& graph_halpern_weights)
{
  // No restart or checkpoint occurs within this graph. Preserve the original
  // device weight expression and keep all host bookkeeping outside capture.
  detail::prepare_graph_halpern_weights(d_iterations_since_last_restart,
                                        graph_halpern_weights.data(),
                                        iterations_per_graph,
                                        stream_view_);
  for (i_t step = 0; step < iterations_per_graph; ++step) {
    compute_At_y();
    if (!try_reflected_projection_bulk(
          cusparse_view_.mixed_precision_enabled_,
          reduced_matrix_.active(),
          initial_primal.data(),
          problem_ptr->objective_coefficients.data(),
          current_saddle_point_state_.get_current_AtY().data(),
          problem_ptr->variable_bounds.data(),
          primal_size_h_,
          primal_reflected_projection<f_t>(primal_step_size.data(),
                                           graph_halpern_weights.data() + step,
                                           hyper_params_.reflection_coefficient),
          stream_view_,
          current_saddle_point_state_.get_primal_solution().data(),
          reflected_primal_.data())) {
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(current_saddle_point_state_.get_primal_solution().data(),
                              initial_primal.data(),
                              problem_ptr->objective_coefficients.data(),
                              current_saddle_point_state_.get_current_AtY().data(),
                              problem_ptr->variable_bounds.data()),
        thrust::make_zip_iterator(reflected_primal_.data(),
                                  current_saddle_point_state_.get_primal_solution().data()),
        primal_size_h_,
        primal_reflected_projection<f_t>(primal_step_size.data(),
                                         graph_halpern_weights.data() + step,
                                         hyper_params_.reflection_coefficient),
        stream_view_.get());
    }
    compute_A_x();
    if (!try_reflected_projection_bulk(
          cusparse_view_.mixed_precision_enabled_,
          reduced_matrix_.active(),
          initial_dual.data(),
          current_saddle_point_state_.get_dual_gradient().data(),
          problem_ptr->constraint_lower_bounds.data(),
          problem_ptr->constraint_upper_bounds.data(),
          dual_size_h_,
          dual_reflected_projection<f_t>(dual_step_size.data(),
                                         graph_halpern_weights.data() + step,
                                         hyper_params_.reflection_coefficient),
          stream_view_,
          current_saddle_point_state_.get_dual_solution().data(),
          reflected_dual_.data())) {
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(current_saddle_point_state_.get_dual_solution().data(),
                              initial_dual.data(),
                              current_saddle_point_state_.get_dual_gradient().data(),
                              problem_ptr->constraint_lower_bounds.data(),
                              problem_ptr->constraint_upper_bounds.data()),
        thrust::make_zip_iterator(reflected_dual_.data(),
                                  current_saddle_point_state_.get_dual_solution().data()),
        dual_size_h_,
        dual_reflected_projection<f_t>(dual_step_size.data(),
                                       graph_halpern_weights.data() + step,
                                       hyper_params_.reflection_coefficient),
        stream_view_.get());
    }
  }
  detail::finish_graph_halpern(d_iterations_since_last_restart,
                               d_halpern_weight_.data(),
                               graph_halpern_weights.data(),
                               iterations_per_graph,
                               stream_view_);
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::redirect_reduced_csr_structure(
  const mip::problem_t<i_t, f_t>& original_problem)
{
  reduced_matrix_.redirect_csr_structure(original_problem);
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::reset_iteration_graphs()
{
  graph_all                     = ping_pong_graph_t<i_t>{stream_view_};
  graph_prim_proj_gradient_dual = ping_pong_graph_t<i_t>{stream_view_};
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::update_reduced_matrix(f_t relative_kkt,
                                                    bool restarted,
                                                    rmm::device_uvector<f_t>& restart_primal)
{
  if (is_distributed_master()) { return; }
  if (reduced_matrix_.update_mode(relative_kkt,
                                  restarted,
                                  potential_next_primal_solution_,
                                  current_saddle_point_state_.get_primal_solution(),
                                  restart_primal,
                                  total_pdhg_iterations_)) {
    reset_iteration_graphs();
  }
}

template <typename i_t, typename f_t>
void pdhg_solver_t<i_t, f_t>::update_solution(
  cusparse_view_t<i_t, f_t>& current_op_problem_evaluation_cusparse_view_)
{
  raft::common::nvtx::range fun_scope("update_solution");

  // Instead of copying, use a swap (that moves pointers)
  // It's ok because the next will be overwritten next iteration anyways
  // No need to sync, compute_step_sizes has already synced the host

  std::swap(current_saddle_point_state_.primal_solution_, potential_next_primal_solution_);
  std::swap(current_saddle_point_state_.dual_solution_, potential_next_dual_solution_);
  // Accepted (valid step size) next_Aty will be current Aty next PDHG iteration, saves an SpMV
  std::swap(current_saddle_point_state_.current_AtY_, current_saddle_point_state_.next_AtY_);

  // Update cusparse views to point to the new values, cost is marginal
  RAFT_CUSPARSE_TRY(cusparseDnVecSetValues(cusparse_view_.current_AtY.get(),
                                           current_saddle_point_state_.current_AtY_.data()));
  RAFT_CUSPARSE_TRY(cusparseDnVecSetValues(cusparse_view_.next_AtY.get(),
                                           current_saddle_point_state_.next_AtY_.data()));
  RAFT_CUSPARSE_TRY(cusparseDnVecSetValues(cusparse_view_.potential_next_dual_solution.get(),
                                           potential_next_dual_solution_.data()));
  RAFT_CUSPARSE_TRY(cusparseDnVecSetValues(cusparse_view_.primal_solution.get(),
                                           current_saddle_point_state_.primal_solution_.data()));
  RAFT_CUSPARSE_TRY(cusparseDnVecSetValues(cusparse_view_.dual_solution.get(),
                                           current_saddle_point_state_.dual_solution_.data()));
  RAFT_CUSPARSE_TRY(
    cusparseDnVecSetValues(current_op_problem_evaluation_cusparse_view_.primal_solution.get(),
                           current_saddle_point_state_.primal_solution_.data()));
  RAFT_CUSPARSE_TRY(
    cusparseDnVecSetValues(current_op_problem_evaluation_cusparse_view_.dual_solution.get(),
                           current_saddle_point_state_.dual_solution_.data()));
}

template <typename i_t, typename f_t>
saddle_point_state_t<i_t, f_t>& pdhg_solver_t<i_t, f_t>::get_saddle_point_state()
{
  return current_saddle_point_state_;
}

template <typename i_t, typename f_t>
cusparse_view_t<i_t, f_t>& pdhg_solver_t<i_t, f_t>::get_cusparse_view()
{
  return cusparse_view_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_primal_tmp_resource()
{
  return tmp_primal_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_dual_tmp_resource()
{
  return tmp_dual_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_potential_next_primal_solution()
{
  return potential_next_primal_solution_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_dual_slack()
{
  return dual_slack_;
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_potential_next_primal_solution() const
{
  return potential_next_primal_solution_;
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_potential_next_dual_solution() const
{
  return potential_next_dual_solution_;
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_reflected_dual() const
{
  return reflected_dual_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_reflected_dual()
{
  return reflected_dual_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_reflected_primal()
{
  return reflected_primal_;
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_reflected_primal() const
{
  return reflected_primal_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_potential_next_dual_solution()
{
  return potential_next_dual_solution_;
}

template <typename i_t, typename f_t>
i_t pdhg_solver_t<i_t, f_t>::get_total_pdhg_iterations()
{
  return total_pdhg_iterations_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_primal_solution()
{
  return current_saddle_point_state_.get_primal_solution();
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& pdhg_solver_t<i_t, f_t>::get_dual_solution()
{
  return current_saddle_point_state_.get_dual_solution();
}

#if MIP_INSTANTIATE_FLOAT || PDLP_INSTANTIATE_FLOAT
template class pdhg_solver_t<int, float>;
#endif
#if MIP_INSTANTIATE_DOUBLE
template class pdhg_solver_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::pdlp
