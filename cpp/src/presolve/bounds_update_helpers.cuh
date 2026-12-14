/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <thrust/pair.h>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/utils.cuh>
#include "bounds_update_data.cuh"

#include <limits>

namespace cuopt::mathematical_optimization::mip {

// Activity calculation

template <typename f_t>
inline __device__ f_t min_act_of_var(f_t coeff, f_t var_lb, f_t var_ub)
{
  return (coeff < 0.) ? coeff * var_ub : coeff * var_lb;
}

template <typename f_t>
inline __device__ f_t max_act_of_var(f_t coeff, f_t var_lb, f_t var_ub)
{
  return (coeff < 0.) ? coeff * var_lb : coeff * var_ub;
}

template <typename f_t, typename f_t2>
inline __device__ void add_activity_term(f_t2& activity, f_t term)
{
  if (isinf(term)) {
    activity.y += 1;
  } else if (!isnan(term)) {
    activity.x += term;
  }
}

// A term that is finite again leaves the side's infinite count. A zero coefficient's term was NaN,
// never counted.
template <typename i_t, typename f_t>
inline __device__ void subtract_now_finite_terms(
  typename bounds_update_data_t<i_t, f_t>::view_t upd,
  i_t cnst_idx,
  i_t var_idx,
  f_t coeff,
  f_t min_term,
  f_t max_term)
{
  if (coeff == 0) { return; }
  const i_t var_change     = upd.var_state[var_idx];
  const bool lb_now_finite = var_change == lb_became_finite || var_change == both_became_finite;
  const bool ub_now_finite = var_change == ub_became_finite || var_change == both_became_finite;
  if ((coeff > 0 ? lb_now_finite : ub_now_finite) && isfinite(min_term)) {
    [[maybe_unused]] const i_t old_count = atomicSub(&upd.min_activity_infinite_count[cnst_idx], 1);
    cuopt_assert(old_count > 0, "a counted infinite term became finite");
  }
  if ((coeff > 0 ? ub_now_finite : lb_now_finite) && isfinite(max_term)) {
    [[maybe_unused]] const i_t old_count = atomicSub(&upd.max_activity_infinite_count[cnst_idx], 1);
    cuopt_assert(old_count > 0, "a counted infinite term became finite");
  }
}

template <typename f_t>
inline __device__ bool accept_candidate_bound_update(f_t bound,
                                                     f_t abs_tol,
                                                     f_t candidate_bound_scale)
{
  return abs(bound) * candidate_bound_scale <= abs_tol;
}

template <typename f_t, typename f_t2>
inline __device__ f_t
bound_candidate(f_t beta, f_t2 activity, f_t coeff, f_t own_bound, f_t no_candidate)
{
  if (!isfinite(beta) || activity.y > 1) { return no_candidate; }
  if (activity.y == 1) { return isfinite(own_bound) ? no_candidate : (beta - activity.x) / coeff; }
  return (beta - (activity.x - coeff * own_bound)) / coeff;
}

// A counting round recounts the infinite terms; later rounds keep the counts by decrements.
template <typename i_t, typename f_t, i_t BDIM, bool count_infinite_terms>
__global__ void calc_activity_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_0,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_1)
{
  using f_t2        = typename type_2<f_t>::type;
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t cnst_idx    = blockIdx.x;
  i_t cnst_offset = pb.offsets[cnst_idx];
  i_t cnst_degree = pb.offsets[cnst_idx + 1] - cnst_offset;
  f_t2 min_act_0{0, 0}, max_act_0{0, 0};
  f_t2 min_act_1{0, 0}, max_act_1{0, 0};
  bool changed_0 = upd_0.changed_constraints[cnst_idx] == 1;
  bool changed_1 = upd_1.changed_constraints[cnst_idx] == 1;
  if (!changed_0 && !changed_1) { return; }

  for (i_t i = threadIdx.x; i < cnst_degree; i += blockDim.x) {
    auto coeff   = pb.coefficients[cnst_offset + i];
    auto var_idx = pb.variables[cnst_offset + i];
    if (changed_0) {
      auto var_lb_0   = upd_0.lb[var_idx];
      auto var_ub_0   = upd_0.ub[var_idx];
      auto min_term_0 = min_act_of_var(coeff, var_lb_0, var_ub_0);
      auto max_term_0 = max_act_of_var(coeff, var_lb_0, var_ub_0);
      add_activity_term(min_act_0, min_term_0);
      add_activity_term(max_act_0, max_term_0);
      if constexpr (!count_infinite_terms) {
        subtract_now_finite_terms<i_t, f_t>(
          upd_0, cnst_idx, var_idx, coeff, min_term_0, max_term_0);
      }
      atomicExch(&upd_0.changed_variables[var_idx], 1);
    }
    if (changed_1) {
      auto var_lb_1   = upd_1.lb[var_idx];
      auto var_ub_1   = upd_1.ub[var_idx];
      auto min_term_1 = min_act_of_var(coeff, var_lb_1, var_ub_1);
      auto max_term_1 = max_act_of_var(coeff, var_lb_1, var_ub_1);
      add_activity_term(min_act_1, min_term_1);
      add_activity_term(max_act_1, max_term_1);
      if constexpr (!count_infinite_terms) {
        subtract_now_finite_terms<i_t, f_t>(
          upd_1, cnst_idx, var_idx, coeff, min_term_1, max_term_1);
      }
      atomicExch(&upd_1.changed_variables[var_idx], 1);
    }
  }
  if (changed_0) {
    min_act_0.x = BlockReduce(temp_storage).Sum(min_act_0.x);
    __syncthreads();
    max_act_0.x = BlockReduce(temp_storage).Sum(max_act_0.x);
    if constexpr (count_infinite_terms) {
      __syncthreads();
      min_act_0.y = BlockReduce(temp_storage).Sum(min_act_0.y);
      __syncthreads();
      max_act_0.y = BlockReduce(temp_storage).Sum(max_act_0.y);
    }
    __syncthreads();
  }
  if (changed_1) {
    min_act_1.x = BlockReduce(temp_storage).Sum(min_act_1.x);
    __syncthreads();
    max_act_1.x = BlockReduce(temp_storage).Sum(max_act_1.x);
    if constexpr (count_infinite_terms) {
      __syncthreads();
      min_act_1.y = BlockReduce(temp_storage).Sum(min_act_1.y);
      __syncthreads();
      max_act_1.y = BlockReduce(temp_storage).Sum(max_act_1.y);
    }
  }

  if (threadIdx.x == 0) {
    if (changed_0) {
      upd_0.min_activity[cnst_idx] = min_act_0.x;
      upd_0.max_activity[cnst_idx] = max_act_0.x;
      if constexpr (count_infinite_terms) {
        upd_0.min_activity_infinite_count[cnst_idx] = i_t(min_act_0.y);
        upd_0.max_activity_infinite_count[cnst_idx] = i_t(max_act_0.y);
      }
    }
    if (changed_1) {
      upd_1.min_activity[cnst_idx] = min_act_1.x;
      upd_1.max_activity[cnst_idx] = max_act_1.x;
      if constexpr (count_infinite_terms) {
        upd_1.min_activity_infinite_count[cnst_idx] = i_t(min_act_1.y);
        upd_1.max_activity_infinite_count[cnst_idx] = i_t(max_act_1.y);
      }
    }
  }
}

template <typename i_t, typename f_t, i_t BDIM, bool count_infinite_terms>
__global__ void calc_activity_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd)
{
  using f_t2        = typename type_2<f_t>::type;
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t cnst_idx    = blockIdx.x;
  i_t cnst_offset = pb.offsets[cnst_idx];
  i_t cnst_degree = pb.offsets[cnst_idx + 1] - cnst_offset;
  f_t2 min_act{0, 0}, max_act{0, 0};
  if (upd.changed_constraints[cnst_idx] == 0) { return; }

  for (i_t i = threadIdx.x; i < cnst_degree; i += blockDim.x) {
    auto coeff    = pb.coefficients[cnst_offset + i];
    auto var_idx  = pb.variables[cnst_offset + i];
    auto var_lb   = upd.lb[var_idx];
    auto var_ub   = upd.ub[var_idx];
    auto min_term = min_act_of_var(coeff, var_lb, var_ub);
    auto max_term = max_act_of_var(coeff, var_lb, var_ub);
    add_activity_term(min_act, min_term);
    add_activity_term(max_act, max_term);
    if constexpr (!count_infinite_terms) {
      subtract_now_finite_terms<i_t, f_t>(upd, cnst_idx, var_idx, coeff, min_term, max_term);
    }
    atomicExch(&upd.changed_variables[var_idx], 1);
  }
  min_act.x = BlockReduce(temp_storage).Sum(min_act.x);
  __syncthreads();
  max_act.x = BlockReduce(temp_storage).Sum(max_act.x);
  if constexpr (count_infinite_terms) {
    __syncthreads();
    min_act.y = BlockReduce(temp_storage).Sum(min_act.y);
    __syncthreads();
    max_act.y = BlockReduce(temp_storage).Sum(max_act.y);
  }

  if (threadIdx.x == 0) {
    upd.min_activity[cnst_idx] = min_act.x;
    upd.max_activity[cnst_idx] = max_act.x;
    if constexpr (count_infinite_terms) {
      upd.min_activity_infinite_count[cnst_idx] = i_t(min_act.y);
      upd.max_activity_infinite_count[cnst_idx] = i_t(max_act.y);
    }
  }
}

// Update bounds

template <typename i_t, typename f_t>
inline __device__ bool check_infeasibility(f_t min_a, f_t max_a, f_t cnst_lb, f_t cnst_ub, f_t eps)
{
  return (min_a > cnst_ub + eps) || (max_a < cnst_lb - eps);
}

template <typename i_t, typename f_t>
inline __device__ bool check_infeasibility(
  f_t min_a, f_t max_a, f_t cnst_lb, f_t cnst_ub, f_t abs_tol, f_t rel_tol)
{
  auto eps = get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, abs_tol, rel_tol);
  return (min_a > cnst_ub + eps) || (max_a < cnst_lb - eps);
}

template <typename i_t, typename f_t>
inline __device__ bool check_redundancy(
  f_t min_a, f_t max_a, f_t cnst_lb, f_t cnst_ub, f_t abs_tol, f_t rel_tol)
{
  auto eps = get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, abs_tol, rel_tol);
  return (min_a > cnst_lb + eps) && (max_a < cnst_ub - eps);
}

template <typename f_t>
inline __device__ bool skip_update(thrust::pair<f_t, f_t> bnd, f_t int_tol)
{
  return (thrust::get<0>(bnd) + int_tol >= thrust::get<1>(bnd));
}

template <typename i_t, typename f_t>
inline __device__ thrust::pair<f_t, f_t> update_bounds_per_cnst(
  typename problem_t<i_t, f_t>::view_t pb,
  f_t coeff,
  i_t cnst_idx,
  f_t cnst_lb,
  f_t cnst_ub,
  typename bounds_update_data_t<i_t, f_t>::view_t upd,
  thrust::pair<f_t, f_t> bnd,
  thrust::pair<f_t, f_t> old_bnd)
{
  using f_t2         = typename type_2<f_t>::type;
  const f_t2 min_act = {upd.min_activity[cnst_idx], f_t(upd.min_activity_infinite_count[cnst_idx])};
  const f_t2 max_act = {upd.max_activity[cnst_idx], f_t(upd.max_activity_infinite_count[cnst_idx])};
  // don't propagate over constraints that are infeasible
  if (check_infeasibility<i_t, f_t>(min_activity_value(min_act.x, min_act.y),
                                    max_activity_value(max_act.x, max_act.y),
                                    cnst_lb,
                                    cnst_ub,
                                    pb.tolerances.absolute_tolerance,
                                    pb.tolerances.relative_tolerance)) {
    return bnd;
  }
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  const f_t old_lb  = thrust::get<0>(old_bnd);
  const f_t old_ub  = thrust::get<1>(old_bnd);
  const f_t lb_cand = coeff > 0 ? bound_candidate(cnst_lb, max_act, coeff, old_ub, -inf)
                                : bound_candidate(cnst_ub, min_act, coeff, old_ub, -inf);
  const f_t ub_cand = coeff > 0 ? bound_candidate(cnst_ub, min_act, coeff, old_lb, inf)
                                : bound_candidate(cnst_lb, max_act, coeff, old_lb, inf);
  auto new_lb       = max(thrust::get<0>(bnd), lb_cand);
  auto new_ub       = min(thrust::get<1>(bnd), ub_cand);

  if (accept_candidate_bound_update(
        new_lb, pb.tolerances.absolute_tolerance, upd.candidate_bound_scale)) {
    thrust::get<0>(bnd) = new_lb;
  }
  if (accept_candidate_bound_update(
        new_ub, pb.tolerances.absolute_tolerance, upd.candidate_bound_scale)) {
    thrust::get<1>(bnd) = new_ub;
  }
  return bnd;
}

template <typename i_t, typename f_t>
inline __device__ bool write_updated_bounds(typename problem_t<i_t, f_t>::view_t pb,
                                            i_t var_idx,
                                            bool is_int,
                                            typename bounds_update_data_t<i_t, f_t>::view_t upd,
                                            thrust::pair<f_t, f_t> bnd,
                                            thrust::pair<f_t, f_t> old_bnd)
{
  auto new_lb = thrust::get<0>(bnd);
  auto new_ub = thrust::get<1>(bnd);
  new_lb      = is_int ? ceil(new_lb - pb.tolerances.integrality_tolerance) : new_lb;
  new_ub      = is_int ? floor(new_ub + pb.tolerances.integrality_tolerance) : new_ub;

  auto lb_updated =
    (abs(new_lb - thrust::get<0>(old_bnd)) > 1e3 * pb.tolerances.absolute_tolerance);
  auto ub_updated =
    (abs(new_ub - thrust::get<1>(old_bnd)) > 1e3 * pb.tolerances.absolute_tolerance);

  if (lb_updated) { upd.lb[var_idx] = new_lb; }
  if (ub_updated) { upd.ub[var_idx] = new_ub; }
  const bool lb_now_finite = lb_updated && isinf(thrust::get<0>(old_bnd)) && isfinite(new_lb);
  const bool ub_now_finite = ub_updated && isinf(thrust::get<1>(old_bnd)) && isfinite(new_ub);
  if (lb_now_finite || ub_now_finite) {
    upd.var_state[var_idx] = lb_now_finite && ub_now_finite ? both_became_finite
                             : lb_now_finite                ? lb_became_finite
                                                            : ub_became_finite;
  }

  if (lb_updated || ub_updated) { atomicAdd(upd.bounds_changed, 1); }
  // bounds_changed tracks the number of significantly changed bounds, we want any small change to
  // be detected
  if (new_lb != old_bnd.first || new_ub != old_bnd.second) { return true; }
  return false;
}

template <typename i_t, typename f_t, i_t BDIM>
__device__ void update_bounds(typename problem_t<i_t, f_t>::view_t pb,
                              i_t var_idx,
                              i_t var_offset,
                              i_t var_degree,
                              bool is_int,
                              typename bounds_update_data_t<i_t, f_t>::view_t upd_0,
                              thrust::pair<f_t, f_t> old_bnd_0,
                              typename bounds_update_data_t<i_t, f_t>::view_t upd_1,
                              thrust::pair<f_t, f_t> old_bnd_1)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  auto bnd_0        = old_bnd_0;
  auto bnd_1        = old_bnd_1;
  i_t var_changed_0 = upd_0.changed_variables[var_idx];
  i_t var_changed_1 = upd_1.changed_variables[var_idx];
  if (!var_changed_0 && !var_changed_1) { return; }
  __syncthreads();
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    auto a        = pb.reverse_coefficients[var_offset + i];
    auto cnst_ub  = pb.constraint_upper_bounds[cnst_idx];
    auto cnst_lb  = pb.constraint_lower_bounds[cnst_idx];
    if (var_changed_0) {
      bool cstr_changed_0 = upd_0.changed_constraints[cnst_idx] == 1;
      if (cstr_changed_0) {
        bnd_0 = update_bounds_per_cnst(pb, a, cnst_idx, cnst_lb, cnst_ub, upd_0, bnd_0, old_bnd_0);
      }
    }
    if (var_changed_1) {
      bool cstr_changed_1 = upd_1.changed_constraints[cnst_idx] == 1;
      if (cstr_changed_1) {
        bnd_1 = update_bounds_per_cnst(pb, a, cnst_idx, cnst_lb, cnst_ub, upd_1, bnd_1, old_bnd_1);
      }
    }
  }
  __syncthreads();
  if (var_changed_0) {
    thrust::get<0>(bnd_0) =
      BlockReduce(temp_storage).Reduce(thrust::get<0>(bnd_0), cuda::maximum());
    __syncthreads();
    thrust::get<1>(bnd_0) =
      BlockReduce(temp_storage).Reduce(thrust::get<1>(bnd_0), cuda::minimum());
    __syncthreads();
  }
  if (var_changed_1) {
    thrust::get<0>(bnd_1) =
      BlockReduce(temp_storage).Reduce(thrust::get<0>(bnd_1), cuda::maximum());
    __syncthreads();
    thrust::get<1>(bnd_1) =
      BlockReduce(temp_storage).Reduce(thrust::get<1>(bnd_1), cuda::minimum());
  }
  __shared__ bool changed_0, changed_1;
  if (threadIdx.x == 0) {
    changed_0 = write_updated_bounds(pb, var_idx, is_int, upd_0, bnd_0, old_bnd_0);
    changed_1 = write_updated_bounds(pb, var_idx, is_int, upd_1, bnd_1, old_bnd_1);
  }
  __syncthreads();
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    if (changed_0) { atomicExch(&upd_0.next_changed_constraints[cnst_idx], 1); }
    if (changed_1) { atomicExch(&upd_1.next_changed_constraints[cnst_idx], 1); }
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__device__ void update_bounds(typename problem_t<i_t, f_t>::view_t pb,
                              i_t var_idx,
                              i_t var_offset,
                              i_t var_degree,
                              bool is_int,
                              typename bounds_update_data_t<i_t, f_t>::view_t upd,
                              thrust::pair<f_t, f_t> old_bnd)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t var_changed = upd.changed_variables[var_idx];
  if (!var_changed) { return; }

  auto bnd = old_bnd;
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    bool changed  = upd.changed_constraints[cnst_idx] == 1;
    if (!changed) { continue; }
    auto a       = pb.reverse_coefficients[var_offset + i];
    auto cnst_ub = pb.constraint_upper_bounds[cnst_idx];
    auto cnst_lb = pb.constraint_lower_bounds[cnst_idx];
    bnd          = update_bounds_per_cnst(pb, a, cnst_idx, cnst_lb, cnst_ub, upd, bnd, old_bnd);
  }

  thrust::get<0>(bnd) = BlockReduce(temp_storage).Reduce(thrust::get<0>(bnd), cuda::maximum());
  __syncthreads();
  thrust::get<1>(bnd) = BlockReduce(temp_storage).Reduce(thrust::get<1>(bnd), cuda::minimum());
  __shared__ bool changed;
  if (threadIdx.x == 0) { changed = write_updated_bounds(pb, var_idx, is_int, upd, bnd, old_bnd); }
  __syncthreads();
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    if (changed) { atomicExch(&upd.next_changed_constraints[cnst_idx], 1); }
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__global__ void update_bounds_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t var_idx    = blockIdx.x;
  i_t var_offset = pb.reverse_offsets[var_idx];
  i_t var_degree = pb.reverse_offsets[var_idx + 1] - var_offset;
  bool is_int    = (pb.variable_types[var_idx] == var_t::INTEGER);

  auto old_bnd = thrust::make_pair(upd.lb[var_idx], upd.ub[var_idx]);
  // The rows read this round's state in calc_activity_kernel before this launch.
  if (threadIdx.x == 0) { upd.var_state[var_idx] = no_candidate; }

  // if it is a set variable then don't propagate the bound
  // consider continuous vars as set if their bounds cross or equal
  auto skip = skip_update(old_bnd, pb.tolerances.integrality_tolerance);
  if (skip) {
    return;
  } else {
    update_bounds<i_t, f_t, BDIM>(pb, var_idx, var_offset, var_degree, is_int, upd, old_bnd);
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__global__ void update_bounds_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_0,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_1)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t var_idx    = blockIdx.x;
  i_t var_offset = pb.reverse_offsets[var_idx];
  i_t var_degree = pb.reverse_offsets[var_idx + 1] - var_offset;
  bool is_int    = (pb.variable_types[var_idx] == var_t::INTEGER);

  auto old_bnd_0 = thrust::make_pair(upd_0.lb[var_idx], upd_0.ub[var_idx]);
  auto old_bnd_1 = thrust::make_pair(upd_1.lb[var_idx], upd_1.ub[var_idx]);
  // The rows read this round's state in calc_activity_kernel before this launch.
  if (threadIdx.x == 0) {
    upd_0.var_state[var_idx] = no_candidate;
    upd_1.var_state[var_idx] = no_candidate;
  }

  // if it is a set variable then don't propagate the bound
  // consider continuous vars as set if their bounds cross or equal
  auto skip_0 = skip_update(old_bnd_0, pb.tolerances.integrality_tolerance);
  auto skip_1 = skip_update(old_bnd_1, pb.tolerances.integrality_tolerance);
  if (skip_0 && skip_1) {
    return;
  } else if (skip_0) {
    update_bounds<i_t, f_t, BDIM>(pb, var_idx, var_offset, var_degree, is_int, upd_1, old_bnd_1);
  } else if (skip_1) {
    update_bounds<i_t, f_t, BDIM>(pb, var_idx, var_offset, var_degree, is_int, upd_0, old_bnd_0);
  } else {
    update_bounds<i_t, f_t, BDIM>(
      pb, var_idx, var_offset, var_degree, is_int, upd_0, old_bnd_0, upd_1, old_bnd_1);
  }
}

}  // namespace cuopt::mathematical_optimization::mip
