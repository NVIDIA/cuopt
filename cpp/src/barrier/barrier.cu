/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <barrier/augmented_matvec.cuh>
#include <barrier/barrier.hpp>

#include <barrier/conjugate_gradient.hpp>
#include <barrier/csr_kkt_build.cuh>
#include <barrier/cusparse_info.hpp>
#include <barrier/cusparse_view.hpp>
#include <barrier/device_sparse_matrix.cuh>
#include <barrier/iterative_refinement.hpp>
#include <barrier/pinned_host_allocator.hpp>
#include <barrier/saved_iterate.hpp>
#include <barrier/second_order_cone_kernels.cuh>
#include <barrier/sparse_cholesky.cuh>
#include <barrier/sparse_matrix_kernels.cuh>
#include <linear_algebra/dense_matrix.hpp>
#include <linear_algebra/dense_vector.hpp>

#include <dual_simplex/presolve.hpp>
#include <dual_simplex/solve.hpp>

#include <linear_algebra/sparse_matrix.hpp>
#include <math_optimization/tic_toc.hpp>
#include <math_optimization/types.hpp>

#include <linear_algebra/vector_math.cuh>

#include <cuopt/error.hpp>
#include <cuopt/mathematical_optimization/utilities/barrier_cache.hpp>

#include <barrier/barrier_transform.hpp>

#include <cuda/stream>
#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <utilities/copy_helpers.hpp>
#include <utilities/cuda_helpers.cuh>
#include <utilities/logger.hpp>
#include <utilities/macros.cuh>

#include <numeric>
#include <optional>
#include <span>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/nvtx.hpp>
#include <raft/linalg/dot.cuh>

#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_transform.cuh>

#include <cstdio>

namespace cuopt::mathematical_optimization::barrier {

using simplex::compute_user_objective;
using simplex::lp_problem_t;
using simplex::lp_solution_t;
using simplex::lp_status_t;
using simplex::simplex_solver_settings_t;

// Custom deleter for device_csc_matrix_t to handle CUDA memory management.
template <typename i_t, typename f_t>
void device_csc_matrix_deleter_t<i_t, f_t>::operator()(device_csc_matrix_t<i_t, f_t>* matrix) const
{
  delete matrix;
}

template <typename i_t, typename f_t>
bool validate_barrier_cone_layout(const lp_problem_t<i_t, f_t>& problem,
                                  const simplex_solver_settings_t<i_t, f_t>& settings)
{
  if (problem.second_order_cone_dims.empty()) { return true; }

  i_t cone_end = problem.cone_var_start;
  for (i_t q_k : problem.second_order_cone_dims) {
    if (q_k <= 1) {
      settings.log.printf(
        "Error: second-order cone dimensions must be at least 2; use linear variables instead of "
        "Q^1\n");
      return false;
    }
    cone_end += q_k;
  }

  if (cone_end != problem.num_cols) {
    settings.log.printf("Error: conic variables must form a trailing block [linear | cone]\n");
    return false;
  }

  for (i_t j = problem.cone_var_start; j < cone_end; ++j) {
    if (problem.lower[j] != 0.0 && problem.lower[j] > -inf) {
      settings.log.printf("Error: explicit lower bound on conic variable %d is not supported\n", j);
      return false;
    }
    if (problem.upper[j] < inf) {
      settings.log.printf("Error: explicit upper bound on conic variable %d is not supported\n", j);
      return false;
    }
  }

  return true;
}

// Push entries into interior of nonnegative orthant and second-order cone.
template <typename i_t, typename f_t>
static void ensure_initial_point_interior(dense_vector_t<i_t, f_t>& values,
                                          f_t epsilon_adjust,
                                          const std::vector<i_t>& linear_mask,
                                          i_t linear_end,
                                          const std::vector<i_t>& cone_dims)
{
  // Linear shift
  std::vector<i_t> linear_only_mask(values.size(), 0);
  std::copy(linear_mask.begin(), linear_mask.begin() + linear_end, linear_only_mask.begin());
  values.ensure_positive(epsilon_adjust, linear_only_mask);

  // Cone shift
  i_t offset = 0;
  for (i_t q_k : cone_dims) {
    const i_t base = linear_end + offset;
    f_t tail_sq    = 0.0;
    for (i_t j = 1; j < q_k; ++j) {
      const f_t t = values[base + j];
      tail_sq += t * t;
    }
    const f_t tail_norm = std::sqrt(tail_sq);
    if (values[base] <= tail_norm + epsilon_adjust) { values[base] = tail_norm + epsilon_adjust; }
    offset += q_k;
  }
}

// -1 automatic: enable for cones, disable otherwise; 0 off; 1 on
template <typename i_t, typename f_t>
bool should_use_adaptive_regularization(const simplex_solver_settings_t<i_t, f_t>& settings,
                                        bool has_cones)
{
  return settings.barrier_adaptive_regularization > 0 ||
         (settings.barrier_adaptive_regularization < 0 && has_cones);
}

template <typename f_t>
[[maybe_unused]] static void pairwise_multiply(
  f_t* a, f_t* b, f_t* out, int size, cuda::stream_ref stream)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(a, b), out, size, cuda::std::multiplies<>{}, stream.get());
}

// out[i] = is_direct_free_linear[i] ? 0 : a[i] * b[i]
template <typename f_t>
[[maybe_unused]] static void pairwise_multiply_skip_direct_free_linear(
  f_t* a, f_t* b, int* is_direct_free_linear, f_t* out, int size, cuda::stream_ref stream)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(a, b, is_direct_free_linear),
    out,
    size,
    [] __host__ __device__(f_t x_j, f_t d_j, int free_j) { return free_j ? f_t{0} : x_j * d_j; },
    stream.get());
}

template <typename f_t>
[[maybe_unused]] static void axpy(
  f_t alpha, f_t* x, f_t beta, f_t* y, f_t* out, int size, cuda::stream_ref stream)
{
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(x, y),
    out,
    size,
    [alpha, beta] __host__ __device__(f_t a, f_t b) { return alpha * a + beta * b; },
    stream.get());
}

// Primal and dual step lengths.
template <typename f_t>
struct step_lengths_t {
  f_t primal;
  f_t dual;
};

template <typename f_t>
struct step_lengths_min_t {
  HD step_lengths_t<f_t> operator()(const step_lengths_t<f_t>& lhs,
                                    const step_lengths_t<f_t>& rhs) const
  {
    return step_lengths_t<f_t>{cuda::std::min(lhs.primal, rhs.primal),
                               cuda::std::min(lhs.dual, rhs.dual)};
  }
};

// Per-element maximum step lengths of two nonnegative pairs, e.g. (w, v) or (x, z).
template <typename i_t, typename f_t>
struct nonnegative_step_length_op_t {
  bool apply_direct_free_mask;

  HD step_lengths_t<f_t> operator()(const thrust::tuple<f_t, f_t, f_t, f_t, i_t>& t) const
  {
    const auto [dx_primal, x_primal, dx_dual, x_dual, is_free] = t;

    const bool masked = apply_direct_free_mask && is_free;
    const f_t primal  = (!masked && dx_primal < f_t(0.0)) ? -x_primal / dx_primal : f_t(1.0);
    const f_t dual    = (!masked && dx_dual < f_t(0.0)) ? -x_dual / dx_dual : f_t(1.0);
    return step_lengths_t<f_t>{primal, dual};
  }
};

// Linear (orthant) block only; SOC uses recover_cone_dz_from_target.
template <typename i_t, typename f_t>
static void recover_linear_orthant_dz(raft::device_span<const f_t> target,
                                      raft::device_span<const f_t> z,
                                      raft::device_span<const f_t> dx,
                                      raft::device_span<const f_t> x,
                                      raft::device_span<f_t> dz,
                                      raft::device_span<const i_t> is_direct_free_linear,
                                      cuda::stream_ref stream)
{
  if (dz.empty()) return;

  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(
      target.data(), z.data(), dx.data(), x.data(), is_direct_free_linear.data()),
    dz.data(),
    dz.size(),
    [] HD(f_t target_val, f_t z_val, f_t dx_val, f_t x_val, i_t is_direct_free) {
      if (is_direct_free) return f_t(0);
      return target_val - (z_val * dx_val) / x_val;
    },
    stream.get());
  RAFT_CHECK_CUDA(stream.get());
}

template <typename f_t>
static void negate_complementarity_rhs(raft::device_span<f_t> out,
                                       raft::device_span<const f_t> residual,
                                       cuda::stream_ref stream)
{
  if (out.empty()) return;
  cub::DeviceTransform::Transform(
    residual.data(), out.data(), out.size(), [] HD(f_t rhs) { return -rhs; }, stream.get());
}

template <typename i_t, typename f_t>
static void fill_linear_cc_rhs(raft::device_span<f_t> out,
                               raft::device_span<const f_t> dx_aff,
                               raft::device_span<const f_t> dz_aff,
                               f_t new_mu,
                               raft::device_span<const i_t> is_direct_free_linear,
                               cuda::stream_ref stream)
{
  if (out.empty()) return;
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(dx_aff.data(), dz_aff.data(), is_direct_free_linear.data()),
    out.data(),
    out.size(),
    [new_mu] HD(f_t dx_aff_val, f_t dz_aff_val, i_t is_direct_free_linear) {
      return is_direct_free_linear ? f_t(0) : (-(dx_aff_val * dz_aff_val) + new_mu);
    },
    stream.get());
  RAFT_CHECK_CUDA(stream.get());
}

// Batches independent GPU reductions/dot-products into one device results buffer, read back with a
// single copy and stream sync. An accessor is valid only after its *_async call and a sync().
template <typename i_t, typename f_t>
class barrier_reduce_helper_t {
 public:
  explicit barrier_reduce_helper_t(cuda::stream_ref stream_view)
    : d_results_(kCount, stream_view), h_results_(kCount), reductions_(stream_view)
  {
  }

  void primal_residual_norm_async(const rmm::device_uvector<f_t>& d_primal_residual,
                                  const rmm::device_uvector<f_t>& d_bound_residual,
                                  cuda::stream_ref stream_view)
  {
    norm_inf_async(
      kPrimalResidual, d_primal_residual.data(), d_primal_residual.size(), stream_view);
    norm_inf_async(kBoundResidual, d_bound_residual.data(), d_bound_residual.size(), stream_view);
  }

  void dual_residual_norm_async(const rmm::device_uvector<f_t>& d_dual_residual,
                                cuda::stream_ref stream_view)
  {
    norm_inf_async(kDualResidual, d_dual_residual.data(), d_dual_residual.size(), stream_view);
  }

  void complementarity_residual_norm_async(raft::device_span<const f_t> linear_xz,
                                           const rmm::device_uvector<f_t>& d_wv,
                                           cuda::stream_ref stream_view)
  {
    norm_inf_async(kComplXzLinear, linear_xz.data(), linear_xz.size(), stream_view);
    norm_inf_async(kComplWv, d_wv.data(), d_wv.size(), stream_view);
  }

  void cone_complementarity_residual_async(raft::device_span<f_t> cone_dot,
                                           cuda::stream_ref stream_view)
  {
    max_async(kComplCone, cone_dot.data(), cone_dot.size(), stream_view);
  }

  void mu_terms_async(const rmm::device_uvector<f_t>& d_xz,
                      const rmm::device_uvector<f_t>& d_wv,
                      cuda::stream_ref stream_view)
  {
    sum_async(kMuXzSum, d_xz.data(), d_xz.size(), stream_view);
    sum_async(kMuWvSum, d_wv.data(), d_wv.size(), stream_view);
  }

  void cTx_async(const rmm::device_uvector<f_t>& d_c,
                 const rmm::device_uvector<f_t>& d_x,
                 cublasHandle_t cublas_handle,
                 cuda::stream_ref stream_view)
  {
    dot_async(kCTx, d_c, d_x, cublas_handle, stream_view);
  }

  void bTy_async(const rmm::device_uvector<f_t>& d_b,
                 const rmm::device_uvector<f_t>& d_y,
                 cublasHandle_t cublas_handle,
                 cuda::stream_ref stream_view)
  {
    dot_async(kBTy, d_b, d_y, cublas_handle, stream_view);
  }

  void uTv_async(const rmm::device_uvector<f_t>& d_u,
                 const rmm::device_uvector<f_t>& d_v,
                 cublasHandle_t cublas_handle,
                 cuda::stream_ref stream_view)
  {
    dot_async(kUTv, d_u, d_v, cublas_handle, stream_view);
  }

  void xTQx_async(const rmm::device_uvector<f_t>& d_Qx,
                  const rmm::device_uvector<f_t>& d_x,
                  cublasHandle_t cublas_handle,
                  cuda::stream_ref stream_view)
  {
    dot_async(kXTQx, d_Qx, d_x, cublas_handle, stream_view);
  }

  // Maximum (primal, dual) step lengths of (w, v) and (x, z), one fused pair reduction each. A
  // full-length (num_cols) pair is reduced over its linear block [0, linear_end) and skips
  // direct-free variables; a shorter pair (the upper-bounded subset) is reduced in full.
  void nonnegative_step_lengths_async(const rmm::device_uvector<f_t>& d_w,
                                      const rmm::device_uvector<f_t>& d_dw,
                                      const rmm::device_uvector<f_t>& d_v,
                                      const rmm::device_uvector<f_t>& d_dv,
                                      const rmm::device_uvector<f_t>& d_x,
                                      const rmm::device_uvector<f_t>& d_dx,
                                      const rmm::device_uvector<f_t>& d_z,
                                      const rmm::device_uvector<f_t>& d_dz,
                                      const rmm::device_uvector<i_t>& is_direct_free_linear,
                                      i_t num_cols,
                                      i_t linear_end,
                                      cuda::stream_ref stream_view)
  {
    step_length_pair_async(kStepWvPrimal,
                           d_w,
                           d_dw,
                           d_v,
                           d_dv,
                           is_direct_free_linear,
                           num_cols,
                           linear_end,
                           stream_view);
    step_length_pair_async(kStepXzPrimal,
                           d_x,
                           d_dx,
                           d_z,
                           d_dz,
                           is_direct_free_linear,
                           num_cols,
                           linear_end,
                           stream_view);
  }

  void cone_step_length_async(cone_data_t<i_t, f_t>& cones,
                              raft::device_span<const f_t> dx,
                              raft::device_span<const f_t> dz,
                              cuda::stream_ref stream_view)
  {
    compute_cone_step_length_async(
      cones, dx, dz, f_t(1), slot_span(kStepCone), reductions_, stream_view);
  }

  template <typename XzOpT, typename WvOpT>
  void affine_complementarity_sums_async(
    XzOpT xz_op, i_t xz_size, WvOpT wv_op, i_t wv_size, cuda::stream_ref stream_view)
  {
    const auto indices = thrust::make_counting_iterator<size_t>(0);
    transform_reduce_async(
      kAffXzSum, indices, xz_size, thrust::plus<f_t>{}, xz_op, f_t(0), stream_view);
    transform_reduce_async(
      kAffWvSum, indices, wv_size, thrust::plus<f_t>{}, wv_op, f_t(0), stream_view);
  }

  // The results on the device, for kernels launched before sync() (see combine_step_lengths).
  raft::device_span<const f_t> results_device() const
  {
    return raft::device_span<const f_t>(d_results_.data(), d_results_.size());
  }

  // The cone limit caps both steps; with Q or cones the primal and dual steps are equal.
  static HD step_lengths_t<f_t> combine_step_lengths(const f_t* results,
                                                     bool has_soc,
                                                     bool equal_steps)
  {
    f_t primal = cuda::std::min(results[kStepWvPrimal], results[kStepXzPrimal]);
    f_t dual   = cuda::std::min(results[kStepWvDual], results[kStepXzDual]);
    if (has_soc) {
      primal = cuda::std::min(primal, results[kStepCone]);
      dual   = cuda::std::min(dual, results[kStepCone]);
    }
    if (equal_steps) { primal = dual = cuda::std::min(primal, dual); }
    return step_lengths_t<f_t>{primal, dual};
  }

  // Single batched device-to-host copy + the one stream synchronize needed before any accessor
  // below can be read.
  void sync(cuda::stream_ref stream_view)
  {
    raft::copy(h_results_.data(), d_results_.data(), static_cast<i_t>(kCount), stream_view);
    stream_view.sync();
  }

  // Raw reduced values; the caller combines these into residual norms, mu, and objectives.
  f_t primal_residual() const { return h_results_[kPrimalResidual]; }
  f_t bound_residual() const { return h_results_[kBoundResidual]; }
  f_t dual_residual_norm() const { return h_results_[kDualResidual]; }
  f_t complementarity_xz_linear() const { return h_results_[kComplXzLinear]; }
  f_t complementarity_wv() const { return h_results_[kComplWv]; }
  f_t complementarity_cone() const { return h_results_[kComplCone]; }
  f_t mu_xz_sum() const { return h_results_[kMuXzSum]; }
  f_t mu_wv_sum() const { return h_results_[kMuWvSum]; }
  f_t cTx() const { return h_results_[kCTx]; }
  f_t bTy() const { return h_results_[kBTy]; }
  f_t uTv() const { return h_results_[kUTv]; }
  f_t xTQx() const { return h_results_[kXTQx]; }
  step_lengths_t<f_t> step_lengths(bool has_soc, bool equal_steps) const
  {
    return combine_step_lengths(h_results_.data(), has_soc, equal_steps);
  }
  f_t affine_xz_sum() const { return h_results_[kAffXzSum]; }
  f_t affine_wv_sum() const { return h_results_[kAffWvSum]; }

 private:
  enum Slot : i_t {
    kPrimalResidual = 0,
    kBoundResidual,
    kDualResidual,
    kComplXzLinear,
    kComplWv,
    kComplCone,
    kMuXzSum,
    kMuWvSum,
    kCTx,
    kBTy,
    kUTv,
    kXTQx,
    kStepWvPrimal,
    kStepWvDual,
    kStepXzPrimal,
    kStepXzDual,
    kStepCone,
    kAffXzSum,
    kAffWvSum,
    kCount
  };
  static_assert(kStepWvDual == kStepWvPrimal + 1 && kStepXzDual == kStepXzPrimal + 1,
                "a step-length pair must occupy two adjacent slots");

  raft::device_span<f_t> slot_span(Slot slot)
  {
    return raft::device_span<f_t>(d_results_.data() + slot, 1);
  }

  raft::device_span<step_lengths_t<f_t>> pair_slot(Slot first)
  {
    static_assert(sizeof(step_lengths_t<f_t>) == 2 * sizeof(f_t),
                  "step_lengths_t must be two packed f_t");
    return raft::device_span<step_lengths_t<f_t>>(
      reinterpret_cast<step_lengths_t<f_t>*>(d_results_.data() + first), 1);
  }

  template <typename InputIteratorT, typename ReduceOpT, typename TransformOpT>
  void transform_reduce_async(Slot slot,
                              InputIteratorT in,
                              i_t size,
                              ReduceOpT op,
                              TransformOpT transform,
                              f_t init,
                              cuda::stream_ref stream_view)
  {
    reductions_.transform_reduce_async(in, op, transform, init, size, slot_span(slot), stream_view);
  }

  template <typename ReduceOpT>
  void reduce_async(
    Slot slot, const f_t* in, i_t size, ReduceOpT op, f_t init, cuda::stream_ref stream_view)
  {
    transform_reduce_async(slot, in, size, op, cuda::std::identity{}, init, stream_view);
  }

  void norm_inf_async(Slot slot, const f_t* in, i_t size, cuda::stream_ref stream_view)
  {
    vector_norm_inf_async(
      raft::device_span<const f_t>(in, size), slot_span(slot), reductions_, stream_view);
  }

  void step_length_pair_async(Slot first,
                              const rmm::device_uvector<f_t>& x1,
                              const rmm::device_uvector<f_t>& dx1,
                              const rmm::device_uvector<f_t>& x2,
                              const rmm::device_uvector<f_t>& dx2,
                              const rmm::device_uvector<i_t>& is_direct_free_linear,
                              i_t num_cols,
                              i_t linear_end,
                              cuda::stream_ref stream_view)
  {
    assert(x1.size() == x2.size());
    const bool full_length = static_cast<i_t>(x1.size()) == num_cols;
    const i_t len          = full_length ? linear_end : static_cast<i_t>(x1.size());
    reductions_.transform_reduce_async(
      thrust::make_zip_iterator(
        dx1.data(), x1.data(), dx2.data(), x2.data(), is_direct_free_linear.data()),
      step_lengths_min_t<f_t>{},
      nonnegative_step_length_op_t<i_t, f_t>{full_length},
      step_lengths_t<f_t>{f_t(1), f_t(1)},
      len,
      pair_slot(first),
      stream_view);
  }

  void max_async(Slot slot, const f_t* in, i_t size, cuda::stream_ref stream_view)
  {
    reduce_async(slot, in, size, thrust::maximum<f_t>{}, f_t(0), stream_view);
  }

  void sum_async(Slot slot, const f_t* in, i_t size, cuda::stream_ref stream_view)
  {
    reduce_async(slot, in, size, thrust::plus<f_t>{}, f_t(0), stream_view);
  }

  void dot_async(Slot slot,
                 const rmm::device_uvector<f_t>& a,
                 const rmm::device_uvector<f_t>& b,
                 cublasHandle_t cublas_handle,
                 cuda::stream_ref stream_view)
  {
    RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(cublas_handle,
                                                    a.size(),
                                                    a.data(),
                                                    1,
                                                    b.data(),
                                                    1,
                                                    d_results_.data() + slot,
                                                    stream_view.get()));
  }

  rmm::device_uvector<f_t> d_results_;
  pinned_dense_vector_t<i_t, f_t> h_results_;
  reduction_workspace_t<f_t> reductions_;
};

template <typename i_t, typename f_t>
class iteration_data_t {
 public:
  /** The device Q to factorize: adopted from the scaling when already there, uploaded otherwise. */
  static device_csc_matrix_t<i_t, f_t> make_device_Q(
    device_csc_matrix_ptr_t<i_t, f_t> scaled_device_Q,
    const lp_problem_t<i_t, f_t>& lp,
    const csc_matrix_t<i_t, f_t>& Qin,
    cuda::stream_ref stream,
    bool& uses_csr_order)
  {
    const bool has_entries = Qin.n > 0 && Qin.col_start[Qin.n] > 0;
    uses_csr_order         = (scaled_device_Q && has_entries);
    if (uses_csr_order) {
      device_csc_matrix_t<i_t, f_t> dQ(std::move(*scaled_device_Q));
      // All that is missing is the slack padding create_Q applies on host, which only extends
      // col_start with the final nz.
      const i_t old_n = dQ.n;
      cuopt_assert(old_n <= Qin.n, "device Q has more columns than the host Q");
      dQ.m = dQ.n = Qin.n;
      if (old_n < Qin.n) {
        dQ.col_start.resize(Qin.n + 1, stream);
        thrust::fill(rmm::exec_policy(stream),
                     dQ.col_start.begin() + old_n + 1,
                     dQ.col_start.end(),
                     dQ.nz_max);
      }
      return dQ;
    }
    if (has_entries) { return device_csc_matrix_t<i_t, f_t>(Qin, stream); }
    // Keep an empty but correctly shaped Q so device views are never zero-sized/uninitialized.
    device_csc_matrix_t<i_t, f_t> empty(stream);
    empty.reset_empty(lp.num_cols, lp.num_cols, stream);
    return empty;
  }

  iteration_data_t(const lp_problem_t<i_t, f_t>& lp,
                   i_t num_upper_bounds,
                   const std::vector<i_t>& direct_free_variables,
                   const csc_matrix_t<i_t, f_t>& Qin,
                   const simplex_solver_settings_t<i_t, f_t>& settings,
                   device_csc_matrix_ptr_t<i_t, f_t> scaled_device_A,
                   device_csc_matrix_ptr_t<i_t, f_t> scaled_device_Q)
    : upper_bounds(num_upper_bounds),
      c(lp.objective),
      b(lp.rhs),
      w(num_upper_bounds),
      x(lp.num_cols),
      y(lp.num_rows),
      v(num_upper_bounds),
      z(lp.num_cols),
      w_save(num_upper_bounds),
      x_save(lp.num_cols),
      y_save(lp.num_rows),
      v_save(num_upper_bounds),
      z_save(lp.num_cols),
      relative_primal_residual_save(inf),
      relative_dual_residual_save(inf),
      relative_complementarity_residual_save(inf),
      relative_objective_gap_save(inf),
      primal_residual_norm_save(inf),
      dual_residual_norm_save(inf),
      complementarity_residual_norm_save(inf),
      diag(lp.num_cols),
      inv_diag(lp.num_cols),
      inv_sqrt_diag(lp.num_cols),
      AD(lp.num_cols, lp.num_rows, 0),
      ADAT(lp.num_rows, lp.num_rows, 0),
      // augmented(lp.num_cols + lp.num_rows, lp.num_cols + lp.num_rows, 0),
      A_dense(lp.num_rows, 0),
      AD_dense(0, 0),
      H(0, 0),
      Hchol(0, 0),
      A(lp.A),
      Q(Qin),
      // Q is stored fully symmetric, so CSC(Q) is CSR(Q) and both descriptors borrow the one
      // device_Q_csc_, which is declared earlier and so is already built.
      cusparse_Q_view_(lp.handle_ptr, device_Q_csc_, device_Q_csc_),
      cusparse_info_(nullptr),
      // Borrows device_A_csc_ / device_AT_csc_, both of which are declared before it and so are
      // already built.
      cusparse_view_(lp.handle_ptr, device_A_csc_, device_AT_csc_),
      device_AD(lp.num_cols, lp.num_rows, 0, lp.handle_ptr->get_stream()),
      device_A(lp.num_cols, lp.num_rows, 0, lp.handle_ptr->get_stream()),
      device_ADAT(lp.num_rows, lp.num_rows, 0, lp.handle_ptr->get_stream()),
      device_augmented(
        lp.num_cols + lp.num_rows, lp.num_cols + lp.num_rows, 0, lp.handle_ptr->get_stream()),
      // Take over the scaled A when the scaling already left it on device, so it is neither
      // downloaded there nor uploaded again here.
      device_A_csc_(scaled_device_A
                      ? std::move(*scaled_device_A)
                      : device_csc_matrix_t<i_t, f_t>(lp.A, lp.handle_ptr->get_stream())),
      device_Q_csc_(make_device_Q(std::move(scaled_device_Q),
                                  lp,
                                  Qin,
                                  lp.handle_ptr->get_stream(),
                                  device_Q_uses_csr_order_)),
      device_AT_csc_(
        typename device_csc_matrix_t<i_t, f_t>::transposed_t{}, device_A_csc_, lp.handle_ptr),
      d_original_A_values(0, lp.handle_ptr->get_stream()),
      d_inv_diag_prime(0, lp.handle_ptr->get_stream()),
      d_flag_buffer(0, lp.handle_ptr->get_stream()),
      d_num_flag(lp.handle_ptr->get_stream()),
      d_inv_diag(lp.num_cols, lp.handle_ptr->get_stream()),
      d_cols_to_remove(0, lp.handle_ptr->get_stream()),
      d_augmented_diagonal_indices_(0, lp.handle_ptr->get_stream()),
      cone_kkt_data_(lp.handle_ptr->get_stream()),
      use_augmented(false),
      has_factorization(false),
      n_direct_free_linear(0),
      d_is_direct_free_linear_(0, lp.handle_ptr->get_stream()),
      num_factorizations(0),
      has_solve_info(false),
      settings_(settings),
      handle_ptr(lp.handle_ptr),
      stream_view_(lp.handle_ptr->get_stream()),
      d_diag_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_x_(0, lp.handle_ptr->get_stream()),
      d_z_(0, lp.handle_ptr->get_stream()),
      d_w_(0, lp.handle_ptr->get_stream()),
      d_v_(0, lp.handle_ptr->get_stream()),
      d_h_(lp.num_rows, lp.handle_ptr->get_stream()),
      d_y_(0, lp.handle_ptr->get_stream()),
      d_tmp3_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_tmp4_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_r1_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_r1_prime_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_augmented_rhs_(0, lp.handle_ptr->get_stream()),
      d_augmented_soln_(0, lp.handle_ptr->get_stream()),
      d_aug_x1_(0, lp.handle_ptr->get_stream()),
      d_aug_x2_(0, lp.handle_ptr->get_stream()),
      d_aug_y1_(0, lp.handle_ptr->get_stream()),
      d_aug_y2_(0, lp.handle_ptr->get_stream()),
      d_aug_y_exp_(0, lp.handle_ptr->get_stream()),
      d_aug_y_exp_orig_(0, lp.handle_ptr->get_stream()),
      d_c_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_b_(lp.num_rows, lp.handle_ptr->get_stream()),
      d_upper_(0, lp.handle_ptr->get_stream()),
      d_u_(lp.A.n, lp.handle_ptr->get_stream()),
      d_upper_bounds_(0, lp.handle_ptr->get_stream()),
      d_dx_(0, lp.handle_ptr->get_stream()),
      d_dy_(0, lp.handle_ptr->get_stream()),
      d_dz_(0, lp.handle_ptr->get_stream()),
      d_dv_(0, lp.handle_ptr->get_stream()),
      d_dw_(0, lp.handle_ptr->get_stream()),
      d_dw_aff_(num_upper_bounds, lp.handle_ptr->get_stream()),
      d_dx_aff_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_dv_aff_(num_upper_bounds, lp.handle_ptr->get_stream()),
      d_dz_aff_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_dy_aff_(lp.num_rows, lp.handle_ptr->get_stream()),
      d_primal_residual_(0, lp.handle_ptr->get_stream()),
      d_dual_residual_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_bound_residual_(0, lp.handle_ptr->get_stream()),
      d_complementarity_xz_residual_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_complementarity_wv_residual_(0, lp.handle_ptr->get_stream()),
      d_y_residual_(lp.num_rows, lp.handle_ptr->get_stream()),
      d_dx_residual_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_xz_residual_(0, lp.handle_ptr->get_stream()),
      d_dw_residual_(0, lp.handle_ptr->get_stream()),
      d_wv_residual_(0, lp.handle_ptr->get_stream()),
      d_bound_rhs_(0, lp.handle_ptr->get_stream()),
      d_complementarity_xz_rhs_(0, lp.handle_ptr->get_stream()),
      d_complementarity_wv_rhs_(0, lp.handle_ptr->get_stream()),
      d_dual_rhs_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_complementarity_target_(lp.num_cols, lp.handle_ptr->get_stream()),
      d_cone_hessian_dx_(0, lp.handle_ptr->get_stream()),
      d_Q_diag_(0, lp.handle_ptr->get_stream()),
      d_Qx_(Qin.m, lp.handle_ptr->get_stream()),
      restrict_u_(0),
      d_restrict_u_(0, lp.handle_ptr->get_stream()),
      reduce_helper_(lp.handle_ptr->get_stream()),
      indefinite_Q(false),
      Q_diagonal(false),
      symbolic_status(0),
      cone_combined_step_(false),
      cone_sigma_mu_(f_t(0))
  {
    raft::common::nvtx::range fun_scope("Barrier: LP Data Creation");

    {
      raft::common::nvtx::range scope("Barrier: LP Data: direct free linear");
      // Setup tracking of direct free variables (linear columns only j < cone_start)
      n_direct_free_linear = direct_free_variables.size();
      std::vector<i_t> is_direct_free_linear_host(lp.num_cols, 0);
      for (i_t j : direct_free_variables) {
        is_direct_free_linear_host[j] = 1;
      }
      d_is_direct_free_linear_.resize(lp.num_cols, stream_view_);
      raft::copy(d_is_direct_free_linear_.data(),
                 is_direct_free_linear_host.data(),
                 lp.num_cols,
                 stream_view_);
      if (n_direct_free_linear > 0) {
        settings.log.printf("Free variables              : %d\n", n_direct_free_linear);
      }
    }

    raft::copy(d_c_.data(), c.data(), c.size(), stream_view_);
    raft::copy(d_b_.data(), b.data(), b.size(), stream_view_);
    bool has_Q   = Q.x.size() > 0;
    indefinite_Q = false;
    {
      raft::common::nvtx::range scope("Barrier: LP Data: Q setup");
      if (has_Q) {
        Qdiag.resize(lp.num_cols, 0.0);

        for (i_t j = 0; j < Q.n; j++) {
          const i_t col_start = Q.col_start[j];
          const i_t col_end   = Q.col_start[j + 1];
          for (i_t p = col_start; p < col_end; p++) {
            const i_t i = Q.i[p];
            if (j == i) {
              Qdiag[j] = Q.x[p];
              break;
            }
          }
        }

        Q_diagonal = Q.is_diagonal();

        if (Q_diagonal) {
          // Check to ensure that Q is positive semi-definite
          for (i_t j = 0; j < lp.num_cols; j++) {
            if (Qdiag[j] < 0.0) {
              settings_.log.printf(
                "Q is not positive semidefinite: Q(%d, %d) = %e\n", j, j, Qdiag[j]);
              indefinite_Q = true;
              return;
            }
          }
        } else if (settings.check_Q) {
          // TODO: Check to ensure that Q is positive semi-definite
          // This requires us to perform a Cholesky factorization.
          settings.log.printf(
            "Warning: positive semidefiniteness check for general Q is not implemented yet.\n");
        }

        d_Q_diag_.resize(lp.num_cols, stream_view_);
        raft::copy(d_Q_diag_.data(), Qdiag.data(), Qdiag.size(), stream_view_);
      }
    }

    if (!lp.second_order_cone_dims.empty()) {
      raft::common::nvtx::range scope("Barrier: LP Data: SOC setup");
      cone_var_start_ = lp.cone_var_start;
      i_t total_cone_dim =
        std::accumulate(lp.second_order_cone_dims.begin(), lp.second_order_cone_dims.end(), i_t(0));
      cuopt_assert(cone_var_start_ >= 0, "cone_var_start must be nonnegative");
      cuopt_assert(cone_var_start_ + total_cone_dim <= lp.num_cols,
                   "cone variables exceed problem dimension");
      cuopt_assert(cone_var_start_ + total_cone_dim == lp.num_cols,
                   "barrier expects [linear | cone] layout");
      cones_.emplace(
        std::span<const i_t>(lp.second_order_cone_dims.data(), lp.second_order_cone_dims.size()),
        raft::device_span<f_t>{},
        raft::device_span<f_t>{},
        stream_view_,
        settings.barrier_soc_threshold);
      cuopt_assert(cone_count() > 0, "second-order cone topology must contain at least one cone");
      cuopt_assert(cone_entry_count() == total_cone_dim, "second-order cone entry count mismatch");
    }

    {
      raft::common::nvtx::range scope("Barrier: LP Data: complementarity buffers");
      const i_t linear_xz_rhs_size = linear_xz_size(lp.num_cols);
      d_complementarity_xz_rhs_.resize(linear_xz_rhs_size, stream_view_);

      // Allocate GPU flag data for Form ADAT
      RAFT_CUDA_TRY(cub::DeviceSelect::Flagged(
        nullptr,
        flag_buffer_size,
        d_inv_diag_prime.data(),  // Not the actual input but just to allcoate the memory
        thrust::make_transform_iterator(d_cols_to_remove.data(), cuda::std::logical_not<i_t>{}),
        d_inv_diag_prime.data(),
        d_num_flag.data(),
        inv_diag.size(),
        stream_view_.get()));

      d_flag_buffer.resize(flag_buffer_size, stream_view_);
    }

    {
      raft::common::nvtx::range scope("Barrier: LP Data: upper bounds");
      // Create the upper bounds vector
      n_upper_bounds = 0;
      for (i_t j = 0; j < lp.num_cols; j++) {
        if (lp.upper[j] < inf) { upper_bounds[n_upper_bounds++] = j; }
      }
      if (n_upper_bounds > 0) {
        settings.log.printf("Upper bounds                : %d\n", n_upper_bounds);
      }
    }

    std::vector<i_t> dense_columns_unordered;
    {
      raft::common::nvtx::range scope("Barrier: LP Data: dense columns and augmented");
      // Decide if we are going to use the augmented system or not
      n_dense_columns      = 0;
      i_t n_dense_rows     = 0;
      i_t max_row_nz       = 0;
      f_t estimated_nz_AAT = 0.0;

      const bool has_soc = has_cones();
      // Apply the adaptive-regularization policy before form_augmented / initial
      // factorization so an explicit enable/disable is honored from the start.
      const bool adaptive_reg = should_use_adaptive_regularization(settings, has_soc);
      primal_perturb          = (settings.barrier_primal_regularization >= 0)
                                  ? settings.barrier_primal_regularization
                                  : (has_soc ? 1e-8 : 1e-6);
      dual_perturb            = (settings.barrier_dual_regularization >= 0)
                                  ? settings.barrier_dual_regularization
                                  : (adaptive_reg ? 1e-8 : 0);

      if (has_soc) {
        // SOCP always use the augmented KKT; skip dense-column / ADAT heuristics.
        use_augmented   = true;
        n_dense_columns = 0;
      } else {
        f_t start_column_density = tic();

        // Do not look for dense columns if Q is not diagonal
        if (!has_Q || Q_diagonal) {
          find_dense_columns(
            lp.A, settings, dense_columns_unordered, n_dense_rows, max_row_nz, estimated_nz_AAT);
        }
        if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
#ifdef PRINT_INFO
        for (i_t j : dense_columns_unordered) {
          settings.log.printf("Dense column %6d\n", j);
        }
#endif
        float64_t column_density_time = toc(start_column_density);
        if (!settings.eliminate_dense_columns) { dense_columns_unordered.clear(); }
        n_dense_columns = static_cast<i_t>(dense_columns_unordered.size());
        if (n_dense_columns > 0) {
          settings.log.printf("Dense columns               : %d\n", n_dense_columns);
        }
        if (n_dense_rows > 0) {
          settings.log.printf("Dense rows                  : %d\n", n_dense_rows);
        }
        settings.log.printf("Density estimator time      : %.2fs\n", column_density_time);
        if ((settings.augmented != 0) &&
            (n_dense_columns > 50 || n_dense_rows > 10 ||
             lp.A.m == 0 /* handle case with no constraints */ ||
             (max_row_nz > 5000 && estimated_nz_AAT > 1e10) || settings.augmented == 1)) {
          use_augmented   = true;
          n_dense_columns = 0;
        }
      }

      if (has_Q && !use_augmented) {
        // For now let's not deal with dense columns
        n_dense_columns = 0;
        use_augmented   = !Q_diagonal;
      }

      if (use_augmented) {
        settings.log.printf("Linear system               : augmented\n");
        const i_t augmented_size = augmented_system_size(lp.num_cols, lp.num_rows);
        d_augmented_rhs_.resize(augmented_size, stream_view_);
        d_augmented_soln_.resize(augmented_size, stream_view_);
        d_aug_x1_.resize(lp.num_cols, stream_view_);
        d_aug_x2_.resize(lp.num_rows, stream_view_);
        d_aug_y1_.resize(lp.num_cols, stream_view_);
        d_aug_y2_.resize(lp.num_rows, stream_view_);
        d_aug_y_exp_.resize(augmented_expansion_count(), stream_view_);
        d_aug_y_exp_orig_.resize(augmented_expansion_count(), stream_view_);
      } else {
        settings.log.printf("Linear system               : ADAT\n");
      }
    }

    {
      raft::common::nvtx::range scope("Barrier: LP Data: diag and inv_diag");
      // D = I + EET
      diag.set_scalar(1.0);
      if (n_upper_bounds > 0) {
        for (i_t k = 0; k < n_upper_bounds; k++) {
          i_t j   = upper_bounds[k];
          diag[j] = 2.0;
        }
      }

      // D = I + EET + Q (if Q is diagonal)
      if (has_Q && !use_augmented) {
        // this means that Q is diagonal
        for (i_t j = 0; j < Q.n; j++) {
          diag[j] += Qdiag[j];
        }
      }

      inv_diag.set_scalar(1.0);

      if (n_upper_bounds > 0 || (has_Q && !use_augmented)) { diag.inverse(inv_diag); }
      // TMP diag and inv_diag should directly created and filled on the GPU
      raft::copy(d_inv_diag.data(), inv_diag.data(), inv_diag.size(), stream_view_);
      raft::copy(d_diag_.data(), diag.data(), diag.size(), stream_view_);
      inv_sqrt_diag.set_scalar(1.0);
      if (n_upper_bounds > 0 || (has_Q && !use_augmented)) { inv_diag.sqrt(inv_sqrt_diag); }
    }

    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }

    // AD only feeds ADAT; the augmented path derives A^T on device instead.
    if (!use_augmented) {
      raft::common::nvtx::range scope("Barrier: LP Data: AD matrix setup");
      if (n_dense_columns == 0) {
        // AD is A, which is already on device; only AD's dimensions are read on the host, so its
        // entries are never materialised here.
        AD.m = lp.A.m;
        AD.n = lp.A.n;
      } else {
        // Copy A into AD
        AD = lp.A;
        cols_to_remove.resize(lp.num_cols, 0);
        for (i_t k : dense_columns_unordered) {
          cols_to_remove[k] = 1;
        }
        d_cols_to_remove.resize(cols_to_remove.size(), stream_view_);
        raft::copy(
          d_cols_to_remove.data(), cols_to_remove.data(), cols_to_remove.size(), stream_view_);
        dense_columns.clear();
        dense_columns.reserve(n_dense_columns);
        for (i_t j = 0; j < lp.num_cols; j++) {
          if (cols_to_remove[j]) { dense_columns.push_back(j); }
        }
        AD.remove_columns(cols_to_remove);

        sparse_mark.resize(lp.num_cols, 1);
        for (i_t k : dense_columns) {
          sparse_mark[k] = 0;
        }

        A_dense.resize(AD.m, n_dense_columns);
        i_t k = 0;
        for (i_t j : dense_columns) {
          A_dense.from_sparse(lp.A, j, k++);
        }
      }
    }

    // device_AD / device_A / ADAT path is only used when forming ADAT (!use_augmented).
    if (!use_augmented) {
      raft::common::nvtx::range scope("Barrier: LP Data: device AD path");
      if (n_dense_columns > 0) {
        device_AD.copy(AD, handle_ptr->get_stream());
        // AD differs from A once dense columns are dropped, so form_adat needs its own snapshot
        // of the unscaled values to restore from.
        d_original_A_values.resize(device_AD.x.size(), handle_ptr->get_stream());
        raft::copy(d_original_A_values.data(),
                   device_AD.x.data(),
                   device_AD.x.size(),
                   handle_ptr->get_stream());
        device_AD.to_compressed_row(device_A, handle_ptr);
      } else {
        // AD == A, so device_AD is seeded straight from device_A_csc_, which also doubles as
        // form_adat's restore source, and device_AT_csc_ (already CSR(A)) serves as the SpGEMM's
        // left operand -- neither needs a second copy. Both stay read-only for the whole solve.
        device_AD.copy(device_A_csc_, handle_ptr->get_stream());
      }
      // For efficient scaling of AD col we form the col index array
      device_AD.form_col_index(handle_ptr->get_stream());
      RAFT_CHECK_CUDA(handle_ptr->get_stream().get());
    }

    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
    {
      raft::common::nvtx::range scope("Barrier: LP Data: Cholesky init");
      i_t factorization_size =
        use_augmented ? augmented_system_size(lp.num_cols, lp.num_rows) : lp.num_rows;
      prepare_gmres_workspace();
      chol = std::make_unique<sparse_cholesky_cudss_t<i_t, f_t>>(
        handle_ptr, settings_, factorization_size);
      chol->set_positive_definite(false);
    }
    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
    {
      raft::common::nvtx::range scope("Barrier: LP Data: symbolic analysis");
      // Perform symbolic analysis
      symbolic_status = 0;
      if (use_augmented) {
        {
          raft::common::nvtx::range form_scope("Barrier: LP Data: form augmented");
          // Build the sparsity pattern of the augmented system
          form_augmented(augmented_form_t::build);
        }
        if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
        symbolic_status = chol->analyze(device_augmented);
      } else {
        {
          raft::common::nvtx::range form_scope("Barrier: LP Data: form ADAT");
          form_adat(true);
        }
        if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
        symbolic_status = chol->analyze(device_ADAT);
      }
    }
  }

  void prepare_gmres_workspace()
  {
    // Dense-column ADAT solves do not use iterative refinement. A cached solve may
    // enable refinement later, but the selected linear system's dimensions stay fixed.
    if (settings_.barrier_iterative_refinement != CUOPT_BARRIER_ITERATIVE_REFINEMENT_OFF &&
        (use_augmented || n_dense_columns == 0) && !gmres_workspace_) {
      gmres_workspace_.emplace(use_augmented ? augmented_system_size(A.n, A.m) : A.m, stream_view_);
    }
  }

  // Attach this solve's settings and rewind iterate-dependent state so barrier can
  // start with the new c / b. A and Q are unchanged. The previous solve left D
  // and the KKT values at its last iterate. reset_for_reuse (or form_adat(false)) rewrites
  // values in the existing CSR. The cone block is put back to the initial diagonal a cold
  // start factorizes; Nesterov-Todd scaling is recomputed from the new point.
  bool reset_iterate_state(const simplex_solver_settings_t<i_t, f_t>& settings)
  {
    if (chol == nullptr || symbolic_status != 0) { return false; }
    settings_ = settings;
    prepare_gmres_workspace();

    {
      raft::common::nvtx::range fun_scope("Barrier: reset diagonal scaling");
      const bool has_Q        = !Q.x.empty();
      const bool has_soc      = has_cones();
      const bool adaptive_reg = should_use_adaptive_regularization(settings, has_soc);
      primal_perturb          = (settings.barrier_primal_regularization >= 0)
                                  ? settings.barrier_primal_regularization
                                  : (has_soc ? 1e-8 : 1e-6);
      dual_perturb            = (settings.barrier_dual_regularization >= 0)
                                  ? settings.barrier_dual_regularization
                                  : (adaptive_reg ? 1e-8 : 0);

      diag.set_scalar(1.0);
      for (i_t k = 0; k < n_upper_bounds; k++) {
        diag[upper_bounds[k]] = 2.0;
      }
      if (has_Q && !use_augmented) {
        for (i_t j = 0; j < Q.n; j++) {
          diag[j] += Qdiag[j];
        }
      }

      inv_diag.set_scalar(1.0);
      if (n_upper_bounds > 0 || (has_Q && !use_augmented)) { diag.inverse(inv_diag); }
      raft::copy(d_diag_.data(), diag.data(), diag.size(), stream_view_);
      raft::copy(d_inv_diag.data(), inv_diag.data(), inv_diag.size(), stream_view_);
      inv_sqrt_diag.set_scalar(1.0);
      if (n_upper_bounds > 0 || (has_Q && !use_augmented)) { inv_diag.sqrt(inv_sqrt_diag); }
    }

    if (use_augmented) {
      form_augmented(augmented_form_t::reset_for_reuse);
    } else {
      form_adat(false);
    }
    if (settings_.concurrent_halt != nullptr && *settings_.concurrent_halt == 1) { return false; }

    // Drop the last iterate's numeric factor and residual history; keep symbolic analysis.
    has_factorization                      = false;
    has_solve_info                         = false;
    relative_primal_residual_save          = inf;
    relative_dual_residual_save            = inf;
    relative_complementarity_residual_save = inf;
    relative_objective_gap_save            = inf;
    primal_residual_norm_save              = inf;
    dual_residual_norm_save                = inf;
    complementarity_residual_norm_save     = inf;
    handle_ptr->sync_stream();
    return true;
  }

  bool has_cones() const { return cones_.has_value(); }

  cone_data_t<i_t, f_t>& cones()
  {
    cuopt_assert(cones_.has_value(), "second-order cone data is not initialized");
    return *cones_;
  }

  const cone_data_t<i_t, f_t>& cones() const
  {
    cuopt_assert(cones_.has_value(), "second-order cone data is not initialized");
    return *cones_;
  }

  i_t cone_count() const { return has_cones() ? cones_->n_cones : i_t(0); }

  i_t cone_entry_count() const
  {
    return has_cones() ? static_cast<i_t>(cones_->n_cone_entries) : i_t(0);
  }

  i_t cone_start() const { return cone_var_start_; }

  i_t cone_end() const { return cone_start() + cone_entry_count(); }

  bool has_sparse_cones() const { return has_cones() && cones_->n_sparse_cones > 0; }

  i_t augmented_expansion_count() const
  {
    return has_sparse_cones() ? cones().expansion_var_count() : i_t(0);
  }

  i_t augmented_system_size(i_t n, i_t m) const { return n + m + augmented_expansion_count(); }

  bool is_cone_variable(i_t variable) const
  {
    return has_cones() && variable >= cone_start() && variable < cone_end();
  }

  i_t linear_xz_size(std::size_t full_xz_size) const
  {
    return has_cones() ? cone_start() : static_cast<i_t>(full_xz_size);
  }

  f_t complementarity_degree(std::size_t num_primal_variables, i_t num_upper_bounds) const
  {
    const bool has_soc = has_cones();
    f_t degree = static_cast<f_t>(num_primal_variables) + static_cast<f_t>(num_upper_bounds);
    // Direct QP free variables (linear only): no x·z complementarity in the barrier degree.
    degree -= static_cast<f_t>(n_direct_free_linear);
    if (has_soc) {
      degree -= static_cast<f_t>(cone_entry_count());
      degree += static_cast<f_t>(cone_count());
    }
    return degree;
  }

  // build: first call, device CSR and metadata.
  // reset_for_reuse: values only; cone block back to the cold-start matrix.
  // update: values only; cone block from the current Nesterov-Todd scaling.
  enum class augmented_form_t { build, reset_for_reuse, update };

  void form_augmented(augmented_form_t mode = augmented_form_t::update)
  {
    i_t n    = A.n;
    i_t m    = A.m;
    i_t nnzQ = Q.n > 0 ? Q.col_start[n] : 0;

    const bool has_soc     = has_cones();
    const i_t m_c          = cone_entry_count();
    const i_t p            = augmented_expansion_count();
    i_t factorization_size = augmented_system_size(n, m);

    if (mode == augmented_form_t::build) {
      raft::common::nvtx::range scope("Barrier: augmented: device CSR build");

      const size_t n_sparse_cone_entries =
        has_soc && p > 0 ? cones().n_sparse_cone_entries : size_t{0};

      if (has_soc) {
        build_augmented_csr_metadata(cones(), cone_kkt_data_, stream_view_);
      } else {
        cone_kkt_data_.dense_soc_kkt_nnz = 0;
      }

      sparse_cone_views_t<i_t, f_t> cone_views;
      if (has_soc) {
        cone_views.element_cone_ids      = cuopt::make_span(cones().element_cone_ids);
        cone_views.cone_offsets          = cuopt::make_span(cones().cone_offsets);
        cone_views.sparse_cone_ids       = cuopt::make_span(cones().sparse_cone_ids);
        cone_views.sparse_entry_offsets  = cuopt::make_span(cones().sparse_entry_offsets);
        cone_views.n_sparse_cone_entries = cones().n_sparse_cone_entries;
      }

      if (n_sparse_cone_entries > 0) {
        cone_kkt_data_.sparse_Hs_diag.resize(n_sparse_cone_entries, stream_view_);
      }

      const i_t total_nnz =
        build_augmented_csr_on_device(n,
                                      m,
                                      p,
                                      cone_start(),
                                      m_c,
                                      nnzQ,
                                      dual_perturb,
                                      primal_perturb,
                                      device_A_csc_,
                                      device_Q_csc_,
                                      device_AT_csc_,
                                      raft::device_span<const f_t>{d_diag_.data(), d_diag_.size()},
                                      cone_views,
                                      cone_kkt_data_,
                                      d_augmented_diagonal_indices_,
                                      device_augmented,
                                      stream_view_);

      settings_.log.debug("augmented nz %d (gpu build)\n", total_nnz);
      handle_ptr->sync_stream();

#ifdef CHECK_SYMMETRY
      csc_matrix_t<i_t, f_t> augmented_transpose(1, 1, 1);
      augmented.transpose(augmented_transpose);
      settings_.log.printf("Aug nnz %d Aug^T nnz %d\n",
                           augmented.col_start[factorization_size],
                           augmented_transpose.col_start[factorization_size]);
      augmented.check_matrix();
      augmented_transpose.check_matrix();
      csc_matrix_t<i_t, f_t> error(factorization_size, factorization_size, 1);
      add(augmented, augmented_transpose, 1.0, -1.0, error);
      settings_.log.printf("|| Aug - Aug^T ||_1 %e\n", error.norm1());
      cuopt_assert(error.norm1() <= 1e-2, "|| Aug - Aug^T ||_1 > 1e-2");
#endif
    } else {
      const i_t linear_n = has_soc ? cone_start() : n;

      // Refactor: update linear primal diagonals (j < cone_start() for SOCP) with
      // -q_diag - d_j - dual_perturb. Cone Hessian block is overwritten by scatter when has_soc.
      // Direct-free linear vars: d_j = 0 here and D·x = 0 in augmented_multiply so the Q/D part
      // of the diagonal matches the matvec (-q_diag); dual_perturb remains factorization-only.
      thrust::for_each_n(rmm::exec_policy_nosync(handle_ptr->get_stream()),
                         thrust::make_counting_iterator<i_t>(0),
                         linear_n,
                         [span_x             = cuopt::make_span(device_augmented.x),
                          span_diag_indices  = cuopt::make_span(d_augmented_diagonal_indices_),
                          span_q_diag        = cuopt::make_span(d_Q_diag_),
                          span_diag          = cuopt::make_span(d_diag_),
                          dual_perturb_value = dual_perturb] __device__(i_t j) {
                           f_t q_diag    = span_q_diag.size() > 0 ? span_q_diag[j] : 0.0;
                           const f_t d_j = span_diag[j];
                           span_x[span_diag_indices[j]] = -q_diag - d_j - dual_perturb_value;
                         });
      RAFT_CHECK_CUDA(handle_ptr->get_stream().get());

      thrust::for_each_n(rmm::exec_policy_nosync(handle_ptr->get_stream()),
                         thrust::make_counting_iterator<i_t>(n),
                         i_t(m),
                         [span_x               = cuopt::make_span(device_augmented.x),
                          span_diag_indices    = cuopt::make_span(d_augmented_diagonal_indices_),
                          primal_perturb_value = primal_perturb] __device__(i_t j) {
                           span_x[span_diag_indices[j]] = primal_perturb_value;
                         });
      RAFT_CHECK_CUDA(handle_ptr->get_stream().get());

      if (has_soc && mode == augmented_form_t::reset_for_reuse) {
        // Cold initial_point factorizes this diagonal, then the first Newton step
        // rebuilds the Nesterov-Todd Hessian. Zero w and eta so a dense block
        // scatter and the matrix-free product both see that same initial matrix.
        auto stream = handle_ptr->get_stream();
        thrust::fill(rmm::exec_policy_nosync(stream), cones().w.begin(), cones().w.end(), f_t(0));
        thrust::fill(
          rmm::exec_policy_nosync(stream), cones().eta.begin(), cones().eta.end(), f_t(0));
        if (cones().has_sparse_cones()) {
          restore_initial_sparse_cone_block(cones(),
                                            device_augmented.x,
                                            cone_kkt_data_.sparse_Hs_diag,
                                            cone_kkt_data_.sparse_hessian_diag,
                                            cone_kkt_data_.sparse_hessian_Q,
                                            cone_kkt_data_.sparse_exp_v_col,
                                            cone_kkt_data_.sparse_exp_u_col,
                                            cone_kkt_data_.sparse_exp_v_row,
                                            cone_kkt_data_.sparse_exp_u_row,
                                            cone_kkt_data_.sparse_expansion_D,
                                            stream,
                                            dual_perturb);
          RAFT_CHECK_CUDA(stream.get());
        }
        if (cones().n_dense_cones() > 0) {
          scatter_dense_hessian_into_augmented(cones(),
                                               device_augmented.x,
                                               cone_kkt_data_.cone_csr_indices,
                                               cone_kkt_data_.cone_Q_values,
                                               cone_kkt_data_.dense_block_offsets,
                                               cone_kkt_data_.dense_cone_ids,
                                               stream,
                                               dual_perturb);
          RAFT_CHECK_CUDA(stream.get());
        }
      } else if (has_soc) {
        if (cones().has_sparse_cones()) {
          scatter_sparse_hessian_into_augmented(cones(),
                                                device_augmented.x,
                                                cone_kkt_data_.sparse_Hs_diag,
                                                cone_kkt_data_.sparse_hessian_diag,
                                                cone_kkt_data_.sparse_hessian_Q,
                                                cone_kkt_data_.sparse_exp_v_col,
                                                cone_kkt_data_.sparse_exp_u_col,
                                                cone_kkt_data_.sparse_exp_v_row,
                                                cone_kkt_data_.sparse_exp_u_row,
                                                cone_kkt_data_.sparse_expansion_D,
                                                handle_ptr->get_stream(),
                                                dual_perturb);
          RAFT_CHECK_CUDA(handle_ptr->get_stream().get());
        }
        if (cones().n_dense_cones() > 0) {
          scatter_dense_hessian_into_augmented(cones(),
                                               device_augmented.x,
                                               cone_kkt_data_.cone_csr_indices,
                                               cone_kkt_data_.cone_Q_values,
                                               cone_kkt_data_.dense_block_offsets,
                                               cone_kkt_data_.dense_cone_ids,
                                               handle_ptr->get_stream(),
                                               dual_perturb);
          RAFT_CHECK_CUDA(handle_ptr->get_stream().get());
        }
      }
      handle_ptr->sync_stream();
    }
  }

  void form_adat(bool first_call = false)
  {
    handle_ptr->sync_stream();
    raft::common::nvtx::range fun_scope("Barrier: Form ADAT");
    float64_t start_form_adat = tic();
    const i_t m               = AD.m;

    {
      raft::common::nvtx::range scope("Barrier: Form ADAT: restore A");
      // device_A_csc_ holds A's unscaled values and is never written, so when AD == A it is the
      // snapshot; with dense columns removed AD differs and carries its own.
      const f_t* original_values =
        n_dense_columns > 0 ? d_original_A_values.data() : device_A_csc_.x.data();
      raft::copy(device_AD.x.data(), original_values, device_AD.x.size(), handle_ptr->get_stream());
    }
    {
      raft::common::nvtx::range scope("Barrier: Form ADAT: inv_diag prime");
      if (n_dense_columns > 0) {
        // Adjust inv_diag
        d_inv_diag_prime.resize(AD.n, stream_view_);
        // Copy If
        cub::DeviceSelect::Flagged(
          d_flag_buffer.data(),
          flag_buffer_size,
          d_inv_diag.data(),
          thrust::make_transform_iterator(d_cols_to_remove.data(), cuda::std::logical_not<i_t>{}),
          d_inv_diag_prime.data(),
          d_num_flag.data(),
          d_inv_diag.size(),
          stream_view_.get());
        RAFT_CHECK_CUDA(stream_view_.get());
      } else {
        d_inv_diag_prime.resize(inv_diag.size(), stream_view_);
        raft::copy(d_inv_diag_prime.data(), d_inv_diag.data(), inv_diag.size(), stream_view_);
      }
    }

    cuopt_assert(static_cast<i_t>(d_inv_diag_prime.size()) == AD.n,
                 "inv_diag_prime.size() != AD.n");

    {
      raft::common::nvtx::range scope("Barrier: Form ADAT: scale AD");
      thrust::for_each_n(rmm::exec_policy(stream_view_),
                         thrust::make_counting_iterator<i_t>(0),
                         i_t(device_AD.x.size()),
                         [span_x       = cuopt::make_span(device_AD.x),
                          span_scale   = cuopt::make_span(d_inv_diag_prime),
                          span_col_ind = cuopt::make_span(device_AD.col_index)] __device__(i_t i) {
                           span_x[i] *= span_scale[span_col_ind[i]];
                         });
      RAFT_CHECK_CUDA(stream_view_.get());
    }
    if (settings_.concurrent_halt != nullptr && *settings_.concurrent_halt == 1) { return; }
    if (first_call) {
      raft::common::nvtx::range scope("Barrier: Form ADAT: cusparse init");
      // With no dense columns AD == A, so CSC(A^T) is the CSR(A) the SpGEMM needs and
      // device_AT_csc_ is used directly instead of keeping a second copy in device_A.
      const bool own_csr = n_dense_columns > 0;
      const i_t A_rows   = own_csr ? device_A.m : device_AT_csc_.n;
      const i_t A_cols   = own_csr ? device_A.n : device_AT_csc_.m;
      const i_t A_nnz    = own_csr ? device_A.nz_max : device_AT_csc_.nz_max;
      i_t* A_offsets     = own_csr ? device_A.row_start.data() : device_AT_csc_.col_start.data();
      i_t* A_indices     = own_csr ? device_A.j.data() : device_AT_csc_.i.data();
      f_t* A_values      = own_csr ? device_A.x.data() : device_AT_csc_.x.data();
      try {
        if (!cusparse_info_) {
          cusparse_info_ = std::make_unique<cusparse_info_t<i_t, f_t>>(handle_ptr);
        }
        initialize_cusparse_data<i_t, f_t>(handle_ptr,
                                           A_rows,
                                           A_cols,
                                           A_nnz,
                                           A_offsets,
                                           A_indices,
                                           A_values,
                                           device_AD,
                                           device_ADAT,
                                           spgemm_info());
      } catch (const raft::cuda_error& e) {
        settings_.log.printf("Error in initialize_cusparse_data: %s\n", e.what());
        return;
      }
    }
    if (settings_.concurrent_halt != nullptr && *settings_.concurrent_halt == 1) { return; }

    {
      raft::common::nvtx::range scope("Barrier: Form ADAT: ADAT multiply");
      multiply_kernels<i_t, f_t>(handle_ptr, device_ADAT, spgemm_info());
      handle_ptr->sync_stream();
    }

    auto adat_nnz       = device_ADAT.row_start.element(device_ADAT.m, handle_ptr->get_stream());
    float64_t adat_time = toc(start_form_adat);

    if (num_factorizations == 0) {
      settings_.log.printf("ADAT time                   : %.2fs\n", adat_time);
      settings_.log.printf("ADAT nonzeros               : %.2e\n",
                           static_cast<float64_t>(adat_nnz));
      settings_.log.printf(
        "ADAT density                : %.2f\n",
        static_cast<float64_t>(adat_nnz) /
          (static_cast<float64_t>(device_ADAT.m) * static_cast<float64_t>(device_ADAT.m)));
    }
  }

  i_t solve_adat(const dense_vector_t<i_t, f_t>& b, dense_vector_t<i_t, f_t>& x, bool debug = false)
  {
    if (n_dense_columns == 0) {
      // Solve ADAT * x = b
      if (debug) { settings_.log.printf("||b|| = %.16e\n", vector_norm2<i_t, f_t>(b)); }
      i_t solve_status = chol->solve(b, x);
      if (debug) { settings_.log.printf("||x|| = %.16e\n", vector_norm2<i_t, f_t>(x)); }
      return solve_status;
    } else {
      // Use Sherman Morrison followed by PCG

      // ADA^T = A_sparse * D_sparse * A_sparse^T + A_dense * D_dense * A_dense^T
      // Let p be the number of dense columns
      // U = A_dense * D_dense^0.5 is m x p
      // U^T = D_dense^0.5 * A_dense^T is p x m

      // We have that A D A^T *x = b is
      // (A_sparse * D_sparse * A_sparse^T + A_dense * D_dense * A_dense^T) * x = b
      // (A_sparse * D_sparse * A_sparse^T + U * U^T ) * x = b
      // We can write this as the 2x2 system
      //
      // [ A_sparse * D_sparse * A_sparse^T     U ][ x ] = [ b ]
      // [ U^T                                  -I][ y ]   [ 0 ]
      //
      // We can write x = (A_sparse * D_sparse * A_sparse^T)^{-1} * (b - U * y)
      // So U^T * x - y = 0 or
      // U^T * (A_sparse * D_sparse * A_sparse^T)^{-1} * (b - U * y) - y = 0
      // (U^T * (A_sparse * D_sparse * A_sparse^T)^{-1} U + I) * y = U^T * (A_sparse * D_sparse *
      // A_sparse^T)^{-1} * b
      //  H * y = g
      // where H = U^T * (A_sparse * D_sparse * A_sparse^T)^{-1} U + I
      // and g = U^T * (A_sparse * D_sparse * A_sparse^T)^{-1} * b
      // Let (A_sparse * D_sparse * A_sparse^T)* w = b
      // then g = U^T * w
      // Let (A_sparse * D_sparse * A_sparse^T) * M = U
      // then H = U^T * M + I
      //
      // We can use a dense cholesky factorization of H to solve for y

      dense_vector_t<i_t, f_t> w(AD.m);
      const bool debug      = false;
      const bool full_debug = false;
      if (debug) { settings_.log.printf("||b|| = %.16e\n", vector_norm2<i_t, f_t>(b)); }
      i_t solve_status = chol->solve(b, w);
      if (debug) { settings_.log.printf("||w|| = %.16e\n", vector_norm2<i_t, f_t>(w)); }
      if (solve_status != 0) {
        settings_.log.printf("Linear solve failed in Sherman Morrison after ADAT solve\n");
        return solve_status;
      }

      if (!has_solve_info) {
        AD_dense = A_dense;

        // AD_dense = A_dense * D_dense
        dense_vector_t<i_t, f_t> dense_diag(n_dense_columns);
        i_t k = 0;
        for (i_t j : dense_columns) {
          dense_diag[k++] = std::sqrt(inv_diag[j]);
        }
        AD_dense.scale_columns(dense_diag);

        dense_matrix_t<i_t, f_t> M(AD.m, n_dense_columns);
        H.resize(n_dense_columns, n_dense_columns);
        for (i_t k = 0; k < n_dense_columns; k++) {
          dense_vector_t<i_t, f_t> U_col(AD.m);
          // U_col = AD_dense(:, k)
          for (i_t i = 0; i < AD.m; i++) {
            U_col[i] = AD_dense(i, k);
          }
          dense_vector_t<i_t, f_t> M_col(AD.m);
          solve_status = chol->solve(U_col, M_col);
          if (solve_status != 0) { return solve_status; }
          if (settings_.concurrent_halt != nullptr && *settings_.concurrent_halt == 1) {
            return CONCURRENT_HALT_RETURN;
          }
          M.set_column(k, M_col);

          if (debug) {
            dense_vector_t<i_t, f_t> M_residual = U_col;
            matrix_vector_multiply(ADAT, 1.0, M_col, -1.0, M_residual);
            settings_.log.printf(
              "|| A_sparse * D_sparse * A_sparse^T * M(:, k) - AD_dense(:, k) ||_2 = %e\n",
              vector_norm2<i_t, f_t>(M_residual));
          }
        }
        // A_sparse * D_sparse * A_sparse^T * M = U = AD_dense
        // H = AD_dense^T * M
        // AD_dense.transpose_matrix_multiply(1.0, M, 0.0, H);
        for (i_t k = 0; k < n_dense_columns; k++) {
          AD_dense.transpose_multiply(
            1.0, M.values.data() + k * M.m, 0.0, H.values.data() + k * H.m);
          if (settings_.concurrent_halt != nullptr && *settings_.concurrent_halt == 1) {
            return CONCURRENT_HALT_RETURN;
          }
        }

        dense_vector_t<i_t, f_t> e(n_dense_columns);
        e.set_scalar(1.0);
        // H = AD_dense^T * M + I
        H.add_diagonal(e);

        // H = L*L^T
        Hchol.resize(n_dense_columns, n_dense_columns);  // Hcol = L
        H.chol(Hchol);
        has_solve_info = true;
      }

      dense_vector_t<i_t, f_t> g(n_dense_columns);
      // g = D_dense * A_dense^T * w
      AD_dense.transpose_multiply(1.0, w, 0.0, g);

      if (debug) {
        for (i_t k = 0; k < n_dense_columns; k++) {
          for (i_t h = 0; h < n_dense_columns; h++) {
            if (std::abs(H(k, h) - H(h, k)) > 1e-10) {
              settings_.log.printf(
                "H(%d, %d) = %e, H(%d, %d) = %e\n", k, h, H(k, h), h, k, H(h, k));
            }
          }
        }
      }

      dense_vector_t<i_t, f_t> y(n_dense_columns);
      // H *y = g
      // L*L^T * y = g
      // L*u = g
      dense_vector_t<i_t, f_t> u(n_dense_columns);
      Hchol.triangular_solve(g, u);
      // L^T y = u
      Hchol.triangular_solve_transpose(u, y);

      if (debug) {
        dense_vector_t<i_t, f_t> H_residual = g;
        H.matrix_vector_multiply(1.0, y, -1.0, H_residual);
        settings_.log.printf("|| H * y - g ||_2 = %e\n", vector_norm2<i_t, f_t>(H_residual));
      }

      // x = (A_sparse * D_sparse * A_sparse^T)^{-1} * (b - U * y)
      // v = U *y = AD_dense * y
      dense_vector_t<i_t, f_t> v(AD.m);
      AD_dense.matrix_vector_multiply(1.0, y, 0.0, v);

      // v = b - U*y
      v.axpy(1.0, b, -1.0);

      // A_sparse * D_sparse * A_sparse^T * x = v
      solve_status = chol->solve(v, x);
      if (solve_status != 0) { return solve_status; }

      if (debug) {
        dense_vector_t<i_t, f_t> solve_residual = v;
        matrix_vector_multiply(ADAT, 1.0, x, -1.0, solve_residual);
        settings_.log.printf("|| A_sparse * D * A_sparse^T * x - v ||_2 = %e\n",
                             vector_norm2<i_t, f_t>(solve_residual));
      }

      if (debug) {
        // Check U^T * x - y = 0;
        dense_vector_t<i_t, f_t> residual_2 = y;
        AD_dense.transpose_multiply(1.0, x, -1.0, residual_2);
        settings_.log.printf("|| U^T * x - y ||_2 = %e\n", vector_norm2<i_t, f_t>(residual_2));
      }

      if (debug) {
        // Check A_sparse * D_sparse * A_sparse^T * x  + U * y = b
        dense_vector_t<i_t, f_t> residual_1 = b;
        AD_dense.matrix_vector_multiply(1.0, y, -1.0, residual_1);
        matrix_vector_multiply(ADAT, 1.0, x, 1.0, residual_1);
        settings_.log.printf("|| A_sparse * D_sparse * A_sparse^T * x + U * y - b ||_2 = %e\n",
                             vector_norm2<i_t, f_t>(residual_1));
      }

      if (full_debug && debug) {
        csc_matrix_t<i_t, f_t> A_full_D = A;
        A_full_D.scale_columns(inv_diag);

        csc_matrix_t<i_t, f_t> A_full_D_T(A_full_D.n, A_full_D.m, 1);
        A_full_D.transpose(A_full_D_T);

        csc_matrix_t<i_t, f_t> ADAT_full(AD.m, AD.m, 1);
        multiply(A, A_full_D_T, ADAT_full);

        f_t max_error = 0.0;
        for (i_t i = 0; i < AD.m; i++) {
          dense_vector_t<i_t, f_t> ei(AD.m);
          ei.set_scalar(0.0);
          ei[i] = 1.0;

          dense_vector_t<i_t, f_t> u(AD.m);

          matrix_vector_multiply(ADAT_full, 1.0, ei, 0.0, u);

          adat_multiply(-1.0, ei, 1.0, u);

          max_error = std::max(max_error, vector_norm2<i_t, f_t>(u));
        }
        settings_.log.printf("|| ADAT(e_i) - ADA^T * e_i ||_2 = %e\n", max_error);
      }

      if (debug) {
        dense_matrix_t<i_t, f_t> UUT(AD.m, AD.m);

        for (i_t i = 0; i < AD.m; i++) {
          dense_vector_t<i_t, f_t> ei(AD.m);
          ei.set_scalar(0.0);
          ei[i] = 1.0;

          dense_vector_t<i_t, f_t> UTei(n_dense_columns);
          AD_dense.transpose_multiply(1.0, ei, 0.0, UTei);

          dense_vector_t<i_t, f_t> U_col(AD.m);
          AD_dense.matrix_vector_multiply(1.0, UTei, 0.0, U_col);

          UUT.set_column(i, U_col);
        }

        csc_matrix_t<i_t, f_t> A_dense_csc = A;
        A_dense_csc.remove_columns(sparse_mark);

        std::vector<f_t> inv_diag_prime(n_dense_columns);
        i_t k = 0;
        for (i_t j : dense_columns) {
          inv_diag_prime[k++] = std::sqrt(inv_diag[j]);
        }
        A_dense_csc.scale_columns(inv_diag_prime);

        csc_matrix_t<i_t, f_t> AT_dense_transpose(1, 1, 1);
        A_dense_csc.transpose(AT_dense_transpose);

        csc_matrix_t<i_t, f_t> ADAT_dense_csc(AD.m, AD.m, 1);
        multiply(A_dense_csc, AT_dense_transpose, ADAT_dense_csc);

        dense_matrix_t<i_t, f_t> ADAT_dense(AD.m, AD.m);
        for (i_t k = 0; k < AD.m; k++) {
          ADAT_dense.from_sparse(ADAT_dense_csc, k, k);
        }

        f_t max_error = 0.0;
        for (i_t i = 0; i < AD.m; i++) {
          for (i_t j = 0; j < AD.m; j++) {
            f_t ij_error = std::abs(ADAT_dense(i, j) - UUT(i, j));
            max_error    = std::max(max_error, ij_error);
          }
        }

        settings_.log.printf("|| ADAT_dense - UUT ||_2 = %e\n", max_error);

        csc_matrix_t<i_t, f_t> A_sparse = A;
        std::vector<i_t> remove_dense(A.n, 0);
        for (i_t k : dense_columns) {
          remove_dense[k] = 1;
        }
        A_sparse.remove_columns(remove_dense);

        std::vector<f_t> inv_diag_sparse(A.n - n_dense_columns);
        i_t new_j = 0;
        for (i_t j = 0; j < A.n; j++) {
          if (cols_to_remove[j]) { continue; }
          inv_diag_sparse[new_j++] = std::sqrt(inv_diag[j]);
        }
        A_sparse.scale_columns(inv_diag_sparse);

        csc_matrix_t<i_t, f_t> AT_sparse_transpose(1, 1, 1);
        A_sparse.transpose(AT_sparse_transpose);

        csc_matrix_t<i_t, f_t> ADAT_sparse(AD.m, AD.m, 1);
        multiply(A_sparse, AT_sparse_transpose, ADAT_sparse);

        csc_matrix_t<i_t, f_t> error(AD.m, AD.m, 1);
        add(ADAT_sparse, ADAT, 1.0, -1.0, error);

        settings_.log.printf("|| ADAT_sparse - ADAT ||_1 = %e\n", error.norm1());

        csc_matrix_t<i_t, f_t> ADAT_test(AD.m, AD.m, 1);
        add(ADAT_sparse, ADAT_dense_csc, 1.0, 1.0, ADAT_test);

        csc_matrix_t<i_t, f_t> ADAT_all_columns(AD.m, AD.m, 1);
        csc_matrix_t<i_t, f_t> AT_all_columns(AD.n, AD.m, 1);
        A.transpose(AT_all_columns);
        csc_matrix_t<i_t, f_t> A_scaled = A;
        A_scaled.scale_columns(inv_diag);
        multiply(A_scaled, AT_all_columns, ADAT_all_columns);

        csc_matrix_t<i_t, f_t> error2(AD.m, AD.m, 1);
        add(ADAT_test, ADAT_all_columns, 1.0, -1.0, error2);

        int64_t large_nz = 0;
        for (i_t j = 0; j < AD.m; j++) {
          i_t col_start = error2.col_start[j];
          i_t col_end   = error2.col_start[j + 1];
          for (i_t p = col_start; p < col_end; p++) {
            if (std::abs(error2.x[p]) > 1e-6) {
              large_nz++;
              settings_.log.printf(
                "large_nz (%d,%d) %e. m %d\n", error2.i[p], j, error2.x[p], AD.m);
            }
          }
        }

        settings_.log.printf(
          "|| A_sparse * D_sparse * A_sparse^T + A_dense * D_dense * A_dense^T - ADAT ||_1 = %e "
          "nz "
          "%e large_nz %ld\n",
          error2.norm1(),
          static_cast<f_t>(error2.col_start[AD.m]),
          large_nz);
      }

      if (full_debug && debug) {
        f_t max_error     = 0.0;
        f_t max_row_error = 0.0;
        for (i_t i = 0; i < AD.m; i++) {
          dense_vector_t<i_t, f_t> ei(AD.m);
          ei.set_scalar(0.0);
          ei[i] = 1.0;

          dense_vector_t<i_t, f_t> VTei(n_dense_columns);
          AD_dense.transpose_multiply(1.0, ei, 0.0, VTei);

          f_t row_error = 0.0;
          for (i_t k = 0; k < n_dense_columns; k++) {
            i_t j = dense_columns[k];
            row_error += std::abs(VTei[k] - AD_dense(i, k));
          }
          if (row_error > 1e-10) { settings_.log.printf("row_error %d = %e\n", i, row_error); }
          max_row_error = std::max(max_row_error, row_error);

          dense_vector_t<i_t, f_t> u(AD.m);
          A_dense.matrix_vector_multiply(1.0, VTei, 0.0, u);

          matrix_vector_multiply(ADAT, 1.0, ei, 1.0, u);

          adat_multiply(-1.0, ei, 1.0, u);

          max_error = std::max(max_error, vector_norm2<i_t, f_t>(u));
        }
        settings_.log.printf(
          "|| (A_sparse * D_sparse * A_sparse^T + U * V^T) * e_i - ADA^T * e_i ||_2 = %e\n",
          max_error);
      }

      if (debug) {
        dense_vector_t<i_t, f_t> total_residual = b;
        adat_multiply(1.0, x, -1.0, total_residual);
        settings_.log.printf("|| A * D * A^T * x - b ||_2 = %e\n",
                             vector_norm2<i_t, f_t>(total_residual));
      }

      // Now do some rounds of PCG
      const bool do_pcg = true;
      if (do_pcg) {
        struct op_t {
          const iteration_data_t* self;
          op_t(const iteration_data_t* s) : self(s) {}
          void a_multiply(f_t alpha,
                          const dense_vector_t<i_t, f_t>& x,
                          f_t beta,
                          dense_vector_t<i_t, f_t>& y) const
          {
            self->adat_multiply(alpha, x, beta, y);
          }
          void m_solve(const dense_vector_t<i_t, f_t>& b, dense_vector_t<i_t, f_t>& x) const
          {
            self->chol->solve(b, x);
          }
        } op(this);
        preconditioned_conjugate_gradient(op, settings_, b, 1e-9, x);
      }

      return solve_status;
    }
  }

  i_t gpu_solve_adat(rmm::device_uvector<f_t>& d_b, rmm::device_uvector<f_t>& d_x)
  {
    if (n_dense_columns == 0) {
      // Solve ADAT * x = b
      return chol->solve(d_b, d_x);
    } else {
      raft::copy(inv_diag.data(), d_inv_diag.data(), d_inv_diag.size(), stream_view_);
      stream_view_.sync();
      dense_vector_t<i_t, f_t> b = host_copy(d_b, stream_view_);
      dense_vector_t<i_t, f_t> x = host_copy(d_x, stream_view_);

      i_t out = solve_adat(b, x);

      d_b.resize(b.size(), stream_view_);
      raft::copy(d_b.data(), b.data(), b.size(), stream_view_);
      d_x.resize(x.size(), stream_view_);
      raft::copy(d_x.data(), x.data(), x.size(), stream_view_);
      stream_view_.sync();  // host x can go out of scope before copy finishes

      return out;
    }
  }

  void restore_saved_iterate()
  {
    x = x_save;
    y = y_save;
    z = z_save;
    v = v_save;
    w = w_save;
  }

  void to_solution(const lp_problem_t<i_t, f_t>& lp,
                   i_t iterations,
                   f_t objective,
                   f_t user_objective,
                   f_t primal_residual,
                   cusparse_view_t<i_t, f_t>& cusparse_view,
                   lp_solution_t<i_t, f_t>& solution)
  {
    solution.x = copy(x);
    solution.y = y;
    dense_vector_t<i_t, f_t> z_tilde(z.size());
    scatter_upper_bounds(v, z_tilde);
    z_tilde.axpy(1.0, z, -1.0);
    solution.z = z_tilde;

    dense_vector_t<i_t, f_t> dual_res = z_tilde;
    dual_res.axpy(-1.0, lp.objective, 1.0);
    cusparse_view.transpose_spmv(1.0, solution.y, 1.0, dual_res);
    if (Q.n > 0) { matrix_vector_multiply(Q, -1.0, x, 1.0, dual_res); }
    f_t dual_residual_norm = vector_norm_inf<i_t, f_t>(dual_res, stream_view_);
#ifdef PRINT_INFO
    settings_.log.printf("Solution Dual residual: %e\n", dual_residual_norm);
#endif

    solution.iterations         = iterations;
    solution.objective          = objective;
    solution.user_objective     = user_objective;
    solution.l2_primal_residual = primal_residual;
    solution.l2_dual_residual   = dual_residual_norm;
  }

  void find_dense_columns(const csc_matrix_t<i_t, f_t>& A,
                          const simplex_solver_settings_t<i_t, f_t>& settings,
                          std::vector<i_t>& columns_to_remove,
                          i_t& n_dense_rows,
                          i_t& max_row_nz,
                          f_t& estimated_nz_AAT)
  {
    f_t start_column_density = tic();
    const i_t m              = A.m;
    const i_t n              = A.n;

    // Quick return if the problem is small
    if (m < 500) { return; }

    // The goal of this function is to find a set of dense columns in A
    // If a column of A is (partially) dense, it will cause A*A^T to be completely full.
    //
    // We can write A*A^T = sum_j A(:, j) * A(:, j)^T
    // We can split A*A^T into two parts
    // A*A^T =  sum_{j such that A(:, j) is sparse} A(:, j) * A(:, j)^T
    //        + sum_{j such that A(:, j) is dense} A(:, j) * A(:, j)^T
    // We call the first term A_sparse * A_sparse^T and the second term A_dense * A_dense^T
    //
    // We can then perform a sparse factorization of A_sparse * A_sparse^T
    // And use Schur complement techniques to extend this to allow us to solve with all of A*A^T

    // Thus, our goal is to find the columns that add the largest number of nonzeros to A*A^T
    // It is too expensive for us to compute the exact sparsity pattern that each column of A
    // contributes to A*A^T. Instead, we will use a heuristic method to estimate this.
    // This function roughly follows the approach taken in the paper:
    //
    //
    //  Meszaros, C. Detecting "dense" columns in interior point methods for linear programs.
    //  Comput Optim Appl 36, 309-320 (2007). https://doi.org/10.1007/s10589-006-9008-6
    //
    // But the reason for this detailed comment is to explain what the algorithm
    // given in the paper is doing.
    //
    // A loose upper bound is that column j contributes  |A(:, j) |^2 nonzeros to A*A^T
    // However, this upper bound assumes that each column of A is independent, when in
    // fact there is overlap in the sparsity pattern of A(:, j_1) and A(:, j_2)
    //
    //
    // Sort the columns of A according to their number of nonzeros
    std::vector<i_t> column_nz(n);
    i_t max_col_nz = 0;
    for (i_t j = 0; j < n; j++) {
      column_nz[j] = A.col_start[j + 1] - A.col_start[j];
      max_col_nz   = std::max(column_nz[j], max_col_nz);
    }
    if (max_col_nz < 100) { return; }  // Quick return if all columns of A have few nonzeros
    std::vector<i_t> column_nz_permutation(n);
    std::iota(column_nz_permutation.begin(), column_nz_permutation.end(), 0);
    std::sort(column_nz_permutation.begin(),
              column_nz_permutation.end(),
              [&column_nz](i_t i, i_t j) { return column_nz[i] < column_nz[j]; });
    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }

    // We then compute the exact sparsity pattern for columns of A whose where
    // the number of nonzeros is less than a threshold. This part can be done
    // quickly given that each column has only a few nonzeros. We will approximate
    // the effect of the dense columns a little later.

    const i_t threshold = 300;

    // Let C = A * A^T, the kth column of C is given by
    //
    // C(:, k) = A * A^T(:, k)
    //         = A * A(k, :)^T
    //         = sum_{j=1}^n A(:, j) * A(k, j)
    //         = sum_{j : A(k, j) != 0} A(:, j) * A(k, j)
    //
    // Thus we can compute the sparsity pattern associated with
    // the kth column of C by maintaining a single array of size m
    // and adding entries into that array as we traverse different
    // columns A(:, j)

    std::vector<i_t> mark(m, 0);

    // We will compute two arrays
    std::vector<i_t> column_count(m, 0);  // column_count[k] = number of nonzeros in C(:, k)
    std::vector<int64_t> delta_nz(n, 0);  // delta_nz[j] = additional fill in C due to A(:, j)

    // Note that we need to find j such that A(k, j) != 0.
    // The best way to do that is to have A stored in CSR format.
    csr_matrix_t<i_t, f_t> A_row(0, 0, 0);
    A.to_compressed_row(A_row);
    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }

    std::vector<i_t> histogram(m + 1, 0);
    for (i_t j = 0; j < n; j++) {
      const i_t col_nz_j = A.col_start[j + 1] - A.col_start[j];
      cuopt_assert(col_nz_j <= m, "Column nonzero count exceeds histogram size");
      histogram[col_nz_j]++;
    }
#ifdef HISTOGRAM
    settings.log.printf("Col Nz  # cols\n");
    for (i_t k = 0; k < m; k++) {
      if (histogram[k] > 0) { settings.log.printf("%6d %6d\n", k, histogram[k]); }
    }
    settings.log.printf("\n");
#endif

    std::vector<i_t> row_nz(m, 0);
    for (i_t j = 0; j < n; j++) {
      const i_t col_start = A.col_start[j];
      const i_t col_end   = A.col_start[j + 1];
      for (i_t p = col_start; p < col_end; p++) {
        row_nz[A.i[p]]++;
      }
    }

    std::vector<i_t> histogram_row(n + 1, 0);
    max_row_nz = 0;
    for (i_t k = 0; k < m; k++) {
      cuopt_assert(row_nz[k] <= n, "Row nonzero count exceeds histogram_row size");
      histogram_row[row_nz[k]]++;
      max_row_nz = std::max(max_row_nz, row_nz[k]);
    }
#ifdef HISTOGRAM
    settings.log.printf("Row Nz  # rows\n");
    for (i_t k = 0; k < n; k++) {
      if (histogram_row[k] > 0) { settings.log.printf("%6d %6d\n", k, histogram_row[k]); }
    }
#endif

    n_dense_rows = 0;
    for (i_t k = 0; k < m; k++) {
      if (row_nz[k] > .1 * n) { n_dense_rows++; }
    }

    for (i_t k = 0; k < m; k++) {
      // The nonzero pattern of C(:, k) will be those entries with mark[i] = k
      const i_t row_start = A_row.row_start[k];
      const i_t row_end   = A_row.row_start[k + 1];
      for (i_t p = row_start; p < row_end; p++) {
        const i_t j = A_row.j[p];
        int64_t fill =
          0;  // This will hold the additional fill coming from A(:, j) in the current pass
        const i_t col_start = A.col_start[j];
        const i_t col_end   = A.col_start[j + 1];
        const i_t col_nz_j  = col_end - col_start;
        // settings.log.printf("col_nz_j %6d j %6d\n", col_nz_j, j);
        if (col_nz_j > threshold) { continue; }  // Skip columns above the threshold
        for (i_t q = col_start; q < col_end; q++) {
          const i_t i = A.i[q];
          // settings.log.printf("A(%d, %d) i %6d mark[%d] = %6d =? %6d\n", i, j, i, i, mark[i],
          // k);
          if (mark[i] != k) {  // We have generated some fill in C(:, k)
            mark[i] = k;
            fill++;
            // settings.log.printf("Fill %6d %6d\n", k, i);
          }
        }
        column_count[k] += fill;  // Add in the contributions from A(:, j) to C(:, k). Since fill
                                  // will be zeroed at next iteration.
        delta_nz[j] +=
          fill;  // Capture contributions from A(:, j). j will be encountered multiple times
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
    }

    int64_t sparse_nz_C = 0;
    for (i_t j = 0; j < n; j++) {
      sparse_nz_C += delta_nz[j];
    }
#ifdef PRINT_INFO
    settings.log.printf("Sparse nz AAT %e\n", static_cast<f_t>(sparse_nz_C));
#endif

    // Now we estimate the fill in C due to the dense columns
    i_t num_estimated_columns = 0;
    for (i_t k = 0; k < n; k++) {
      const i_t j = column_nz_permutation[k];  // We want to traverse columns in order of
                                               // increasing number of nonzeros
      const i_t col_nz_j = A.col_start[j + 1] - A.col_start[j];
      if (col_nz_j <= threshold) { continue; }
      num_estimated_columns++;
      // This column will contribute A(:, j) * A(: j)^T to C
      // The columns of C that will be affected are k such that A(k, j) ! = 0
      const i_t col_start = A.col_start[j];
      const i_t col_end   = A.col_start[j + 1];
      for (i_t q = col_start; q < col_end; q++) {
        const i_t k = A.i[q];
        // The max possible fill in C(:, k) is | A(:, j) |
        f_t max_possible = static_cast<f_t>(col_nz_j);
        // But if the C(:, k) = m, i.e the column is already full, there will be no fill.
        // So we use the following heuristic
        const f_t fraction_filled = 1.0 * static_cast<f_t>(column_count[k]) / static_cast<f_t>(m);
        f_t fill_estimate         = max_possible * (1.0 - fraction_filled);
        column_count[k] =
          std::min(m,
                   column_count[k] +
                     static_cast<i_t>(fill_estimate));  // Capture the estimated fill to C(:, k)
        delta_nz[j] = std::min(
          static_cast<int64_t>(m) * static_cast<int64_t>(m),
          delta_nz[j] + static_cast<int64_t>(
                          fill_estimate));  // Capture the estimated fill associated with column j
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }
    }

    int64_t estimated_nz_C = 0;
    for (i_t i = 0; i < m; i++) {
      estimated_nz_C += static_cast<int64_t>(column_count[i]);
    }
#ifdef PRINT_INFO
    settings.log.printf("Estimated nz AAT %e\n", static_cast<f_t>(estimated_nz_C));
#endif
    estimated_nz_AAT = static_cast<f_t>(estimated_nz_C);

    // Sort the columns of A according to their additional fill
    std::vector<i_t> permutation(n);
    std::iota(permutation.begin(), permutation.end(), 0);
    std::sort(permutation.begin(), permutation.end(), [&delta_nz](i_t i, i_t j) {
      return delta_nz[i] < delta_nz[j];
    });
    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) { return; }

    // Now we make a forward pass and compute the number of nonzeros in C
    // assuming we had included column j
    std::vector<f_t> cumulative_nonzeros(n, 0.0);
    int64_t nnz_C = 0;
    for (i_t k = 0; k < n; k++) {
      const i_t j = permutation[k];
      // settings.log.printf("Column %6d delta nz %d\n", j, delta_nz[j]);
      nnz_C += delta_nz[j];
      cumulative_nonzeros[k] = static_cast<f_t>(nnz_C);
#ifdef PRINT_INFO
      if (n - k < 10) {
        settings.log.printf("Cumulative nonzeros %ld %6.2e k %6d delta nz %ld col %6d\n",
                            nnz_C,
                            cumulative_nonzeros[k],
                            k,
                            delta_nz[j],
                            j);
      }
#endif
    }
#ifdef PRINT_INFO
    settings.log.printf("Cumulative nonzeros %ld %6.2e\n", nnz_C, cumulative_nonzeros[n - 1]);
#endif

    // Forward pass again to pick up the dense columns
    columns_to_remove.reserve(n);
    f_t total_nz_estimate = cumulative_nonzeros[n - 1];
    for (i_t k = 1; k < n; k++) {
      const i_t j     = permutation[k];
      i_t col_nz      = A.col_start[j + 1] - A.col_start[j];
      f_t delta_nz_j  = std::max(static_cast<f_t>(col_nz * col_nz),
                                cumulative_nonzeros[k] - cumulative_nonzeros[k - 1]);
      const f_t ratio = delta_nz_j / total_nz_estimate;
      if (ratio > .01) {
#ifdef DEBUG
        settings.log.printf(
          "Column: nz %10d cumulative nz %6.2e estimated delta nz %6.2e percent %.2f col %6d\n",
          col_nz,
          cumulative_nonzeros[k],
          delta_nz_j,
          ratio,
          j);
#endif
        columns_to_remove.push_back(j);
      }
    }
  }

  template <typename AllocatorA, typename AllocatorB>
  void scatter_upper_bounds(const dense_vector_t<i_t, f_t, AllocatorA>& y,
                            dense_vector_t<i_t, f_t, AllocatorB>& z)
  {
    if (n_upper_bounds > 0) {
      for (i_t k = 0; k < n_upper_bounds; k++) {
        i_t j = upper_bounds[k];
        z[j]  = y[k];
      }
    }
  }

  template <typename AllocatorA, typename AllocatorB>
  void gather_upper_bounds(const std::vector<f_t, AllocatorA>& z, std::vector<f_t, AllocatorB>& y)
  {
    if (n_upper_bounds > 0) {
      for (i_t k = 0; k < n_upper_bounds; k++) {
        i_t j = upper_bounds[k];
        y[k]  = z[j];
      }
    }
  }

  // v = alpha * A * Dinv * A^T * y + beta * v
  void gpu_adat_multiply(f_t alpha,
                         const rmm::device_uvector<f_t>& y,
                         pdlp::cusparse_dn_vec_descr_view cusparse_y,

                         f_t beta,
                         rmm::device_uvector<f_t>& v,
                         pdlp::cusparse_dn_vec_descr_view cusparse_v,
                         rmm::device_uvector<f_t>& u,
                         pdlp::cusparse_dn_vec_descr_view cusparse_u,
                         cusparse_view_t<i_t, f_t>& cusparse_view,
                         const rmm::device_uvector<f_t>& d_inv_diag) const
  {
    raft::common::nvtx::range fun_scope("Barrier: gpu_adat_multiply");

    const i_t m = A.m;
    const i_t n = A.n;

    cuopt_assert(static_cast<i_t>(y.size()) == m, "adat_multiply: y.size() != m");
    cuopt_assert(static_cast<i_t>(v.size()) == m, "adat_multiply: v.size() != m");

    // v = alpha * A * Dinv * A^T * y + beta * v

    // u = A^T * y

    cusparse_view.transpose_spmv(1.0, cusparse_y, 0.0, cusparse_u);

    // u = Dinv * u
    cub::DeviceTransform::Transform(cuda::std::make_tuple(u.data(), d_inv_diag.data()),
                                    u.data(),
                                    u.size(),
                                    cuda::std::multiplies<>{},
                                    stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());

    // y = alpha * A * w + beta * v = alpha * A * Dinv * A^T * y + beta * v
    cusparse_view.spmv(alpha, cusparse_u, beta, cusparse_v);
  }

  // v = alpha * A * Dinv * A^T * y + beta * v. Simple interface (plain device vectors,
  // no pre-built cusparse descriptors) so it can be used as the `a_multiply` callback of
  // the generic iterative-refinement operator for the ADAT (non-augmented) solve path.
  void gpu_adat_multiply_simple(f_t alpha,
                                const rmm::device_uvector<f_t>& y,
                                f_t beta,
                                rmm::device_uvector<f_t>& v)
  {
    const i_t n = A.n;
    rmm::device_uvector<f_t> u(n, stream_view_);
    cusparse_view_.transpose_spmv(1.0, y, 0.0, u);
    cub::DeviceTransform::Transform(cuda::std::make_tuple(u.data(), d_inv_diag.data()),
                                    u.data(),
                                    u.size(),
                                    cuda::std::multiplies<>{},
                                    stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
    cusparse_view_.spmv(alpha, u, beta, v);
  }

  // v = alpha * A * Dinv * A^T * y + beta * v
  void adat_multiply(f_t alpha,
                     const dense_vector_t<i_t, f_t>& y,
                     f_t beta,
                     dense_vector_t<i_t, f_t>& v,
                     bool debug = false) const
  {
    const i_t m = A.m;
    const i_t n = A.n;

    cuopt_assert(static_cast<i_t>(y.size()) == m, "adat_multiply: y.size() != m");
    cuopt_assert(static_cast<i_t>(v.size()) == m, "adat_multiply: v.size() != m");

    // v = alpha * A * Dinv * A^T * y + beta * v

    // u = A^T * y
    dense_vector_t<i_t, f_t> u(n);
    matrix_transpose_vector_multiply(A, 1.0, y, 0.0, u);
    if (debug) { printf("||u|| = %.16e\n", vector_norm2<i_t, f_t>(u)); }

    // w = Dinv * u
    dense_vector_t<i_t, f_t> w(n);
    inv_diag.pairwise_product(u, w);
    if (debug) { printf("||inv_diag|| = %.16e\n", vector_norm2<i_t, f_t>(inv_diag)); }

    // v = alpha * A * w + beta * v = alpha * A * Dinv * A^T * y + beta * v
    matrix_vector_multiply(A, alpha, w, beta, v);
    if (debug) {
      printf("||A|| = %.16e\n", vector_norm2<i_t, f_t>(A.x));
      printf("||w|| = %.16e\n", vector_norm2<i_t, f_t>(w));
      printf("||v|| = %.16e\n", vector_norm2<i_t, f_t>(v));
    }
  }

  template <typename T>
  struct axpy_op {
    T alpha;
    T beta;
    __host__ __device__ T operator()(T x, T y) const { return alpha * x + beta * y; }
  };

  // y <- alpha * Augmented * x + beta * y
  void augmented_multiply(f_t alpha,
                          const rmm::device_uvector<f_t>& x,
                          f_t beta,
                          rmm::device_uvector<f_t>& y)
  {
    raft::common::nvtx::range fun_scope("Barrier: augmented_multiply");
    const i_t m        = A.m;
    const i_t n        = A.n;
    const bool has_soc = has_cones();
    const i_t p        = augmented_expansion_count();
    const i_t sys_size = augmented_system_size(n, m);
    cuopt_assert(static_cast<i_t>(x.size()) >= sys_size, "augmented_multiply: x too small");
    cuopt_assert(static_cast<i_t>(y.size()) >= sys_size, "augmented_multiply: y too small");

    const i_t linear_n    = has_soc ? cone_start() : n;
    const i_t vector_size = std::max(n, std::max(m, p));
    if (vector_size == 0) { return; }
    const i_t blocks = (vector_size + 255) / 256;
    prepare_augmented_matvec<i_t, f_t><<<blocks, 256, 0, stream_view_.get()>>>(
      raft::device_span<const f_t>(x.data(), sys_size),
      raft::device_span<const f_t>(y.data(), sys_size),
      raft::device_span<const f_t>(d_diag_.data(), n),
      raft::device_span<const i_t>(d_is_direct_free_linear_.data(), n),
      raft::device_span<f_t>(d_aug_x1_.data(), n),
      raft::device_span<f_t>(d_aug_x2_.data(), m),
      raft::device_span<f_t>(d_aug_y1_.data(), n),
      raft::device_span<f_t>(d_aug_y2_.data(), m),
      raft::device_span<f_t>(d_r1_.data(), n),
      raft::device_span<f_t>(d_aug_y_exp_.data(), p),
      raft::device_span<f_t>(d_aug_y_exp_orig_.data(), p),
      linear_n);
    RAFT_CHECK_CUDA(stream_view_.get());

    // r1 <- D * x_1 + H x_1 on cone rows
    // (dense cones: explicit dense H block; sparse cones: rank-2 expansion, which adds
    //  Hs_diag .* x_cone to r1 here and writes the expansion rows into d_aug_y_exp_)
    if (has_soc) {
      raft::common::nvtx::range scope("Barrier: augmented_multiply: cone Hessian (H * x1)");
      const i_t m_c = cone_entry_count();
      if (cones().has_sparse_cones()) {
        launch_sparse_augmented_matvec(
          raft::device_span<const f_t>(x.data(), x.size()),
          raft::device_span<f_t>(d_r1_.data(), d_r1_.size()),
          raft::device_span<f_t>(d_aug_y_exp_.data(), d_aug_y_exp_.size()),
          cones(),
          raft::device_span<const f_t>(cone_kkt_data_.sparse_Hs_diag.data(),
                                       cone_kkt_data_.sparse_Hs_diag.size()),
          cone_start(),
          n,
          m,
          handle_ptr->get_stream());
        RAFT_CHECK_CUDA(stream_view_.get());
      }
      if (cones().n_dense_cones() > 0) {
        launch_dense_hessian_matvec(
          raft::device_span<const f_t>(d_aug_x1_.data() + cone_start(), m_c),
          cones(),
          raft::device_span<f_t>(d_r1_.data() + cone_start(), m_c),
          stream_view_);
        RAFT_CHECK_CUDA(stream_view_.get());
      }
    }

    // r1 <- Q x1 + D x1 + H x1  (cone: same H as above)
    if (Q.n > 0) {
      raft::common::nvtx::range scope("Barrier: augmented_multiply: Q * x1");
      // matrix_vector_multiply(Q, 1.0, x1, 1.0, r1);
      cusparse_Q_view_.spmv(1.0, d_aug_x1_, 1.0, d_r1_);
    }

    {
      raft::common::nvtx::range scope("Barrier: augmented_multiply: A products (A^T x2, A x1)");
      // y1 <- - alpha * r1 + beta * y1
      // flip the sign of r1 = (Q x1 + D x1 + H x1)
      axpy(-alpha, d_r1_.data(), beta, d_aug_y1_.data(), d_aug_y1_.data(), n, stream_view_);

      // matrix_transpose_vector_multiply(A, alpha, x2, 1.0, y1);
      cusparse_view_.transpose_spmv(alpha, d_aug_x2_, 1.0, d_aug_y1_);
      // y2 <- alpha ( A*x) + beta * y2
      // matrix_vector_multiply(A, alpha, x1, beta, y2);
      cusparse_view_.spmv(alpha, d_aug_x1_, beta, d_aug_y2_);
    }

    finish_augmented_matvec<i_t, f_t><<<blocks, 256, 0, stream_view_.get()>>>(
      raft::device_span<f_t>(y.data(), sys_size),
      raft::device_span<const f_t>(d_aug_y1_.data(), n),
      raft::device_span<const f_t>(d_aug_y2_.data(), m),
      raft::device_span<const f_t>(d_aug_y_exp_.data(), p),
      raft::device_span<const f_t>(d_aug_y_exp_orig_.data(), p),
      alpha,
      beta);
    RAFT_CHECK_CUDA(stream_view_.get());
  }

  void augmented_multiply(f_t alpha,
                          const dense_vector_t<i_t, f_t>& x,
                          f_t beta,
                          dense_vector_t<i_t, f_t>& y)
  {
    rmm::device_uvector<f_t> d_x(x.size(), handle_ptr->get_stream());
    raft::copy(d_x.data(), x.data(), x.size(), handle_ptr->get_stream());
    rmm::device_uvector<f_t> d_y(y.size(), handle_ptr->get_stream());
    raft::copy(d_y.data(), y.data(), y.size(), handle_ptr->get_stream());
    augmented_multiply(alpha, d_x, beta, d_y);
    raft::copy(y.data(), d_y.data(), y.size(), handle_ptr->get_stream());
    handle_ptr->sync_stream();
  }

  raft::handle_t const* handle_ptr;
  i_t n_upper_bounds;
  dense_vector_t<i_t, i_t> upper_bounds;
  dense_vector_t<i_t, f_t> c;
  dense_vector_t<i_t, f_t> b;

  dense_vector_t<i_t, f_t> w;
  dense_vector_t<i_t, f_t> x;
  dense_vector_t<i_t, f_t> y;
  dense_vector_t<i_t, f_t> v;
  dense_vector_t<i_t, f_t> z;

  dense_vector_t<i_t, f_t> w_save;
  dense_vector_t<i_t, f_t> x_save;
  dense_vector_t<i_t, f_t> y_save;
  dense_vector_t<i_t, f_t> v_save;
  dense_vector_t<i_t, f_t> z_save;
  f_t relative_primal_residual_save;
  f_t relative_dual_residual_save;
  f_t relative_complementarity_residual_save;
  f_t relative_objective_gap_save;
  f_t primal_residual_norm_save;
  f_t dual_residual_norm_save;
  f_t complementarity_residual_norm_save;

  dynamic_iterative_refinement_t<i_t, f_t> dynamic_ir;

  bool dynamic_iterative_refinement() const
  {
    return settings_.barrier_iterative_refinement == CUOPT_BARRIER_ITERATIVE_REFINEMENT_DYNAMIC;
  }

  // Whether KKT solves are refined: always in the automatic and always-on modes, in dynamic mode
  // once dynamic_ir switched on.
  bool refine_kkt_solves() const
  {
    if (settings_.barrier_iterative_refinement == CUOPT_BARRIER_ITERATIVE_REFINEMENT_OFF) {
      return false;
    }
    return !dynamic_iterative_refinement() || dynamic_ir.is_on();
  }

  f_t affine_ir_error_       = 0;
  bool use_high_accuracy_ir_ = false;

  // KKT iterative-refinement tolerance. By default LP/QP use 1e-8 throughout, dense-cone problems
  // start at 1e-8 and tighten to 1e-12 once use_high_accuracy_ir_ is set, and sparse SOCs use 1e-12
  // throughout. barrier_adaptive_iterative_refinement applies the adaptive 1e-8 -> 1e-12 tolerance
  // to every problem.
  f_t kkt_ir_tol() const
  {
    const bool always_high = has_sparse_cones() && !settings_.barrier_adaptive_iterative_refinement;
    return (always_high || use_high_accuracy_ir_) ? f_t(1e-12) : f_t(1e-8);
  }
  // ADAT (normal equations) IR tolerance: 1e-8 throughout unless
  // barrier_adaptive_iterative_refinement.
  f_t adat_ir_tol() const
  {
    return (settings_.barrier_adaptive_iterative_refinement && use_high_accuracy_ir_) ? f_t(1e-12)
                                                                                      : f_t(1e-8);
  }

  dense_vector_t<i_t, f_t> diag;
  pinned_dense_vector_t<i_t, f_t> inv_diag;
  dense_vector_t<i_t, f_t> inv_sqrt_diag;

  rmm::device_uvector<f_t> d_original_A_values;

  csc_matrix_t<i_t, f_t> AD;
  csc_matrix_t<i_t, f_t> ADAT;
  // csc_matrix_t<i_t, f_t> augmented;
  device_csr_matrix_t<i_t, f_t> device_augmented;
  device_csc_matrix_t<i_t, f_t> device_A_csc_;
  bool device_Q_uses_csr_order_{false};
  device_csc_matrix_t<i_t, f_t> device_Q_csc_;
  device_csc_matrix_t<i_t, f_t> device_AT_csc_;

  device_csr_matrix_t<i_t, f_t> device_ADAT;
  device_csr_matrix_t<i_t, f_t> device_A;
  device_csc_matrix_t<i_t, f_t> device_AD;
  // For GPU Form ADAT
  rmm::device_uvector<f_t> d_inv_diag_prime;
  rmm::device_buffer d_flag_buffer;
  size_t flag_buffer_size;
  rmm::device_scalar<i_t> d_num_flag;
  rmm::device_uvector<f_t> d_inv_diag;

  i_t n_dense_columns;
  std::vector<i_t> dense_columns;
  std::vector<i_t> sparse_mark;
  std::vector<i_t> cols_to_remove;
  rmm::device_uvector<i_t> d_cols_to_remove;
  dense_matrix_t<i_t, f_t> A_dense;
  dense_matrix_t<i_t, f_t> AD_dense;
  dense_matrix_t<i_t, f_t> H;
  dense_matrix_t<i_t, f_t> Hchol;
  const csc_matrix_t<i_t, f_t>& A;

  const csc_matrix_t<i_t, f_t>& Q;
  std::vector<f_t> Qdiag;
  bool Q_diagonal;
  rmm::device_uvector<i_t> d_augmented_diagonal_indices_;

  cusparse_info_t<i_t, f_t>& spgemm_info()
  {
    cuopt_assert(cusparse_info_ != nullptr, "spgemm_info: cusparse workspace unset");
    return *cusparse_info_;
  }

  cone_kkt_data_t<i_t, f_t> cone_kkt_data_;
  bool indefinite_Q;
  cusparse_view_t<i_t, f_t> cusparse_Q_view_;

  std::optional<cone_data_t<i_t, f_t>> cones_;
  i_t cone_var_start_ = 0;

  bool use_augmented;
  i_t symbolic_status;
  i_t n_direct_free_linear{0};
  rmm::device_uvector<i_t>
    d_is_direct_free_linear_;  // 1 if variable is free in the linear block, else 0

  // Adaptive regularization for the augmented system
  f_t dual_perturb{1e-8};
  f_t primal_perturb{1e-8};

  std::unique_ptr<sparse_cholesky_base_t<i_t, f_t>> chol;

  bool has_factorization;
  bool has_solve_info;
  i_t num_factorizations;

  std::unique_ptr<cusparse_info_t<i_t, f_t>> cusparse_info_;
  cusparse_view_t<i_t, f_t> cusparse_view_;
  pdlp::cusparse_dn_vec_uptr cusparse_tmp4_;
  pdlp::cusparse_dn_vec_uptr cusparse_h_;
  pdlp::cusparse_dn_vec_uptr cusparse_dx_residual_;
  pdlp::cusparse_dn_vec_uptr cusparse_dy_;
  pdlp::cusparse_dn_vec_uptr cusparse_dx_residual_5_;
  pdlp::cusparse_dn_vec_uptr cusparse_dx_residual_6_;
  pdlp::cusparse_dn_vec_uptr cusparse_dx_;
  pdlp::cusparse_dn_vec_uptr cusparse_dx_residual_3_;
  pdlp::cusparse_dn_vec_uptr cusparse_dx_residual_4_;
  pdlp::cusparse_dn_vec_uptr cusparse_r1_;
  pdlp::cusparse_dn_vec_uptr cusparse_dual_residual_;
  pdlp::cusparse_dn_vec_uptr cusparse_y_residual_;
  // GPU ADAT multiply
  pdlp::cusparse_dn_vec_uptr cusparse_u_;

  // Device vectors

  rmm::device_uvector<f_t> d_diag_;

  rmm::device_uvector<f_t> d_x_;
  rmm::device_uvector<f_t> d_z_;
  rmm::device_uvector<f_t> d_w_;
  rmm::device_uvector<f_t> d_v_;
  rmm::device_uvector<f_t> d_h_;
  rmm::device_uvector<f_t> d_y_;

  rmm::device_uvector<f_t> d_tmp3_;
  rmm::device_uvector<f_t> d_tmp4_;
  rmm::device_uvector<f_t> d_r1_;
  rmm::device_uvector<f_t> d_r1_prime_;
  rmm::device_uvector<f_t> d_augmented_rhs_;
  rmm::device_uvector<f_t> d_augmented_soln_;
  rmm::device_uvector<f_t> d_aug_x1_;
  rmm::device_uvector<f_t> d_aug_x2_;
  rmm::device_uvector<f_t> d_aug_y1_;
  rmm::device_uvector<f_t> d_aug_y2_;
  rmm::device_uvector<f_t> d_aug_y_exp_;
  rmm::device_uvector<f_t> d_aug_y_exp_orig_;
  rmm::device_uvector<f_t> d_c_;
  rmm::device_uvector<f_t> d_b_;
  rmm::device_uvector<f_t> d_upper_;
  rmm::device_uvector<f_t> d_u_;
  rmm::device_uvector<i_t> d_upper_bounds_;

  rmm::device_uvector<f_t> d_dx_;
  rmm::device_uvector<f_t> d_dy_;
  rmm::device_uvector<f_t> d_dz_;
  rmm::device_uvector<f_t> d_dv_;
  rmm::device_uvector<f_t> d_dw_;

  rmm::device_uvector<f_t> d_dw_aff_;
  rmm::device_uvector<f_t> d_dx_aff_;
  rmm::device_uvector<f_t> d_dv_aff_;
  rmm::device_uvector<f_t> d_dz_aff_;
  rmm::device_uvector<f_t> d_dy_aff_;

  rmm::device_uvector<f_t> d_primal_residual_;
  rmm::device_uvector<f_t> d_dual_residual_;
  rmm::device_uvector<f_t> d_bound_residual_;
  rmm::device_uvector<f_t> d_complementarity_xz_residual_;
  rmm::device_uvector<f_t> d_complementarity_wv_residual_;

  rmm::device_uvector<f_t> d_y_residual_;
  rmm::device_uvector<f_t> d_dx_residual_;
  rmm::device_uvector<f_t> d_xz_residual_;
  rmm::device_uvector<f_t> d_dw_residual_;
  rmm::device_uvector<f_t> d_wv_residual_;

  rmm::device_uvector<f_t> d_bound_rhs_;
  rmm::device_uvector<f_t> d_complementarity_xz_rhs_;
  rmm::device_uvector<f_t> d_complementarity_wv_rhs_;
  rmm::device_uvector<f_t> d_dual_rhs_;
  rmm::device_uvector<f_t> d_complementarity_target_;
  rmm::device_uvector<f_t> d_cone_hessian_dx_;

  rmm::device_uvector<f_t> d_Q_diag_;
  rmm::device_uvector<f_t> d_Qx_;

  dense_vector_t<i_t, f_t> restrict_u_;
  rmm::device_uvector<f_t> d_restrict_u_;

  barrier_reduce_helper_t<i_t, f_t> reduce_helper_;
  std::optional<gmres_workspace_t<f_t>> gmres_workspace_;

  bool cone_combined_step_;
  f_t cone_sigma_mu_;

  cuda::stream_ref stream_view_;

  simplex_solver_settings_t<i_t, f_t> settings_;
};

// Move the Cholesky debug logic to a reusable function.

template <typename i_t, typename f_t>
void cholesky_debug_check(const iteration_data_t<i_t, f_t>& data,
                          const lp_problem_t<i_t, f_t>& lp,
                          bool use_augmented)
{
  // return;
  srand(42);

  i_t vec_size = use_augmented ? data.augmented_system_size(lp.num_cols, lp.num_rows) : lp.num_rows;
  // 1. Create a random test vector
  dense_vector_t<i_t, f_t> test_vec(vec_size);
  for (size_t i = 0; i < test_vec.size(); i++) {
    test_vec[i] = static_cast<f_t>(rand()) / static_cast<f_t>(RAND_MAX);  // random in [0,1]
  }

  // 2. Compute rhs as augmented_matrix * test_vec
  dense_vector_t<i_t, f_t> test_rhs(vec_size);
  std::fill(test_rhs.begin(), test_rhs.end(), 0.0);
  if (use_augmented) {
    data.augmented_multiply(1.0, test_vec, 0.0, test_rhs);
  } else {
    data.adat_multiply(1.0, test_vec, 0.0, test_rhs);
  }

  // 3. Solve the system with Cholesky
  dense_vector_t<i_t, f_t> test_soln(vec_size);
  i_t cholesky_status = data.chol->solve(test_rhs, test_soln);

  // 4. Compute norms/differences and print results
  f_t err_norm2      = 0.0;
  f_t testvec_norm2  = 0.0;
  f_t soln_norm2     = 0.0;
  f_t test_rhs_norm2 = 0.0;
  for (size_t i = 0; i < test_vec.size(); i++) {
    f_t diff = test_soln[i] - test_vec[i];
    err_norm2 += diff * diff;
    testvec_norm2 += test_vec[i] * test_vec[i];
    soln_norm2 += test_soln[i] * test_soln[i];
    test_rhs_norm2 += test_rhs[i] * test_rhs[i];
  }
  f_t rel_err_norm2 = sqrt(err_norm2) / sqrt(soln_norm2);
  printf("Cholesky check: status = %d\n", cholesky_status);
  printf("test_vec norm2 = %e, test_soln norm2 = %e, diff norm2 = %e, test_rhs norm2 = %e \n",
         sqrt(testvec_norm2),
         sqrt(soln_norm2),
         sqrt(err_norm2),
         sqrt(test_rhs_norm2));
  printf("rel_err_norm2 = %e\n", rel_err_norm2);

  if (false && rel_err_norm2 > 1e-2) {
    FILE* fid = fopen("augmented.mtx", "w");
    data.augmented.write_matrix_market(fid);
    fclose(fid);
    printf("Augmented matrix written to augmented.mtx\n");
    exit(1);
  }
}

template <typename i_t, typename f_t>
barrier_solver_t<i_t, f_t>::barrier_solver_t(const lp_problem_t<i_t, f_t>& lp,
                                             const simplex::presolve_info_t<i_t, f_t>& presolve,
                                             const simplex_solver_settings_t<i_t, f_t>& settings,
                                             device_csc_matrix_ptr_t<i_t, f_t> device_A,
                                             device_csc_matrix_ptr_t<i_t, f_t> device_Q)
  : lp(lp),
    settings(settings),
    presolve_info(presolve),
    stream_view_(lp.handle_ptr->get_stream()),
    device_A_(std::move(device_A)),
    device_Q_(std::move(device_Q))
{
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::create_Q(const lp_problem_t<i_t, f_t>& lp,
                                          csc_matrix_t<i_t, f_t>& Q)
{
  cuopt_assert(lp.Q.n <= lp.num_cols && lp.Q.m <= lp.num_cols,
               "Q.n <= num_cols && Q.m <= num_cols");
  lp.Q.to_compressed_col(Q);
  // The original Q matrix will not have the slack variables. Let's resize it to include those
  // variables.
  if (Q.n != lp.num_cols) {
    i_t nz    = Q.col_start[Q.n];
    i_t old_n = Q.n;
    Q.m = Q.n = lp.num_cols;
    Q.col_start.resize(Q.m + 1);
    for (i_t i = old_n; i < Q.n; i++) {
      Q.col_start[i + 1] = nz;
    }
  }
}

template <typename i_t, typename f_t>
int barrier_solver_t<i_t, f_t>::initial_point(iteration_data_t<i_t, f_t>& data)
{
  raft::common::nvtx::range fun_scope("Barrier: initial_point");
  const bool use_augmented          = data.use_augmented;
  const bool has_direct_free_linear = data.n_direct_free_linear > 0;

  const barrier_dual_initial_point_t input_strategy = settings.barrier_dual_initial_point;

  const barrier_dual_initial_point_t init_strategy =
    (data.has_cones() && input_strategy == barrier_dual_initial_point_t::Automatic)
      ? barrier_dual_initial_point_t::SedumiMu
      : input_strategy;

  // SedumiMu: Sturm/SeDuMi-style mu-based primal+dual initial point.
  //   mu = sqrt((1 + ||b||_inf) * (1 + ||c||_inf)); x = z = mu * e_K.
  // where e_K is the identity of the symmetric cone:
  //   LP block: e = 1,  SOC block: e = (sqrt(2), 0, ..., 0)
  // Full primal+dual point; no factorization/solve (main loop factorizes later).
  if (init_strategy == barrier_dual_initial_point_t::SedumiMu) {
    const f_t norm_b     = vector_norm_inf<i_t, f_t>(lp.rhs);
    const f_t norm_c     = vector_norm_inf<i_t, f_t>(lp.objective);
    const f_t mu         = std::sqrt((1.0 + norm_b) * (1.0 + norm_c));
    const f_t sqrt2      = std::sqrt(2.0);
    const i_t linear_end = data.linear_xz_size(lp.num_cols);

    // Linear orthant: x = z = mu * e, with e = 1
    for (i_t j = 0; j < linear_end; ++j) {
      data.x[j] = mu;
      data.z[j] = mu;
    }
    if (has_direct_free_linear) {
      for (i_t j : presolve_info.direct_free_variables) {
        if (j < linear_end) { data.z[j] = 0.0; }
      }
    }

    // Second-order cone blocks: x = z = mu * e, with e = (sqrt(2), 0, ..., 0)
    if (data.has_cones()) {
      const i_t cone_start = data.cone_start();
      const f_t x_soc      = mu * sqrt2;
      const f_t z_soc      = mu * sqrt2;
      i_t offset           = 0;
      for (size_t k = 0; k < lp.second_order_cone_dims.size(); k++) {
        i_t q_k                     = lp.second_order_cone_dims[k];
        data.x[cone_start + offset] = x_soc;
        data.z[cone_start + offset] = z_soc;
        for (i_t j = 1; j < q_k; ++j) {
          data.x[cone_start + offset + j] = 0.0;
          data.z[cone_start + offset + j] = 0.0;
        }
        offset += q_k;
      }
    }

    data.y.set_scalar(0.0);
    if (data.n_upper_bounds > 0) {
      data.w.set_scalar(mu);
      data.v.set_scalar(mu);
    }
    return 0;
  }

  // Mask used by the two ADAT/augmented branches below to enforce z > 0.
  std::vector<i_t> nonnegative_z(lp.num_cols, 1);

  // Perform a numerical factorization
  i_t status;
  if (use_augmented) {
    status = data.chol->factorize(data.device_augmented);

#ifdef CHOLESKY_DEBUG_CHECK
    cholesky_debug_check(data, lp, use_augmented);
#endif
  } else {
    status = data.chol->factorize(data.device_ADAT);
  }
  if (status == CONCURRENT_HALT_RETURN) { return CONCURRENT_HALT_RETURN; }
  if (status != 0) {
    settings.log.printf("Initial factorization failed\n");
    return -1;
  }
  data.num_factorizations++;
  data.has_solve_info = false;

  // rhs_x <- b
  dense_vector_t<i_t, f_t> rhs_x(lp.rhs);

  dense_vector_t<i_t, f_t> Fu(lp.num_cols);
  data.gather_upper_bounds(lp.upper, Fu);

  dense_vector_t<i_t, f_t> DinvFu(lp.num_cols);  // DinvFu = Dinv * Fu
  data.inv_diag.pairwise_product(Fu, DinvFu);
  dense_vector_t<i_t, f_t> q(lp.num_rows);
  if (use_augmented) {
    const i_t aug_size = data.augmented_system_size(lp.num_cols, lp.num_rows);
    dense_vector_t<i_t, f_t> rhs(aug_size);
    rhs.set_scalar(0.0);
    for (i_t k = 0; k < lp.num_cols; k++) {
      rhs[k] = -Fu[k];
    }
    for (i_t k = 0; k < lp.num_rows; k++) {
      rhs[lp.num_cols + k] = rhs_x[k];
    }
    dense_vector_t<i_t, f_t> soln(aug_size);
    i_t solve_status = data.chol->solve(rhs, soln);
    struct op_t {
      op_t(iteration_data_t<i_t, f_t>& data) : data_(data) {}
      iteration_data_t<i_t, f_t>& data_;
      void a_multiply(f_t alpha,
                      const rmm::device_uvector<f_t>& x,
                      f_t beta,
                      rmm::device_uvector<f_t>& y) const
      {
        data_.augmented_multiply(alpha, x, beta, y);
      }
      void solve(rmm::device_uvector<f_t>& b, rmm::device_uvector<f_t>& x) const
      {
        data_.chol->solve(b, x);
      }
    } op(data);

    if (data.refine_kkt_solves()) {
      const f_t ir_tol = data.kkt_ir_tol();
      iterative_refinement<i_t, f_t, op_t>(op, rhs, soln, ir_tol);
    }

    for (i_t k = 0; k < lp.num_cols; k++) {
      data.x[k] = soln[k];
    }
    for (i_t k = 0; k < lp.num_rows; k++) {
      q[k] = -soln[lp.num_cols + k];
    }
  } else {
    // rhs_x <-  A * Dinv * F * u  - b
    data.cusparse_view_.spmv(1.0, DinvFu, -1.0, rhs_x);
#ifdef PRINT_INFO
    settings.log.printf("||DinvFu|| = %e\n", vector_norm2<i_t, f_t>(DinvFu));
#endif

    // Solve A*Dinv*A'*q = A*Dinv*F*u - b
#ifdef PRINT_INFO
    settings.log.printf("||rhs_x|| = %.16e\n", vector_norm2<i_t, f_t>(rhs_x));
#endif
    // i_t solve_status = data.chol->solve(rhs_x, q);
    i_t solve_status = data.solve_adat(rhs_x, q);
    if (solve_status != 0) { return status; }
#ifdef PRINT_INFO
    settings.log.printf("Initial solve status %d\n", solve_status);
    settings.log.printf("||q|| = %.16e\n", vector_norm2<i_t, f_t>(q));
#endif

    // rhs_x <- A*Dinv*A'*q - rhs_x
    data.adat_multiply(1.0, q, -1.0, rhs_x);
    // matrix_vector_multiply(data.ADAT, 1.0, q, -1.0, rhs_x);
#ifdef PRINT_INFO
    settings.log.printf("|| A*Dinv*A'*q - (A*Dinv*F*u - b) || = %.16e\n",
                        vector_norm2<i_t, f_t>(rhs_x));
#endif

    // x = Dinv*(F*u - A'*q)
    // Fu <- -1.0 * A' * q + 1.0 * Fu
    data.cusparse_view_.transpose_spmv(-1.0, q, 1.0, Fu);
    data.handle_ptr->get_stream().sync();

    // x <- Dinv * (F*u - A'*q)
    data.inv_diag.pairwise_product(Fu, data.x);
  }

  // w <- E'*u - E'*x
  if (data.n_upper_bounds > 0) {
    for (i_t k = 0; k < data.n_upper_bounds; k++) {
      i_t j     = data.upper_bounds[k];
      data.w[k] = lp.upper[j] - data.x[j];
    }
  }

#ifdef PRINT_INFO
  // Verify A*x = b
  dense_vector_t<i_t, f_t> init_primal_residual(lp.num_rows);
  init_primal_residual = lp.rhs;
  data.cusparse_view_.spmv(1.0, data.x, -1.0, init_primal_residual);
  data.handle_ptr->get_stream().sync();
  settings.log.printf("||b - A * x||: %.16e\n", vector_norm2<i_t, f_t>(init_primal_residual));

  if (data.n_upper_bounds > 0) {
    dense_vector_t<i_t, f_t> init_bound_residual(data.n_upper_bounds);
    for (i_t k = 0; k < data.n_upper_bounds; k++) {
      i_t j                  = data.upper_bounds[k];
      init_bound_residual[k] = lp.upper[j] - data.w[k] - data.x[j];
    }
    settings.log.printf("|| u - w - x||: %e\n", vector_norm2<i_t, f_t>(init_bound_residual));
  }
#endif

  const f_t epsilon_adjust = settings.barrier_initial_point_safeguard;
  // Push entries into interior of nonnegative orthant and second-order cone.
  const bool has_soc   = data.has_cones();
  const i_t linear_end = has_soc ? data.cone_start() : lp.num_cols;

  if (init_strategy == barrier_dual_initial_point_t::Automatic ||
      init_strategy == barrier_dual_initial_point_t::LustigMarstenShanno) {
    // Use the dual starting point suggested by the paper
    // On Implementing Mehrotra’s Predictor–Corrector Interior-Point Method for Linear Programming
    // Irvin J. Lustig, Roy E. Marsten, and David F. Shanno
    // SIAM Journal on Optimization 1992 2:3, 435-449
    // y = 0
    data.y.set_scalar(0.0);

    f_t epsilon = 1.0 + vector_norm1<i_t, f_t>(lp.objective);

    // A^T y + z - E^T v  - Q x = c
    // when y = 0, z - E^T v = c + Q x
    dense_vector_t<i_t, f_t> c = data.c;
    if (data.Q.n > 0) { matrix_vector_multiply(data.Q, 1.0, data.x, 1.0, c); }

    // First handle the upper bounds case
    for (i_t k = 0; k < data.n_upper_bounds; k++) {
      i_t j = data.upper_bounds[k];
      if (c[j] > epsilon) {
        data.z[j] = c[j] + epsilon;
        data.v[k] = epsilon;
      } else if (c[j] < -epsilon) {
        data.z[j] = -c[j];
        data.v[k] = -2.0 * c[j];
      } else if (0 <= c[j] && c[j] < epsilon) {
        data.z[j] = c[j] + epsilon;
        data.v[k] = epsilon;
      } else if (-epsilon <= c[j] && c[j] <= 0) {
        data.z[j] = epsilon;
        data.v[k] = -c[j] + epsilon;
      }
    }
    // Now handle the case with no upper bounds
    for (i_t j = 0; j < lp.num_cols; j++) {
      if (lp.upper[j] == inf) {
        if (c[j] > epsilon_adjust) {
          data.z[j] = c[j];
        } else {
          data.z[j] = epsilon_adjust;
        }
      }
    }
    // Free variables have z = 0 (no complementarity condition)
    if (has_direct_free_linear) {
      for (i_t j : presolve_info.direct_free_variables) {
        data.z[j] = 0.0;
      }
    }
  } else if (use_augmented) {
    const i_t aug_size = data.augmented_system_size(lp.num_cols, lp.num_rows);
    dense_vector_t<i_t, f_t> dual_rhs(aug_size);
    dual_rhs.set_scalar(0.0);
    for (i_t k = 0; k < lp.num_cols; k++) {
      dual_rhs[k] = data.c[k];
    }
    dense_vector_t<i_t, f_t> py(aug_size);
    data.chol->solve(dual_rhs, py);
    for (i_t k = 0; k < lp.num_cols; k++) {
      data.z[k] = py[k];
    }
    for (i_t k = 0; k < lp.num_rows; k++) {
      data.y[k] = py[lp.num_cols + k];
    }

    // v = -E'*z
    data.gather_upper_bounds(data.z, data.v);
    data.v.multiply_scalar(-1.0);

    data.v.ensure_positive(epsilon_adjust);
  } else {
    // First compute rhs = A*Dinv*c
    dense_vector_t<i_t, f_t> rhs(lp.num_rows);
    dense_vector_t<i_t, f_t> Dinvc(lp.num_cols);
    data.inv_diag.pairwise_product(lp.objective, Dinvc);
    // rhs = 1.0 * A * Dinv * c
    data.cusparse_view_.spmv(1.0, Dinvc, 0.0, rhs);

    // Solve A*Dinv*A'*q = A*Dinv*c
    // data.chol->solve(rhs, data.y);
    i_t solve_status = data.solve_adat(rhs, data.y);
    if (solve_status != 0) { return solve_status; }

    // z = Dinv*(c - A'*y)
    dense_vector_t<i_t, f_t> cmATy = data.c;
    data.cusparse_view_.transpose_spmv(-1.0, data.y, 1.0, cmATy);
    // z <- Dinv * (c - A'*y)
    data.inv_diag.pairwise_product(cmATy, data.z);

    // v = -E'*z
    data.gather_upper_bounds(data.z, data.v);
    data.v.multiply_scalar(-1.0);
    data.v.ensure_positive(epsilon_adjust);
  }

#ifdef PRINT_INFO
  // Verify A'*y + z - E*v  - Q*x = c
  dense_vector_t<i_t, f_t> init_dual_residual(lp.num_cols);
  data.z.pairwise_subtract(data.c, init_dual_residual);
  if (data.Q.n > 0) { matrix_vector_multiply(data.Q, -1.0, data.x, 1.0, init_dual_residual); }
  data.cusparse_view_.transpose_spmv(1.0, data.y, 1.0, init_dual_residual);
  if (data.n_upper_bounds > 0) {
    for (i_t k = 0; k < data.n_upper_bounds; k++) {
      i_t j = data.upper_bounds[k];
      init_dual_residual[j] -= data.v[k];
    }
  }
  settings.log.printf("||A^T y + z - E*v - Q*x - c ||: %e\n",
                      vector_norm2<i_t, f_t>(init_dual_residual));
#endif

  // Make sure (w, x, v, z) > 0. Skip free variables being handled directly.
  data.w.ensure_positive(epsilon_adjust);
  std::vector<i_t> nonnegative_variables(data.x.size(), 1);
  if (has_direct_free_linear) {
    for (i_t j : presolve_info.direct_free_variables) {
      nonnegative_variables[j] = 0;
    }
  }
  ensure_initial_point_interior(
    data.z, epsilon_adjust, nonnegative_z, linear_end, lp.second_order_cone_dims);
  ensure_initial_point_interior(
    data.x, epsilon_adjust, nonnegative_variables, linear_end, lp.second_order_cone_dims);
  // Direct free variables: reduced cost z = 0 (no complementarity condition).
  if (has_direct_free_linear) {
    for (i_t j : presolve_info.direct_free_variables) {
      data.z[j] = 0.0;
    }
  }
#ifdef PRINT_INFO
  settings.log.printf("min v %e min z %e\n", data.v.minimum(), data.z.minimum());
#endif

  return 0;
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::gpu_compute_residuals(const rmm::device_uvector<f_t>& d_w,
                                                       const rmm::device_uvector<f_t>& d_x,
                                                       const rmm::device_uvector<f_t>& d_y,
                                                       const rmm::device_uvector<f_t>& d_v,
                                                       const rmm::device_uvector<f_t>& d_z,
                                                       iteration_data_t<i_t, f_t>& data)
{
  raft::common::nvtx::range fun_scope("Barrier: GPU compute_residuals");

  data.d_primal_residual_.resize(lp.num_rows, stream_view_);
  raft::copy(data.d_primal_residual_.data(), data.d_b_.data(), data.d_b_.size(), stream_view_);

  data.d_dual_residual_.resize(lp.num_cols, stream_view_);

  // Compute primal_residual = b - A*x

  auto cusparse_d_x          = data.cusparse_view_.create_vector(d_x);
  auto descr_primal_residual = data.cusparse_view_.create_vector(data.d_primal_residual_);
  data.cusparse_view_.spmv(-1.0, cusparse_d_x.get(), 1.0, descr_primal_residual.get());

  // Compute bound_residual = E'*u - w - E'*x
  if (data.n_upper_bounds > 0) {
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(
        thrust::make_permutation_iterator(data.d_upper_.data(), data.d_upper_bounds_.data()),
        d_w.data(),
        thrust::make_permutation_iterator(d_x.data(), data.d_upper_bounds_.data())),
      data.d_bound_residual_.data(),
      data.d_upper_bounds_.size(),
      [] HD(f_t upper_j, f_t w_k, f_t x_j) { return upper_j - w_k - x_j; },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
  }

  // Compute dual_residual = c - A'*y - z + E*v + Q*x
  cub::DeviceTransform::Transform(cuda::std::make_tuple(data.d_c_.data(), data.d_z_.data()),
                                  data.d_dual_residual_.data(),
                                  data.d_dual_residual_.size(),
                                  cuda::std::minus<>{},
                                  stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  auto descr_dual_residual = data.cusparse_view_.create_vector(data.d_dual_residual_);
  if (data.Q.n > 0) {
    data.cusparse_Q_view_.spmv(1.0, cusparse_d_x.get(), 1.0, descr_dual_residual.get());
  }
  // Compute dual_residual = c - A'*y - z + E*v
  auto cusparse_d_y = data.cusparse_view_.create_vector(d_y);
  data.cusparse_view_.transpose_spmv(-1.0, cusparse_d_y.get(), 1.0, descr_dual_residual.get());

  if (data.n_upper_bounds > 0) {
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(thrust::make_permutation_iterator(data.d_dual_residual_.data(),
                                                              data.d_upper_bounds_.data()),
                            d_v.data()),
      thrust::make_permutation_iterator(data.d_dual_residual_.data(), data.d_upper_bounds_.data()),
      data.d_upper_bounds_.size(),
      [] HD(f_t dual_residual_j, f_t v_k) { return dual_residual_j + v_k; },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
  }

  // Compute complementarity_xz_residual = x.*z
  cub::DeviceTransform::Transform(cuda::std::make_tuple(d_x.data(), d_z.data()),
                                  data.d_complementarity_xz_residual_.data(),
                                  data.d_complementarity_xz_residual_.size(),
                                  cuda::std::multiplies<>{},
                                  stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  // Compute complementarity_wv_residual = w.*v
  cub::DeviceTransform::Transform(cuda::std::make_tuple(d_w.data(), d_v.data()),
                                  data.d_complementarity_wv_residual_.data(),
                                  data.d_complementarity_wv_residual_.size(),
                                  cuda::std::multiplies<>{},
                                  stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::max_step_lengths_async(iteration_data_t<i_t, f_t>& data)
{
  auto& rh = data.reduce_helper_;

  // SOCP layout is [linear | cone].
  const i_t linear_end = data.has_cones() ? data.cone_start() : lp.num_cols;
  rh.nonnegative_step_lengths_async(data.d_w_,
                                    data.d_dw_,
                                    data.d_v_,
                                    data.d_dv_,
                                    data.d_x_,
                                    data.d_dx_,
                                    data.d_z_,
                                    data.d_dz_,
                                    data.d_is_direct_free_linear_,
                                    lp.num_cols,
                                    linear_end,
                                    stream_view_);
  if (data.has_cones()) {
    const i_t cone_start = data.cone_start();
    const i_t mc         = data.cone_entry_count();
    rh.cone_step_length_async(data.cones(),
                              raft::device_span<const f_t>(data.d_dx_.data() + cone_start, mc),
                              raft::device_span<const f_t>(data.d_dz_.data() + cone_start, mc),
                              stream_view_);
  }
}

template <typename i_t, typename f_t>
i_t barrier_solver_t<i_t, f_t>::gpu_compute_search_direction(iteration_data_t<i_t, f_t>& data,
                                                             f_t& dual_perturb,
                                                             f_t& primal_perturb,
                                                             f_t& max_residual)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_search_direction");

  const bool debug                  = false;
  const bool use_augmented          = data.use_augmented;
  const bool has_soc                = data.has_cones();
  const bool has_direct_free_linear = data.n_direct_free_linear > 0;
  const i_t m_c                     = data.cone_entry_count();
  const i_t cone_var_start          = data.cone_start();
  const i_t linear_size             = data.linear_xz_size(lp.num_cols);

  {
    raft::common::nvtx::range fun_scope("Barrier: GPU allocation and copies");

    // RHS and state are already on device (set by compute_affine_rhs/compute_cc_rhs)
    data.d_upper_bounds_.resize(data.upper_bounds.size(), stream_view_);
    data.d_dy_.resize(lp.num_rows, stream_view_);
    data.d_dx_.resize(lp.num_cols, stream_view_);
    data.d_dz_.resize(lp.num_cols, stream_view_);
    data.d_dv_.resize(data.n_upper_bounds, stream_view_);
    data.d_dw_.resize(data.n_upper_bounds, stream_view_);
    data.d_dw_residual_.resize(data.n_upper_bounds, stream_view_);
    data.d_wv_residual_.resize(data.d_complementarity_wv_rhs_.size(), stream_view_);
    data.d_xz_residual_.resize(data.d_complementarity_xz_rhs_.size(), stream_view_);
    data.d_bound_residual_.resize(data.n_upper_bounds, stream_view_);
  }

  // Solves the linear system
  //
  //  dw dx dy dv dz
  // [ 0 A    0   0  0      ]  [ dw ]  = [ rp  ]
  // [ I E'   0   0  0      ]  [ dx ]    [ rw  ]
  // [ 0 0    A' -E  I      ]  [ dy ]    [ rd  ]
  // [ 0 Z(S) 0   0  X(S^-T)]  [ dv ]    [ rxz ]
  // [ V 0    0   W  0      ]  [ dz ]    [ rwv ]

  // NT-scaling:
  //  \lambda = Sx = S^-T z
  //  Affine step: (\lambda + S \delta xa) \circ (\lambda + S^-T \delta za) = 0
  //  S \delta xa + S^-T \delta za = - \lambda
  //  \delta za = -S^T (S \delta xa + \lambda) = - S^T S \delta xa -S^T \lambda=  - S^T S \delta xa
  //  - z
  if (has_soc && !data.cone_combined_step_) {
    raft::common::nvtx::range fun_scope("Barrier: NT scaling");
    auto& cones = data.cones();
    cones.x     = raft::device_span<f_t>(data.d_x_.data() + cone_var_start, m_c);
    cones.z     = raft::device_span<f_t>(data.d_z_.data() + cone_var_start, m_c);
    launch_nt_scaling(cones, stream_view_);
    if (cones.has_sparse_cones()) { launch_update_scaling_sparse(cones, stream_view_); }
  }

  max_residual = 0.0;
  {
    raft::common::nvtx::range fun_scope("Barrier: GPU diag, inv diag and sqrt inv diag formation");

    // Linear orthant barrier on [0, linear_size); direct-free vars get D = 0 here.
    if (has_direct_free_linear) {
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(
          data.d_z_.data(), data.d_x_.data(), data.d_is_direct_free_linear_.data()),
        data.d_diag_.data(),
        linear_size,
        [] HD(f_t z_j, f_t x_j, i_t is_direct_free_linear) {
          constexpr f_t free_var_reg = 1e-7;
          return is_direct_free_linear ? free_var_reg : (z_j / x_j);
        },
        stream_view_.get());
    } else {
      cub::DeviceTransform::Transform(cuda::std::make_tuple(data.d_z_.data(), data.d_x_.data()),
                                      data.d_diag_.data(),
                                      linear_size,
                                      cuda::std::divides<>{},
                                      stream_view_.get());
    }
    RAFT_CHECK_CUDA(stream_view_.get());

    // Upper-bound slacks: D_j += v_k/w_k.
    if (data.n_upper_bounds > 0) {
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(
          data.d_v_.data(),
          data.d_w_.data(),
          thrust::make_permutation_iterator(data.d_diag_.data(), data.d_upper_bounds_.data())),
        thrust::make_permutation_iterator(data.d_diag_.data(), data.d_upper_bounds_.data()),
        data.d_upper_bounds_.size(),
        [] HD(f_t v_k, f_t w_k, f_t diag_j) { return diag_j + (v_k / w_k); },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
    }

    // ADAT-only: fold diagonal Q and direct-free regularization (augmented KKT keeps Q explicit).
    if (!use_augmented) {
      constexpr f_t free_var_reg = 1e-7;
      if (data.Q.n > 0 && data.Q_diagonal) {
        cub::DeviceTransform::Transform(
          cuda::std::make_tuple(data.d_Q_diag_.data(), data.d_diag_.data()),
          data.d_diag_.data(),
          data.d_diag_.size(),
          [] HD(f_t Q_diag_j, f_t diag_j) { return diag_j + Q_diag_j; },
          stream_view_.get());
        RAFT_CHECK_CUDA(stream_view_.get());

        cub::DeviceTransform::Transform(
          cuda::std::make_tuple(
            data.d_diag_.data(), data.d_is_direct_free_linear_.data(), data.d_Q_diag_.data()),
          data.d_diag_.data(),
          linear_size,
          [free_var_reg] HD(f_t diag_j, i_t is_direct_free_linear, f_t q_jj) {
            if (!is_direct_free_linear || q_jj > f_t(0)) return diag_j;
            return diag_j + free_var_reg;
          },
          stream_view_.get());
      } else {
        cub::DeviceTransform::Transform(
          cuda::std::make_tuple(data.d_diag_.data(), data.d_is_direct_free_linear_.data()),
          data.d_diag_.data(),
          linear_size,
          [free_var_reg] HD(f_t diag_j, i_t is_direct_free_linear) {
            return is_direct_free_linear ? (diag_j + free_var_reg) : diag_j;
          },
          stream_view_.get());
      }
      RAFT_CHECK_CUDA(stream_view_.get());

      // inv_diag and h = A*inv_diag*... are only used for the ADAT solve path.
      cub::DeviceTransform::Transform(
        data.d_diag_.data(),
        data.d_inv_diag.data(),
        data.d_diag_.size(),
        [] HD(f_t diag) { return f_t(1) / diag; },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
    }
  }

  // Track whether we (re)factorize on this call.
  const bool did_factorize = !data.has_factorization;

  // Form A*D*A' or the augmented system and factorize it
  if (!data.has_factorization) {
    i_t status;
    if (use_augmented) {
      data.dual_perturb   = dual_perturb;
      data.primal_perturb = primal_perturb;
      {
        raft::common::nvtx::range fun_scope("Barrier: form_augmented");
        data.form_augmented();
      }
      // Check halt after form_augmented (synchronous) and before factorize (~1s).
      // If halt was set while form_augmented ran, we catch it here and skip the
      // expensive factorization entirely.
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        return CONCURRENT_HALT_RETURN;
      }
      {
        raft::common::nvtx::range fun_scope("Barrier: factorize");
        status = data.chol->factorize(data.device_augmented);
      }

#ifdef CHOLESKY_DEBUG_CHECK
      cholesky_debug_check(data, lp, use_augmented);
#endif
    } else {
      {
        raft::common::nvtx::range fun_scope("Barrier: form_adat");
        // compute ADAT = A Dinv * A^T
        data.form_adat();
      }
      // Check halt after form_adat (synchronous) and before factorize (~1s).
      // If halt was set while form_adat ran, we catch it here and skip the
      // expensive Cholesky factorization entirely.
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        return CONCURRENT_HALT_RETURN;
      }
      {
        raft::common::nvtx::range fun_scope("Barrier: factorize");
        status = data.chol->factorize(data.device_ADAT);
      }
    }
    data.has_factorization = true;
    data.num_factorizations++;

    data.has_solve_info = false;
    if (status == CONCURRENT_HALT_RETURN) { return CONCURRENT_HALT_RETURN; }

    if (status < 0) {
      settings.log.printf("Factorization failed.\n");
      return -1;
    }
  }

  // Primal RHS: dual_rhs - complementarity_target + E*((wv_rhs - v.*bound_rhs)./w)
  // (linear: target = xz_rhs/x; direct free: no xz term). Used as d_r1_ (augmented) and
  // unscaled input to ADAT's h = primal_rhs + A*inv_diag*tmp3.
  {
    raft::common::nvtx::range fun_scope("Barrier: GPU assemble primal RHS");
    RAFT_CUDA_TRY(cudaMemsetAsync(
      data.d_tmp3_.data(), 0, sizeof(f_t) * data.d_tmp3_.size(), stream_view_.get()));
    if (data.n_upper_bounds > 0) {
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(data.d_bound_rhs_.data(),
                              data.d_v_.data(),
                              data.d_complementarity_wv_rhs_.data(),
                              data.d_w_.data()),
        thrust::make_permutation_iterator(data.d_tmp3_.data(), data.d_upper_bounds_.data()),
        data.n_upper_bounds,
        [] HD(f_t bound_rhs, f_t v, f_t complementarity_wv_rhs, f_t w) {
          return (complementarity_wv_rhs - v * bound_rhs) / w;
        },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
    }
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(data.d_tmp3_.data(),
                            data.d_complementarity_target_.data(),
                            data.d_dual_rhs_.data(),
                            data.d_is_direct_free_linear_.data()),
      data.d_tmp3_.data(),
      lp.num_cols,
      [] HD(f_t tmp3, f_t target, f_t dual_rhs, i_t is_direct_free_linear) {
        const f_t comp_term = is_direct_free_linear ? f_t(0) : target;
        return tmp3 + dual_rhs - comp_term;
      },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
    raft::copy(data.d_r1_.data(), data.d_tmp3_.data(), data.d_tmp3_.size(), stream_view_);
    raft::copy(data.d_r1_prime_.data(), data.d_tmp3_.data(), data.d_tmp3_.size(), stream_view_);
  }

  if (use_augmented) {
    raft::common::nvtx::range fun_scope("Barrier: GPU augmented solve");
    // Augmented RHS [dx; dy]: primal block is d_r1_ (assembled above).
    //   linear j: dual_rhs[j] - complementarity_target[j]
    //             + E_j*((complementarity_wv_rhs - v.*bound_rhs)./w)  (target = xz_rhs/x; free: 0)
    //   cone j:   dual_rhs[j] - complementarity_target[j]  (NT target: -z or combined centering
    //   term)
    // Constraint block: primal_rhs.

    raft::copy(data.d_augmented_rhs_.data(), data.d_r1_.data(), lp.num_cols, stream_view_);
    raft::copy(
      data.d_augmented_rhs_.data() + lp.num_cols, data.d_h_.data(), lp.num_rows, stream_view_);
    const i_t expansion_count = data.augmented_expansion_count();
    if (expansion_count > 0) {
      const i_t expansion_start = lp.num_cols + lp.num_rows;
      thrust::fill_n(rmm::exec_policy_nosync(stream_view_),
                     data.d_augmented_rhs_.begin() + expansion_start,
                     expansion_count,
                     f_t(0));
    }
    data.chol->solve(data.d_augmented_rhs_, data.d_augmented_soln_);
    struct op_t {
      op_t(iteration_data_t<i_t, f_t>& data) : data_(data) {}
      iteration_data_t<i_t, f_t>& data_;

      void a_multiply(f_t alpha,
                      const rmm::device_uvector<f_t>& x,
                      f_t beta,
                      rmm::device_uvector<f_t>& y)
      {
        data_.augmented_multiply(alpha, x, beta, y);
      }

      void solve(rmm::device_uvector<f_t>& b, rmm::device_uvector<f_t>& x) const
      {
        data_.chol->solve(b, x);
      }
    } op(data);
    if (data.refine_kkt_solves()) {
      raft::common::nvtx::range fun_scope("Barrier: iterative_refinement");
      const f_t ir_tol    = data.kkt_ir_tol();
      const f_t solve_err = iterative_refinement<i_t, f_t, op_t>(
        op, data.d_augmented_rhs_, data.d_augmented_soln_, ir_tol);
      if (solve_err > 1e-1) {
        settings.log.printf("|| Aug (dx, dy) - aug_rhs || %e after IR\n", solve_err);
      }

      // Store the affine IR error, then adapt after corrector refinement.
      // The larger error determines regularization for the next factorization.
      if (did_factorize) { data.affine_ir_error_ = solve_err; }
      if (!did_factorize && should_use_adaptive_regularization(settings, data.has_cones())) {
        const f_t regularization_error = std::max(data.affine_ir_error_, solve_err);
        constexpr f_t min_perturb      = 1e-8;
        constexpr f_t max_perturb      = 1e-1;
        if (regularization_error > 1e-2) {
          f_t old_dp     = dual_perturb;
          dual_perturb   = std::min(max_perturb, dual_perturb * 10.0);
          primal_perturb = std::min(max_perturb, primal_perturb * 10.0);
          settings.log.debug(
            "  reg UP: %e -> %e (solve_err=%e)\n", old_dp, dual_perturb, regularization_error);
        } else if (regularization_error < 1e-4) {
          f_t old_dp     = dual_perturb;
          dual_perturb   = std::max(min_perturb, dual_perturb / 10.0);
          primal_perturb = std::max(min_perturb, primal_perturb / 10.0);
          if (old_dp != dual_perturb) {
            settings.log.debug(
              "  reg DOWN: %e -> %e (solve_err=%e)\n", old_dp, dual_perturb, regularization_error);
          }
        }
      }
    }

    raft::copy(data.d_dx_.data(), data.d_augmented_soln_.data(), lp.num_cols, stream_view_);
    raft::copy(
      data.d_dy_.data(), data.d_augmented_soln_.data() + lp.num_cols, lp.num_rows, stream_view_);

    // TMP should only be init once
    data.cusparse_dy_ = data.cusparse_view_.create_vector(data.d_dy_);
  } else {
    {
      raft::common::nvtx::range fun_scope("Barrier: GPU compute H");
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(data.d_inv_diag.data(), data.d_tmp3_.data()),
        data.d_tmp4_.data(),
        lp.num_cols,
        [] HD(f_t inv_diag, f_t tmp3) { return inv_diag * tmp3; },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
      data.cusparse_view_.spmv(1, data.cusparse_tmp4_.get(), 1, data.cusparse_h_.get());
    }

    {
      raft::common::nvtx::range fun_scope("Barrier: Solve A D^{-1} A^T dy = h");

      // Solve A D^{-1} A^T dy = h
      i_t solve_status = data.gpu_solve_adat(data.d_h_, data.d_dy_);
      if (solve_status == CONCURRENT_HALT_RETURN) { return CONCURRENT_HALT_RETURN; }
      if (solve_status < 0) {
        settings.log.printf("Linear solve failed\n");
        return -1;
      }

      // Iterative refinement on the ADAT (Schur-complement) system using GMRES.
      // The direct Cholesky solve can degrade in accuracy on ill-conditioned D near
      // convergence, as the diagonal D can span many orders of magnitude with small
      // barrier parameter. In this case, we launch a GMRES-based iterative refinement
      // loop for added robustness in the Schur-complement (ADAT) approach.
      // GMRES can handle large, potentially ill-conditioned systems better than simple Richardson
      // or classical iterative refinement, at the potential cost of higher computational work and
      // memory. This is only used on the pure Schur-complement (n_dense_columns == 0).
      if (data.refine_kkt_solves() && data.n_dense_columns == 0) {
        struct adat_op_t {
          adat_op_t(iteration_data_t<i_t, f_t>& data) : data_(data) {}
          iteration_data_t<i_t, f_t>& data_;
          void a_multiply(f_t alpha,
                          const rmm::device_uvector<f_t>& x,
                          f_t beta,
                          rmm::device_uvector<f_t>& y) const
          {
            data_.gpu_adat_multiply_simple(alpha, x, beta, y);
          }
          void solve(rmm::device_uvector<f_t>& b, rmm::device_uvector<f_t>& x) const
          {
            data_.gpu_solve_adat(b, x);
          }
        } adat_op(data);
        const f_t ir_tol = data.adat_ir_tol();
        const f_t adat_solve_err =
          iterative_refinement<i_t, f_t, adat_op_t>(adat_op, data.d_h_, data.d_dy_, ir_tol);
        if (adat_solve_err > 1e-1) {
          settings.log.debug("||ADAT*dy - h|| %e after IR\n", adat_solve_err);
        }
      }
    }  // Close NVTX range

    // y_residual <- ADAT*dy - h
    {
      raft::common::nvtx::range fun_scope("Barrier: GPU y_residual");

      raft::copy(data.d_y_residual_.data(), data.d_h_.data(), data.d_h_.size(), stream_view_);

      // TMP should be done only once
      auto cusparse_dy_ = data.cusparse_view_.create_vector(data.d_dy_);

      data.gpu_adat_multiply(1.0,
                             data.d_dy_,
                             cusparse_dy_.get(),
                             -1.0,
                             data.d_y_residual_,
                             data.cusparse_y_residual_.get(),
                             data.d_u_,
                             data.cusparse_u_.get(),
                             data.cusparse_view_,
                             data.d_inv_diag);

      f_t y_residual_norm = device_vector_norm_inf<i_t, f_t>(data.d_y_residual_, stream_view_);
      max_residual        = std::max(max_residual, y_residual_norm);
      if (y_residual_norm > 1e-2) {
        settings.log.printf(
          "Residual norm (||ADAT*dy - h|| = %.2e) indicates a large factorization error "
          "relative to || h || = %.2e\n",
          y_residual_norm,
          device_vector_norm_inf<i_t, f_t>(data.d_h_, stream_view_));
      }
      if (y_residual_norm > 1e4) { return -1; }
    }

    // dx = dinv .* (A'*dy - dual_rhs + complementarity_xz_rhs ./ x  - E *((complementarity_wv_rhs -
    // v
    // .* bound_rhs) ./ w))
    {
      raft::common::nvtx::range fun_scope("Barrier: dx formation GPU");

      // TMP should only be init once
      data.cusparse_dy_ = data.cusparse_view_.create_vector(data.d_dy_);

      // r1 <- A'*dy - r1
      data.cusparse_view_.transpose_spmv(
        1.0, data.cusparse_dy_.get(), -1.0, data.cusparse_r1_.get());

      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(data.d_inv_diag.data(), data.d_r1_.data(), data.d_diag_.data()),
        thrust::make_zip_iterator(data.d_dx_.data(), data.d_dx_residual_.data()),
        data.d_inv_diag.size(),
        [] HD(f_t inv_diag, f_t r1, f_t diag) -> thrust::tuple<f_t, f_t> {
          const f_t dx = inv_diag * r1;
          return {dx, dx * diag};
        },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());

      data.cusparse_view_.transpose_spmv(
        -1.0, data.cusparse_dy_.get(), 1.0, data.cusparse_dx_residual_.get());
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(data.d_dx_residual_.data(), data.d_r1_prime_.data()),
        data.d_dx_residual_.data(),
        data.d_dx_residual_.size(),
        [] HD(f_t dx_residual, f_t r1_prime) { return dx_residual + r1_prime; },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
    }

    // Not put on the GPU since debug only
    if (debug) {
      const f_t dx_residual_norm =
        device_vector_norm_inf<i_t, f_t>(data.d_dx_residual_, stream_view_);
      max_residual = std::max(max_residual, dx_residual_norm);
      if (dx_residual_norm > 1e-2) {
        settings.log.printf("|| D * dx - A'*y + r1 || = %.2e\n", dx_residual_norm);
      }
    }

    if (debug) {
      raft::common::nvtx::range fun_scope("Barrier: dx_residual_2 GPU");

      // norm_inf(D^-1 * (A'*dy - r1) - dx)
      const f_t dx_residual_2_norm = device_custom_vector_norm_inf<i_t, f_t>(
        thrust::make_transform_iterator(
          thrust::make_zip_iterator(data.d_inv_diag.data(), data.d_r1_.data(), data.d_dx_.data()),
          [] HD(thrust::tuple<f_t, f_t, f_t> t) -> f_t {
            f_t inv_diag = thrust::get<0>(t);
            f_t r1       = thrust::get<1>(t);
            f_t dx       = thrust::get<2>(t);
            return inv_diag * r1 - dx;
          }),
        data.d_dx_.size(),
        stream_view_);
      max_residual = std::max(max_residual, dx_residual_2_norm);
      if (dx_residual_2_norm > 1e-2)
        settings.log.printf("|| D^-1 (A'*dy - r1) - dx || = %.2e\n", dx_residual_2_norm);
    }

    if (debug) {
      raft::common::nvtx::range fun_scope("Barrier: GPU dx_residual_5_6");

      // TMP data should already be on the GPU (not fixed for now since debug only)
      rmm::device_uvector<f_t> d_dx_residual_5(lp.num_cols, stream_view_);
      rmm::device_uvector<f_t> d_dx_residual_6(lp.num_rows, stream_view_);

      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(data.d_inv_diag.data(), data.d_r1_.data()),
        d_dx_residual_5.data(),
        d_dx_residual_5.size(),
        [] HD(f_t ind_diag, f_t r1) { return ind_diag * r1; },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
      // TMP should be done just one in the constructor
      data.cusparse_dx_residual_5_ = data.cusparse_view_.create_vector(d_dx_residual_5);
      data.cusparse_dx_residual_6_ = data.cusparse_view_.create_vector(d_dx_residual_6);
      data.cusparse_dx_            = data.cusparse_view_.create_vector(data.d_dx_);

      data.cusparse_view_.spmv(
        1.0, data.cusparse_dx_residual_5_.get(), 0.0, data.cusparse_dx_residual_6_.get());
      data.cusparse_view_.spmv(
        -1.0, data.cusparse_dx_.get(), 1.0, data.cusparse_dx_residual_6_.get());

      const f_t dx_residual_6_norm =
        device_vector_norm_inf<i_t, f_t>(d_dx_residual_6, stream_view_);
      max_residual = std::max(max_residual, dx_residual_6_norm);
      if (dx_residual_6_norm > 1e-2) {
        settings.log.printf("|| A * D^-1 (A'*dy - r1) - A * dx || = %.2e\n", dx_residual_6_norm);
      }
    }

    if (debug) {
      raft::common::nvtx::range fun_scope("Barrier: GPU dx_residual_3_4");

      // TMP data should already be on the GPU
      rmm::device_uvector<f_t> d_dx_residual_3(lp.num_cols, stream_view_);
      rmm::device_uvector<f_t> d_dx_residual_4(lp.num_rows, stream_view_);

      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(data.d_inv_diag.data(), data.d_r1_prime_.data()),
        d_dx_residual_3.data(),
        d_dx_residual_3.size(),
        [] HD(f_t ind_diag, f_t r1_prime) { return ind_diag * r1_prime; },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
      // TMP vector creation should only be done once
      data.cusparse_dx_residual_3_ = data.cusparse_view_.create_vector(d_dx_residual_3);
      data.cusparse_dx_residual_4_ = data.cusparse_view_.create_vector(d_dx_residual_4);
      data.cusparse_dx_            = data.cusparse_view_.create_vector(data.d_dx_);

      data.cusparse_view_.spmv(
        1.0, data.cusparse_dx_residual_3_.get(), 0.0, data.cusparse_dx_residual_4_.get());
      data.cusparse_view_.spmv(
        1.0, data.cusparse_dx_.get(), 1.0, data.cusparse_dx_residual_4_.get());
    }

#if CHECK_FORM_ADAT
    csc_matrix_t<i_t, f_t> ADinv = lp.A;
    ADinv.scale_columns(data.inv_diag);
    csc_matrix_t<i_t, f_t> ADinvAT(lp.num_rows, lp.num_rows, 1);
    csc_matrix_t<i_t, f_t> Atranspose(1, 1, 0);
    lp.A.transpose(Atranspose);
    multiply(ADinv, Atranspose, ADinvAT);
    matrix_vector_multiply(ADinvAT, 1.0, dy, -1.0, dx_residual_4);
    const f_t dx_residual_4_norm = vector_norm_inf<i_t, f_t>(dx_residual_4, stream_view_);
    max_residual                 = std::max(max_residual, dx_residual_4_norm);
    if (dx_residual_4_norm > 1e-2) {
      settings.log.printf("|| ADAT * dy - A * D^-1 * r1 - A * dx || = %.2e\n", dx_residual_4_norm);
    }

    csc_matrix_t<i_t, f_t> C(lp.num_rows, lp.num_rows, 1);
    add(ADinvAT, data.ADAT, 1.0, -1.0, C);
    const f_t matrix_residual = C.norm1();
    max_residual              = std::max(max_residual, matrix_residual);
    if (matrix_residual > 1e-2) {
      settings.log.printf("|| AD^{-1/2} D^{-1} A^T + E - A D^{-1} A^T|| = %.2e\n", matrix_residual);
    }
#endif

    if (debug) {
      raft::common::nvtx::range fun_scope("Barrier: GPU dx_residual_7");

      // TMP data should already be on the GPU
      rmm::device_uvector<f_t> d_dx_residual_7(data.d_h_, stream_view_);
      auto cusparse_dy_           = data.cusparse_view_.create_vector(data.d_dy_);
      auto cusparse_dx_residual_7 = data.cusparse_view_.create_vector(d_dx_residual_7);

      // matrix_vector_multiply(data.ADAT, 1.0, dy, -1.0, dx_residual_7);
      data.gpu_adat_multiply(1.0,
                             data.d_dy_,
                             cusparse_dy_.get(),
                             -1.0,
                             d_dx_residual_7,
                             cusparse_dx_residual_7.get(),
                             data.d_u_,
                             data.cusparse_u_.get(),
                             data.cusparse_view_,
                             data.d_inv_diag);

      const f_t dx_residual_7_norm =
        device_vector_norm_inf<i_t, f_t>(d_dx_residual_7, stream_view_);
      max_residual = std::max(max_residual, dx_residual_7_norm);
      if (dx_residual_7_norm > 1e-2) {
        settings.log.printf("|| A D^{-1} A^T * dy - h || = %.2e\n", dx_residual_7_norm);
      }
    }
  }

  {
    raft::common::nvtx::range fun_scope("Barrier: dz formation GPU");

    const i_t linear_dz_size = has_soc ? cone_var_start : static_cast<i_t>(data.d_dz_.size());

    if (has_soc) {
      recover_cone_dz_from_target(
        raft::device_span<const f_t>(data.d_dx_.data() + cone_var_start, m_c),
        data.cones(),
        raft::device_span<const f_t>(data.d_complementarity_target_.data() + cone_var_start, m_c),
        raft::device_span<f_t>(data.d_dz_.data() + cone_var_start, m_c),
        stream_view_);
    }

    recover_linear_orthant_dz<i_t, f_t>(
      raft::device_span<const f_t>(data.d_complementarity_target_.data(), linear_dz_size),
      raft::device_span<const f_t>(data.d_z_.data(), linear_dz_size),
      raft::device_span<const f_t>(data.d_dx_.data(), linear_dz_size),
      raft::device_span<const f_t>(data.d_x_.data(), linear_dz_size),
      raft::device_span<f_t>(data.d_dz_.data(), linear_dz_size),
      raft::device_span<const i_t>(data.d_is_direct_free_linear_.data(), linear_dz_size),
      stream_view_);
  }

  if (debug) {
    raft::common::nvtx::range fun_scope("Barrier: xz_residual GPU");

    // xz_residual <- z .* dx + x .* dz - complementarity_xz_rhs
    auto compute_linear_xz_residual = [&](raft::device_span<f_t> out,
                                          raft::device_span<const f_t> rhs,
                                          raft::device_span<const f_t> z,
                                          raft::device_span<const f_t> dz_span,
                                          raft::device_span<const f_t> dx_span,
                                          raft::device_span<const f_t> x) {
      if (out.empty()) return;
      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(rhs.data(), z.data(), dz_span.data(), dx_span.data(), x.data()),
        out.data(),
        out.size(),
        [] HD(f_t complementarity_xz_rhs, f_t z_val, f_t dz_val, f_t dx_val, f_t x_val) {
          return z_val * dx_val + x_val * dz_val - complementarity_xz_rhs;
        },
        stream_view_.get());
    };
    compute_linear_xz_residual(
      raft::device_span<f_t>(data.d_xz_residual_.data(), linear_size),
      raft::device_span<const f_t>(data.d_complementarity_xz_rhs_.data(), linear_size),
      raft::device_span<const f_t>(data.d_z_.data(), linear_size),
      raft::device_span<const f_t>(data.d_dz_.data(), linear_size),
      raft::device_span<const f_t>(data.d_dx_.data(), linear_size),
      raft::device_span<const f_t>(data.d_x_.data(), linear_size));
    RAFT_CHECK_CUDA(stream_view_.get());
    const f_t xz_residual_norm =
      device_vector_norm_inf<i_t, f_t>(data.d_xz_residual_, stream_view_);
    max_residual = std::max(max_residual, xz_residual_norm);
    if (xz_residual_norm > 1e-2)
      settings.log.printf("|| Z dx + X dz - rxz || = %.2e\n", xz_residual_norm);
  }

  {
    raft::common::nvtx::range fun_scope("Barrier: dv formation GPU");
    // dv <- (v .* E' * dx + complementarity_wv_rhs - v .* bound_rhs) ./ w
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(
        data.d_v_.data(),
        thrust::make_permutation_iterator(data.d_dx_.data(), data.d_upper_bounds_.data()),
        data.d_bound_rhs_.data(),
        data.d_complementarity_wv_rhs_.data(),
        data.d_w_.data()),
      data.d_dv_.data(),
      data.d_dv_.size(),
      [] HD(f_t v, f_t gathered_dx, f_t bound_rhs, f_t complementarity_wv_rhs, f_t w) {
        return (v * gathered_dx - bound_rhs * v + complementarity_wv_rhs) / w;
      },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
  }

  if (debug) {
    raft::common::nvtx::range fun_scope("Barrier: dv_residual GPU");

    // TMP data should already be on the GPU (not fixed for now since debug only)
    rmm::device_uvector<f_t> d_dv_residual(data.n_upper_bounds, stream_view_);
    // dv_residual <- -v .* E' * dx + w .* dv - complementarity_wv_rhs + v .* bound_rhs
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(
        data.d_v_.data(),
        thrust::make_permutation_iterator(data.d_dx_.data(), data.d_upper_bounds_.data()),
        data.d_dv_.data(),
        data.d_bound_rhs_.data(),
        data.d_complementarity_wv_rhs_.data(),
        data.d_w_.data()),
      d_dv_residual.data(),
      d_dv_residual.size(),
      [] HD(f_t v, f_t gathered_dx, f_t dv, f_t bound_rhs, f_t complementarity_wv_rhs, f_t w) {
        return -v * gathered_dx + w * dv - complementarity_wv_rhs + v * bound_rhs;
      },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
    const f_t dv_residual_norm = device_vector_norm_inf<i_t, f_t>(d_dv_residual, stream_view_);
    max_residual               = std::max(max_residual, dv_residual_norm);
    if (dv_residual_norm > 1e-2) {
      settings.log.printf(
        "|| -v .* E' * dx + w .* dv - complementarity_wv_rhs - v .* bound_rhs || = %.2e\n",
        dv_residual_norm);
    }
  }

  if (debug) {
    raft::common::nvtx::range fun_scope("Barrier: dual_residual GPU");

    // dual_residual <- A' * dy - E * dv  + dz -  dual_rhs
    thrust::fill(rmm::exec_policy(stream_view_),
                 data.d_dual_residual_.begin(),
                 data.d_dual_residual_.end(),
                 f_t(0.0));

    // dual_residual <- E * dv
    thrust::scatter(rmm::exec_policy(stream_view_),
                    data.d_dv_.begin(),
                    data.d_dv_.end(),
                    data.d_upper_bounds_.data(),
                    data.d_dual_residual_.begin());

    // dual_residual <- A' * dy - E * dv
    data.cusparse_view_.transpose_spmv(
      1.0, data.cusparse_dy_.get(), -1.0, data.cusparse_dual_residual_.get());

    // dual_residual <- A' * dy - E * dv + dz - dual_rhs
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(
        data.d_dual_residual_.data(), data.d_dz_.data(), data.d_dual_rhs_.data()),
      data.d_dual_residual_.data(),
      data.d_dual_residual_.size(),
      [] HD(f_t dual_residual, f_t dz, f_t dual_rhs) { return dual_residual + dz - dual_rhs; },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
    const f_t dual_residual_norm =
      device_vector_norm_inf<i_t, f_t>(data.d_dual_residual_, stream_view_);
    max_residual = std::max(max_residual, dual_residual_norm);
    if (dual_residual_norm > 1e-2) {
      settings.log.printf("|| A' * dy - E * dv  + dz -  dual_rhs || = %.2e\n", dual_residual_norm);
    }
  }

  {
    raft::common::nvtx::range fun_scope("Barrier: dw formation GPU");

    // dw = bound_rhs - E'*dx
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(
        data.d_dw_.data(),
        thrust::make_permutation_iterator(data.d_dx_.data(), data.d_upper_bounds_.data())),
      data.d_dw_.data(),
      data.d_dw_.size(),
      [] HD(f_t dw, f_t gathered_dx) { return dw - gathered_dx; },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());

    if (debug) {
      // dw_residual <- dw + E'*dx - bound_rhs

      cub::DeviceTransform::Transform(
        cuda::std::make_tuple(
          data.d_dw_.data(),
          thrust::make_permutation_iterator(data.d_dx_.data(), data.d_upper_bounds_.data()),
          data.d_bound_rhs_.data()),
        data.d_dw_residual_.data(),
        data.d_dw_residual_.size(),
        [] HD(f_t dw, f_t gathered_dx, f_t bound_rhs) { return dw + gathered_dx - bound_rhs; },
        stream_view_.get());
      RAFT_CHECK_CUDA(stream_view_.get());
      const f_t dw_residual_norm =
        device_vector_norm_inf<i_t, f_t>(data.d_dw_residual_, stream_view_);
      max_residual = std::max(max_residual, dw_residual_norm);
      if (dw_residual_norm > 1e-2) {
        settings.log.printf("|| dw + E'*dx - bound_rhs || = %.2e\n", dw_residual_norm);
      }
    }
  }

  if (debug) {
    raft::common::nvtx::range fun_scope("Barrier: wv_residual GPU");

    // wv_residual <- v .* dw + w .* dv - complementarity_wv_rhs
    cub::DeviceTransform::Transform(
      cuda::std::make_tuple(data.d_complementarity_wv_rhs_.data(),
                            data.d_w_.data(),
                            data.d_v_.data(),
                            data.d_dw_.data(),
                            data.d_dv_.data()),
      data.d_wv_residual_.data(),
      data.d_wv_residual_.size(),
      [] HD(f_t complementarity_wv_rhs, f_t w, f_t v, f_t dw, f_t dv) {
        return v * dw + w * dv - complementarity_wv_rhs;
      },
      stream_view_.get());
    RAFT_CHECK_CUDA(stream_view_.get());
    const f_t wv_residual_norm =
      device_vector_norm_inf<i_t, f_t>(data.d_wv_residual_, stream_view_);
    max_residual = std::max(max_residual, wv_residual_norm);
    if (wv_residual_norm > 1e-2) {
      settings.log.printf("|| V dw + W dv - rwv || = %.2e\n", wv_residual_norm);
    }
  }

  return 0;
}

template <typename i_t, typename f_t>
void fill_linear_complementarity_target(iteration_data_t<i_t, f_t>& data,
                                        raft::device_span<f_t> target,
                                        raft::device_span<const f_t> xz_rhs,
                                        raft::device_span<const f_t> x,
                                        cuda::stream_ref stream)
{
  if (target.empty()) return;
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(xz_rhs.data(), x.data(), data.d_is_direct_free_linear_.data()),
    target.data(),
    target.size(),
    [] HD(f_t complementarity_xz_rhs, f_t x_val, i_t is_direct_free_linear) {
      if (is_direct_free_linear) return f_t(0);
      return complementarity_xz_rhs / x_val;
    },
    stream.get());
  RAFT_CHECK_CUDA(stream.get());
}

template <typename i_t, typename f_t>
void fill_affine_cone_complementarity_target(iteration_data_t<i_t, f_t>& data,
                                             i_t cone_var_start,
                                             i_t m_c,
                                             cuda::stream_ref stream)
{
  if (m_c == 0) return;
  auto& cones = data.cones();
  cones.x     = raft::device_span<f_t>(data.d_x_.data() + cone_var_start, m_c);
  cones.z     = raft::device_span<f_t>(data.d_z_.data() + cone_var_start, m_c);
  auto cone_target =
    raft::device_span<f_t>(data.d_complementarity_target_.data() + cone_var_start, m_c);
  cub::DeviceTransform::Transform(
    cones.z.data(), cone_target.data(), m_c, [] HD(f_t z_val) { return -z_val; }, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CHECK_CUDA(stream.get());
}

template <typename i_t, typename f_t>
void fill_corrector_cone_complementarity_target(iteration_data_t<i_t, f_t>& data,
                                                i_t cone_var_start,
                                                i_t m_c,
                                                f_t sigma_mu,
                                                cuda::stream_ref stream)
{
  if (m_c == 0) return;
  auto& cones = data.cones();
  cones.x     = raft::device_span<f_t>(data.d_x_.data() + cone_var_start, m_c);
  cones.z     = raft::device_span<f_t>(data.d_z_.data() + cone_var_start, m_c);
  auto cone_target =
    raft::device_span<f_t>(data.d_complementarity_target_.data() + cone_var_start, m_c);
  compute_combined_cone_rhs_term(
    raft::device_span<const f_t>(data.d_dx_aff_.data() + cone_var_start, m_c),
    raft::device_span<const f_t>(data.d_dz_aff_.data() + cone_var_start, m_c),
    cones,
    sigma_mu,
    cone_target,
    stream);
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_affine_rhs(iteration_data_t<i_t, f_t>& data)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_affine_rhs");
  const bool has_soc       = data.has_cones();
  const i_t linear_size    = data.linear_xz_size(lp.num_cols);
  const i_t cone_var_start = data.cone_start();
  const i_t m_c            = data.cone_entry_count();

  // D2D: RHS = residuals (all on device)
  data.cone_combined_step_ = false;
  data.cone_sigma_mu_      = f_t(0);
  raft::copy(
    data.d_h_.data(), data.d_primal_residual_.data(), data.d_primal_residual_.size(), stream_view_);
  raft::copy(data.d_dual_rhs_.data(),
             data.d_dual_residual_.data(),
             data.d_dual_residual_.size(),
             stream_view_);
  data.d_bound_rhs_.resize(data.d_bound_residual_.size(), stream_view_);
  raft::copy(data.d_bound_rhs_.data(),
             data.d_bound_residual_.data(),
             data.d_bound_residual_.size(),
             stream_view_);
  data.d_dw_.resize(data.d_bound_residual_.size(), stream_view_);
  raft::copy(
    data.d_dw_.data(), data.d_bound_residual_.data(), data.d_bound_residual_.size(), stream_view_);

  // xz -> -x .* z for the linear complementarity block.
  negate_complementarity_rhs<f_t>(
    raft::device_span<f_t>(data.d_complementarity_xz_rhs_.data(), linear_size),
    raft::device_span<const f_t>(data.d_complementarity_xz_residual_.data(), linear_size),
    stream_view_);
  // w.*v -> -w .* v.
  negate_complementarity_rhs<f_t>(
    raft::device_span<f_t>(data.d_complementarity_wv_rhs_.data(),
                           data.d_complementarity_wv_rhs_.size()),
    raft::device_span<const f_t>(data.d_complementarity_wv_residual_.data(),
                                 data.d_complementarity_wv_residual_.size()),
    stream_view_);
  RAFT_CHECK_CUDA(stream_view_.get());

  fill_linear_complementarity_target<i_t, f_t>(
    data,
    raft::device_span<f_t>(data.d_complementarity_target_.data(), linear_size),
    raft::device_span<const f_t>(data.d_complementarity_xz_rhs_.data(), linear_size),
    raft::device_span<const f_t>(data.d_x_.data(), linear_size),
    stream_view_);
  if (has_soc) {
    cuopt_assert(cone_var_start + m_c == lp.num_cols, "barrier expects [linear | cone] layout");
    fill_affine_cone_complementarity_target<i_t, f_t>(data, cone_var_start, m_c, stream_view_);
  }
}

// Affine complementarity term of one element, with the step lengths read from the reduce helper's
// device results; also saves (dx, dz) as the affine direction.
template <typename i_t, typename f_t>
struct affine_complementarity_op_t {
  raft::device_span<const f_t> step_results;
  bool has_soc;
  bool equal_steps;
  raft::device_span<const f_t> x, z, dx, dz;
  raft::device_span<f_t> dx_aff, dz_aff;

  HD f_t operator()(size_t idx) const
  {
    const step_lengths_t<f_t> alpha = barrier_reduce_helper_t<i_t, f_t>::combine_step_lengths(
      step_results.data(), has_soc, equal_steps);
    dx_aff[idx] = dx[idx];
    dz_aff[idx] = dz[idx];
    return (x[idx] + alpha.primal * dx[idx]) * (z[idx] + alpha.dual * dz[idx]);
  }
};

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_target_mu(
  iteration_data_t<i_t, f_t>& data, f_t mu, f_t& mu_aff, f_t& sigma, f_t& new_mu)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_target_mu");
  const bool has_soc = data.has_cones();

  max_step_lengths_async(data);
  auto& rh                = data.reduce_helper_;
  const auto step_results = rh.results_device();
  const bool equal_steps  = data.Q.n > 0 || has_soc;
  using affine_op         = affine_complementarity_op_t<i_t, f_t>;

  rh.affine_complementarity_sums_async(affine_op{step_results,
                                                 has_soc,
                                                 equal_steps,
                                                 cuopt::make_span(data.d_x_),
                                                 cuopt::make_span(data.d_z_),
                                                 cuopt::make_span(data.d_dx_),
                                                 cuopt::make_span(data.d_dz_),
                                                 cuopt::make_span(data.d_dx_aff_),
                                                 cuopt::make_span(data.d_dz_aff_)},
                                       data.d_x_.size(),
                                       affine_op{step_results,
                                                 has_soc,
                                                 equal_steps,
                                                 cuopt::make_span(data.d_w_),
                                                 cuopt::make_span(data.d_v_),
                                                 cuopt::make_span(data.d_dw_),
                                                 cuopt::make_span(data.d_dv_),
                                                 cuopt::make_span(data.d_dw_aff_),
                                                 cuopt::make_span(data.d_dv_aff_)},
                                       data.d_w_.size(),
                                       stream_view_);
  raft::copy(data.d_dy_aff_.data(), data.d_dy_.data(), data.d_dy_.size(), stream_view_);
  rh.sync(stream_view_);
  const f_t complementarity_aff_sum = rh.affine_xz_sum() + rh.affine_wv_sum();

  const f_t mu_denom = data.complementarity_degree(data.x.size(), data.n_upper_bounds);
  mu_aff             = complementarity_aff_sum / mu_denom;
  sigma              = std::max(0.0, std::min(1.0, std::pow(mu_aff / mu, 3.0)));
  new_mu             = sigma * mu_aff;
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_cc_rhs(iteration_data_t<i_t, f_t>& data, f_t& new_mu)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_cc_rhs");
  const bool has_soc    = data.has_cones();
  const i_t linear_size = data.linear_xz_size(lp.num_cols);

  fill_linear_cc_rhs<i_t, f_t>(
    raft::device_span<f_t>(data.d_complementarity_xz_rhs_.data(), linear_size),
    raft::device_span<const f_t>(data.d_dx_aff_.data(), linear_size),
    raft::device_span<const f_t>(data.d_dz_aff_.data(), linear_size),
    new_mu,
    raft::device_span<const i_t>(data.d_is_direct_free_linear_.data(), linear_size),
    stream_view_);

  const i_t cone_var_start = data.cone_start();
  const i_t m_c            = data.cone_entry_count();

  fill_linear_complementarity_target<i_t, f_t>(
    data,
    raft::device_span<f_t>(data.d_complementarity_target_.data(), linear_size),
    raft::device_span<const f_t>(data.d_complementarity_xz_rhs_.data(), linear_size),
    raft::device_span<const f_t>(data.d_x_.data(), linear_size),
    stream_view_);
  if (has_soc) {
    cuopt_assert(cone_var_start + m_c == lp.num_cols, "barrier expects [linear | cone] layout");
    fill_corrector_cone_complementarity_target<i_t, f_t>(
      data, cone_var_start, m_c, new_mu, stream_view_);
  }

  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(data.d_dw_aff_.data(), data.d_dv_aff_.data()),
    data.d_complementarity_wv_rhs_.data(),
    data.d_complementarity_wv_rhs_.size(),
    [new_mu] HD(f_t dw_aff, f_t dv_aff) { return -(dw_aff * dv_aff) + new_mu; },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  // Zero the corrector RHS on device
  RAFT_CUDA_TRY(
    cudaMemsetAsync(data.d_h_.data(), 0, sizeof(f_t) * data.d_h_.size(), stream_view_.get()));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    data.d_dual_rhs_.data(), 0, sizeof(f_t) * data.d_dual_rhs_.size(), stream_view_.get()));
  if (data.n_upper_bounds > 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(
      data.d_bound_rhs_.data(), 0, sizeof(f_t) * data.d_bound_rhs_.size(), stream_view_.get()));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(data.d_dw_.data(), 0, sizeof(f_t) * data.d_dw_.size(), stream_view_.get()));
  }
  data.cone_combined_step_ = has_soc;
  data.cone_sigma_mu_      = has_soc ? new_mu : f_t(0);
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_final_direction(iteration_data_t<i_t, f_t>& data)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_final_direction");

  // dw = dw_aff + dw_cc
  // dx = dx_aff + dx_cc
  // dy = dy_aff + dy_cc
  // dv = dv_aff + dv_cc
  // dz = dz_aff + dz_cc
  // Note: dw_cc - dz_cc are stored in dw - dz

  // Transforms are grouped according to vector sizes.
  assert(data.d_dw_.size() == data.d_dv_.size());
  assert(data.d_dx_.size() == data.d_dz_.size());
  assert(data.d_dw_aff_.size() == data.d_dv_aff_.size());
  assert(data.d_dx_aff_.size() == data.d_dz_aff_.size());
  assert(data.d_dy_aff_.size() == data.d_dy_.size());

  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(
      data.d_dw_aff_.data(), data.d_dv_aff_.data(), data.d_dw_.data(), data.d_dv_.data()),
    thrust::make_zip_iterator(data.d_dw_.data(), data.d_dv_.data()),
    data.d_dw_.size(),
    [] HD(f_t dw_aff, f_t dv_aff, f_t dw, f_t dv) -> thrust::tuple<f_t, f_t> {
      return {dw + dw_aff, dv + dv_aff};
    },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(
      data.d_dx_aff_.data(), data.d_dz_aff_.data(), data.d_dx_.data(), data.d_dz_.data()),
    thrust::make_zip_iterator(data.d_dx_.data(), data.d_dz_.data()),
    data.d_dx_.size(),
    [] HD(f_t dx_aff, f_t dz_aff, f_t dx, f_t dz) -> thrust::tuple<f_t, f_t> {
      return {dx + dx_aff, dz + dz_aff};
    },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(data.d_dy_aff_.data(), data.d_dy_.data()),
    data.d_dy_.data(),
    data.d_dy_.size(),
    [] HD(f_t dy_aff, f_t dy) { return dy + dy_aff; },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_primal_dual_step_length(iteration_data_t<i_t, f_t>& data,
                                                                 f_t step_scale,
                                                                 f_t& step_primal,
                                                                 f_t& step_dual)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_primal_dual_step_length");
  const bool has_soc = data.has_cones();

  max_step_lengths_async(data);
  data.reduce_helper_.sync(stream_view_);
  const step_lengths_t<f_t> max_step =
    data.reduce_helper_.step_lengths(has_soc, data.Q.n > 0 || has_soc);

  step_primal = step_scale * max_step.primal;
  step_dual   = step_scale * max_step.dual;
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_next_iterate(iteration_data_t<i_t, f_t>& data,
                                                      f_t step_scale,
                                                      f_t step_primal,
                                                      f_t step_dual)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_next_iterate");

  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(data.d_w_.data(), data.d_v_.data(), data.d_dw_.data(), data.d_dv_.data()),
    thrust::make_zip_iterator(data.d_w_.data(), data.d_v_.data()),
    data.d_dw_.size(),
    [step_primal, step_dual] HD(f_t w, f_t v, f_t dw, f_t dv) -> thrust::tuple<f_t, f_t> {
      return {w + step_primal * dw, v + step_dual * dv};
    },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(data.d_x_.data(), data.d_z_.data(), data.d_dx_.data(), data.d_dz_.data()),
    thrust::make_zip_iterator(data.d_x_.data(), data.d_z_.data()),
    data.d_dx_.size(),
    [step_primal, step_dual] HD(f_t x, f_t z, f_t dx, f_t dz) -> thrust::tuple<f_t, f_t> {
      return {x + step_primal * dx, z + step_dual * dz};
    },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  cub::DeviceTransform::Transform(
    cuda::std::make_tuple(data.d_y_.data(), data.d_dy_.data()),
    data.d_y_.data(),
    data.d_y_.size(),
    [step_dual] HD(f_t y, f_t dy) { return y + step_dual * dy; },
    stream_view_.get());
  RAFT_CHECK_CUDA(stream_view_.get());
  // Do not handle free variables for quadratic problems
  i_t num_free_variables = presolve_info.free_variable_pairs.size() / 2;
  if (num_free_variables > 0 && data.Q.n == 0) {
    auto d_free_variable_pairs = device_copy(presolve_info.free_variable_pairs, stream_view_);
    thrust::for_each(rmm::exec_policy(stream_view_),
                     thrust::make_counting_iterator(0),
                     thrust::make_counting_iterator(num_free_variables),
                     [span_free_variable_pairs = cuopt::make_span(d_free_variable_pairs),
                      span_x                   = cuopt::make_span(data.d_x_),
                      my_step_scale            = step_scale] __device__(i_t i) {
                       // Not coalesced
                       i_t k       = 2 * i;
                       i_t u       = span_free_variable_pairs[k];
                       i_t v       = span_free_variable_pairs[k + 1];
                       f_t u_val   = span_x[u];
                       f_t v_val   = span_x[v];
                       f_t min_val = cuda::std::min(u_val, v_val);
                       f_t eta     = my_step_scale * min_val;
                       span_x[u] -= eta;
                       span_x[v] -= eta;
                     });
  }
}

template <typename i_t, typename f_t>
void barrier_solver_t<i_t, f_t>::compute_residual_norms_mu_and_objective(
  iteration_data_t<i_t, f_t>& data,
  f_t& primal_residual_norm,
  f_t& dual_residual_norm,
  f_t& complementarity_residual_norm,
  f_t& mu,
  f_t& primal_objective,
  f_t& dual_objective)
{
  raft::common::nvtx::range fun_scope("Barrier: compute_residual_norms_mu_and_objective");

  gpu_compute_residuals(data.d_w_, data.d_x_, data.d_y_, data.d_v_, data.d_z_, data);

  auto& rh = data.reduce_helper_;

  const bool has_soc       = data.has_cones();
  const i_t linear_xz_size = data.linear_xz_size(data.d_complementarity_xz_residual_.size());
  auto linear_xz_span =
    raft::device_span<const f_t>(data.d_complementarity_xz_residual_.data(), linear_xz_size);

  // All *_async calls below must stay on stream_view_: correctness relies on strict
  // single-stream FIFO ordering, so that the single rh.sync() at the bottom is enough for every
  // result to be ready on the host.
  rh.primal_residual_norm_async(data.d_primal_residual_, data.d_bound_residual_, stream_view_);
  rh.dual_residual_norm_async(data.d_dual_residual_, stream_view_);
  rh.complementarity_residual_norm_async(
    linear_xz_span, data.d_complementarity_wv_residual_, stream_view_);
  if (has_soc) {
    raft::device_span<f_t> cone_dot = data.cones().scratch.template get_slot<0>();
    data.cones().segmented_sum(
      data.d_complementarity_xz_residual_.data() + data.cone_start(), cone_dot, stream_view_);
    rh.cone_complementarity_residual_async(cone_dot, stream_view_);
  }
  rh.mu_terms_async(
    data.d_complementarity_xz_residual_, data.d_complementarity_wv_residual_, stream_view_);

  cublasHandle_t cublas_handle = lp.handle_ptr->get_cublas_handle();
  rh.cTx_async(data.d_c_, data.d_x_, cublas_handle, stream_view_);
  rh.bTy_async(data.d_b_, data.d_y_, cublas_handle, stream_view_);
  rh.uTv_async(data.d_restrict_u_, data.d_v_, cublas_handle, stream_view_);
  if (data.Q.n > 0) {
    auto cusparse_d_x = data.cusparse_view_.create_vector(data.d_x_);
    auto cusparse_Qx  = data.cusparse_view_.create_vector(data.d_Qx_);
    data.cusparse_Q_view_.spmv(1.0, cusparse_d_x.get(), 0.0, cusparse_Qx.get());
    rh.xTQx_async(data.d_Qx_, data.d_x_, cublas_handle, stream_view_);
  }

  rh.sync(stream_view_);

  primal_residual_norm = std::max(rh.primal_residual(), rh.bound_residual());
  dual_residual_norm   = rh.dual_residual_norm();

  complementarity_residual_norm = std::max(rh.complementarity_xz_linear(), rh.complementarity_wv());
  if (has_soc) {
    complementarity_residual_norm =
      std::max(complementarity_residual_norm, rh.complementarity_cone());
  }

  const f_t mu_denom = data.complementarity_degree(data.x.size(), data.n_upper_bounds);
  mu                 = (rh.mu_xz_sum() + rh.mu_wv_sum()) / mu_denom;

  const f_t quad_objective = (data.Q.n > 0) ? 0.5 * rh.xTQx() : f_t(0);
  primal_objective         = rh.cTx() + quad_objective;
  dual_objective           = rh.bTy() - rh.uTv() - quad_objective;

#ifdef CHECK_OBJECTIVE_GAP
  rmm::device_scalar<f_t> d_xz(stream_view_);
  rmm::device_scalar<f_t> d_wv(stream_view_);
  rmm::device_scalar<f_t> d_rdx(stream_view_);
  rmm::device_scalar<f_t> d_rpy(stream_view_);
  rmm::device_scalar<f_t> d_rwv(stream_view_);
  rmm::device_scalar<f_t> d_p(stream_view_);
  rmm::device_scalar<f_t> d_y(stream_view_);
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_x_.size(),
                                                  data.d_x_.data(),
                                                  1,
                                                  data.d_z_.data(),
                                                  1,
                                                  d_xz.data(),
                                                  stream_view_.get()));
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_w_.size(),
                                                  data.d_w_.data(),
                                                  1,
                                                  data.d_v_.data(),
                                                  1,
                                                  d_wv.data(),
                                                  stream_view_.get()));
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_x_.size(),
                                                  data.d_x_.data(),
                                                  1,
                                                  data.d_dual_residual_.data(),
                                                  1,
                                                  d_rdx.data(),
                                                  stream_view_.get()));
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_y_.size(),
                                                  data.d_y_.data(),
                                                  1,
                                                  data.d_primal_residual_.data(),
                                                  1,
                                                  d_rpy.data(),
                                                  stream_view_.get()));
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_bound_residual_.size(),
                                                  data.d_bound_residual_.data(),
                                                  1,
                                                  data.d_v_.data(),
                                                  1,
                                                  d_rwv.data(),
                                                  stream_view_.get()));
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_primal_residual_.size(),
                                                  data.d_primal_residual_.data(),
                                                  1,
                                                  data.d_primal_residual_.data(),
                                                  1,
                                                  d_p.data(),
                                                  stream_view_.get()));
  RAFT_CUBLAS_TRY(raft::linalg::detail::cublasdot(lp.handle_ptr->get_cublas_handle(),
                                                  data.d_y_.size(),
                                                  data.d_y_.data(),
                                                  1,
                                                  data.d_y_.data(),
                                                  1,
                                                  d_y.data(),
                                                  stream_view_.get()));
  f_t xz  = d_xz.value(stream_view_);
  f_t wv  = d_wv.value(stream_view_);
  f_t rdx = d_rdx.value(stream_view_);
  f_t rpy = d_rpy.value(stream_view_);
  f_t rwv = d_rwv.value(stream_view_);
  f_t p   = d_p.value(stream_view_);
  f_t y   = d_y.value(stream_view_);

  stream_view_.sync();

  f_t objective_gap_1 = primal_objective - dual_objective;
  f_t objective_gap_2 = xz + wv + rdx - rpy + rwv;

  settings.log.printf("Objective gap 1: %.2e, Objective gap 2: %.2e Diff: %.2e\n",
                      objective_gap_1,
                      objective_gap_2,
                      std::abs(objective_gap_1 - objective_gap_2));
  settings.log.printf(
    "Objective - Complementarity: %.2e, rdx: %.2e, rpy: %.2e, rwv: %.2e, p: %.2e, y: %.2e\n",
    std::abs(objective_gap_1 - (xz + wv)),
    rdx,
    rpy,
    rwv,
    p,
    y);
#endif
}

template <typename i_t, typename f_t>
lp_status_t barrier_solver_t<i_t, f_t>::check_for_suboptimal_solution(
  iteration_data_t<i_t, f_t>& data,
  f_t start_time,
  i_t iter,
  f_t& primal_objective,
  f_t& primal_residual_norm,
  f_t& dual_residual_norm,
  f_t& complementarity_residual_norm,
  f_t& objective_gap,
  f_t& relative_primal_residual,
  f_t& relative_dual_residual,
  f_t& relative_complementarity_residual,
  f_t& relative_objective_gap,
  lp_solution_t<i_t, f_t>& solution)
{
  raft::common::nvtx::range fun_scope("Barrier: check_for_suboptimal_solution");
  bool small_gap = (!data.has_cones() && data.Q.n == 0) ||
                   relative_objective_gap < settings.barrier_relaxed_relative_objective_gap_tol;
  if (relative_primal_residual < settings.barrier_relaxed_feasibility_tol &&
      relative_dual_residual < settings.barrier_relaxed_optimality_tol &&
      relative_complementarity_residual < settings.barrier_relaxed_complementarity_tol &&
      small_gap && primal_objective == primal_objective) {
    raft::copy(data.x.data(), data.d_x_.data(), data.d_x_.size(), stream_view_);
    raft::copy(data.y.data(), data.d_y_.data(), data.d_y_.size(), stream_view_);
    raft::copy(data.z.data(), data.d_z_.data(), data.d_z_.size(), stream_view_);
    raft::copy(data.v.data(), data.d_v_.data(), data.d_v_.size(), stream_view_);
    stream_view_.sync();
    data.to_solution(lp,
                     iter,
                     primal_objective,
                     compute_user_objective(lp, primal_objective),
                     primal_residual_norm,
                     data.cusparse_view_,
                     solution);
    settings.log.printf("\n");
    settings.log.printf(
      "Suboptimal solution found in %d iterations and %.2f seconds\n", iter, toc(start_time));
    settings.log.printf("Objective %+.8e\n", compute_user_objective(lp, primal_objective));
    settings.log.printf("Primal infeasibility (abs/rel): %8.2e/%8.2e\n",
                        primal_residual_norm,
                        relative_primal_residual);
    settings.log.printf(
      "Dual infeasibility   (abs/rel): %8.2e/%8.2e\n", dual_residual_norm, relative_dual_residual);
    settings.log.printf("Complementarity gap  (abs/rel): %8.2e/%8.2e\n",
                        complementarity_residual_norm,
                        relative_complementarity_residual);
    settings.log.printf(
      "Objective gap        (abs/rel): %8.2e/%8.2e\n", objective_gap, relative_objective_gap);
    settings.log.printf("\n");
    return lp_status_t::OPTIMAL;  // TODO: Barrier should probably have a separate suboptimal
                                  // status
  }

  f_t primal_objective_save = data.c.inner_product(data.x_save);
  f_t dual_objective_save =
    data.b.inner_product(data.y_save) - data.restrict_u_.inner_product(data.v_save);
  if (data.Q.n > 0) {
    dense_vector_t<i_t, f_t> Qx_save(data.Q.n);
    dense_vector_t<i_t, f_t> x_save_host(data.Q.n);
    std::copy(data.x_save.begin(), data.x_save.begin() + data.Q.n, x_save_host.begin());
    matrix_vector_multiply(data.Q, 1.0, x_save_host, 0.0, Qx_save);
    f_t quad_objective = 0.5 * x_save_host.inner_product(Qx_save);
    primal_objective_save += quad_objective;
    dual_objective_save -= quad_objective;
  }

  f_t objective_gap_save, relative_objective_gap_save;
  compute_objective_gap(lp,
                        primal_objective_save,
                        dual_objective_save,
                        objective_gap_save,
                        relative_objective_gap_save);
  bool small_gap_save =
    (!data.has_cones() && data.Q.n == 0) ||
    relative_objective_gap_save < settings.barrier_relaxed_relative_objective_gap_tol;

  if (data.relative_primal_residual_save < settings.barrier_relaxed_feasibility_tol &&
      data.relative_dual_residual_save < settings.barrier_relaxed_optimality_tol &&
      data.relative_complementarity_residual_save < settings.barrier_relaxed_complementarity_tol &&
      small_gap_save) {
    settings.log.printf("Restoring previous solution\n");
    data.restore_saved_iterate();
    data.to_solution(lp,
                     iter,
                     primal_objective_save,
                     compute_user_objective(lp, primal_objective_save),
                     data.primal_residual_norm_save,
                     data.cusparse_view_,
                     solution);
    settings.log.printf("\n");
    settings.log.printf(
      "Suboptimal solution found in %d iterations and %.2f seconds\n", iter, toc(start_time));
    settings.log.printf("Objective %+.8e\n", compute_user_objective(lp, primal_objective_save));
    settings.log.printf("Primal infeasibility (abs/rel): %8.2e/%8.2e\n",
                        data.primal_residual_norm_save,
                        data.relative_primal_residual_save);
    settings.log.printf("Dual infeasibility   (abs/rel): %8.2e/%8.2e\n",
                        data.dual_residual_norm_save,
                        data.relative_dual_residual_save);
    settings.log.printf("Complementarity gap  (abs/rel): %8.2e/%8.2e\n",
                        data.complementarity_residual_norm_save,
                        data.relative_complementarity_residual_save);
    settings.log.printf("Objective gap        (abs/rel): %8.2e/%8.2e\n",
                        objective_gap_save,
                        relative_objective_gap_save);
    settings.log.printf("\n");
    return lp_status_t::OPTIMAL;  // TODO: Barrier should probably have a separate suboptimal
                                  // status
  } else {
    settings.log.printf(
      "Primal residual %.2e dual residual %.2e complementarity residual %.2e objective gap %.2e\n",
      relative_primal_residual,
      relative_dual_residual,
      relative_complementarity_residual,
      relative_objective_gap);
  }
  settings.log.printf("Current and saved solutions do not satisfy relaxed barrier tolerances\n");
  return lp_status_t::NUMERICAL_ISSUES;
}

template <typename i_t, typename f_t>
lp_status_t barrier_solver_t<i_t, f_t>::barrier_advanced_solve(f_t start_time,
                                                               lp_solution_t<i_t, f_t>& solution,
                                                               iteration_data_t<i_t, f_t>& data)
{
  if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
    settings.log.printf("Barrier solver halted\n");
    return lp_status_t::CONCURRENT_LIMIT;
  }
  if (data.indefinite_Q) { return lp_status_t::NUMERICAL_ISSUES; }
  if (data.symbolic_status != 0) {
    settings.log.printf("Error in symbolic analysis\n");
    return lp_status_t::NUMERICAL_ISSUES;
  }
  settings.log.printf("Barrier setup complete at %.2f seconds\n", toc(start_time));

  {
    data.cusparse_dual_residual_ = data.cusparse_view_.create_vector(data.d_dual_residual_);
    data.cusparse_r1_            = data.cusparse_view_.create_vector(data.d_r1_);
    data.cusparse_tmp4_          = data.cusparse_view_.create_vector(data.d_tmp4_);
    data.cusparse_h_             = data.cusparse_view_.create_vector(data.d_h_);
    data.cusparse_dx_residual_   = data.cusparse_view_.create_vector(data.d_dx_residual_);
    data.cusparse_u_             = data.cusparse_view_.create_vector(data.d_u_);
    data.cusparse_y_residual_    = data.cusparse_view_.create_vector(data.d_y_residual_);
    data.restrict_u_.resize(data.n_upper_bounds);

    settings.log.printf("Elapsed time                : %.2fs\n", toc(start_time));

    if (toc(start_time) > settings.time_limit) {
      settings.log.printf("Barrier time limit exceeded\n");
      return lp_status_t::TIME_LIMIT;
    }

    // Handle automatic adaptive regularization (-1: auto, 0: off, 1: on).
    // Policy is already applied to data.dual_perturb during construction
    // (before form_augmented / initial_point).
    const bool adaptive_regularization =
      should_use_adaptive_regularization(settings, data.has_cones());
    if (settings.barrier_adaptive_regularization == -1 && adaptive_regularization) {
      settings.log.printf("Adaptive regularization enabled\n");
    }

    // Refinement state is per solve; a cached iteration_data still holds the previous solve's.
    data.dynamic_ir            = dynamic_iterative_refinement_t<i_t, f_t>{};
    data.use_high_accuracy_ir_ = false;

    i_t initial_status = initial_point(data);
    if (toc(start_time) > settings.time_limit) {
      settings.log.printf("Barrier time limit exceeded\n");
      return lp_status_t::TIME_LIMIT;
    }
    if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
      settings.log.printf("Barrier solver halted\n");
      return lp_status_t::CONCURRENT_LIMIT;
    }
    if (initial_status != 0) {
      settings.log.printf("Unable to compute initial point\n");
      return lp_status_t::NUMERICAL_ISSUES;
    }
    // Upload initial point to device and compute initial residuals/norms on GPU
    data.d_complementarity_wv_residual_.resize(data.n_upper_bounds, stream_view_);
    data.d_complementarity_wv_rhs_.resize(data.n_upper_bounds, stream_view_);
    data.d_x_.resize(data.x.size(), stream_view_);
    raft::copy(data.d_x_.data(), data.x.data(), data.x.size(), stream_view_);
    data.d_y_.resize(data.y.size(), stream_view_);
    raft::copy(data.d_y_.data(), data.y.data(), data.y.size(), stream_view_);
    data.d_z_.resize(data.z.size(), stream_view_);
    raft::copy(data.d_z_.data(), data.z.data(), data.z.size(), stream_view_);
    data.d_w_.resize(data.w.size(), stream_view_);
    raft::copy(data.d_w_.data(), data.w.data(), data.w.size(), stream_view_);
    data.d_v_.resize(data.v.size(), stream_view_);
    raft::copy(data.d_v_.data(), data.v.data(), data.v.size(), stream_view_);
    data.d_upper_bounds_.resize(data.upper_bounds.size(), stream_view_);
    raft::copy(data.d_upper_bounds_.data(),
               data.upper_bounds.data(),
               data.upper_bounds.size(),
               stream_view_);
    data.d_upper_.resize(lp.upper.size(), stream_view_);
    raft::copy(data.d_upper_.data(), lp.upper.data(), lp.upper.size(), stream_view_);
    data.d_bound_residual_.resize(data.n_upper_bounds, stream_view_);

    f_t norm_b = vector_norm_inf<i_t, f_t>(data.b, stream_view_);
    f_t norm_c = vector_norm_inf<i_t, f_t>(data.c, stream_view_);

    dense_vector_t<i_t, f_t> upper(lp.upper);
    data.gather_upper_bounds(upper, data.restrict_u_);
    data.d_restrict_u_.resize(data.restrict_u_.size(), stream_view_);
    raft::copy(
      data.d_restrict_u_.data(), data.restrict_u_.data(), data.restrict_u_.size(), stream_view_);

    f_t primal_residual_norm, dual_residual_norm, complementarity_residual_norm;
    f_t mu;
    f_t primal_objective, dual_objective;
    compute_residual_norms_mu_and_objective(data,
                                            primal_residual_norm,
                                            dual_residual_norm,
                                            complementarity_residual_norm,
                                            mu,
                                            primal_objective,
                                            dual_objective);
    f_t user_primal_objective = compute_user_objective(lp, primal_objective);
    f_t user_dual_objective   = compute_user_objective(lp, dual_objective);

    f_t relative_primal_residual = primal_residual_norm / (1.0 + norm_b);
    f_t relative_dual_residual   = dual_residual_norm / (1.0 + norm_c);
    f_t relative_complementarity_residual =
      complementarity_residual_norm /
      (1.0 + std::min(std::abs(user_primal_objective), std::abs(primal_objective)));

    f_t objective_gap, relative_objective_gap;
    compute_objective_gap(
      lp, primal_objective, dual_objective, objective_gap, relative_objective_gap);

    data.w_save = data.w;
    data.x_save = data.x;
    data.y_save = data.y;
    data.v_save = data.v;
    data.z_save = data.z;

    i_t iter = 0;
    settings.log.printf("\n");
    settings.log.printf(
      "                  Objective                         Infeasibility        Time\n");
    settings.log.printf(
      "Iter   Primal              Dual                Primal   Dual    Compl.   Elapsed\n");
    float64_t elapsed_time = toc(start_time);
    settings.log.printf("%3d   %+.12e %+.12e %.2e %.2e %.2e %.3f\n",
                        iter,
                        user_primal_objective,
                        user_dual_objective,
                        relative_primal_residual,
                        relative_dual_residual,
                        relative_complementarity_residual,
                        elapsed_time);

    bool small_gap = (!data.has_cones() && data.Q.n == 0) ||
                     relative_objective_gap < settings.barrier_relaxed_relative_objective_gap_tol;
    bool converged =
      primal_residual_norm < settings.barrier_relative_feasibility_tol &&
      dual_residual_norm < settings.barrier_relative_optimality_tol &&
      complementarity_residual_norm < settings.barrier_relative_complementarity_tol && small_gap;

    const i_t iteration_limit = settings.iteration_limit;

    // Adaptive regularization for the augmented system.
    f_t dual_perturb   = (settings.barrier_dual_regularization >= 0)
                           ? settings.barrier_dual_regularization
                           : (adaptive_regularization ? 1e-8 : 0);
    f_t primal_perturb = (settings.barrier_primal_regularization >= 0)
                           ? settings.barrier_primal_regularization
                           : (data.has_cones() ? 1e-8 : 1e-6);

    while (iter < iteration_limit) {
      raft::common::nvtx::range fun_scope("Barrier: iteration");

      if (toc(start_time) > settings.time_limit) {
        settings.log.printf("Barrier time limit exceeded\n");
        return lp_status_t::TIME_LIMIT;
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        settings.log.printf("Barrier solver halted\n");
        return lp_status_t::CONCURRENT_LIMIT;
      }

      // The affine step factorizes; the corrector reuses that factorization.
      // Both IR errors determine regularization for the next iteration's
      // augmented matrix after corrector refinement.
      compute_affine_rhs(data);
      f_t max_affine_residual = 0.0;

      i_t status;
      {
        raft::common::nvtx::range fun_scope("Barrier: search_direction (affine)");
        status =
          gpu_compute_search_direction(data, dual_perturb, primal_perturb, max_affine_residual);
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        settings.log.printf("Barrier solver halted\n");
        return lp_status_t::CONCURRENT_LIMIT;
      }

      if (status < 0) {
        settings.log.printf("Search direction computation failed (affine step)\n");
        return check_for_suboptimal_solution(data,
                                             start_time,
                                             iter,
                                             primal_objective,
                                             primal_residual_norm,
                                             dual_residual_norm,
                                             complementarity_residual_norm,
                                             objective_gap,
                                             relative_primal_residual,
                                             relative_dual_residual,
                                             relative_complementarity_residual,
                                             relative_objective_gap,
                                             solution);
      }
      if (toc(start_time) > settings.time_limit) {
        settings.log.printf("Barrier time limit exceeded\n");
        return lp_status_t::TIME_LIMIT;
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        settings.log.printf("Barrier solver halted\n");
        return lp_status_t::CONCURRENT_LIMIT;
      }

      f_t mu_aff, sigma, new_mu;
      compute_target_mu(data, mu, mu_aff, sigma, new_mu);

      compute_cc_rhs(data, new_mu);

      // Corrector / centering step: reuses the factorization built by the
      // affine call above, so the perturbation is fixed for this solve
      f_t max_corrector_residual = 0.0;

      {
        raft::common::nvtx::range fun_scope("Barrier: search_direction (corrector)");
        status =
          gpu_compute_search_direction(data, dual_perturb, primal_perturb, max_corrector_residual);
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        settings.log.printf("Barrier solver halted\n");
        return lp_status_t::CONCURRENT_LIMIT;
      }
      if (status < 0) {
        settings.log.printf("Search direction computation failed (corrector step)\n");
        return check_for_suboptimal_solution(data,
                                             start_time,
                                             iter,
                                             primal_objective,
                                             primal_residual_norm,
                                             dual_residual_norm,
                                             complementarity_residual_norm,
                                             objective_gap,
                                             relative_primal_residual,
                                             relative_dual_residual,
                                             relative_complementarity_residual,
                                             relative_objective_gap,
                                             solution);
      }
      data.has_factorization = false;
      data.has_solve_info    = false;
      if (toc(start_time) > settings.time_limit) {
        settings.log.printf("Barrier time limit exceeded\n");
        return lp_status_t::TIME_LIMIT;
      }
      if (settings.concurrent_halt != nullptr && *settings.concurrent_halt == 1) {
        settings.log.printf("Barrier solver halted\n");
        return lp_status_t::CONCURRENT_LIMIT;
      }

      compute_final_direction(data);
      f_t step_primal, step_dual;
      compute_primal_dual_step_length(data, settings.barrier_step_scale, step_primal, step_dual);

      compute_next_iterate(data, settings.barrier_step_scale, step_primal, step_dual);

      compute_residual_norms_mu_and_objective(data,
                                              primal_residual_norm,
                                              dual_residual_norm,
                                              complementarity_residual_norm,
                                              mu,
                                              primal_objective,
                                              dual_objective);

      f_t user_primal_objective = compute_user_objective(lp, primal_objective);
      relative_primal_residual  = primal_residual_norm / (1.0 + norm_b);
      relative_dual_residual    = dual_residual_norm / (1.0 + norm_c);
      relative_complementarity_residual =
        complementarity_residual_norm /
        (1.0 + std::min(std::abs(user_primal_objective), std::abs(primal_objective)));

      compute_objective_gap(
        lp, primal_objective, dual_objective, objective_gap, relative_objective_gap);

      if ((data.has_cones() || settings.barrier_adaptive_iterative_refinement) &&
          !data.use_high_accuracy_ir_ && relative_primal_residual < 1e-6 &&
          relative_dual_residual < 1e-6 && relative_complementarity_residual < 1e-6) {
        data.use_high_accuracy_ir_ = true;
      }

      const iterate_residuals_t<f_t> current_residuals{relative_primal_residual,
                                                       relative_dual_residual,
                                                       relative_complementarity_residual,
                                                       relative_objective_gap};
      const iterate_residuals_t<f_t> saved_residuals{data.relative_primal_residual_save,
                                                     data.relative_dual_residual_save,
                                                     data.relative_complementarity_residual_save,
                                                     data.relative_objective_gap_save};
      const iterate_residuals_t<f_t> relaxed_tolerances{
        settings.barrier_relaxed_feasibility_tol,
        settings.barrier_relaxed_optimality_tol,
        settings.barrier_relaxed_complementarity_tol,
        settings.barrier_relaxed_relative_objective_gap_tol};
      if (should_save_iterate(current_residuals,
                              saved_residuals,
                              relaxed_tolerances,
                              data.has_cones() || data.Q.n > 0) &&
          std::isfinite(primal_objective) && std::isfinite(dual_objective)) {
        settings.log.debug(
          "Saving solution at iter %d: feasibility %.2e, optimality %.2e, complementarity "
          "%.2e\n",
          iter + 1,
          relative_primal_residual,
          relative_dual_residual,
          relative_complementarity_residual);
        raft::copy(data.w.data(), data.d_w_.data(), data.d_w_.size(), stream_view_);
        raft::copy(data.x.data(), data.d_x_.data(), data.d_x_.size(), stream_view_);
        raft::copy(data.y.data(), data.d_y_.data(), data.d_y_.size(), stream_view_);
        raft::copy(data.v.data(), data.d_v_.data(), data.d_v_.size(), stream_view_);
        raft::copy(data.z.data(), data.d_z_.data(), data.d_z_.size(), stream_view_);
        stream_view_.sync();
        data.w_save                                 = data.w;
        data.x_save                                 = data.x;
        data.y_save                                 = data.y;
        data.v_save                                 = data.v;
        data.z_save                                 = data.z;
        data.relative_primal_residual_save          = relative_primal_residual;
        data.relative_dual_residual_save            = relative_dual_residual;
        data.relative_complementarity_residual_save = relative_complementarity_residual;
        data.relative_objective_gap_save            = relative_objective_gap;
        data.primal_residual_norm_save              = primal_residual_norm;
        data.dual_residual_norm_save                = dual_residual_norm;
        data.complementarity_residual_norm_save     = complementarity_residual_norm;
      }

      iter++;
      elapsed_time = toc(start_time);

      if (primal_objective != primal_objective || dual_objective != dual_objective) {
        settings.log.printf("Numerical error in objective\n");
        return check_for_suboptimal_solution(data,
                                             start_time,
                                             iter,
                                             primal_objective,
                                             primal_residual_norm,
                                             dual_residual_norm,
                                             complementarity_residual_norm,
                                             objective_gap,
                                             relative_primal_residual,
                                             relative_dual_residual,
                                             relative_complementarity_residual,
                                             relative_objective_gap,
                                             solution);
      }

      settings.log.printf("%3d   %+.12e %+.12e %.2e %.2e %.2e %.3f\n",
                          iter,
                          compute_user_objective(lp, primal_objective),
                          compute_user_objective(lp, dual_objective),
                          relative_primal_residual,
                          relative_dual_residual,
                          relative_complementarity_residual,
                          elapsed_time);

      bool primal_feasible = relative_primal_residual < settings.barrier_relative_feasibility_tol;
      bool dual_feasible   = relative_dual_residual < settings.barrier_relative_optimality_tol;
      bool small_gap =
        relative_complementarity_residual < settings.barrier_relative_complementarity_tol;
      bool small_objective_gap =
        (!data.has_cones() && data.Q.n == 0) ||
        relative_objective_gap < settings.barrier_relative_objective_gap_tol;

      converged = primal_feasible && dual_feasible && small_gap && small_objective_gap;

      if (converged) {
        settings.log.printf("\n");
        settings.log.printf(
          "Optimal solution found in %d iterations and %.3fs\n", iter, toc(start_time));
        settings.log.printf("Objective %+.8e\n", compute_user_objective(lp, primal_objective));
        settings.log.printf("Primal infeasibility (abs/rel): %8.2e/%8.2e\n",
                            primal_residual_norm,
                            relative_primal_residual);
        settings.log.printf("Dual infeasibility   (abs/rel): %8.2e/%8.2e\n",
                            dual_residual_norm,
                            relative_dual_residual);
        settings.log.printf("Complementarity gap  (abs/rel): %8.2e/%8.2e\n",
                            complementarity_residual_norm,
                            relative_complementarity_residual);
        settings.log.printf(
          "Objective gap        (abs/rel): %8.2e/%8.2e\n", objective_gap, relative_objective_gap);
        settings.log.printf("\n");
        raft::copy(data.x.data(), data.d_x_.data(), data.d_x_.size(), stream_view_);
        raft::copy(data.y.data(), data.d_y_.data(), data.d_y_.size(), stream_view_);
        raft::copy(data.z.data(), data.d_z_.data(), data.d_z_.size(), stream_view_);
        raft::copy(data.v.data(), data.d_v_.data(), data.d_v_.size(), stream_view_);
        stream_view_.sync();
        data.to_solution(lp,
                         iter,
                         primal_objective,
                         compute_user_objective(lp, primal_objective),
                         primal_residual_norm,
                         data.cusparse_view_,
                         solution);
        return lp_status_t::OPTIMAL;
      }

      if (data.dynamic_iterative_refinement()) {
        data.dynamic_ir.update(settings,
                               relative_primal_residual,
                               relative_dual_residual,
                               relative_complementarity_residual,
                               std::min(step_primal, step_dual));
      }

      // Check if the solution is getting worse
      if (data.Q.n > 0 &&
          ((!primal_feasible &&
            relative_primal_residual > 100 * data.relative_primal_residual_save) ||
           (!dual_feasible && relative_dual_residual > 100 * data.relative_dual_residual_save) ||
           (!small_gap && relative_complementarity_residual >
                            10000 * data.relative_complementarity_residual_save))) {
        if (data.relative_primal_residual_save < settings.barrier_relaxed_feasibility_tol &&
            data.relative_dual_residual_save < settings.barrier_relaxed_optimality_tol &&
            data.relative_complementarity_residual_save <
              settings.barrier_relaxed_complementarity_tol) {
          return check_for_suboptimal_solution(data,
                                               start_time,
                                               iter,
                                               primal_objective,
                                               primal_residual_norm,
                                               dual_residual_norm,
                                               complementarity_residual_norm,
                                               objective_gap,
                                               relative_primal_residual,
                                               relative_dual_residual,
                                               relative_complementarity_residual,
                                               relative_objective_gap,
                                               solution);
        }
      }
    }
    raft::copy(data.x.data(), data.d_x_.data(), data.d_x_.size(), stream_view_);
    raft::copy(data.y.data(), data.d_y_.data(), data.d_y_.size(), stream_view_);
    raft::copy(data.z.data(), data.d_z_.data(), data.d_z_.size(), stream_view_);
    raft::copy(data.v.data(), data.d_v_.data(), data.d_v_.size(), stream_view_);
    stream_view_.sync();
    data.to_solution(lp,
                     iter,
                     primal_objective,
                     compute_user_objective(lp, primal_objective),
                     primal_residual_norm,
                     data.cusparse_view_,
                     solution);
    return lp_status_t::ITERATION_LIMIT;
  }
}

template <typename i_t, typename f_t>
lp_status_t barrier_solver_t<i_t, f_t>::solve_with_cache(
  f_t start_time,
  lp_solution_t<i_t, f_t>& solution,
  cuopt::mathematical_optimization::barrier_cache_t<i_t, f_t>* cache)
{
  settings.log.printf("Barrier solver started at %.2f seconds\n", toc(start_time));
  try {
    raft::common::nvtx::range fun_scope("Barrier: solve_with_cache");

    i_t n = lp.num_cols;
    i_t m = lp.num_rows;
    solution.resize(m, n);
    settings.log.printf(
      "Barrier solver: %d constraints, %d variables, %ld nonzeros\n", m, n, lp.A.col_start[n]);
    if (lp.Q.n > 0) {
      settings.log.printf("Quadratic objective matrix  : %d nonzeros\n", lp.Q.row_start[lp.Q.n]);
    }

    std::unique_ptr<iteration_data_t<i_t, f_t>> owned_data;
    if (cache != nullptr) {
      auto* cached = cache->release_iteration_data();
      if (cached) { owned_data.reset(cached); }
    }
    if (!owned_data) {
      if (cache != nullptr) { cache->clear(); }
      settings.log.printf(
        "Barrier: cache reuse failed; cached iteration_data is missing or invalid\n");
      return lp_status_t::NUMERICAL_ISSUES;
    }
    try {
      if (!owned_data->reset_iterate_state(settings)) {
        owned_data.reset();
        if (cache != nullptr) { cache->clear(); }
        settings.log.printf(
          "Barrier: cache reuse failed; cached iteration_data is missing or invalid\n");
        return lp_status_t::NUMERICAL_ISSUES;
      }
    } catch (const raft::cuda_error&) {
      owned_data.reset();
      if (cache != nullptr) { cache->clear(); }
      settings.log.printf(
        "Barrier: cache reuse failed; cached iteration_data is missing or invalid\n");
      return lp_status_t::NUMERICAL_ISSUES;
    }

    lp_status_t status = barrier_advanced_solve(start_time, solution, *owned_data);
    return store_or_clear_cache(cache, owned_data, status);
  } catch (const raft::cuda_error& e) {
    settings.log.printf("Error in barrier_solver_t: %s\n", e.what());
    return lp_status_t::NUMERICAL_ISSUES;
  } catch (const std::bad_alloc& e) {
    settings.log.printf("Out of memory in barrier_solver_t: %s\n", e.what());
    return lp_status_t::NUMERICAL_ISSUES;
  }
}

template <typename i_t, typename f_t>
lp_status_t barrier_solver_t<i_t, f_t>::solve(
  f_t start_time,
  lp_solution_t<i_t, f_t>& solution,
  cuopt::mathematical_optimization::barrier_cache_t<i_t, f_t>* cache)
{
  settings.log.printf("Barrier solver started at %.2f seconds\n", toc(start_time));
  try {
    raft::common::nvtx::range fun_scope("Barrier: solve");

    i_t n = lp.num_cols;
    i_t m = lp.num_rows;

    solution.resize(m, n);
    settings.log.printf(
      "Barrier solver: %d constraints, %d variables, %ld nonzeros\n", m, n, lp.A.col_start[n]);

    settings.log.printf("\n");

    if (lp.Q.n > 0) {
      settings.log.printf("Quadratic objective matrix  : %d nonzeros\n", lp.Q.row_start[lp.Q.n]);
    }
    if (lp.second_order_cone_dims.size() > 0) {
      settings.log.printf("Second-order cones          : %d\n",
                          static_cast<int>(lp.second_order_cone_dims.size()));
    }

    // Compute the number of free variables
    i_t num_free_variables = presolve_info.free_variable_pairs.size() / 2;
    if (num_free_variables > 0) {
      settings.log.printf("Free variables              : %d\n", num_free_variables);
    }

    // Compute the number of upper bounds
    i_t num_upper_bounds = 0;
    for (i_t j = 0; j < n; j++) {
      if (lp.upper[j] < inf) { num_upper_bounds++; }
    }

    std::unique_ptr<iteration_data_t<i_t, f_t>> owned_data;
    if (cache != nullptr) { cache->store_iteration_data(nullptr); }

    csc_matrix_t<i_t, f_t> local_Q(lp.num_cols, 0, 0);
    csc_matrix_t<i_t, f_t>* Qin = &local_Q;
    if (cache != nullptr && cache->transform() != nullptr) {
      auto* xf      = cache->transform();
      xf->barrier_Q = std::make_unique<csc_matrix_t<i_t, f_t>>(lp.num_cols, 0, 0);
      Qin           = xf->barrier_Q.get();
    }
    if (lp.Q.n > 0) { create_Q(lp, *Qin); }
    owned_data         = std::make_unique<iteration_data_t<i_t, f_t>>(lp,
                                                              num_upper_bounds,
                                                              presolve_info.direct_free_variables,
                                                              *Qin,
                                                              settings,
                                                              std::move(device_A_),
                                                              std::move(device_Q_));
    lp_status_t status = barrier_advanced_solve(start_time, solution, *owned_data);
    return store_or_clear_cache(cache, owned_data, status);
  } catch (const raft::cuda_error& e) {
    settings.log.printf("Error in barrier_solver_t: %s\n", e.what());
    return lp_status_t::NUMERICAL_ISSUES;
  } catch (const std::bad_alloc& e) {
    // Covers rmm::out_of_memory and any other allocation failure. The barrier sizes its normal
    // equations from the problem, so a shape it cannot hold is a property of the input rather
    // than a defect, and the solvers running concurrently with it are unaffected.
    settings.log.printf("Out of memory in barrier_solver_t: %s\n", e.what());
    return lp_status_t::NUMERICAL_ISSUES;
  }
}

// Optimal: persist iteration_data_t on the cache. Otherwise drop it.
template <typename i_t, typename f_t>
lp_status_t store_or_clear_cache(cuopt::mathematical_optimization::barrier_cache_t<i_t, f_t>* cache,
                                 std::unique_ptr<iteration_data_t<i_t, f_t>>& owned_data,
                                 lp_status_t status)
{
  if (cache != nullptr && owned_data) {
    if (status == lp_status_t::OPTIMAL) {
      cache->store_iteration_data(owned_data.release());
    } else {
      cache->clear();
    }
  }
  return status;
}

void destroy_iteration_data(iteration_data_t<int, double>* data) { delete data; }

void apply_barrier_linear_objective(iteration_data_t<int, double>& data,
                                    double const* barrier_c,
                                    int n)
{
  cuopt_expects(barrier_c != nullptr && static_cast<int>(data.c.size()) == n &&
                  static_cast<int>(data.d_c_.size()) == n,
                error_type_t::ValidationError,
                "update_linear_objective: barrier linear objective size does not match cached "
                "iteration_data_t.");
  std::copy(barrier_c, barrier_c + n, data.c.data());
  raft::copy(
    data.d_c_.data(), data.c.data(), static_cast<std::size_t>(n), data.handle_ptr->get_stream());
}

void apply_barrier_rhs(iteration_data_t<int, double>& data, double const* barrier_b, int m)
{
  cuopt_expects(barrier_b != nullptr && static_cast<int>(data.b.size()) == m &&
                  static_cast<int>(data.d_b_.size()) == m,
                error_type_t::ValidationError,
                "update_rhs: barrier RHS size does not match cached iteration_data_t.");
  std::copy(barrier_b, barrier_b + m, data.b.data());
  raft::copy(
    data.d_b_.data(), data.b.data(), static_cast<std::size_t>(m), data.handle_ptr->get_stream());
}

void apply_barrier_quadratic_objective(iteration_data_t<int, double>& data,
                                       std::span<const double> barrier_Q_csr_x)
{
  if (data.Q.x.empty()) { return; }

  // GPU scaling builds device_Q_csc_ from barrier_lp.Q's CSR arrays; host scaling uploads Q (CSC).
  std::span<const double> device_values =
    data.device_Q_uses_csr_order_ ? barrier_Q_csr_x : std::span<const double>(data.Q.x);
  cuopt_expects(device_values.size() == data.device_Q_csc_.x.size(),
                error_type_t::ValidationError,
                "update_quadratic_objective: barrier Q size does not match cached "
                "iteration_data_t.");

  data.Qdiag.assign(data.c.size(), 0.0);
  for (int j = 0; j < data.Q.n; ++j) {
    for (int p = data.Q.col_start[j]; p < data.Q.col_start[j + 1]; ++p) {
      if (data.Q.i[p] == j) {
        data.Qdiag[j] = data.Q.x[p];
        break;
      }
    }
  }
  raft::copy(data.d_Q_diag_.data(), data.Qdiag.data(), data.Qdiag.size(), data.stream_view_);
  raft::copy(
    data.device_Q_csc_.x.data(), device_values.data(), device_values.size(), data.stream_view_);

  // Only the build pass of form_augmented writes Q's off-diagonal values.
  if (data.use_augmented) {
    thrust::for_each_n(rmm::exec_policy(data.stream_view_),
                       thrust::make_counting_iterator<int>(0),
                       data.A.n,
                       [aug_x         = cuopt::make_span(data.device_augmented.x),
                        aug_row_start = cuopt::make_span(data.device_augmented.row_start),
                        Qv            = data.device_Q_csc_.view()] __device__(int row) {
                         int q           = aug_row_start[row];
                         int p           = Qv.col_start[row];
                         const int p_end = Qv.col_start[row + 1];
                         for (; p < p_end && Qv.i[p] < row; ++p) {
                           aug_x[q++] = -Qv.x[p];
                         }
                         if (p < p_end && Qv.i[p] == row) { ++p; }
                         ++q;
                         for (; p < p_end; ++p) {
                           aug_x[q++] = -Qv.x[p];
                         }
                       });
    RAFT_CHECK_CUDA(data.stream_view_.get());
  }
  data.handle_ptr->sync_stream();
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE
template bool validate_barrier_cone_layout<int, double>(
  const lp_problem_t<int, double>& problem, const simplex_solver_settings_t<int, double>& settings);
template struct device_csc_matrix_deleter_t<int, double>;
template class barrier_solver_t<int, double>;
template class sparse_cholesky_base_t<int, double>;
template class sparse_cholesky_cudss_t<int, double>;
template class iteration_data_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::barrier
