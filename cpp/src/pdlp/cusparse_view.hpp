/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <cuopt/mathematical_optimization/pdlp/pdlp_hyper_params.cuh>
#include <pdlp/pdlp_climber_strategy.hpp>
#include <pdlp/saddle_point.hpp>
#include <pdlp/spmv_select.hpp>

#include <mip_heuristics/problem/problem.cuh>

#include <rmm/device_uvector.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/cusparse_macros.hpp>

#include <cusparse_v2.h>

#include <memory>
#include <type_traits>
#include <vector>

// cuSPARSE 12.8 ships with CUDA Toolkit 13.3
#define CUOPT_CUSPARSE_VER_12_8_UP (CUSPARSE_VERSION >= 12800)

namespace cuopt::mathematical_optimization::pdlp {

class reisp_plan;  // reisp_spmv.cuh (device code: included by cusparse_view.cu only)

// ---------------------------------------------------------------------------
// Deleters and unique_ptr aliases for cuSPARSE opaque handles.
//
// Each cuSPARSE handle (cusparseSpMatDescr_t etc.) is a typedef for a pointer
// to an opaque struct. We use std::remove_pointer_t to feed unique_ptr the
// pointee type so that unique_ptr<...>::pointer matches the cuSPARSE handle.
// ---------------------------------------------------------------------------

struct cusparse_sp_mat_deleter_t {
  void operator()(cusparseSpMatDescr_t descr) const noexcept
  {
    if (descr) { RAFT_CUSPARSE_TRY_NO_THROW(cusparseDestroySpMat(descr)); }
  }
};

struct cusparse_dn_vec_deleter_t {
  void operator()(cusparseDnVecDescr_t descr) const noexcept
  {
    if (descr) { RAFT_CUSPARSE_TRY_NO_THROW(cusparseDestroyDnVec(descr)); }
  }
};

struct cusparse_dn_mat_deleter_t {
  void operator()(cusparseDnMatDescr_t descr) const noexcept
  {
    if (descr) { RAFT_CUSPARSE_TRY_NO_THROW(cusparseDestroyDnMat(descr)); }
  }
};

using cusparse_sp_mat_uptr =
  std::unique_ptr<std::remove_pointer_t<cusparseSpMatDescr_t>, cusparse_sp_mat_deleter_t>;
using cusparse_dn_vec_uptr =
  std::unique_ptr<std::remove_pointer_t<cusparseDnVecDescr_t>, cusparse_dn_vec_deleter_t>;
using cusparse_dn_mat_uptr =
  std::unique_ptr<std::remove_pointer_t<cusparseDnMatDescr_t>, cusparse_dn_mat_deleter_t>;

// Borrowed views: identical to the raw cuSPARSE handle types but the alias makes the non-owning
// intent explicit at API boundaries. Pair with the *_uptr aliases above:
//   _uptr  -> owns the descriptor; the destructor calls cusparseDestroy*
//   _view  -> non-owning, just the raw handle, lifetime managed elsewhere
using cusparse_sp_mat_descr_view = cusparseSpMatDescr_t;
using cusparse_dn_vec_descr_view = cusparseDnVecDescr_t;
using cusparse_dn_mat_descr_view = cusparseDnMatDescr_t;

// Factory functions replacing the old `wrapper.create(...)` two-phase init.

template <typename i_t, typename f_t>
cusparse_sp_mat_uptr make_csr(
  int64_t m, int64_t n, int64_t nnz, i_t* offsets, i_t* indices, f_t* values)
{
  cusparseSpMatDescr_t descr{nullptr};
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsecreatecsr(&descr, m, n, nnz, offsets, indices, values));
  return cusparse_sp_mat_uptr{descr};
}

template <typename f_t>
cusparse_dn_vec_uptr make_dnvec(int64_t size, f_t* values)
{
  cusparseDnVecDescr_t descr{nullptr};
  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsecreatednvec(&descr, size, values));
  return cusparse_dn_vec_uptr{descr};
}

template <typename f_t>
cusparse_dn_mat_uptr make_dnmat(
  int64_t row, int64_t col, int64_t ld, f_t* values, cusparseOrder_t order)
{
  cusparseDnMatDescr_t descr{nullptr};
  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsecreatednmat(&descr, row, col, ld, values, order));
  return cusparse_dn_mat_uptr{descr};
}

#if CUOPT_CUSPARSE_VER_12_8_UP
// ---------------------------------------------------------------------------
// SpMVOp descriptor and plan deleters.
//
// The cusparseSpMVOp_{create,destroy}{Descr,Plan} symbols may not be present
// in the runtime cuSPARSE (the compiled CUDA version may differ from the one
// at runtime), so destruction is dispatched through dlsym. The deleters below
// resolve the destroy symbol at first use and cache it via a function-local
// static.
// ---------------------------------------------------------------------------

struct cusparse_spmvop_descr_deleter_t {
  void operator()(cusparseSpMVOpDescr_t descr) const noexcept;
};

struct cusparse_spmvop_plan_deleter_t {
  void operator()(cusparseSpMVOpPlan_t plan) const noexcept;
};

using cusparse_spmvop_descr_uptr =
  std::unique_ptr<std::remove_pointer_t<cusparseSpMVOpDescr_t>, cusparse_spmvop_descr_deleter_t>;
using cusparse_spmvop_plan_uptr =
  std::unique_ptr<std::remove_pointer_t<cusparseSpMVOpPlan_t>, cusparse_spmvop_plan_deleter_t>;

// Factories. `make_spmvop_descr` resolves cusparseSpMVOp_createDescr via dlsym.
cusparse_spmvop_descr_uptr make_spmvop_descr(cusparseHandle_t handle,
                                             cusparseOperation_t opA,
                                             cusparse_sp_mat_descr_view matA,
                                             cusparse_dn_vec_descr_view vecX,
                                             cusparse_dn_vec_descr_view vecY,
                                             cusparse_dn_vec_descr_view vecZ,
                                             cudaDataType computeType,
                                             rmm::device_uvector<uint8_t>& buffer,
                                             cusparseSpMVOpAlg_t alg = CUSPARSE_SPMVOP_ALG_DEFAULT);

// `make_spmvop_plan` passes nullptr/0 for ltoIRBuf/ltoIRSize so cuSPARSE JITs
// internally; cuOpt does not supply user-provided LTO IR.
cusparse_spmvop_plan_uptr make_spmvop_plan(cusparseHandle_t handle, cusparseSpMVOpDescr_t descr);
#endif  // CUOPT_CUSPARSE_VER_12_8_UP

template <typename i_t, typename f_t>
class cusparse_view_t {
 public:
  cusparse_view_t(raft::handle_t const* handle_ptr,
                  const mip::problem_t<i_t, f_t>& op_problem,
                  saddle_point_state_t<i_t, f_t>& current_saddle_point_state,
                  rmm::device_uvector<f_t>& _tmp_primal,
                  rmm::device_uvector<f_t>& _tmp_dual,
                  rmm::device_uvector<f_t>& _potential_next_dual_solution,
                  rmm::device_uvector<f_t>& _reflected_primal_solution,
                  const std::vector<pdlp_climber_strategy_t>& climber_strategies,
                  const pdlp::pdlp_hyper_params_t& hyper_params,
                  bool enable_mixed_precision_spmv);

  cusparse_view_t(raft::handle_t const* handle_ptr,
                  const mip::problem_t<i_t, f_t>& op_problem,
                  rmm::device_uvector<f_t>& _primal_solution,
                  rmm::device_uvector<f_t>& _dual_solution,
                  rmm::device_uvector<f_t>& _tmp_primal,
                  rmm::device_uvector<f_t>& _tmp_dual,
                  rmm::device_uvector<f_t>& _potential_next_primal,
                  rmm::device_uvector<f_t>& _potential_next_dual,
                  const rmm::device_uvector<f_t>& _A_T,
                  const rmm::device_uvector<i_t>& _A_T_offsets,
                  const rmm::device_uvector<i_t>& _A_T_indices,
                  const std::vector<pdlp_climber_strategy_t>& climber_strategies,
                  const pdlp::pdlp_hyper_params_t& hyper_params);

  cusparse_view_t(raft::handle_t const* handle_ptr,
                  const mip::problem_t<i_t, f_t>& op_problem,
                  const cusparse_view_t<i_t, f_t>& existing_cusparse_view,
                  f_t* _primal_solution,
                  f_t* _dual_solution,
                  f_t* _primal_gradient,
                  f_t* _dual_gradient);

  cusparse_view_t(raft::handle_t const* handle_ptr,
                  const rmm::device_uvector<f_t>&,               // Empty just to init the const&
                  const rmm::device_uvector<i_t>&,               // Empty just to init the const&
                  const std::vector<pdlp_climber_strategy_t>&);  // Empty just to init the const&

  const bool batch_mode_{false};

  raft::handle_t const* handle_ptr_{nullptr};

  // cusparse view of linear program
  cusparse_sp_mat_uptr A;
  cusparse_sp_mat_uptr A_T;
  cusparse_dn_vec_uptr c;

  // cusparse view of solutions
  cusparse_dn_vec_uptr primal_solution;
  cusparse_dn_vec_uptr dual_solution;

  // cusparse view of gradients
  cusparse_dn_vec_uptr primal_gradient;
  cusparse_dn_vec_uptr dual_gradient;

  // cusparse view of batch gradients
  cusparse_dn_mat_uptr batch_dual_gradients;

  // cusparse view of batch solutions
  cusparse_dn_mat_uptr batch_primal_solutions;
  cusparse_dn_mat_uptr batch_dual_solutions;
  cusparse_dn_mat_uptr batch_potential_next_dual_solution;
  cusparse_dn_mat_uptr batch_next_AtYs;
  cusparse_dn_mat_uptr batch_tmp_duals;
  cusparse_dn_mat_uptr batch_reflected_primal_solutions;
  cusparse_dn_mat_uptr batch_delta_primal_solutions;
  cusparse_dn_mat_uptr batch_delta_dual_solutions;

  // cusparse view of At * Y batch computation
  cusparse_dn_mat_uptr batch_current_AtYs;

  // cusparse view of auxillirary space needed for some spmm computations
  cusparse_dn_mat_uptr batch_tmp_primals;

  // cusparse view of At * Y computation
  cusparse_dn_vec_uptr current_AtY;  // Only used at very first iteration and after each restart to
                                     // average
  cusparse_dn_vec_uptr next_AtY;     // Next value is swapped out with current after each valid PDHG
                                     // step to save the first AtY SpMV in compute next primal
  cusparse_dn_vec_uptr potential_next_dual_solution;

  // cusparse view of auxiliary space needed for some spmv computations
  cusparse_dn_vec_uptr tmp_primal;
  cusparse_dn_vec_uptr tmp_dual;

  // reuse buffers for cusparse spmv
  rmm::device_uvector<uint8_t> buffer_non_transpose;
  rmm::device_uvector<uint8_t> buffer_transpose;

  // SpMVOp buffers for A and A_T
  rmm::device_uvector<uint8_t> buffer_non_transpose_spmvop{0, handle_ptr_->get_stream()};
  rmm::device_uvector<uint8_t> buffer_transpose_spmvop{0, handle_ptr_->get_stream()};

#if CUOPT_CUSPARSE_VER_12_8_UP
  // SpMVOp descriptors and plans for A and A_T (descr before plan so dtor destroys plan first)
  cusparse_spmvop_descr_uptr spmv_op_descr_A_;
  cusparse_spmvop_plan_uptr spmv_op_plan_A_;
  cusparse_spmvop_descr_uptr spmv_op_descr_A_t_;
  cusparse_spmvop_plan_uptr spmv_op_plan_A_t_;
#endif  // CUOPT_CUSPARSE_VER_12_8_UP
  // reuse buffers for cusparse spmm
  rmm::device_uvector<uint8_t> buffer_transpose_batch;
  rmm::device_uvector<uint8_t> buffer_non_transpose_batch;
  rmm::device_uvector<uint8_t> buffer_transpose_batch_row_row_;
  rmm::device_uvector<uint8_t> buffer_non_transpose_batch_row_row_;
  // Only when using reflection
  cusparse_dn_vec_uptr reflected_primal_solution;

  // Ref to the A_T found in either
  // Initial problem, we use it to have an unscaled A_T
  // PDLP copy of the problem which holds the scaled version
  // This works under the assumption that while PDLP is optimizing a problem, the original problem
  // is never modified by anyone (including MIP)
  const rmm::device_uvector<f_t>& A_T_;
  const rmm::device_uvector<i_t>& A_T_offsets_;
  const rmm::device_uvector<i_t>& A_T_indices_;

  // original A non-transpose matrix
  const rmm::device_uvector<f_t>& A_;
  const rmm::device_uvector<i_t>& A_offsets_;
  const rmm::device_uvector<i_t>& A_indices_;

  const std::vector<pdlp_climber_strategy_t>& climber_strategies_;

  // Mixed precision SpMV support (FP32 matrix with FP64 vectors/compute)
  // Only used when mixed_precision_enabled_ is true and f_t = double
  rmm::device_uvector<float> A_float_;                       // FP32 copy of A values
  rmm::device_uvector<float> A_T_float_;                     // FP32 copy of A_T values
  cusparse_sp_mat_uptr A_mixed_;                             // FP32 matrix descriptor for A
  cusparse_sp_mat_uptr A_T_mixed_;                           // FP32 matrix descriptor for A_T
  rmm::device_uvector<uint8_t> buffer_non_transpose_mixed_;  // SpMV buffer for mixed precision A
  rmm::device_uvector<uint8_t> buffer_transpose_mixed_;      // SpMV buffer for mixed precision A_T
  bool mixed_precision_enabled_{false};

  // Update FP32 matrix copies after scaling (must be called after scale_problem())
  void update_mixed_precision_matrices();

  // Redirects the cuSPARSE CSR structure pointers from op_problem_scaled_ to the original problem
  // so the duplicated row/column buffers can be freed.
  void redirect_cusparse_csr_structure_pointers(const mip::problem_t<i_t, f_t>& original_problem);
  // Creates SpMVOp plans. Must be called after scale_problem() so plans use the scaled matrix.
  void create_spmv_op_plans(bool is_reflected);

  // ---------------------------------------------------------------------------------------------
  // Runtime SpMV selection (PDLP hyper-parameter spmv_selection), see spmv_select.hpp. FP64 only.
  //
  // Every call PDLP makes is y = M x with alpha = 1 and beta = 0, M being A or A^T (an explicit CSR
  // copy of each). The candidates are
  // clang-format off
  //   csr_alg2_device   cusparseSpMV CSR_ALG2, device scalars         (shipped without SpMVOp)
  //   csr_alg2_host     cusparseSpMV CSR_ALG2, host scalars
  //   spmvop_device     cusparseSpMVOp, device scalars                (shipped with SpMVOp)
  //   spmvop_host       cusparseSpMVOp, host scalars
  //   spmvop_alg2_host  cusparseSpMVOp ALG2, host scalars (extra workspace)
  // clang-format on
  // Host scalars are baked into the captured CUDA graph; the pointer mode of the shared handle is
  // switched only around the call.
  enum class spmv_impl_t : int {
    csr_alg2_device,
    csr_alg2_host,
    spmvop_device,
    spmvop_host,
    spmvop_alg2_host,
    reisp  // row-length-binned SpMV of reisp_spmv.cuh; the plan is side.reisp_plans[variant]
  };
  static const char* spmv_impl_name(spmv_impl_t impl);

  struct spmv_side_t {
    spmv_impl_t impl{spmv_impl_t::spmvop_device};
    bool selected{false};  // a call other than the default was chosen: dispatch through run_*
    std::vector<std::shared_ptr<reisp_plan>> reisp_plans;  // one plan per parameter set tried
    int reisp_variant{0};  // index into reisp_plans of the chosen one
#if CUOPT_CUSPARSE_VER_12_8_UP
    // SpMVOp ALG2 objects, which the default path does not have. Declared buffer, descriptor, plan
    // so that the plan is destroyed first and the buffer last.
    std::unique_ptr<rmm::device_uvector<uint8_t>> buffer_alt;
    cusparse_spmvop_descr_uptr descr_alt;
    cusparse_spmvop_plan_uptr plan_alt;
#endif
  };
  spmv_side_t sel_At_;  // A^T * y (dual -> primal gradient side)
  spmv_side_t sel_A_;   // A * x   (reflected primal -> dual gradient side)
  double host_one_{1.0};
  double host_zero_{0.0};
  std::unique_ptr<rmm::device_scalar<double>> sel_alpha_dev_;  // scalars of the timing calls
  std::unique_ptr<rmm::device_scalar<double>> sel_beta_dev_;   // (device-mode candidates)

  // True when the selector chose another call for the side, which then must be called through
  // run_At_y / run_A_x.
  bool spmv_side_selected_At() const { return sel_At_.selected; }
  bool spmv_side_selected_A() const { return sel_A_.selected; }

  // y = A^T x or y = A x through the chosen candidate; vectors and device scalars are the ones PDLP
  // uses.
  void run_At_y(const f_t* alpha_dev, const f_t* beta_dev, cudaStream_t stream);
  void run_A_x(const f_t* alpha_dev, const f_t* beta_dev, cudaStream_t stream);

  // Times the candidates of both sides and records the winners. Must be called after
  // redirect_cusparse_csr_structure_pointers() and create_spmv_op_plans().
  void select_spmv_impls(bool is_reflected, const spmv_select::options_t& options);

 private:
  // One call y = M x of the given kind. at_side selects A^T (true) or A (false).
  void spmv_call_(spmv_impl_t impl,
                  bool at_side,
                  cusparse_dn_vec_descr_view x,
                  cusparse_dn_vec_descr_view y,
                  const f_t* alpha_dev,
                  const f_t* beta_dev,
                  cudaStream_t stream,
                  int variant = 0);
};

// Mixed precision SpMV: FP32 matrix with FP64 vectors and FP64 compute type
void mixed_precision_spmv(cusparseHandle_t handle,
                          cusparseOperation_t opA,
                          const double* alpha,
                          cusparse_sp_mat_descr_view matA,  // FP32 matrix
                          cusparse_dn_vec_descr_view vecX,  // FP64 vector
                          const double* beta,
                          cusparse_dn_vec_descr_view vecY,  // FP64 vector
                          cusparseSpMVAlg_t alg,
                          void* externalBuffer,
                          cudaStream_t stream);

size_t mixed_precision_spmv_buffersize(cusparseHandle_t handle,
                                       cusparseOperation_t opA,
                                       const double* alpha,
                                       cusparse_sp_mat_descr_view matA,  // FP32 matrix
                                       cusparse_dn_vec_descr_view vecX,  // FP64 vector
                                       const double* beta,
                                       cusparse_dn_vec_descr_view vecY,  // FP64 vector
                                       cusparseSpMVAlg_t alg,
                                       cudaStream_t stream);

#if CUDA_VER_12_4_UP
void mixed_precision_spmv_preprocess(cusparseHandle_t handle,
                                     cusparseOperation_t opA,
                                     const double* alpha,
                                     cusparse_sp_mat_descr_view matA,  // FP32 matrix
                                     cusparse_dn_vec_descr_view vecX,  // FP64 vector
                                     const double* beta,
                                     cusparse_dn_vec_descr_view vecY,  // FP64 vector
                                     cusparseSpMVAlg_t alg,
                                     void* externalBuffer,
                                     cudaStream_t stream);
#endif

#if CUDA_VER_12_4_UP
template <
  typename T,
  typename std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>>* = nullptr>
void my_cusparsespmm_preprocess(cusparseHandle_t handle,
                                cusparseOperation_t opA,
                                cusparseOperation_t opB,
                                const T* alpha,
                                cusparse_sp_mat_descr_view matA,
                                cusparse_dn_mat_descr_view matB,
                                const T* beta,
                                cusparse_dn_mat_descr_view matC,
                                cusparseSpMMAlg_t alg,
                                void* externalBuffer,
                                cudaStream_t stream);
#endif

bool is_cusparse_runtime_mixed_precision_supported();

// False if cuSparse version < 12.8 or runtime cuSPARSE does not export SpMVOp symbols. True
// otherwise.
bool is_cusparse_runtime_spmvop_supported();

#if CUOPT_CUSPARSE_VER_12_8_UP
// Dispatches to the runtime cusparseSpMVOp via dlsym so callers (e.g., pdhg.cu) never
// reference the symbol statically. Caller must have verified
// is_cusparse_runtime_spmvop_supported().
void cusparse_spmvop_run(cusparseHandle_t handle,
                         cusparseSpMVOpPlan_t plan,
                         const void* alpha,
                         const void* beta,
                         cusparse_dn_vec_descr_view vecX,
                         cusparse_dn_vec_descr_view vecY,
                         cusparse_dn_vec_descr_view vecZ,
                         cudaStream_t stream);
#endif  // CUOPT_CUSPARSE_VER_12_8_UP

}  // namespace cuopt::mathematical_optimization::pdlp
