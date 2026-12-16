/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/error.hpp>
#include <utilities/device_scalar_init.hpp>
#include <utilities/logger.hpp>
#include <utilities/macros.cuh>

#include <mip_heuristics/mip_constants.hpp>
#include <pdlp/cusparse_view.hpp>
#include <pdlp/pdlp_climber_strategy.hpp>
#include <pdlp/reisp_spmv.cuh>
#include <pdlp/utilities/pdlp_debug.hpp>
#include <pdlp/utils.cuh>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/cusparse_macros.hpp>
#include <raft/sparse/linalg/transpose.cuh>

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <thrust/fill.h>
#include <cub/device/device_transform.cuh>

#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct double_to_float_functor {
  __host__ __device__ float operator()(double val) const { return static_cast<float>(val); }
};

namespace cuopt::mathematical_optimization::pdlp {

// All factories and aliases for SpMat/DnVec/DnMat live in the header.
// Deleter operator() bodies for SpMVOpDescr/SpMVOpPlan are defined further down
// because they need dlsym-resolved cuSPARSE symbols.

#if CUDA_VER_12_4_UP
struct dynamic_load_runtime {
  static void* get_cusparse_runtime_handle()
  {
    auto close_cudart = [](void* handle) { ::dlclose(handle); };
    auto open_cudart  = []() {
      ::dlerror();
      int major_version;
      RAFT_CUSPARSE_TRY(cusparseGetProperty(libraryPropertyType_t::MAJOR_VERSION, &major_version));
      const std::string libname_ver_o = "libcusparse.so." + std::to_string(major_version) + ".0";
      const std::string libname_ver   = "libcusparse.so." + std::to_string(major_version);
      const std::string libname       = "libcusparse.so";

      auto ptr = ::dlopen(libname_ver_o.c_str(), RTLD_LAZY);
      if (!ptr) { ptr = ::dlopen(libname_ver.c_str(), RTLD_LAZY); }
      if (!ptr) { ptr = ::dlopen(libname.c_str(), RTLD_LAZY); }
      if (ptr) { return ptr; }

      EXE_CUOPT_FAIL("Unable to dlopen cusparse");
    };
    static std::unique_ptr<void, decltype(close_cudart)> cudart_handle{open_cudart(), close_cudart};
    return cudart_handle.get();
  }

  template <typename... Args>
  using function_sig = std::add_pointer_t<cusparseStatus_t(Args...)>;

  template <typename signature>
  static std::optional<signature> function(const char* func_name)
  {
    auto* runtime = get_cusparse_runtime_handle();
    auto* handle  = ::dlsym(runtime, func_name);
    if (!handle) { return std::nullopt; }
    auto* function_ptr = reinterpret_cast<signature>(handle);
    return std::optional<signature>(function_ptr);
  }
};

template <typename... Args>
using cusparse_sig = dynamic_load_runtime::function_sig<Args...>;

using cusparseSpMV_preprocess_sig = cusparse_sig<cusparseHandle_t,
                                                 cusparseOperation_t,
                                                 const void*,
                                                 cusparseConstSpMatDescr_t,
                                                 cusparseConstDnVecDescr_t,
                                                 const void*,
                                                 cusparseDnVecDescr_t,
                                                 cudaDataType,
                                                 cusparseSpMVAlg_t,
                                                 void*>;

// This is tmp until it's added to raft
template <
  typename T,
  typename std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>>* = nullptr>
void my_cusparsespmv_preprocess(cusparseHandle_t handle,
                                cusparseOperation_t opA,
                                const T* alpha,
                                cusparseConstSpMatDescr_t matA,
                                cusparseConstDnVecDescr_t vecX,
                                const T* beta,
                                cusparseDnVecDescr_t vecY,
                                cusparseSpMVAlg_t alg,
                                void* externalBuffer,
                                cudaStream_t stream)
{
  auto constexpr float_type = []() constexpr {
    if constexpr (std::is_same_v<T, float>) {
      return CUDA_R_32F;
    } else if constexpr (std::is_same_v<T, double>) {
      return CUDA_R_64F;
    }
  }();

  // There can be a missmatch between compiled CUDA version and the runtime CUDA version
  // Since cusparse is only available post >= 12.4 we need to use dlsym to make sure the symbol is
  // present at runtime
  static const auto func =
    dynamic_load_runtime::function<cusparseSpMV_preprocess_sig>("cusparseSpMV_preprocess");
  if (func.has_value()) {
    RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream));
    RAFT_CUSPARSE_TRY(
      (*func)(handle, opA, alpha, matA, vecX, beta, vecY, float_type, alg, externalBuffer));
  }
}
#endif

// TODO add proper checking
#if CUDA_VER_12_4_UP
template <typename T,
          typename std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>>*>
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
                                cudaStream_t stream)
{
  auto constexpr float_type = []() constexpr {
    if constexpr (std::is_same_v<T, float>) {
      return CUDA_R_32F;
    } else if constexpr (std::is_same_v<T, double>) {
      return CUDA_R_64F;
    }
  }();
  RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream));
  RAFT_CUSPARSE_TRY(cusparseSpMM_preprocess(
    handle, opA, opB, alpha, matA, matB, beta, matC, float_type, alg, externalBuffer));
}
#endif

#if CUOPT_CUSPARSE_VER_12_8_UP
// SpMVOp symbols. Resolved at runtime via dlsym, because the runtime minor version might not match
// the compiled minor version. We can go back to direct linking once CUDA 14 is adopted
using cusparseSpMVOp_destroyDescr_sig = cusparse_sig<cusparseSpMVOpDescr_t>;
using cusparseSpMVOp_destroyPlan_sig  = cusparse_sig<cusparseSpMVOpPlan_t>;
using cusparseSpMVOp_bufferSize_sig   = cusparse_sig<cusparseHandle_t,
                                                     cusparseOperation_t,
                                                     cusparseConstSpMatDescr_t,
                                                     cusparseConstDnVecDescr_t,
                                                     cusparseDnVecDescr_t,
                                                     cusparseDnVecDescr_t,
                                                     cudaDataType,
                                                     cusparseSpMVOpAlg_t,
                                                     size_t*>;
using cusparseSpMVOp_createDescr_sig  = cusparse_sig<cusparseHandle_t,
                                                     cusparseSpMVOpDescr_t*,
                                                     cusparseOperation_t,
                                                     cusparseConstSpMatDescr_t,
                                                     cusparseConstDnVecDescr_t,
                                                     cusparseDnVecDescr_t,
                                                     cusparseDnVecDescr_t,
                                                     cudaDataType,
                                                     cusparseSpMVOpAlg_t,
                                                     void*>;
using cusparseSpMVOp_createPlan_sig =
  cusparse_sig<cusparseHandle_t, cusparseSpMVOpDescr_t, cusparseSpMVOpPlan_t*, char*, size_t>;
using cusparseSpMVOp_sig = cusparse_sig<cusparseHandle_t,
                                        cusparseSpMVOpPlan_t,
                                        const void*,
                                        const void*,
                                        cusparseDnVecDescr_t,
                                        cusparseDnVecDescr_t,
                                        cusparseDnVecDescr_t>;

cusparseStatus_t cusparse_spmvop_buffer_size(cusparseHandle_t handle,
                                             cusparseOperation_t opA,
                                             cusparseSpMatDescr_t matA,
                                             cusparseDnVecDescr_t vecX,
                                             cusparseDnVecDescr_t vecY,
                                             cusparseDnVecDescr_t vecZ,
                                             cudaDataType computeType,
                                             size_t* bufferSize,
                                             cusparseSpMVOpAlg_t alg = CUSPARSE_SPMVOP_ALG_DEFAULT)
{
  static const auto fn =
    dynamic_load_runtime::function<cusparseSpMVOp_bufferSize_sig>("cusparseSpMVOp_bufferSize");
  return (*fn)(handle, opA, matA, vecX, vecY, vecZ, computeType, alg, bufferSize);
}

cusparseStatus_t cusparse_spmvop_create_descr(cusparseHandle_t handle,
                                              cusparseSpMVOpDescr_t* descr,
                                              cusparseOperation_t opA,
                                              cusparseSpMatDescr_t matA,
                                              cusparseDnVecDescr_t vecX,
                                              cusparseDnVecDescr_t vecY,
                                              cusparseDnVecDescr_t vecZ,
                                              cudaDataType computeType,
                                              void* buffer,
                                              cusparseSpMVOpAlg_t alg = CUSPARSE_SPMVOP_ALG_DEFAULT)
{
  static const auto fn =
    dynamic_load_runtime::function<cusparseSpMVOp_createDescr_sig>("cusparseSpMVOp_createDescr");
  return (*fn)(handle, descr, opA, matA, vecX, vecY, vecZ, computeType, alg, buffer);
}

void cusparse_spmvop_descr_deleter_t::operator()(cusparseSpMVOpDescr_t descr) const noexcept
{
  if (!descr) { return; }
  static const auto fn =
    dynamic_load_runtime::function<cusparseSpMVOp_destroyDescr_sig>("cusparseSpMVOp_destroyDescr");
  if (fn.has_value()) { RAFT_CUSPARSE_TRY_NO_THROW((*fn)(descr)); }
}

void cusparse_spmvop_plan_deleter_t::operator()(cusparseSpMVOpPlan_t plan) const noexcept
{
  if (!plan) { return; }
  static const auto fn =
    dynamic_load_runtime::function<cusparseSpMVOp_destroyPlan_sig>("cusparseSpMVOp_destroyPlan");
  if (fn.has_value()) { RAFT_CUSPARSE_TRY_NO_THROW((*fn)(plan)); }
}

cusparse_spmvop_descr_uptr make_spmvop_descr(cusparseHandle_t handle,
                                             cusparseOperation_t opA,
                                             cusparse_sp_mat_descr_view matA,
                                             cusparse_dn_vec_descr_view vecX,
                                             cusparse_dn_vec_descr_view vecY,
                                             cusparse_dn_vec_descr_view vecZ,
                                             cudaDataType computeType,
                                             rmm::device_uvector<uint8_t>& buffer,
                                             cusparseSpMVOpAlg_t alg)
{
  cusparseSpMVOpDescr_t descr{nullptr};
  RAFT_CUSPARSE_TRY(cusparse_spmvop_create_descr(
    handle, &descr, opA, matA, vecX, vecY, vecZ, computeType, buffer.data(), alg));
  return cusparse_spmvop_descr_uptr{descr};
}

cusparse_spmvop_plan_uptr make_spmvop_plan(cusparseHandle_t handle, cusparseSpMVOpDescr_t descr)
{
  static const auto fn =
    dynamic_load_runtime::function<cusparseSpMVOp_createPlan_sig>("cusparseSpMVOp_createPlan");
  if (!fn.has_value()) { EXE_CUOPT_FAIL("Unable to resolve cusparseSpMVOp_createPlan at runtime"); }
  cusparseSpMVOpPlan_t plan{nullptr};
  // cuOpt does not supply user-provided LTO IR; pass nullptr/0 so cuSPARSE JITs internally.
  RAFT_CUSPARSE_TRY((*fn)(handle, descr, &plan, /*ltoIRBuf=*/nullptr, /*ltoIRSize=*/0));
  return cusparse_spmvop_plan_uptr{plan};
}

void cusparse_spmvop_run(cusparseHandle_t handle,
                         cusparseSpMVOpPlan_t plan,
                         const void* alpha,
                         const void* beta,
                         cusparse_dn_vec_descr_view vecX,
                         cusparse_dn_vec_descr_view vecY,
                         cusparse_dn_vec_descr_view vecZ,
                         cudaStream_t stream)
{
  static const auto func = dynamic_load_runtime::function<cusparseSpMVOp_sig>("cusparseSpMVOp");
  RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream));
  RAFT_CUSPARSE_TRY((*func)(handle, plan, alpha, beta, vecX, vecY, vecZ));
}
#endif  // CUOPT_CUSPARSE_VER_12_8_UP

// This cstr is used in pdhg, step size strategy and in cuPDLPx infeasible detection
// A_T is owned by the scaled problem
// It was already transposed in the scaled_problem version
template <typename i_t, typename f_t>
cusparse_view_t<i_t, f_t>::cusparse_view_t(
  raft::handle_t const* handle_ptr,
  const mip::problem_t<i_t, f_t>& op_problem_scaled,
  saddle_point_state_t<i_t, f_t>& current_saddle_point_state,
  rmm::device_uvector<f_t>& _tmp_primal,
  rmm::device_uvector<f_t>& _tmp_dual,
  rmm::device_uvector<f_t>& _potential_next_dual_solution,
  rmm::device_uvector<f_t>& _reflected_primal_solution,
  const std::vector<pdlp_climber_strategy_t>& climber_strategies,
  const pdlp::pdlp_hyper_params_t& hyper_params,
  bool enable_mixed_precision_spmv)
  : batch_mode_(climber_strategies.size() > 1),
    handle_ptr_(handle_ptr),
    A_T_{op_problem_scaled.reverse_coefficients},
    A_T_offsets_{op_problem_scaled.reverse_offsets},
    A_T_indices_{op_problem_scaled.reverse_constraints},
    buffer_non_transpose{0, handle_ptr->get_stream()},
    buffer_transpose{0, handle_ptr->get_stream()},
    buffer_non_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_batch{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch{0, handle_ptr->get_stream()},
    buffer_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    A_{op_problem_scaled.coefficients},
    A_offsets_{op_problem_scaled.offsets},
    A_indices_{op_problem_scaled.variables},
    climber_strategies_(climber_strategies),
    A_float_{0, handle_ptr->get_stream()},
    A_T_float_{0, handle_ptr->get_stream()},
    buffer_non_transpose_mixed_{0, handle_ptr->get_stream()},
    buffer_transpose_mixed_{0, handle_ptr->get_stream()},
    mixed_precision_enabled_{false}
{
  raft::common::nvtx::range fun_scope("Initializing cuSparse view");

  PDLP_DEBUG_SYNC();
  PDLP_DEBUG_LOG("PDHG cusparse view init");

  // setup cusparse view
  A = make_csr<i_t, f_t>(op_problem_scaled.n_constraints,
                         op_problem_scaled.n_variables,
                         static_cast<int64_t>(A_.size()),
                         const_cast<i_t*>(op_problem_scaled.offsets.data()),
                         const_cast<i_t*>(op_problem_scaled.variables.data()),
                         const_cast<f_t*>(op_problem_scaled.coefficients.data()));

  A_T = make_csr<i_t, f_t>(op_problem_scaled.n_variables,
                           op_problem_scaled.n_constraints,
                           static_cast<int64_t>(A_T_.size()),
                           const_cast<i_t*>(A_T_offsets_.data()),
                           const_cast<i_t*>(A_T_indices_.data()),
                           const_cast<f_t*>(A_T_.data()));

  c = make_dnvec<f_t>(op_problem_scaled.n_variables,
                      const_cast<f_t*>(op_problem_scaled.objective_coefficients.data()));

  primal_solution = make_dnvec<f_t>(op_problem_scaled.n_variables,
                                    current_saddle_point_state.get_primal_solution().data());
  dual_solution   = make_dnvec<f_t>(op_problem_scaled.n_constraints,
                                  current_saddle_point_state.get_dual_solution().data());

  if (batch_mode_) {
    [[maybe_unused]] const bool is_cupdlpx = is_cupdlpx_restart<i_t, f_t>(hyper_params);
    cuopt_assert(is_cupdlpx, "Batch mode only supported with cuPDLPx restart");
    batch_dual_solutions               = make_dnmat<f_t>(op_problem_scaled.n_constraints,
                                           climber_strategies.size(),
                                           climber_strategies.size(),
                                           current_saddle_point_state.get_dual_solution().data(),
                                           CUSPARSE_ORDER_ROW);
    batch_current_AtYs                 = make_dnmat<f_t>(op_problem_scaled.n_variables,
                                         climber_strategies.size(),
                                         climber_strategies.size(),
                                         current_saddle_point_state.get_current_AtY().data(),
                                         CUSPARSE_ORDER_ROW);
    batch_potential_next_dual_solution = make_dnmat<f_t>(op_problem_scaled.n_constraints,
                                                         climber_strategies.size(),
                                                         op_problem_scaled.n_constraints,
                                                         _potential_next_dual_solution.data(),
                                                         CUSPARSE_ORDER_COL);
    batch_next_AtYs                    = make_dnmat<f_t>(op_problem_scaled.n_variables,
                                      climber_strategies.size(),
                                      op_problem_scaled.n_variables,
                                      current_saddle_point_state.get_next_AtY().data(),
                                      CUSPARSE_ORDER_COL);
    cuopt_assert(_reflected_primal_solution.size() >=
                   static_cast<size_t>(op_problem_scaled.n_variables) * climber_strategies.size(),
                 "Reflected primal solution undersized");
    batch_reflected_primal_solutions = make_dnmat<f_t>(op_problem_scaled.n_variables,
                                                       climber_strategies.size(),
                                                       climber_strategies.size(),
                                                       _reflected_primal_solution.data(),
                                                       CUSPARSE_ORDER_ROW);
    batch_dual_gradients             = make_dnmat<f_t>(op_problem_scaled.n_constraints,
                                           climber_strategies.size(),
                                           climber_strategies.size(),
                                           current_saddle_point_state.get_dual_gradient().data(),
                                           CUSPARSE_ORDER_ROW);
  }

  // Necessary even in non batch mode (because of infeasiblity detection)
  batch_delta_primal_solutions =
    make_dnmat<f_t>(op_problem_scaled.n_variables,
                    climber_strategies.size(),
                    op_problem_scaled.n_variables,
                    current_saddle_point_state.get_delta_primal().data(),
                    CUSPARSE_ORDER_COL);
  batch_delta_dual_solutions = make_dnmat<f_t>(op_problem_scaled.n_constraints,
                                               climber_strategies.size(),
                                               op_problem_scaled.n_constraints,
                                               current_saddle_point_state.get_delta_dual().data(),
                                               CUSPARSE_ORDER_COL);
  batch_tmp_duals            = make_dnmat<f_t>(op_problem_scaled.n_constraints,
                                    climber_strategies.size(),
                                    op_problem_scaled.n_constraints,
                                    _tmp_dual.data(),
                                    CUSPARSE_ORDER_COL);
  batch_tmp_primals          = make_dnmat<f_t>(op_problem_scaled.n_variables,
                                      climber_strategies.size(),
                                      op_problem_scaled.n_variables,
                                      _tmp_primal.data(),
                                      CUSPARSE_ORDER_COL);

  primal_gradient =
    make_dnvec<f_t>(current_saddle_point_state.get_primal_gradient().size(),  // It is 0 in cupdlpx
                    current_saddle_point_state.get_primal_gradient().data());
  dual_gradient = make_dnvec<f_t>(op_problem_scaled.n_constraints,
                                  current_saddle_point_state.get_dual_gradient().data());

  current_AtY = make_dnvec<f_t>(op_problem_scaled.n_variables,
                                current_saddle_point_state.get_current_AtY().data());
  next_AtY    = make_dnvec<f_t>(op_problem_scaled.n_variables,
                             current_saddle_point_state.get_next_AtY().data());

  potential_next_dual_solution =
    make_dnvec<f_t>(op_problem_scaled.n_constraints, _potential_next_dual_solution.data());

  tmp_primal = make_dnvec<f_t>(op_problem_scaled.n_variables, _tmp_primal.data());
  tmp_dual   = make_dnvec<f_t>(op_problem_scaled.n_constraints, _tmp_dual.data());
  if (hyper_params.use_reflected_primal_dual) {
    cuopt_assert(
      _reflected_primal_solution.size() >= static_cast<size_t>(op_problem_scaled.n_variables),
      "Reflected primal solution undersized");
    reflected_primal_solution =
      make_dnvec<f_t>(op_problem_scaled.n_variables, _reflected_primal_solution.data());
  }

  const rmm::device_scalar<f_t> alpha{one_v<f_t>, handle_ptr->get_stream()};
  const rmm::device_scalar<f_t> beta{zero_v<f_t>, handle_ptr->get_stream()};
  size_t buffer_size_non_transpose = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A.get(),
                                                  c.get(),
                                                  beta.data(),
                                                  dual_solution.get(),
                                                  CUSPARSE_SPMV_CSR_ALG2,
                                                  &buffer_size_non_transpose,
                                                  handle_ptr->get_stream().get()));
  buffer_non_transpose.resize(buffer_size_non_transpose, handle_ptr->get_stream());

  size_t buffer_size_transpose = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A_T.get(),
                                                  dual_solution.get(),
                                                  beta.data(),
                                                  c.get(),
                                                  CUSPARSE_SPMV_CSR_ALG2,
                                                  &buffer_size_transpose,
                                                  handle_ptr->get_stream().get()));

  buffer_transpose.resize(buffer_size_transpose, handle_ptr->get_stream());

  // We need it even in non batch mode since we also use SpMM in infeasibility detection
  size_t buffer_size_transpose_batch = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmm_bufferSize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A_T.get(),
                                                  batch_delta_dual_solutions.get(),
                                                  beta.data(),
                                                  batch_tmp_primals.get(),
                                                  CUSPARSE_SPMM_CSR_ALG3,
                                                  &buffer_size_transpose_batch,
                                                  handle_ptr->get_stream().get()));

  buffer_transpose_batch.resize(buffer_size_transpose_batch, handle_ptr->get_stream());
  size_t buffer_size_non_transpose_batch = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmm_bufferSize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A.get(),
                                                  batch_delta_primal_solutions.get(),
                                                  beta.data(),
                                                  batch_tmp_duals.get(),
                                                  CUSPARSE_SPMM_CSR_ALG3,
                                                  &buffer_size_non_transpose_batch,
                                                  handle_ptr->get_stream().get()));
  buffer_non_transpose_batch.resize(buffer_size_non_transpose_batch, handle_ptr->get_stream());

  // In row row the buffer size may be different
  if (batch_mode_) {
    size_t buffer_size_transpose_batch_row_row = 0;
    RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmm_bufferSize(
      handle_ptr_->get_cusparse_handle(),
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      alpha.data(),
      A_T.get(),
      batch_dual_solutions.get(),
      beta.data(),
      batch_current_AtYs.get(),
      (deterministic_batch_pdlp) ? CUSPARSE_SPMM_CSR_ALG3 : CUSPARSE_SPMM_CSR_ALG2,
      &buffer_size_transpose_batch_row_row,
      handle_ptr->get_stream().get()));
    buffer_transpose_batch_row_row_.resize(buffer_size_transpose_batch_row_row,
                                           handle_ptr->get_stream());
    size_t buffer_size_non_transpose_batch_row_row = 0;
    RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmm_bufferSize(
      handle_ptr_->get_cusparse_handle(),
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      alpha.data(),
      A.get(),
      batch_reflected_primal_solutions.get(),
      beta.data(),
      batch_dual_gradients.get(),
      (deterministic_batch_pdlp) ? CUSPARSE_SPMM_CSR_ALG3 : CUSPARSE_SPMM_CSR_ALG2,
      &buffer_size_non_transpose_batch_row_row,
      handle_ptr->get_stream().get()));
    buffer_non_transpose_batch_row_row_.resize(buffer_size_non_transpose_batch_row_row,
                                               handle_ptr->get_stream());
  }

#if CUDA_VER_12_4_UP
  my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A.get(),
                             c.get(),
                             beta.data(),
                             dual_solution.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             buffer_non_transpose.data(),
                             handle_ptr->get_stream().get());

  my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A_T.get(),
                             dual_solution.get(),
                             beta.data(),
                             c.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             buffer_transpose.data(),
                             handle_ptr->get_stream().get());
  my_cusparsespmm_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A_T.get(),
                             batch_delta_dual_solutions.get(),
                             beta.data(),
                             batch_tmp_primals.get(),
                             CUSPARSE_SPMM_CSR_ALG3,
                             buffer_transpose_batch.data(),
                             handle_ptr->get_stream().get());

  my_cusparsespmm_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A.get(),
                             batch_delta_primal_solutions.get(),
                             beta.data(),
                             batch_tmp_duals.get(),
                             CUSPARSE_SPMM_CSR_ALG3,
                             buffer_non_transpose_batch.data(),
                             handle_ptr->get_stream().get());
  if (batch_mode_) {
    my_cusparsespmm_preprocess(
      handle_ptr_->get_cusparse_handle(),
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      alpha.data(),
      A_T.get(),
      batch_dual_solutions.get(),
      beta.data(),
      batch_current_AtYs.get(),
      (deterministic_batch_pdlp) ? CUSPARSE_SPMM_CSR_ALG3 : CUSPARSE_SPMM_CSR_ALG2,
      buffer_transpose_batch_row_row_.data(),
      handle_ptr->get_stream().get());
    my_cusparsespmm_preprocess(
      handle_ptr_->get_cusparse_handle(),
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      alpha.data(),
      A.get(),
      batch_reflected_primal_solutions.get(),
      beta.data(),
      batch_dual_gradients.get(),
      (deterministic_batch_pdlp) ? CUSPARSE_SPMM_CSR_ALG3 : CUSPARSE_SPMM_CSR_ALG2,
      buffer_non_transpose_batch_row_row_.data(),
      handle_ptr->get_stream().get());
  }
#endif

  if constexpr (std::is_same_v<f_t, double>) {
    if (enable_mixed_precision_spmv && !batch_mode_) {
      mixed_precision_enabled_ = true;

      A_float_.resize(op_problem_scaled.nnz, handle_ptr->get_stream());
      A_T_float_.resize(op_problem_scaled.nnz, handle_ptr->get_stream());

      RAFT_CUDA_TRY(cub::DeviceTransform::Transform(op_problem_scaled.coefficients.data(),
                                                    A_float_.data(),
                                                    op_problem_scaled.nnz,
                                                    double_to_float_functor{},
                                                    handle_ptr->get_stream().get()));

      RAFT_CUDA_TRY(cub::DeviceTransform::Transform(A_T_.data(),
                                                    A_T_float_.data(),
                                                    op_problem_scaled.nnz,
                                                    double_to_float_functor{},
                                                    handle_ptr->get_stream().get()));

      A_mixed_   = make_csr<i_t, float>(op_problem_scaled.n_constraints,
                                      op_problem_scaled.n_variables,
                                      op_problem_scaled.nnz,
                                      const_cast<i_t*>(op_problem_scaled.offsets.data()),
                                      const_cast<i_t*>(op_problem_scaled.variables.data()),
                                      A_float_.data());
      A_T_mixed_ = make_csr<i_t, float>(op_problem_scaled.n_variables,
                                        op_problem_scaled.n_constraints,
                                        op_problem_scaled.nnz,
                                        const_cast<i_t*>(A_T_offsets_.data()),
                                        const_cast<i_t*>(A_T_indices_.data()),
                                        A_T_float_.data());

      const rmm::device_scalar<double> alpha_d{one_v<double>, handle_ptr->get_stream()};
      const rmm::device_scalar<double> beta_d{zero_v<double>, handle_ptr->get_stream()};

      size_t buffer_size_non_transpose_mixed =
        mixed_precision_spmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        alpha_d.data(),
                                        A_mixed_.get(),
                                        c.get(),
                                        beta_d.data(),
                                        dual_solution.get(),
                                        CUSPARSE_SPMV_CSR_ALG2,
                                        handle_ptr->get_stream().get());
      buffer_non_transpose_mixed_.resize(buffer_size_non_transpose_mixed, handle_ptr->get_stream());

      size_t buffer_size_transpose_mixed =
        mixed_precision_spmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        alpha_d.data(),
                                        A_T_mixed_.get(),
                                        dual_solution.get(),
                                        beta_d.data(),
                                        c.get(),
                                        CUSPARSE_SPMV_CSR_ALG2,
                                        handle_ptr->get_stream().get());
      buffer_transpose_mixed_.resize(buffer_size_transpose_mixed, handle_ptr->get_stream());

#if CUDA_VER_12_4_UP
      mixed_precision_spmv_preprocess(handle_ptr_->get_cusparse_handle(),
                                      CUSPARSE_OPERATION_NON_TRANSPOSE,
                                      alpha_d.data(),
                                      A_mixed_.get(),
                                      c.get(),
                                      beta_d.data(),
                                      dual_solution.get(),
                                      CUSPARSE_SPMV_CSR_ALG2,
                                      buffer_non_transpose_mixed_.data(),
                                      handle_ptr->get_stream().get());

      mixed_precision_spmv_preprocess(handle_ptr_->get_cusparse_handle(),
                                      CUSPARSE_OPERATION_NON_TRANSPOSE,
                                      alpha_d.data(),
                                      A_T_mixed_.get(),
                                      dual_solution.get(),
                                      beta_d.data(),
                                      c.get(),
                                      CUSPARSE_SPMV_CSR_ALG2,
                                      buffer_transpose_mixed_.data(),
                                      handle_ptr->get_stream().get());
#endif
    }
  }
}

// Used by pdlp object for current and average termination condition
// A_T is owned by the problem object and is transposed by the problem
template <typename i_t, typename f_t>
cusparse_view_t<i_t, f_t>::cusparse_view_t(
  raft::handle_t const* handle_ptr,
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
  const pdlp::pdlp_hyper_params_t& hyper_params)
  : batch_mode_(climber_strategies.size() > 1),
    handle_ptr_(handle_ptr),
    A_T_{_A_T},
    A_T_offsets_{_A_T_offsets},
    A_T_indices_{_A_T_indices},
    buffer_non_transpose{0, handle_ptr->get_stream()},
    buffer_transpose{0, handle_ptr->get_stream()},
    buffer_non_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_batch{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch{0, handle_ptr->get_stream()},
    buffer_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    A_{op_problem.coefficients},
    A_offsets_{op_problem.offsets},
    A_indices_{op_problem.variables},
    climber_strategies_(climber_strategies),
    A_float_{0, handle_ptr->get_stream()},
    A_T_float_{0, handle_ptr->get_stream()},
    buffer_non_transpose_mixed_{0, handle_ptr->get_stream()},
    buffer_transpose_mixed_{0, handle_ptr->get_stream()},
    mixed_precision_enabled_{false}
{
  PDLP_DEBUG_SYNC();
  PDLP_DEBUG_LOG("PDLP cusparse view init");

  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsesetpointermode(handle_ptr_->get_cusparse_handle(),
                                                                 CUSPARSE_POINTER_MODE_DEVICE,
                                                                 handle_ptr->get_stream().get()));

  // setup cusparse view
  A = make_csr<i_t, f_t>(op_problem.n_constraints,
                         op_problem.n_variables,
                         static_cast<int64_t>(A_.size()),
                         const_cast<i_t*>(op_problem.offsets.data()),
                         const_cast<i_t*>(op_problem.variables.data()),
                         const_cast<f_t*>(op_problem.coefficients.data()));

  A_T = make_csr<i_t, f_t>(op_problem.n_variables,
                           op_problem.n_constraints,
                           static_cast<int64_t>(A_T_.size()),
                           const_cast<i_t*>(A_T_offsets_.data()),
                           const_cast<i_t*>(A_T_indices_.data()),
                           const_cast<f_t*>(A_T_.data()));

  c = make_dnvec<f_t>(op_problem.n_variables,
                      const_cast<f_t*>(op_problem.objective_coefficients.data()));

  if (!hyper_params.use_adaptive_step_size_strategy) {
    primal_solution = make_dnvec<f_t>(op_problem.n_variables, _potential_next_primal.data());
    dual_solution   = make_dnvec<f_t>(op_problem.n_constraints, _potential_next_dual.data());
  } else {
    primal_solution = make_dnvec<f_t>(op_problem.n_variables, _primal_solution.data());
    dual_solution   = make_dnvec<f_t>(op_problem.n_constraints, _dual_solution.data());
  }

  tmp_primal = make_dnvec<f_t>(op_problem.n_variables, _tmp_primal.data());
  tmp_dual   = make_dnvec<f_t>(op_problem.n_constraints, _tmp_dual.data());

  if (batch_mode_) {
    [[maybe_unused]] const bool is_cupdlpx = is_cupdlpx_restart<i_t, f_t>(hyper_params);
    cuopt_assert(is_cupdlpx, "Batch mode only supported with cuPDLPx restart");
    batch_primal_solutions = make_dnmat<f_t>(op_problem.n_variables,
                                             climber_strategies.size(),
                                             op_problem.n_variables,
                                             _potential_next_primal.data(),
                                             CUSPARSE_ORDER_COL);
    batch_dual_solutions   = make_dnmat<f_t>(op_problem.n_constraints,
                                           climber_strategies.size(),
                                           op_problem.n_constraints,
                                           _potential_next_dual.data(),
                                           CUSPARSE_ORDER_COL);
    batch_tmp_duals        = make_dnmat<f_t>(op_problem.n_constraints,
                                      climber_strategies.size(),
                                      op_problem.n_constraints,
                                      _tmp_dual.data(),
                                      CUSPARSE_ORDER_COL);
    batch_tmp_primals      = make_dnmat<f_t>(op_problem.n_variables,
                                        climber_strategies.size(),
                                        op_problem.n_variables,
                                        _tmp_primal.data(),
                                        CUSPARSE_ORDER_COL);
  }

  const rmm::device_scalar<f_t> alpha{one_v<f_t>, handle_ptr->get_stream()};
  const rmm::device_scalar<f_t> beta{one_v<f_t>, handle_ptr->get_stream()};
  size_t buffer_size_non_transpose = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A.get(),
                                                  c.get(),
                                                  beta.data(),
                                                  dual_solution.get(),
                                                  CUSPARSE_SPMV_CSR_ALG2,
                                                  &buffer_size_non_transpose,
                                                  handle_ptr->get_stream().get()));
  buffer_non_transpose.resize(buffer_size_non_transpose, handle_ptr->get_stream());

  size_t buffer_size_transpose = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A_T.get(),
                                                  dual_solution.get(),
                                                  beta.data(),
                                                  c.get(),
                                                  CUSPARSE_SPMV_CSR_ALG2,
                                                  &buffer_size_transpose,
                                                  handle_ptr->get_stream().get()));

  buffer_transpose.resize(buffer_size_transpose, handle_ptr->get_stream());

  if (batch_mode_) {
    size_t buffer_size_transpose_batch = 0;
    RAFT_CUSPARSE_TRY(
      raft::sparse::detail::cusparsespmm_bufferSize(handle_ptr_->get_cusparse_handle(),
                                                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                    alpha.data(),
                                                    A_T.get(),
                                                    batch_dual_solutions.get(),
                                                    beta.data(),
                                                    batch_tmp_primals.get(),
                                                    CUSPARSE_SPMM_CSR_ALG3,
                                                    &buffer_size_transpose_batch,
                                                    handle_ptr->get_stream().get()));
    buffer_transpose_batch.resize(buffer_size_transpose_batch, handle_ptr->get_stream());
    size_t buffer_size_non_transpose_batch = 0;
    RAFT_CUSPARSE_TRY(
      raft::sparse::detail::cusparsespmm_bufferSize(handle_ptr_->get_cusparse_handle(),
                                                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                    alpha.data(),
                                                    A.get(),
                                                    batch_primal_solutions.get(),
                                                    beta.data(),
                                                    batch_tmp_duals.get(),
                                                    CUSPARSE_SPMM_CSR_ALG3,
                                                    &buffer_size_non_transpose_batch,
                                                    handle_ptr->get_stream().get()));
    buffer_non_transpose_batch.resize(buffer_size_non_transpose_batch, handle_ptr->get_stream());
  }

#if CUDA_VER_12_4_UP
  my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A.get(),
                             c.get(),
                             beta.data(),
                             dual_solution.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             buffer_non_transpose.data(),
                             handle_ptr->get_stream().get());

  my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A_T.get(),
                             dual_solution.get(),
                             beta.data(),
                             c.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             buffer_transpose.data(),
                             handle_ptr->get_stream().get());

  if (batch_mode_) {
    my_cusparsespmm_preprocess(handle_ptr_->get_cusparse_handle(),
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               alpha.data(),
                               A.get(),
                               batch_primal_solutions.get(),
                               beta.data(),
                               batch_tmp_duals.get(),
                               CUSPARSE_SPMM_CSR_ALG3,
                               buffer_non_transpose_batch.data(),
                               handle_ptr->get_stream().get());

    my_cusparsespmm_preprocess(handle_ptr_->get_cusparse_handle(),
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               alpha.data(),
                               A_T.get(),
                               batch_dual_solutions.get(),
                               beta.data(),
                               batch_tmp_primals.get(),
                               CUSPARSE_SPMM_CSR_ALG3,
                               buffer_transpose_batch.data(),
                               handle_ptr->get_stream().get());
  }
#endif
}

// Constructor used 3 times in restart strategy for the duality gaps
// Used in trust region restart
template <typename i_t, typename f_t>
cusparse_view_t<i_t, f_t>::cusparse_view_t(
  raft::handle_t const* handle_ptr,
  const mip::problem_t<i_t, f_t>& op_problem,  // Just used for the sizes
  const cusparse_view_t<i_t, f_t>& existing_cusparse_view,
  f_t* _primal_solution,  // Solutions of each duality gap container
  f_t* _dual_solution,
  f_t* _primal_gradient,
  f_t* _dual_gradient)
  : handle_ptr_(handle_ptr),
    buffer_non_transpose{0, handle_ptr->get_stream()},
    buffer_transpose{0, handle_ptr->get_stream()},
    buffer_non_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_batch{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch{0, handle_ptr->get_stream()},
    buffer_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    A_T_{existing_cusparse_view.A_T_},                  // Need to be init but not used
    A_T_offsets_{existing_cusparse_view.A_T_offsets_},  // Need to be init but not used
    A_T_indices_{existing_cusparse_view.A_T_indices_},  // Need to be init but not used
    A_{existing_cusparse_view.A_},
    A_offsets_{existing_cusparse_view.A_offsets_},
    A_indices_{existing_cusparse_view.A_indices_},
    climber_strategies_(existing_cusparse_view.climber_strategies_),
    A_float_{0, handle_ptr->get_stream()},
    A_T_float_{0, handle_ptr->get_stream()},
    buffer_non_transpose_mixed_{0, handle_ptr->get_stream()},
    buffer_transpose_mixed_{0, handle_ptr->get_stream()},
    mixed_precision_enabled_{false}
{
  PDLP_DEBUG_SYNC();
  PDLP_DEBUG_LOG("Restart Strategy cusparse view init");

  RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsesetpointermode(handle_ptr_->get_cusparse_handle(),
                                                                 CUSPARSE_POINTER_MODE_DEVICE,
                                                                 handle_ptr->get_stream().get()));

  // Need to reinstanciate the cuSparse views
  // Copying them from the existing cuSparse view is a bad practice and creates segfault post
  // CUDA 12.4 Using the saved pointer of the existing cusparse view to make sure we capture the
  // correct pointer
  // See comment in the PDHG cusparse_view_t ctor: bind the descriptor nnz to
  // the actual value-buffer length so A and A_T stay symmetric and shard-safe.
  A = make_csr<i_t, f_t>(op_problem.n_constraints,
                         op_problem.n_variables,
                         static_cast<int64_t>(A_.size()),
                         const_cast<i_t*>(A_offsets_.data()),
                         const_cast<i_t*>(A_indices_.data()),
                         const_cast<f_t*>(A_.data()));

  A_T = make_csr<i_t, f_t>(op_problem.n_variables,
                           op_problem.n_constraints,
                           static_cast<int64_t>(existing_cusparse_view.A_T_.size()),
                           const_cast<i_t*>(existing_cusparse_view.A_T_offsets_.data()),
                           const_cast<i_t*>(existing_cusparse_view.A_T_indices_.data()),
                           const_cast<f_t*>(existing_cusparse_view.A_T_.data()));

  c = make_dnvec<f_t>(op_problem.n_variables,
                      const_cast<f_t*>(op_problem.objective_coefficients.data()));

  primal_solution = make_dnvec<f_t>(op_problem.n_variables, _primal_solution);
  dual_solution   = make_dnvec<f_t>(op_problem.n_constraints, _dual_solution);

  primal_gradient = make_dnvec<f_t>(op_problem.n_variables, _primal_gradient);
  dual_gradient   = make_dnvec<f_t>(op_problem.n_constraints, _dual_gradient);

  // tmp_primal/tmp_dual alias pdhg-owned scratch, so re-wrap the existing view's buffers instead
  // of allocating
  void* scratch{nullptr};
  RAFT_CUSPARSE_TRY(cusparseDnVecGetValues(existing_cusparse_view.tmp_primal.get(), &scratch));
  tmp_primal = make_dnvec<f_t>(op_problem.n_variables, static_cast<f_t*>(scratch));
  RAFT_CUSPARSE_TRY(cusparseDnVecGetValues(existing_cusparse_view.tmp_dual.get(), &scratch));
  tmp_dual = make_dnvec<f_t>(op_problem.n_constraints, static_cast<f_t*>(scratch));

  const rmm::device_scalar<f_t> alpha{one_v<f_t>, handle_ptr->get_stream()};
  const rmm::device_scalar<f_t> beta{one_v<f_t>, handle_ptr->get_stream()};
  size_t buffer_size_non_transpose = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A.get(),
                                                  c.get(),
                                                  beta.data(),
                                                  dual_solution.get(),
                                                  CUSPARSE_SPMV_CSR_ALG2,
                                                  &buffer_size_non_transpose,
                                                  handle_ptr->get_stream().get()));
  buffer_non_transpose.resize(buffer_size_non_transpose, handle_ptr->get_stream());

  size_t buffer_size_transpose = 0;
  RAFT_CUSPARSE_TRY(
    raft::sparse::detail::cusparsespmv_buffersize(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  alpha.data(),
                                                  A_T.get(),
                                                  dual_solution.get(),
                                                  beta.data(),
                                                  c.get(),
                                                  CUSPARSE_SPMV_CSR_ALG2,
                                                  &buffer_size_transpose,
                                                  handle_ptr->get_stream().get()));

  buffer_transpose.resize(buffer_size_transpose, handle_ptr->get_stream());

#if CUDA_VER_12_4_UP
  my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A.get(),
                             c.get(),
                             beta.data(),
                             dual_solution.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             buffer_non_transpose.data(),
                             handle_ptr->get_stream().get());

  my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                             CUSPARSE_OPERATION_NON_TRANSPOSE,
                             alpha.data(),
                             A_T.get(),
                             dual_solution.get(),
                             beta.data(),
                             c.get(),
                             CUSPARSE_SPMV_CSR_ALG2,
                             buffer_transpose.data(),
                             handle_ptr->get_stream().get());
#endif
}

// Empty constructor used in kkt restart to save memory
template <typename i_t, typename f_t>
cusparse_view_t<i_t, f_t>::cusparse_view_t(
  raft::handle_t const* handle_ptr,
  const rmm::device_uvector<f_t>& dummy_float,  // Empty just to init the const&
  const rmm::device_uvector<i_t>& dummy_int,    // Empty just to init the const&
  const std::vector<pdlp_climber_strategy_t>& climber_strategies)
  : handle_ptr_(handle_ptr),
    buffer_non_transpose{0, handle_ptr->get_stream()},
    buffer_transpose{0, handle_ptr->get_stream()},
    buffer_non_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_spmvop{0, handle_ptr->get_stream()},
    buffer_transpose_batch{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch{0, handle_ptr->get_stream()},
    buffer_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    buffer_non_transpose_batch_row_row_{0, handle_ptr->get_stream()},
    A_T_(dummy_float),
    A_T_offsets_(dummy_int),
    A_T_indices_(dummy_int),
    A_(dummy_float),
    A_offsets_(dummy_int),
    A_indices_(dummy_int),
    climber_strategies_(climber_strategies),
    A_float_{0, handle_ptr->get_stream()},
    A_T_float_{0, handle_ptr->get_stream()},
    buffer_non_transpose_mixed_{0, handle_ptr->get_stream()},
    buffer_transpose_mixed_{0, handle_ptr->get_stream()},
    mixed_precision_enabled_{false}
{
}

// Update FP32 matrix copies after scaling (must be called after scale_problem())
template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::update_mixed_precision_matrices()
{
  if constexpr (std::is_same_v<f_t, double>) {
    if (!mixed_precision_enabled_) { return; }

    RAFT_CUDA_TRY(cub::DeviceTransform::Transform(A_.data(),
                                                  A_float_.data(),
                                                  A_.size(),
                                                  double_to_float_functor{},
                                                  handle_ptr_->get_stream().get()));

    RAFT_CUDA_TRY(cub::DeviceTransform::Transform(A_T_.data(),
                                                  A_T_float_.data(),
                                                  A_T_.size(),
                                                  double_to_float_functor{},
                                                  handle_ptr_->get_stream().get()));

    handle_ptr_->get_stream().sync();
  }
}

// Redirects the cuSPARSE CSR structure pointers from op_problem_scaled_ to the original problem
// so the duplicated row/column buffers can be freed.
template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::redirect_cusparse_csr_structure_pointers(
  const mip::problem_t<i_t, f_t>& original_problem)
{
  RAFT_CUSPARSE_TRY(cusparseCsrSetPointers(A.get(),
                                           const_cast<i_t*>(original_problem.offsets.data()),
                                           const_cast<i_t*>(original_problem.variables.data()),
                                           const_cast<f_t*>(A_.data())));

  RAFT_CUSPARSE_TRY(
    cusparseCsrSetPointers(A_T.get(),
                           const_cast<i_t*>(original_problem.reverse_offsets.data()),
                           const_cast<i_t*>(original_problem.reverse_constraints.data()),
                           const_cast<f_t*>(A_T_.data())));

  if constexpr (std::is_same_v<f_t, double>) {
    if (mixed_precision_enabled_) {
      RAFT_CUSPARSE_TRY(cusparseCsrSetPointers(A_mixed_.get(),
                                               const_cast<i_t*>(original_problem.offsets.data()),
                                               const_cast<i_t*>(original_problem.variables.data()),
                                               A_float_.data()));

      RAFT_CUSPARSE_TRY(
        cusparseCsrSetPointers(A_T_mixed_.get(),
                               const_cast<i_t*>(original_problem.reverse_offsets.data()),
                               const_cast<i_t*>(original_problem.reverse_constraints.data()),
                               A_T_float_.data()));
    }
  }

#if CUDA_VER_12_4_UP
  // A cuSPARSE that drops the SpMV preprocess when the offsets or indices pointers change (newer
  // than the CUDA 13.3 toolkit's) leaves the CSR_ALG2 calls on A and A_T unpreprocessed after the
  // re-pointing above, which makes every call slower. Redo it on the final arrays: one pass over
  // the offsets, and a no-op for a library that keeps the preprocess.
  if (!batch_mode_) {
    const auto stream = handle_ptr_->get_stream();
    const rmm::device_scalar<f_t> alpha{one_v<f_t>, stream};
    const rmm::device_scalar<f_t> beta{zero_v<f_t>, stream};
    my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               alpha.data(),
                               A.get(),
                               c.get(),
                               beta.data(),
                               dual_solution.get(),
                               CUSPARSE_SPMV_CSR_ALG2,
                               buffer_non_transpose.data(),
                               stream.get());
    my_cusparsespmv_preprocess(handle_ptr_->get_cusparse_handle(),
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               alpha.data(),
                               A_T.get(),
                               dual_solution.get(),
                               beta.data(),
                               c.get(),
                               CUSPARSE_SPMV_CSR_ALG2,
                               buffer_transpose.data(),
                               stream.get());
  }
#endif
}

namespace {
// Switches the pointer mode of a cuSPARSE handle for the duration of one call and restores it.
class pointer_mode_guard_t {
 public:
  pointer_mode_guard_t(cusparseHandle_t handle, cusparsePointerMode_t wanted) : handle_(handle)
  {
    RAFT_CUSPARSE_TRY(cusparseGetPointerMode(handle_, &previous_));
    if (previous_ != wanted) {
      RAFT_CUSPARSE_TRY(cusparseSetPointerMode(handle_, wanted));
      changed_ = true;
    }
  }
  ~pointer_mode_guard_t()
  {
    if (changed_) { RAFT_CUSPARSE_TRY_NO_THROW(cusparseSetPointerMode(handle_, previous_)); }
  }
  pointer_mode_guard_t(const pointer_mode_guard_t&)            = delete;
  pointer_mode_guard_t& operator=(const pointer_mode_guard_t&) = delete;

 private:
  cusparseHandle_t handle_;
  cusparsePointerMode_t previous_{CUSPARSE_POINTER_MODE_DEVICE};
  bool changed_{false};
};

#if CUOPT_CUSPARSE_VER_12_8_UP
constexpr cusparseSpMVOpAlg_t k_spmvop_alg2 = static_cast<cusparseSpMVOpAlg_t>(2);
#endif
}  // namespace

template <typename i_t, typename f_t>
const char* cusparse_view_t<i_t, f_t>::spmv_impl_name(spmv_impl_t impl)
{
  switch (impl) {
    case spmv_impl_t::csr_alg2_device: return "csr_alg2_device";
    case spmv_impl_t::csr_alg2_host: return "csr_alg2_host";
    case spmv_impl_t::spmvop_device: return "spmvop_device";
    case spmv_impl_t::spmvop_host: return "spmvop_host";
    case spmv_impl_t::spmvop_alg2_host: return "spmvop_alg2_host";
    case spmv_impl_t::reisp: return "reisp";
  }
  return "?";
}

// Mixed precision SpMV implementation: FP32 matrix with FP64 vectors and FP64 compute type
size_t mixed_precision_spmv_buffersize(cusparseHandle_t handle,
                                       cusparseOperation_t opA,
                                       const double* alpha,
                                       cusparse_sp_mat_descr_view matA,  // FP32 matrix
                                       cusparse_dn_vec_descr_view vecX,  // FP64 vector
                                       const double* beta,
                                       cusparse_dn_vec_descr_view vecY,  // FP64 vector
                                       cusparseSpMVAlg_t alg,
                                       cudaStream_t stream)
{
  size_t bufferSize = 0;
  RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream));
  RAFT_CUSPARSE_TRY(cusparseSpMV_bufferSize(
    handle, opA, alpha, matA, vecX, beta, vecY, CUDA_R_64F, alg, &bufferSize));
  return bufferSize;
}

void mixed_precision_spmv(cusparseHandle_t handle,
                          cusparseOperation_t opA,
                          const double* alpha,
                          cusparse_sp_mat_descr_view matA,  // FP32 matrix
                          cusparse_dn_vec_descr_view vecX,  // FP64 vector
                          const double* beta,
                          cusparse_dn_vec_descr_view vecY,  // FP64 vector
                          cusparseSpMVAlg_t alg,
                          void* externalBuffer,
                          cudaStream_t stream)
{
  RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream));
  RAFT_CUSPARSE_TRY(
    cusparseSpMV(handle, opA, alpha, matA, vecX, beta, vecY, CUDA_R_64F, alg, externalBuffer));
}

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
                                     cudaStream_t stream)
{
  static const auto func =
    dynamic_load_runtime::function<cusparseSpMV_preprocess_sig>("cusparseSpMV_preprocess");
  if (func.has_value()) {
    RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream));
    RAFT_CUSPARSE_TRY(
      (*func)(handle, opA, alpha, matA, vecX, beta, vecY, CUDA_R_64F, alg, externalBuffer));
  }
}
#endif

bool is_cusparse_runtime_mixed_precision_supported()
{
  int major = 0, minor = 0;
  auto status = cusparseGetProperty(libraryPropertyType_t::MAJOR_VERSION, &major);
  if (status != CUSPARSE_STATUS_SUCCESS) return false;
  status = cusparseGetProperty(libraryPropertyType_t::MINOR_VERSION, &minor);
  if (status != CUSPARSE_STATUS_SUCCESS) return false;
  return (major > 12) || (major == 12 && minor >= 5);
}

bool is_cusparse_runtime_spmvop_supported()
{
#if CUOPT_CUSPARSE_VER_12_8_UP
  // Probe the runtimme to ensure cusparseSpMVOp is supported
  static const bool supported =
    dynamic_load_runtime::function<cusparseSpMVOp_sig>("cusparseSpMVOp").has_value();
  return supported;
#else
  return false;
#endif  // CUOPT_CUSPARSE_VER_12_8_UP
}

// Creates SpMVOp plans. Must be called after scale_problem() so plans use the scaled matrix.
template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::create_spmv_op_plans(bool is_reflected)
{
#if CUOPT_CUSPARSE_VER_12_8_UP
  if (!is_cusparse_runtime_spmvop_supported() || !(std::is_same_v<f_t, double>)) { return; }
  RAFT_CUSPARSE_TRY(
    cusparseSetStream(handle_ptr_->get_cusparse_handle(), handle_ptr_->get_stream().get()));
  // Prepare buffers for At_y SpMVOp
  size_t buffer_size_transpose = 0;
  RAFT_CUSPARSE_TRY(cusparse_spmvop_buffer_size(handle_ptr_->get_cusparse_handle(),
                                                CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                A_T.get(),
                                                dual_solution.get(),
                                                current_AtY.get(),
                                                current_AtY.get(),
                                                CUDA_R_64F,
                                                &buffer_size_transpose));
  buffer_transpose_spmvop.resize(buffer_size_transpose, handle_ptr_->get_stream());

  spmv_op_descr_A_t_ = make_spmvop_descr(handle_ptr_->get_cusparse_handle(),
                                         CUSPARSE_OPERATION_NON_TRANSPOSE,
                                         A_T.get(),
                                         dual_solution.get(),
                                         current_AtY.get(),
                                         current_AtY.get(),
                                         CUDA_R_64F,
                                         buffer_transpose_spmvop);

  spmv_op_plan_A_t_ =
    make_spmvop_plan(handle_ptr_->get_cusparse_handle(), spmv_op_descr_A_t_.get());

  // Only prepare buffers for A_x if we are using reflected_halpern
  if (is_reflected) {
    size_t buffer_size_non_transpose = 0;
    RAFT_CUSPARSE_TRY(cusparse_spmvop_buffer_size(handle_ptr_->get_cusparse_handle(),
                                                  CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  A.get(),
                                                  reflected_primal_solution.get(),
                                                  dual_gradient.get(),
                                                  dual_gradient.get(),
                                                  CUDA_R_64F,
                                                  &buffer_size_non_transpose));
    buffer_non_transpose_spmvop.resize(buffer_size_non_transpose, handle_ptr_->get_stream());

    spmv_op_descr_A_ = make_spmvop_descr(handle_ptr_->get_cusparse_handle(),
                                         CUSPARSE_OPERATION_NON_TRANSPOSE,
                                         A.get(),
                                         reflected_primal_solution.get(),
                                         dual_gradient.get(),
                                         dual_gradient.get(),
                                         CUDA_R_64F,
                                         buffer_non_transpose_spmvop);

    spmv_op_plan_A_ = make_spmvop_plan(handle_ptr_->get_cusparse_handle(), spmv_op_descr_A_.get());
  }
#endif  // CUOPT_CUSPARSE_VER_12_8_UP
}

// One SpMV y = M x with alpha = 1 and beta = 0 through the given candidate. at_side: M = A^T (true)
// or A.
template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::spmv_call_(spmv_impl_t impl,
                                           bool at_side,
                                           cusparse_dn_vec_descr_view x,
                                           cusparse_dn_vec_descr_view y,
                                           const f_t* alpha_dev,
                                           const f_t* beta_dev,
                                           cudaStream_t stream,
                                           int variant)
{
  if constexpr (std::is_same_v<f_t, double>) {
    if (impl == spmv_impl_t::reisp) {
      const spmv_side_t& rside = at_side ? sel_At_ : sel_A_;
      cuopt_assert(variant >= 0 && static_cast<size_t>(variant) < rside.reisp_plans.size(),
                   "reisp plan index out of range");
      int64_t xs = 0, ys = 0;
      void *xp = nullptr, *yp = nullptr;
      cudaDataType_t xt, yt;
      RAFT_CUSPARSE_TRY(cusparseDnVecGet(x, &xs, &xp, &xt));
      RAFT_CUSPARSE_TRY(cusparseDnVecGet(y, &ys, &yp, &yt));
      rside.reisp_plans[variant]->launch(
        static_cast<const double*>(xp), static_cast<double*>(yp), stream);
      return;
    }
    auto handle     = handle_ptr_->get_cusparse_handle();
    const bool host = impl == spmv_impl_t::csr_alg2_host || impl == spmv_impl_t::spmvop_host ||
                      impl == spmv_impl_t::spmvop_alg2_host;
    const double* alpha = host ? &host_one_ : alpha_dev;
    const double* beta  = host ? &host_zero_ : beta_dev;
    pointer_mode_guard_t guard(handle,
                               host ? CUSPARSE_POINTER_MODE_HOST : CUSPARSE_POINTER_MODE_DEVICE);
    if (impl == spmv_impl_t::csr_alg2_device || impl == spmv_impl_t::csr_alg2_host) {
      RAFT_CUSPARSE_TRY(raft::sparse::detail::cusparsespmv(
        handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha,
        at_side ? A_T.get() : A.get(),
        x,
        beta,
        y,
        CUSPARSE_SPMV_CSR_ALG2,
        reinterpret_cast<double*>(at_side ? buffer_transpose.data() : buffer_non_transpose.data()),
        stream));
      return;
    }
#if CUOPT_CUSPARSE_VER_12_8_UP
    const spmv_side_t& side   = at_side ? sel_At_ : sel_A_;
    cusparseSpMVOpPlan_t plan = (impl == spmv_impl_t::spmvop_alg2_host)
                                  ? side.plan_alt.get()
                                  : (at_side ? spmv_op_plan_A_t_.get() : spmv_op_plan_A_.get());
    cusparse_spmvop_run(handle, plan, alpha, beta, x, y, y, stream);
#else
    EXE_CUOPT_FAIL("cusparseSpMVOp is not available in this build");
#endif
  }
}

template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::run_At_y(const f_t* alpha_dev,
                                         const f_t* beta_dev,
                                         cudaStream_t stream)
{
  spmv_call_(sel_At_.impl,
             true,
             dual_solution.get(),
             current_AtY.get(),
             alpha_dev,
             beta_dev,
             stream,
             sel_At_.reisp_variant);
}

template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::run_A_x(const f_t* alpha_dev,
                                        const f_t* beta_dev,
                                        cudaStream_t stream)
{
  spmv_call_(sel_A_.impl,
             false,
             reflected_primal_solution.get(),
             dual_gradient.get(),
             alpha_dev,
             beta_dev,
             stream,
             sel_A_.reisp_variant);
}

// Runtime selection of the SpMV of both sides, see spmv_select.hpp. Candidates are timed with the
// real matrices on scratch vectors (the solver state is not touched). The first candidate of every
// side is the call the default code makes and the second is its twin with host scalars (same
// algorithm); the faster of the two is the reference, and any other candidate is chosen only if it
// beats the reference by the margin. Every candidate's result must equal the default call's result
// (another summation order only); a wrong but fast candidate is dropped. In the non-reflected
// (adaptive step) modes only the A-transpose side is selected: its call runs on the first
// iteration and after a restart to the average, while the other SpMVs of those modes keep their
// fixed calls.
template <typename i_t, typename f_t>
void cusparse_view_t<i_t, f_t>::select_spmv_impls(bool is_reflected,
                                                  const spmv_select::options_t& opt)
{
  if (!opt.enabled) { return; }
  if constexpr (std::is_same_v<f_t, double>) {
    if (batch_mode_ || mixed_precision_enabled_) { return; }
    const auto stream            = handle_ptr_->get_stream();
    [[maybe_unused]] auto handle = handle_ptr_->get_cusparse_handle();
    RAFT_CUSPARSE_TRY(cusparseSetStream(handle, stream.get()));
    int64_t rows = 0, cols = 0, nnz = 0;
    RAFT_CUSPARSE_TRY(cusparseSpMatGetSize(A.get(), &rows, &cols, &nnz));
    if (nnz < opt.min_nnz) {
      CUOPT_LOG_DEBUG("SpMV selection: %lld nonzeros are below the minimum %lld, default call kept",
                      static_cast<long long>(nnz),
                      static_cast<long long>(opt.min_nnz));
      return;
    }
    if (!sel_alpha_dev_) {
      // The selection is optional: if its scalars cannot be allocated the default calls stay.
      try {
        const double one_d  = 1.0;  // lvalues: this RMM deletes the constructor taking a temporary
        const double zero_d = 0.0;
        auto alpha          = std::make_unique<rmm::device_scalar<double>>(one_d, stream);
        auto beta           = std::make_unique<rmm::device_scalar<double>>(zero_d, stream);
        // the constructors enqueue copies from one_d and zero_d: finish them while those are alive
        RAFT_CUDA_TRY(cudaStreamSynchronize(stream.get()));
        sel_alpha_dev_ = std::move(alpha);
        sel_beta_dev_  = std::move(beta);
      } catch (const std::exception& e) {
        cudaGetLastError();
        CUOPT_LOG_INFO("SpMV selection skipped, its scalars cannot be allocated: %s", e.what());
        return;
      }
    }
    [[maybe_unused]] const bool have_op = is_cusparse_runtime_spmvop_supported();

    for (const bool at_side : {true, false}) {
      if (!at_side && !is_reflected) { continue; }
      spmv_side_t& side = at_side ? sel_At_ : sel_A_;
      const char* label = at_side ? "A^T" : "A";
      side.selected     = false;
      const int64_t xl  = at_side ? rows : cols;
      const int64_t yl  = at_side ? cols : rows;

      bool default_is_spmvop = false;
#if CUOPT_CUSPARSE_VER_12_8_UP
      default_is_spmvop =
        have_op && (at_side ? spmv_op_plan_A_t_.get() : spmv_op_plan_A_.get()) != nullptr;
#endif
      // Index 0 is the default call, index 1 its twin with host scalars (same algorithm, same
      // risk).
      std::vector<spmv_impl_t> impls;
      if (default_is_spmvop) {
        impls = {spmv_impl_t::spmvop_device, spmv_impl_t::spmvop_host, spmv_impl_t::csr_alg2_host};
      } else {
        impls = {spmv_impl_t::csr_alg2_device, spmv_impl_t::csr_alg2_host};
      }

#if CUOPT_CUSPARSE_VER_12_8_UP
      // SpMVOp ALG2, which the default path does not have (extra workspace, only if it fits).
      if (default_is_spmvop) {
        try {
          cusparse_sp_mat_descr_view mat = at_side ? A_T.get() : A.get();
          cusparse_dn_vec_descr_view vx =
            at_side ? dual_solution.get() : reflected_primal_solution.get();
          cusparse_dn_vec_descr_view vy = at_side ? current_AtY.get() : dual_gradient.get();
          size_t bytes                  = 0;
          RAFT_CUSPARSE_TRY(cusparse_spmvop_buffer_size(handle,
                                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                        mat,
                                                        vx,
                                                        vy,
                                                        vy,
                                                        CUDA_R_64F,
                                                        &bytes,
                                                        k_spmvop_alg2));
          size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && bytes > free_b / 10) {
            CUOPT_LOG_INFO(
              "SpMV selection (%s): SpMVOp ALG2 workspace of %zu bytes does not fit", label, bytes);
          } else {
            side.buffer_alt = std::make_unique<rmm::device_uvector<uint8_t>>(bytes, stream);
            side.descr_alt  = make_spmvop_descr(handle,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               mat,
                                               vx,
                                               vy,
                                               vy,
                                               CUDA_R_64F,
                                               *side.buffer_alt,
                                               k_spmvop_alg2);
            side.plan_alt   = make_spmvop_plan(handle, side.descr_alt.get());
            impls.push_back(spmv_impl_t::spmvop_alg2_host);
          }
        } catch (const std::exception& e) {
          side.plan_alt.reset();
          side.descr_alt.reset();
          side.buffer_alt.reset();
          CUOPT_LOG_INFO("SpMV selection (%s): SpMVOp ALG2 not available: %s", label, e.what());
        }
      }
#endif

      // reisp (opt-in): one plan per parameter set; the timing below keeps the best.
      std::vector<int> variants(impls.size(), 0);  // index into side.reisp_plans, per candidate
      side.reisp_plans.clear();
      side.reisp_variant = 0;
      if (opt.reisp) {
        try {
          cusparse_sp_mat_descr_view mat = at_side ? A_T.get() : A.get();
          int64_t r_ = 0, c_ = 0, z_ = 0;
          void *p_off = nullptr, *p_idx = nullptr, *p_val = nullptr;
          cusparseIndexType_t t_off, t_idx;
          cusparseIndexBase_t base;
          cudaDataType_t t_val;
          RAFT_CUSPARSE_TRY(cusparseCsrGet(
            mat, &r_, &c_, &z_, &p_off, &p_idx, &p_val, &t_off, &t_idx, &base, &t_val));
          if (t_off != CUSPARSE_INDEX_32I || t_idx != CUSPARSE_INDEX_32I || t_val != CUDA_R_64F ||
              base != CUSPARSE_INDEX_BASE_ZERO) {
            throw std::runtime_error("reisp needs a 32-bit, zero-based, FP64 CSR matrix");
          }
          size_t free_b = 0, total_b = 0;
          RAFT_CUDA_TRY(cudaMemGetInfo(&free_b, &total_b));
          const size_t per_plan = static_cast<size_t>(z_) * 14 + static_cast<size_t>(r_) * 16;
          const int sets        = std::min<int>(
            opt.reisp_sets,
            static_cast<int>(std::min<size_t>(8, free_b / 3 / std::max<size_t>(1, per_plan))));
          if (sets < 1) {
            CUOPT_LOG_INFO(
              "SpMV selection (%s): reisp skipped, a plan needs about %zu bytes", label, per_plan);
          } else {
            const auto t_plan = std::chrono::steady_clock::now();
            const auto host   = reisp_fetch_csr(static_cast<int>(r_),
                                              z_,
                                              static_cast<const int*>(p_off),
                                              static_cast<const int*>(p_idx),
                                              static_cast<const double*>(p_val),
                                              stream.get());
            // capacity first: the appends below cannot throw, so impls and variants stay in step
            impls.reserve(impls.size() + sets);
            variants.reserve(variants.size() + sets);
            side.reisp_plans.reserve(sets);
            for (int set = 0; set < sets; ++set) {
              side.reisp_plans.push_back(
                std::make_shared<reisp_plan>(host,
                                             static_cast<const int*>(p_off),
                                             static_cast<const int*>(p_idx),
                                             static_cast<const double*>(p_val),
                                             set));
              impls.push_back(spmv_impl_t::reisp);
              variants.push_back(static_cast<int>(side.reisp_plans.size()) - 1);
            }
            RAFT_CUDA_TRY(cudaStreamSynchronize(stream.get()));
            CUOPT_LOG_INFO(
              "SpMV selection (%s): %d reisp plans of %lld nonzeros built in %.1f ms",
              label,
              sets,
              static_cast<long long>(z_),
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_plan)
                .count());
          }
        } catch (const std::exception& e) {
          cudaGetLastError();
          CUOPT_LOG_INFO("SpMV selection (%s): reisp not available: %s", label, e.what());
        }
      }

      try {
        rmm::device_uvector<double> sx(static_cast<size_t>(xl), stream);
        rmm::device_uvector<double> sy(static_cast<size_t>(yl), stream);
        thrust::fill(handle_ptr_->get_thrust_policy(), sx.begin(), sx.end(), 1.0);
        RAFT_CUDA_TRY(cudaMemsetAsync(sy.data(), 0, sizeof(double) * yl, stream.get()));
        auto dx = make_dnvec<double>(xl, sx.data());
        auto dy = make_dnvec<double>(yl, sy.data());

        std::vector<spmv_select::candidate_t> cands;
        for (size_t ci = 0; ci < impls.size(); ++ci) {
          const auto impl   = impls[ci];
          const int variant = variants[ci];
          std::string name  = spmv_impl_name(impl);
          if (impl == spmv_impl_t::reisp) {
            name += "_s" + std::to_string(side.reisp_plans[variant]->set());
          }
          cands.push_back(
            {name, [this, impl, variant, at_side, x = dx.get(), y = dy.get()](cudaStream_t s) {
               spmv_call_(
                 impl, at_side, x, y, sel_alpha_dev_->data(), sel_beta_dev_->data(), s, variant);
             }});
        }
        const auto t = spmv_select::time_candidates(stream.get(), cands, opt);
        RAFT_CUDA_TRY(cudaStreamSynchronize(stream.get()));
        if (!std::isfinite(t.us[0])) {
          throw std::runtime_error("the default call could not be timed");
        }

        // The reference of the margin rule is the better of the default call and its host-scalar
        // twin.
        const int ref      = (std::isfinite(t.us[1]) && t.us[1] <= t.us[0]) ? 1 : 0;
        const int pick     = spmv_select::decide(t, ref, opt.margin);
        side.impl          = impls[pick];
        side.reisp_variant = variants[pick];
        side.selected      = pick != 0;
        std::string times;
        for (size_t i = 0; i < impls.size(); ++i) {
          char buf[96];
          std::snprintf(buf, sizeof(buf), " %s=%.2f", cands[i].name.c_str(), t.us[i]);
          times += buf;
        }
        CUOPT_LOG_DEBUG("SpMV selection %s: nnz=%lld K=%d us:%s",
                        label,
                        static_cast<long long>(nnz),
                        t.k,
                        times.c_str());
        CUOPT_LOG_INFO("SpMV selection %s: %s (%.3fx over the default call) [%.1f ms]",
                       label,
                       cands[pick].name.c_str(),
                       t.us[0] / t.us[pick],
                       t.overhead_ms);
      } catch (const std::exception& e) {
        side.selected = false;
        cudaGetLastError();  // a failed capture or candidate must not trip later error checks
        CUOPT_LOG_INFO("SpMV selection (%s) failed, default call kept: %s", label, e.what());
      }
      if (side.selected && side.impl == spmv_impl_t::reisp) {
        auto keep = side.reisp_plans[side.reisp_variant];
        side.reisp_plans.assign(1, keep);
        side.reisp_variant = 0;
      } else {
        side.reisp_plans.clear();
        side.reisp_variant = 0;
      }
#if CUOPT_CUSPARSE_VER_12_8_UP
      if (!(side.selected && side.impl == spmv_impl_t::spmvop_alg2_host)) {
        side.plan_alt.reset();
        side.descr_alt.reset();
        side.buffer_alt.reset();
      }
#endif
    }
  }
}

#if MIP_INSTANTIATE_FLOAT || PDLP_INSTANTIATE_FLOAT
template class cusparse_view_t<int, float>;
#endif
#if MIP_INSTANTIATE_DOUBLE
template class cusparse_view_t<int, double>;
#endif

#if CUDA_VER_12_4_UP
#if MIP_INSTANTIATE_FLOAT || PDLP_INSTANTIATE_FLOAT
template void my_cusparsespmm_preprocess<float>(cusparseHandle_t,
                                                cusparseOperation_t,
                                                cusparseOperation_t,
                                                const float*,
                                                const cusparseSpMatDescr_t,
                                                const cusparseDnMatDescr_t,
                                                const float*,
                                                const cusparseDnMatDescr_t,
                                                cusparseSpMMAlg_t,
                                                void*,
                                                cudaStream_t);
#endif
#if MIP_INSTANTIATE_DOUBLE
template void my_cusparsespmm_preprocess<double>(cusparseHandle_t,
                                                 cusparseOperation_t,
                                                 cusparseOperation_t,
                                                 const double*,
                                                 const cusparseSpMatDescr_t,
                                                 const cusparseDnMatDescr_t,
                                                 const double*,
                                                 const cusparseDnMatDescr_t,
                                                 cusparseSpMMAlg_t,
                                                 void*,
                                                 cudaStream_t);
#endif
#endif

}  // namespace cuopt::mathematical_optimization::pdlp
