/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <pdlp/cusparse_view.hpp>

#include <cuda_runtime.h>
#include <nvrtc.h>

#include <dlfcn.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#if CUOPT_CUSPARSE_VER_12_8_UP

namespace cuopt::mathematical_optimization::pdlp {

// Fused Halpern half-steps for the reflected PDHG iteration.
//
// A^T y with the primal update and A x with the dual update as the epilogue of cusparseSpMVOp:
// each half-step is one kernel instead of an SpMV followed by an elementwise kernel. The
// epilogue is called once per output row with the SpMV value. It returns the reflected iterate
// (the Z output of the SpMVOp) and stores the Halpern-blended iterate through a pointer, which is
// the same arithmetic as primal_reflected_projection and dual_reflected_projection.
//
// The epilogues are compiled to LTO-IR with NVRTC, which is loaded with dlopen so that a runtime
// without it only loses this feature.

namespace spmvop_epilogue {

// Host copies of the device structs in the sources below; cuSPARSE checks the size.
struct primal_data_t {
  const double* x;
  const double* initial;
  const double* c;
  const double2* bounds;
  double* x_out;
  const double* step;
  const double* weight;
  double reflection;
};

struct dual_data_t {
  const double* y;
  const double* initial;
  const double* lower;
  const double* upper;
  double* y_out;
  const double* step;
  const double* weight;
  double reflection;
};

inline const char* primal_source()
{
  return R"(
struct __align__(16) d2 { double x; double y; };
struct primal_data_t {
  const double* x;
  const double* initial;
  const double* c;
  const d2* bounds;
  double* x_out;
  const double* step;
  const double* weight;
  double reflection;
};
__constant__ primal_data_t primal_epi;
__device__ double spmvop_epilogue(int row, double acc)
{
  const double current   = primal_epi.x[row];
  const double next      = current - *primal_epi.step * (primal_epi.c[row] - acc);
  const d2 b             = primal_epi.bounds[row];
  const double clamped   = fmax(fmin(next, b.y), b.x);
  const double reflected = 2.0 * clamped - current;
  const double relaxed   = primal_epi.reflection * reflected + (1.0 - primal_epi.reflection) * current;
  primal_epi.x_out[row]  = *primal_epi.weight * relaxed + (1.0 - *primal_epi.weight) * primal_epi.initial[row];
  return reflected;
}
)";
}

inline const char* dual_source()
{
  return R"(
struct dual_data_t {
  const double* y;
  const double* initial;
  const double* lower;
  const double* upper;
  double* y_out;
  const double* step;
  const double* weight;
  double reflection;
};
__constant__ dual_data_t dual_epi;
__device__ double spmvop_epilogue(int row, double acc)
{
  const double current   = dual_epi.y[row];
  const double scalar    = *dual_epi.step;
  const double tmp       = current / scalar - acc;
  const double tmp_proj  = fmax(-dual_epi.upper[row], fmin(tmp, -dual_epi.lower[row]));
  const double next_dual = (tmp - tmp_proj) * scalar;
  const double reflected = 2.0 * next_dual - current;
  const double relaxed   = dual_epi.reflection * reflected + (1.0 - dual_epi.reflection) * current;
  dual_epi.y_out[row]    = *dual_epi.weight * relaxed + (1.0 - *dual_epi.weight) * dual_epi.initial[row];
  return reflected;
}
)";
}

struct nvrtc_api_t {
  decltype(&nvrtcCreateProgram) create{nullptr};
  decltype(&nvrtcCompileProgram) compile{nullptr};
  decltype(&nvrtcGetLTOIRSize) lto_size{nullptr};
  decltype(&nvrtcGetLTOIR) lto{nullptr};
  decltype(&nvrtcGetProgramLogSize) log_size{nullptr};
  decltype(&nvrtcGetProgramLog) log{nullptr};
  decltype(&nvrtcDestroyProgram) destroy{nullptr};
  bool ok{false};
};

inline const nvrtc_api_t& nvrtc_api()
{
  static const nvrtc_api_t api = [] {
    nvrtc_api_t a;
    // The LTO-IR must come from the same toolkit as the nvJitLink that cuSPARSE uses, so look
    // next to the cuSPARSE library that is loaded before the generic search path, which can
    // hold another NVRTC (for instance the one of a pip cuDSS).
    void* lib = nullptr;
    std::vector<std::string> names;
    Dl_info info{};
    if (void* sym = dlsym(RTLD_DEFAULT, "cusparseCreate");
        sym && dladdr(sym, &info) && info.dli_fname) {
      const std::string path(info.dli_fname);
      const auto slash = path.find_last_of('/');
      if (slash != std::string::npos) {
        const std::string dir = path.substr(0, slash + 1);
        names.push_back(dir + "libnvrtc.so.13");
        names.push_back(dir + "libnvrtc.so.12");
      }
    }
    for (const char* name : {"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"}) {
      names.push_back(name);
    }
    for (const auto& name : names) {
      lib = dlopen(name.c_str(), RTLD_LAZY | RTLD_LOCAL);
      if (lib) { break; }
    }
    if (!lib) { return a; }
    auto get = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, sym));
      return fn != nullptr;
    };
    a.ok = get(a.create, "nvrtcCreateProgram") && get(a.compile, "nvrtcCompileProgram") &&
           get(a.lto_size, "nvrtcGetLTOIRSize") && get(a.lto, "nvrtcGetLTOIR") &&
           get(a.log_size, "nvrtcGetProgramLogSize") && get(a.log, "nvrtcGetProgramLog") &&
           get(a.destroy, "nvrtcDestroyProgram");
    return a;
  }();
  return api;
}

// LTO-IR of one epilogue for the architecture of the current device. Compiled once per process
// and kept until exit: cuSPARSE stores the code pointer in the plan.
inline const std::vector<char>& lto_ir(bool primal, int arch, std::string* why)
{
  static std::mutex mutex;
  static std::vector<char> code[2];
  static std::string failure[2];
  static int compiled_arch[2] = {0, 0};
  std::lock_guard<std::mutex> lock(mutex);
  const int k = primal ? 0 : 1;
  if (compiled_arch[k] != arch) {
    code[k].clear();
    failure[k].clear();
    compiled_arch[k] = arch;
    const auto& api  = nvrtc_api();
    if (!api.ok) {
      failure[k] = "libnvrtc is not available";
    } else {
      nvrtcProgram prog;
      if (api.create(
            &prog, primal ? primal_source() : dual_source(), nullptr, 0, nullptr, nullptr) !=
          NVRTC_SUCCESS) {
        failure[k] = "nvrtcCreateProgram failed";
      } else {
        const std::string arch_opt = "-arch=compute_" + std::to_string(arch);
        const char* opts[]         = {arch_opt.c_str(), "-rdc=true", "-dlto", "-std=c++11"};
        const nvrtcResult st       = api.compile(prog, 4, opts);
        size_t size                = 0;
        if (st == NVRTC_SUCCESS && api.lto_size(prog, &size) == NVRTC_SUCCESS && size > 0) {
          code[k].resize(size);
          if (api.lto(prog, code[k].data()) != NVRTC_SUCCESS) { code[k].clear(); }
        }
        if (code[k].empty()) {
          size_t log_size = 0;
          api.log_size(prog, &log_size);
          std::string log(log_size, '\0');
          if (log_size > 1) { api.log(prog, log.data()); }
          failure[k] = "NVRTC compile failed: " + log;
        }
        api.destroy(&prog);
      }
    }
  }
  *why = failure[k];
  return code[k];
}

}  // namespace spmvop_epilogue

class fused_halpern_epilogue_t {
 public:
  explicit fused_halpern_epilogue_t(cuda::stream_ref stream)
    : primal_plan_{stream}, dual_plan_{stream}
  {
  }

  bool ready() const { return ready_; }

  // Builds both plans. Returns false and fills `why` if any piece is unavailable.
  //   A_T x dual_solution -> reflected_primal (primal update in the epilogue)
  //   A   x reflected_primal -> reflected_dual (dual update in the epilogue)
  bool create(cusparseHandle_t handle,
              cuda::stream_ref stream,
              cusparse_sp_mat_descr_view A_T,
              cusparse_sp_mat_descr_view A,
              cusparse_dn_vec_descr_view dual_solution,
              cusparse_dn_vec_descr_view reflected_primal,
              double* reflected_dual,
              int64_t dual_size,
              cusparseSpMVOpAlg_t alg,
              std::string* why)
  {
    try {
      cudaDeviceProp prop{};
      int device = 0;
      RAFT_CUDA_TRY(cudaGetDevice(&device));
      RAFT_CUDA_TRY(cudaGetDeviceProperties(&prop, device));
      const int arch          = prop.major * 10 + prop.minor;
      const auto& primal_code = spmvop_epilogue::lto_ir(true, arch, why);
      if (primal_code.empty()) { return false; }
      const auto& dual_code = spmvop_epilogue::lto_ir(false, arch, why);
      if (dual_code.empty()) { return false; }
      reflected_dual_ = make_dnvec<double>(dual_size, reflected_dual);
      create_spmvop_epilogue_plan(primal_plan_,
                                  handle,
                                  stream,
                                  A_T,
                                  dual_solution,
                                  reflected_primal,
                                  alg,
                                  primal_code.data(),
                                  primal_code.size());
      create_spmvop_epilogue_plan(dual_plan_,
                                  handle,
                                  stream,
                                  A,
                                  reflected_primal,
                                  reflected_dual_.get(),
                                  alg,
                                  dual_code.data(),
                                  dual_code.size());
      dual_solution_desc_    = dual_solution;
      reflected_primal_desc_ = reflected_primal;
      handle_                = handle;
      ready_                 = true;
      return true;
    } catch (const std::exception& e) {
      *why   = e.what();
      ready_ = false;
      return false;
    }
  }

  // Updates the epilogue data when a pointer or a scalar changed since the last call. It
  // synchronizes the stream, so call it outside graph capture.
  void set_data(const spmvop_epilogue::primal_data_t& primal,
                const spmvop_epilogue::dual_data_t& dual,
                cudaStream_t stream)
  {
    if (!primal_set_ || std::memcmp(&primal, &primal_, sizeof(primal)) != 0) {
      RAFT_CUSPARSE_TRY(cusparseSetStream(handle_, stream));
      auto copy = primal;
      cusparse_spmvop_set_global_user_data(
        handle_, primal_plan_.plan.get(), "primal_epi", &copy, sizeof(copy));
      primal_     = primal;
      primal_set_ = true;
    }
    if (!dual_set_ || std::memcmp(&dual, &dual_, sizeof(dual)) != 0) {
      RAFT_CUSPARSE_TRY(cusparseSetStream(handle_, stream));
      auto copy = dual;
      cusparse_spmvop_set_global_user_data(
        handle_, dual_plan_.plan.get(), "dual_epi", &copy, sizeof(copy));
      dual_     = dual;
      dual_set_ = true;
    }
  }

  // reflected_primal = reflected iterate of the primal step, primal solution updated in place
  void run_primal(const double* alpha, const double* beta, cudaStream_t stream)
  {
    cusparse_spmvop_run(handle_,
                        primal_plan_.plan.get(),
                        alpha,
                        beta,
                        dual_solution_desc_,
                        reflected_primal_desc_,
                        reflected_primal_desc_,
                        stream);
  }

  // reflected_dual = reflected iterate of the dual step, dual solution updated in place
  void run_dual(const double* alpha, const double* beta, cudaStream_t stream)
  {
    cusparse_spmvop_run(handle_,
                        dual_plan_.plan.get(),
                        alpha,
                        beta,
                        reflected_primal_desc_,
                        reflected_dual_.get(),
                        reflected_dual_.get(),
                        stream);
  }

 private:
  spmvop_epilogue_plan_t primal_plan_;
  spmvop_epilogue_plan_t dual_plan_;
  cusparse_dn_vec_uptr reflected_dual_;
  cusparse_dn_vec_descr_view dual_solution_desc_{nullptr};
  cusparse_dn_vec_descr_view reflected_primal_desc_{nullptr};
  cusparseHandle_t handle_{nullptr};
  spmvop_epilogue::primal_data_t primal_{};
  spmvop_epilogue::dual_data_t dual_{};
  bool primal_set_{false};
  bool dual_set_{false};
  bool ready_{false};
};

}  // namespace cuopt::mathematical_optimization::pdlp

#endif  // CUOPT_CUSPARSE_VER_12_8_UP
