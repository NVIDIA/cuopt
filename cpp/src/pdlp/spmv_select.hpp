/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Timing core of the runtime selection of the cuSPARSE SpMV that PDLP calls for A*x and A^T*y.
//
// It does not depend on cuSPARSE or on cuOpt types: a candidate is a name and a function that
// enqueues one SpMV on a stream. time_candidates() measures every candidate with CUDA graphs and
// decide() picks the fastest. The cuSPARSE calls themselves live in cusparse_view.cu
// (cusparse_view_t::select_spmv_impls). The selection is switched on by the PDLP hyper-parameter
// spmv_selection.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp::spmv_select {

struct options_t {
  bool enabled{false};       // hyper-parameter spmv_selection
  int64_t min_nnz{1000000};  // hyper-parameter spmv_selection_min_nnz
  bool reisp{false};         // hyper-parameter spmv_selection_reisp
  int reisp_sets{8};         // reisp parameter sets to try (fewer if memory is short)
  // a candidate replaces the default call only if it is at least this fraction faster
  double margin{0.03};
  double target_ms{0.5};  // length of one timing replay
  int replays{3};
  int min_k{8};
  int max_k{256};
};

// One candidate: a name and a function that enqueues ONE SpMV on the stream. The call must be
// capturable into a CUDA graph (every call PDLP makes inside its iteration graph is).
struct candidate_t {
  std::string name;
  std::function<void(cudaStream_t)> call;
};

struct timing_t {
  std::vector<double> us;  // time per call in microseconds, +infinity if the candidate failed
  int k{0};                // calls per timing graph
  double overhead_ms{0.0};
};

constexpr double kFailed = std::numeric_limits<double>::infinity();

namespace detail {
// Cleanup calls run in destructors, which must not throw: a failed destroy is cleared here so it
// cannot leak into the solver's later error checks.
inline void cleanup(cudaError_t e)
{
  if (e != cudaSuccess) { cudaGetLastError(); }
}

inline void check(cudaError_t e, const char* what)
{
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("spmv_select: ") + what + ": " + cudaGetErrorString(e));
  }
}
}  // namespace detail

namespace detail {
struct event_guard_t {
  cudaEvent_t e{nullptr};
  ~event_guard_t()
  {
    if (e != nullptr) { cleanup(cudaEventDestroy(e)); }
  }
};
struct graphs_guard_t {
  std::vector<cudaGraph_t> graphs;
  std::vector<cudaGraphExec_t> execs;
  explicit graphs_guard_t(size_t n) : graphs(n, nullptr), execs(n, nullptr) {}
  ~graphs_guard_t()
  {
    for (auto e : execs) {
      if (e != nullptr) { cleanup(cudaGraphExecDestroy(e)); }
    }
    for (auto g : graphs) {
      if (g != nullptr) { cleanup(cudaGraphDestroy(g)); }
    }
  }
};
}  // namespace detail

// Times every candidate. Each one is first called once eagerly (outside any capture, so lazy module
// loading and library initialisation do not end up inside a graph). Then K calls are captured into
// a graph; the graphs are replayed interleaved (candidate 0, 1, 2, ..., then again) and the fastest
// replay of each is kept, which cancels slow drifts of the GPU clock. K is chosen from the eager
// time of candidate 0 so that a replay lasts about target_ms. A candidate whose call throws or
// that cannot be captured gets kFailed. Candidate 0 is the call the solver
// makes today: if it fails, nothing is timed and every entry is kFailed, so the caller keeps it.
// Any CUDA error that is not specific to one candidate is thrown.
inline timing_t time_candidates(cudaStream_t stream,
                                const std::vector<candidate_t>& cands,
                                const options_t& o)
{
  const auto t_begin = std::chrono::steady_clock::now();
  const size_t n     = cands.size();
  timing_t t;
  t.us.assign(n, kFailed);
  if (n == 0) { return t; }

  detail::check(cudaStreamSynchronize(stream),
                "stream error before the selection");  // surface earlier errors
  detail::event_guard_t g0, g1;
  detail::check(cudaEventCreate(&g0.e), "cudaEventCreate");
  detail::check(cudaEventCreate(&g1.e), "cudaEventCreate");
  const cudaEvent_t e0 = g0.e;
  const cudaEvent_t e1 = g1.e;

  std::vector<char> ok(n, 1);
  for (size_t i = 0; i < n; ++i) {
    try {
      cands[i].call(stream);
    } catch (const std::exception&) {
      ok[i] = 0;
      cudaGetLastError();  // a library error of this candidate must not leak into the solver's
                           // later checks
      if (i == 0) { return t; }  // the default call failed: nothing to compare with
      continue;
    }
    detail::check(cudaStreamSynchronize(stream), "eager warm-up");
  }
  if (!ok[0]) {
    return t;
  }  // the shipped call itself failed: the environment is not usable for timing

  // eager time of candidate 0 -> K
  constexpr int kEager = 4;
  detail::check(cudaEventRecord(e0, stream), "event");
  for (int i = 0; i < kEager; ++i) {
    cands[0].call(stream);
  }
  detail::check(cudaEventRecord(e1, stream), "event");
  detail::check(cudaEventSynchronize(e1), "eager timing");
  float eager_ms = 0.f;
  detail::check(cudaEventElapsedTime(&eager_ms, e0, e1), "event time");
  const double eager_us = std::max(1.0, 1000.0 * eager_ms / kEager);
  const int k =
    std::clamp(static_cast<int>(std::ceil(1000.0 * o.target_ms / eager_us)), o.min_k, o.max_k);
  t.k = k;

  detail::graphs_guard_t gg(n);
  for (size_t i = 0; i < n; ++i) {
    if (!ok[i]) { continue; }
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      cudaGetLastError();
      ok[i] = 0;
      continue;
    }
    try {
      for (int j = 0; j < k; ++j) {
        cands[i].call(stream);
      }
    } catch (const std::exception&) {
      ok[i] = 0;
    }
    cudaGraph_t g        = nullptr;
    const cudaError_t ec = cudaStreamEndCapture(stream, &g);  // always end the capture
    if (ec != cudaSuccess || !ok[i] || g == nullptr) {
      if (g != nullptr) { cudaGraphDestroy(g); }
      cudaGetLastError();
      ok[i] = 0;
      continue;
    }
    gg.graphs[i] = g;
    if (cudaGraphInstantiate(&gg.execs[i], g, 0) != cudaSuccess) {
      cudaGetLastError();
      gg.execs[i] = nullptr;
      ok[i]       = 0;
    }
  }
  if (!ok[0]) {  // the shipped call could not be captured: nothing comparable
    t.us.assign(n, kFailed);
    return t;
  }

  // A graph that fails to launch belongs to its candidate: the candidate is dropped and the others
  // are still timed. Errors of the stream or the device show up in the checks below and are thrown.
  const auto launch = [&](size_t i) -> bool {
    if (cudaGraphLaunch(gg.execs[i], stream) == cudaSuccess) { return true; }
    cudaGetLastError();
    ok[i]   = 0;
    t.us[i] = kFailed;
    return false;
  };
  for (size_t i = 0; i < n; ++i) {
    if (ok[i]) { launch(i); }  // warm replay
  }
  if (!ok[0]) {  // the default call cannot be replayed: nothing comparable
    t.us.assign(n, kFailed);
    return t;
  }
  detail::check(cudaStreamSynchronize(stream), "warm replay");
  for (int rep = 0; rep < o.replays; ++rep) {
    for (size_t i = 0; i < n; ++i) {
      if (!ok[i]) { continue; }
      detail::check(cudaEventRecord(e0, stream), "event");
      if (!launch(i)) {
        if (i == 0) {
          t.us.assign(n, kFailed);
          return t;
        }
        continue;
      }
      detail::check(cudaEventRecord(e1, stream), "event");
      detail::check(cudaEventSynchronize(e1), "replay timing");
      float ms = 0.f;
      detail::check(cudaEventElapsedTime(&ms, e0, e1), "event time");
      t.us[i] = std::min(t.us[i], 1000.0 * static_cast<double>(ms) / k);
    }
  }
  t.overhead_ms =
    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
  return t;
}

// Index of the candidate to use. The reference (index `shipped`) stays unless another candidate is
// at least `margin` (fraction) faster; among the faster ones the fastest wins. A failed reference
// is replaced by the fastest working candidate (cusparse_view.cu never passes one: it aborts the
// selection when the shipped call itself fails).
inline int decide(const timing_t& t, int shipped, double margin)
{
  const int n = static_cast<int>(t.us.size());
  int best    = -1;
  for (int i = 0; i < n; ++i) {
    if (std::isfinite(t.us[i]) && (best < 0 || t.us[i] < t.us[best])) { best = i; }
  }
  if (best < 0) { return shipped; }
  if (!std::isfinite(t.us[shipped])) { return best; }
  if (best != shipped && t.us[best] <= (1.0 - margin) * t.us[shipped]) { return best; }
  return shipped;
}

}  // namespace cuopt::mathematical_optimization::pdlp::spmv_select
