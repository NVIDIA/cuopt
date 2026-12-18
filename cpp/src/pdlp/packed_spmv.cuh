/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Packed SpMV backends for y = A x (alpha 1, beta 0), after the HPR-LP-C operators of the same
// name. Both keep the CSR row pointers of the matrix and replace the (column, value) pair of every
// nonzero by ONE 16- or 32-bit word:
//
//   signed_packed   every stored value is +1 or -1:   word = (col << 1) | negative
//                   no value table, the sign flips x[col]; sums in FP64.
//   dict_shared     at most 256 distinct values:      word = (col << code_bits) | code
//                   the table (<= 2 KB) is staged in shared memory by every block.
//   dict_global     257..65535 distinct values:       same word, the table stays in global memory
//                   (L1/L2 cached).
//
// Values are deduplicated by their FP64 bit pattern, so a decoded value equals the stored one
// exactly (0.0 and -0.0 are different entries). A plan is built entirely on the device from the
// CSR arrays (sort + unique of the values, binary-search encode); only the row pointers visit the
// host. It returns nullptr, with a reason, if the matrix is not eligible (too many distinct values,
// column and code bits do not fit 32 bits, or too little free memory).
//
// Launch structure: rows are bucketed by length once at build time,
//   thread   (len <= 8)            one thread per row
//   warp     (8 < len <= 256)      one warp per row
//   block    (256 < len < 8192)    one 256-thread block per row
//   split    (len >= 8192)         rows cut into 4096-entry tiles, one block per tile, then a
//                                  fixed-order sum of the tile partials (deterministic)
// The buckets run concurrently on auxiliary streams (fork/join with events, capturable into a CUDA
// graph).
//
// This header contains device code: include it only from .cu files.

#include <cuda_runtime.h>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/binary_search.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp {
namespace packed_detail {

inline void pk_check(cudaError_t e, const char* what)
{
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("packed spmv: ") + what + ": " + cudaGetErrorString(e));
  }
}

constexpr int kMaxCodes    = 65535;  // distinct values the builder accepts
constexpr int kSharedCodes = 256;    // table size of the shared-memory variant (2 KB)
constexpr int kThreadMax   = 8;      // rows up to this length: one thread per row
constexpr int kWarpMax     = 256;    // up to this length: one warp per row
constexpr int kSplitMin    = 8192;   // from this length: split into tiles
constexpr int kTile        = 4096;   // entries per tile of a split row
constexpr int kBlock       = 256;
constexpr int kNumAux      = 4;
constexpr int kSampleSize  = 1 << 18;

enum Mode : int { M_SIGNED = 0, M_DICT_SHARED = 1, M_DICT_GLOBAL = 2 };

// word = (col << cbits) | code
template <typename W, int MODE>
__device__ __forceinline__ double pk_fma(
  double acc, W w, int cbits, uint32_t mask, const double* tab, const double* __restrict__ x)
{
  const uint32_t u = static_cast<uint32_t>(w);
  const double xv  = x[u >> cbits];
  if constexpr (MODE == M_SIGNED) {
    return (u & 1u) ? acc - xv : acc + xv;
  } else {
    return fma(tab[u & mask], xv, acc);
  }
}

template <int MODE>
__device__ __forceinline__ const double* pk_table(const double* g_tab, int ncodes, double* s_tab)
{
  if constexpr (MODE == M_DICT_SHARED) {
    for (int i = threadIdx.x; i < ncodes; i += blockDim.x) {
      s_tab[i] = g_tab[i];
    }
    __syncthreads();
    return s_tab;
  } else {
    return g_tab;
  }
}

// ---- one thread per row ---------------------------------------------------------------------
template <typename W, int MODE>
__global__ void pk_thread(int n,
                          const int* __restrict__ rows,
                          const int* __restrict__ rowptr,
                          const W* __restrict__ words,
                          const double* __restrict__ g_tab,
                          int ncodes,
                          int cbits,
                          const double* __restrict__ x,
                          double* __restrict__ y)
{
  extern __shared__ double s_tab[];
  const double* tab = pk_table<MODE>(g_tab, ncodes, s_tab);
  const int i       = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  const uint32_t mask = (1u << cbits) - 1u;
  const int r         = rows[i];
  double acc          = 0.0;
  for (int k = rowptr[r], e = rowptr[r + 1]; k < e; ++k) {
    acc = pk_fma<W, MODE>(acc, words[k], cbits, mask, tab, x);
  }
  y[r] = acc;
}

// ---- one warp per row -----------------------------------------------------------------------
template <typename W, int MODE>
__global__ void pk_warp(int n,
                        const int* __restrict__ rows,
                        const int* __restrict__ rowptr,
                        const W* __restrict__ words,
                        const double* __restrict__ g_tab,
                        int ncodes,
                        int cbits,
                        const double* __restrict__ x,
                        double* __restrict__ y)
{
  extern __shared__ double s_tab[];
  const double* tab = pk_table<MODE>(g_tab, ncodes, s_tab);
  const int warp    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane    = threadIdx.x & 31;
  if (warp >= n) { return; }
  const uint32_t mask = (1u << cbits) - 1u;
  const int r         = rows[warp];
  double acc          = 0.0;
  for (int k = rowptr[r] + lane, e = rowptr[r + 1]; k < e; k += 32) {
    acc = pk_fma<W, MODE>(acc, words[k], cbits, mask, tab, x);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  }
  if (lane == 0) { y[r] = acc; }
}

// ---- one block per row ----------------------------------------------------------------------
__device__ __forceinline__ double pk_block_sum(double acc, double* s_red)
{
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { s_red[warp] = acc; }
  __syncthreads();
  double v = 0.0;
  if (warp == 0) {
    v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, o);
    }
  }
  return v;  // valid in thread 0
}

template <typename W, int MODE>
__global__ void pk_block(const int* __restrict__ rows,
                         const int* __restrict__ rowptr,
                         const W* __restrict__ words,
                         const double* __restrict__ g_tab,
                         int ncodes,
                         int cbits,
                         const double* __restrict__ x,
                         double* __restrict__ y)
{
  extern __shared__ double s_tab[];
  __shared__ double s_red[kBlock / 32];
  const double* tab   = pk_table<MODE>(g_tab, ncodes, s_tab);
  const uint32_t mask = (1u << cbits) - 1u;
  const int r         = rows[blockIdx.x];
  double acc          = 0.0;
  for (int k = rowptr[r] + threadIdx.x, e = rowptr[r + 1]; k < e; k += blockDim.x) {
    acc = pk_fma<W, MODE>(acc, words[k], cbits, mask, tab, x);
  }
  const double s = pk_block_sum(acc, s_red);
  if (threadIdx.x == 0) { y[r] = s; }
}

// ---- rows of 8192 or more nonzeros: tiles, then a fixed-order sum ---------------------------
template <typename W, int MODE>
__global__ void pk_tile(const int* __restrict__ tile_begin,
                        const int* __restrict__ tile_end,
                        const W* __restrict__ words,
                        const double* __restrict__ g_tab,
                        int ncodes,
                        int cbits,
                        const double* __restrict__ x,
                        double* __restrict__ partial)
{
  extern __shared__ double s_tab[];
  __shared__ double s_red[kBlock / 32];
  const double* tab   = pk_table<MODE>(g_tab, ncodes, s_tab);
  const uint32_t mask = (1u << cbits) - 1u;
  double acc          = 0.0;
  for (int k = tile_begin[blockIdx.x] + threadIdx.x, e = tile_end[blockIdx.x]; k < e;
       k += blockDim.x) {
    acc = pk_fma<W, MODE>(acc, words[k], cbits, mask, tab, x);
  }
  const double s = pk_block_sum(acc, s_red);
  if (threadIdx.x == 0) { partial[blockIdx.x] = s; }
}

static __global__ void pk_tile_final(int n,
                                     const int* __restrict__ rows,
                                     const int* __restrict__ row_tile_ptr,
                                     const double* __restrict__ partial,
                                     double* __restrict__ y)
{
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= n) { return; }
  double acc = 0.0;
  for (int t = row_tile_ptr[warp] + lane, e = row_tile_ptr[warp + 1]; t < e; t += 32) {
    acc += partial[t];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  }
  if (lane == 0) { y[rows[warp]] = acc; }
}

// ---- encoding (device) ----------------------------------------------------------------------
static __global__ void pk_gather_sample(
  const uint64_t* __restrict__ v, int64_t nnz, int64_t stride, int n, uint64_t* __restrict__ out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { out[i] = v[static_cast<int64_t>(i) * stride]; }
}

template <typename W>
__global__ void pk_encode(int64_t nnz,
                          const int* __restrict__ cols,
                          const uint64_t* __restrict__ bits,
                          const uint64_t* __restrict__ uniq,
                          int ncodes,
                          int cbits,
                          bool signed_mode,
                          W* __restrict__ words)
{
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nnz) { return; }
  uint32_t code;
  if (signed_mode) {
    code = static_cast<uint32_t>(bits[k] >> 63);
  } else {
    int lo = 0, hi = ncodes - 1;  // the value is in the table
    const uint64_t b = bits[k];
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (uniq[mid] < b) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    code = static_cast<uint32_t>(lo);
  }
  words[k] = static_cast<W>((static_cast<uint32_t>(cols[k]) << cbits) | code);
}

inline int ceil_log2(int64_t v)
{
  int b = 0;
  while ((int64_t{1} << b) < v) {
    ++b;
  }
  return b;
}

}  // namespace packed_detail

// Result of the eligibility analysis, also reported in the log.
struct packed_info_t {
  int distinct{0};
  std::string kind;  // "signed_packed", "dict_shared", "dict_global" or "" if not eligible
  std::string why_not;
};

class packed_plan {
 public:
  // Builds a plan for the 32-bit, zero-based, FP64 CSR matrix (rows x cols, nnz) on the device.
  // Returns nullptr (and fills info.why_not) if the matrix is not eligible.
  static std::unique_ptr<packed_plan> try_build(int rows,
                                                int cols,
                                                int64_t nnz,
                                                const int* d_rowptr,
                                                const int* d_cols,
                                                const double* d_vals,
                                                cudaStream_t stream,
                                                packed_info_t& info)
  {
    using namespace packed_detail;
    info = packed_info_t{};
    if (nnz <= 0 || rows <= 0 || cols <= 0) {
      info.why_not = "empty matrix";
      return nullptr;
    }
    if (nnz > INT32_MAX) {
      info.why_not = "nnz does not fit 32 bits";
      return nullptr;
    }
    size_t free_b = 0, total_b = 0;
    pk_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    // sort copy + radix temp + words
    if (static_cast<size_t>(nnz) * 20 > free_b / 2) {
      info.why_not = "not enough free memory";
      return nullptr;
    }
    const uint64_t* d_bits = reinterpret_cast<const uint64_t*>(d_vals);
    auto policy            = rmm::exec_policy_nosync(stream);

    // 1. A strided sample gives a lower bound of the distinct count; most matrices fail here.
    {
      const int n_s        = static_cast<int>(std::min<int64_t>(nnz, kSampleSize));
      const int64_t stride = nnz / n_s;
      rmm::device_uvector<uint64_t> s(n_s, stream);
      pk_gather_sample<<<(n_s + 255) / 256, 256, 0, stream>>>(d_bits, nnz, stride, n_s, s.data());
      pk_check(cudaGetLastError(), "sample kernel");
      thrust::sort(policy, s.begin(), s.end());
      const auto end         = thrust::unique(policy, s.begin(), s.end());
      const int64_t d_sample = end - s.begin();
      if (d_sample > kMaxCodes) {
        info.distinct = static_cast<int>(std::min<int64_t>(d_sample, INT32_MAX));
        info.why_not  = "more than 65535 distinct values (sample)";
        return nullptr;
      }
    }
    // 2. Exact table: sort a copy of the values, unique.
    rmm::device_uvector<uint64_t> sorted(nnz, stream);
    pk_check(cudaMemcpyAsync(
               sorted.data(), d_bits, sizeof(uint64_t) * nnz, cudaMemcpyDeviceToDevice, stream),
             "copy values");
    thrust::sort(policy, sorted.begin(), sorted.end());
    const auto uend = thrust::unique(policy, sorted.begin(), sorted.end());
    const int64_t D = uend - sorted.begin();
    info.distinct   = static_cast<int>(std::min<int64_t>(D, INT32_MAX));
    if (D > kMaxCodes) {
      info.why_not = "more than 65535 distinct values";
      return nullptr;
    }

    auto plan       = std::unique_ptr<packed_plan>(new packed_plan());
    plan->rows_     = rows;
    plan->ncodes_   = static_cast<int>(D);
    plan->d_rowptr_ = d_rowptr;

    // signed: every value is +1.0 or -1.0
    bool is_signed = true;
    {
      std::vector<uint64_t> h(D);
      pk_check(cudaMemcpyAsync(
                 h.data(), sorted.data(), sizeof(uint64_t) * D, cudaMemcpyDeviceToHost, stream),
               "copy table");
      pk_check(cudaStreamSynchronize(stream), "sync table");
      for (uint64_t b : h) {
        if ((b & 0x7fffffffffffffffull) != 0x3ff0000000000000ull) { is_signed = false; }
      }
      plan->mode_  = is_signed ? M_SIGNED : (D <= kSharedCodes ? M_DICT_SHARED : M_DICT_GLOBAL);
      plan->cbits_ = is_signed ? 1 : std::max(1, ceil_log2(D));
      if (!is_signed) {
        plan->table_ = std::make_unique<rmm::device_uvector<uint64_t>>(D, stream);
        pk_check(
          cudaMemcpyAsync(
            plan->table_->data(), h.data(), sizeof(uint64_t) * D, cudaMemcpyHostToDevice, stream),
          "upload table");
        pk_check(cudaStreamSynchronize(stream), "sync upload");
      }
    }
    const int col_bits = std::max(1, ceil_log2(cols));
    const int total    = col_bits + plan->cbits_;
    if (total > 32) {
      info.why_not = "column and code bits exceed 32";
      return nullptr;
    }
    plan->wide_ = total > 16;
    info.kind =
      is_signed ? "signed_packed" : (plan->mode_ == M_DICT_SHARED ? "dict_shared" : "dict_global");

    // 3. Encode.
    const size_t wsize = plan->wide_ ? 4 : 2;
    plan->words_ =
      std::make_unique<rmm::device_uvector<uint8_t>>(wsize * static_cast<size_t>(nnz), stream);
    const unsigned grid = static_cast<unsigned>((nnz + 255) / 256);
    if (plan->wide_) {
      pk_encode<uint32_t>
        <<<grid, 256, 0, stream>>>(nnz,
                                   d_cols,
                                   d_bits,
                                   plan->table_ ? plan->table_->data() : nullptr,
                                   plan->ncodes_,
                                   plan->cbits_,
                                   is_signed,
                                   reinterpret_cast<uint32_t*>(plan->words_->data()));
    } else {
      pk_encode<uint16_t>
        <<<grid, 256, 0, stream>>>(nnz,
                                   d_cols,
                                   d_bits,
                                   plan->table_ ? plan->table_->data() : nullptr,
                                   plan->ncodes_,
                                   plan->cbits_,
                                   is_signed,
                                   reinterpret_cast<uint16_t*>(plan->words_->data()));
    }
    pk_check(cudaGetLastError(), "encode kernel");

    // 4. Row buckets (row pointers to the host).
    std::vector<int> rp(static_cast<size_t>(rows) + 1);
    pk_check(
      cudaMemcpyAsync(rp.data(), d_rowptr, rp.size() * sizeof(int), cudaMemcpyDeviceToHost, stream),
      "copy row pointers");
    pk_check(cudaStreamSynchronize(stream), "sync row pointers");
    std::vector<int> th, wa, bl, sp;
    for (int r = 0; r < rows; ++r) {
      const int L = rp[r + 1] - rp[r];
      (L <= kThreadMax ? th : L <= kWarpMax ? wa : L < kSplitMin ? bl : sp).push_back(r);
    }
    plan->nthread_  = static_cast<int>(th.size());
    plan->nwarp_    = static_cast<int>(wa.size());
    plan->nblock_   = static_cast<int>(bl.size());
    plan->nsplit_   = static_cast<int>(sp.size());
    plan->d_thread_ = plan->upload(th, stream);
    plan->d_warp_   = plan->upload(wa, stream);
    plan->d_block_  = plan->upload(bl, stream);
    if (!sp.empty()) {
      std::vector<int> rtp(sp.size() + 1, 0), tb, te;
      for (size_t i = 0; i < sp.size(); ++i) {
        const int b = rp[sp[i]], e = rp[sp[i] + 1];
        for (int k = b; k < e; k += kTile) {
          tb.push_back(k);
          te.push_back(std::min(k + kTile, e));
        }
        rtp[i + 1] = static_cast<int>(tb.size());
      }
      plan->ntiles_      = static_cast<int>(tb.size());
      plan->d_splitrows_ = plan->upload(sp, stream);
      plan->d_rtp_       = plan->upload(rtp, stream);
      plan->d_tb_        = plan->upload(tb, stream);
      plan->d_te_        = plan->upload(te, stream);
      plan->partial_     = std::make_unique<rmm::device_uvector<double>>(plan->ntiles_, stream);
    }
    pk_check(cudaStreamSynchronize(stream), "sync build");
    plan->make_streams();  // created here, never inside a graph capture
    return plan;
  }

  ~packed_plan()
  {
    if (streams_ready_) {
      cudaDeviceSynchronize();
      for (int i = 0; i < packed_detail::kNumAux; ++i) {
        cudaStreamDestroy(aux_[i]);
        cudaEventDestroy(join_ev_[i]);
      }
      cudaEventDestroy(fork_ev_);
    }
  }
  packed_plan(const packed_plan&)            = delete;
  packed_plan& operator=(const packed_plan&) = delete;

  const char* kind() const
  {
    return mode_ == packed_detail::M_SIGNED        ? "signed_packed"
           : mode_ == packed_detail::M_DICT_SHARED ? "dict_shared"
                                                   : "dict_global";
  }
  int distinct() const { return ncodes_; }
  bool wide() const { return wide_; }

  // y = A x, plain store. All rows of y are written (empty rows get 0).
  void launch(const double* x, double* y, cudaStream_t s)
  {
    if (wide_) {
      run<uint32_t>(x, y, s);
    } else {
      run<uint16_t>(x, y, s);
    }
  }

 private:
  packed_plan() = default;

  std::unique_ptr<rmm::device_uvector<int>> upload_holder_[8];
  int holder_count_{0};

  const int* upload(const std::vector<int>& v, cudaStream_t s)
  {
    if (v.empty()) { return nullptr; }
    auto buf = std::make_unique<rmm::device_uvector<int>>(v.size(), s);
    packed_detail::pk_check(
      cudaMemcpyAsync(buf->data(), v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice, s),
      "upload");
    packed_detail::pk_check(cudaStreamSynchronize(s), "sync upload");  // v dies after the call
    const int* p                    = buf->data();
    upload_holder_[holder_count_++] = std::move(buf);
    return p;
  }

  void make_streams()
  {
    for (int i = 0; i < packed_detail::kNumAux; ++i) {
      packed_detail::pk_check(cudaStreamCreateWithFlags(&aux_[i], cudaStreamNonBlocking), "stream");
      packed_detail::pk_check(cudaEventCreateWithFlags(&join_ev_[i], cudaEventDisableTiming),
                              "event");
    }
    packed_detail::pk_check(cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming), "event");
    streams_ready_ = true;
  }

  template <typename W, int MODE>
  void run_mode(const double* x, double* y, cudaStream_t s)
  {
    using namespace packed_detail;
    const W* words    = reinterpret_cast<const W*>(words_->data());
    const double* tab = table_ ? reinterpret_cast<const double*>(table_->data()) : nullptr;
    const size_t smem = MODE == M_DICT_SHARED ? sizeof(double) * ncodes_ : 0;
    const int nreg    = (nthread_ > 0) + (nwarp_ > 0) + (nblock_ > 0) + (nsplit_ > 0);
    const bool fan    = nreg > 1;
    if (fan) { cudaEventRecord(fork_ev_, s); }
    int ri          = 0;
    auto stream_for = [&]() {
      if (!fan) { return s; }
      cudaStream_t a = aux_[ri];
      cudaStreamWaitEvent(a, fork_ev_, 0);
      return a;
    };
    auto done = [&](cudaStream_t a) {
      if (fan) { cudaEventRecord(join_ev_[ri], a); }
      ++ri;
    };
    if (nsplit_ > 0) {
      cudaStream_t a = stream_for();
      pk_tile<W, MODE><<<ntiles_, kBlock, smem, a>>>(
        d_tb_, d_te_, words, tab, ncodes_, cbits_, x, partial_->data());
      pk_tile_final<<<(nsplit_ * 32 + 255) / 256, 256, 0, a>>>(
        nsplit_, d_splitrows_, d_rtp_, partial_->data(), y);
      done(a);
    }
    if (nblock_ > 0) {
      cudaStream_t a = stream_for();
      pk_block<W, MODE>
        <<<nblock_, kBlock, smem, a>>>(d_block_, d_rowptr_, words, tab, ncodes_, cbits_, x, y);
      done(a);
    }
    if (nwarp_ > 0) {
      cudaStream_t a = stream_for();
      pk_warp<W, MODE><<<(nwarp_ * 32 + 255) / 256, 256, smem, a>>>(
        nwarp_, d_warp_, d_rowptr_, words, tab, ncodes_, cbits_, x, y);
      done(a);
    }
    if (nthread_ > 0) {
      cudaStream_t a = stream_for();
      pk_thread<W, MODE><<<(nthread_ + 255) / 256, 256, smem, a>>>(
        nthread_, d_thread_, d_rowptr_, words, tab, ncodes_, cbits_, x, y);
      done(a);
    }
    if (fan) {
      for (int i = 0; i < ri; ++i) {
        cudaStreamWaitEvent(s, join_ev_[i], 0);
      }
    }
  }

  template <typename W>
  void run(const double* x, double* y, cudaStream_t s)
  {
    switch (mode_) {
      case packed_detail::M_SIGNED: run_mode<W, packed_detail::M_SIGNED>(x, y, s); break;
      case packed_detail::M_DICT_SHARED: run_mode<W, packed_detail::M_DICT_SHARED>(x, y, s); break;
      default: run_mode<W, packed_detail::M_DICT_GLOBAL>(x, y, s); break;
    }
  }

  int rows_{0}, ncodes_{0}, cbits_{1};
  int mode_{0};
  bool wide_{true};
  const int* d_rowptr_{nullptr};  // the matrix's own row pointers (must outlive the plan)
  std::unique_ptr<rmm::device_uvector<uint8_t>> words_;
  std::unique_ptr<rmm::device_uvector<uint64_t>> table_;
  std::unique_ptr<rmm::device_uvector<double>> partial_;
  int nthread_{0}, nwarp_{0}, nblock_{0}, nsplit_{0}, ntiles_{0};
  const int *d_thread_{nullptr}, *d_warp_{nullptr}, *d_block_{nullptr}, *d_splitrows_{nullptr};
  const int *d_rtp_{nullptr}, *d_tb_{nullptr}, *d_te_{nullptr};
  cudaStream_t aux_[packed_detail::kNumAux]{};
  cudaEvent_t join_ev_[packed_detail::kNumAux]{};
  cudaEvent_t fork_ev_{nullptr};
  bool streams_ready_{false};
};

}  // namespace cuopt::mathematical_optimization::pdlp
