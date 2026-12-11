// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fast_fp64_parser.hpp"
#include "source_location.hpp"

#include <utilities/macros.cuh>

#include <bit>
#include <cmath>
#include <concepts>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

#include <hwy/highway.h>

#ifndef LIKELY
#define LIKELY(x) __builtin_expect(!!(x), 1)
#endif

#ifndef UNLIKELY
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

#if defined(CUOPT_FAST_PARSE_PRIMITIVES_TOGGLE) == defined(HWY_TARGET_TOGGLE)
#ifdef CUOPT_FAST_PARSE_PRIMITIVES_TOGGLE
#undef CUOPT_FAST_PARSE_PRIMITIVES_TOGGLE
#else
#define CUOPT_FAST_PARSE_PRIMITIVES_TOGGLE
#endif

HWY_BEFORE_NAMESPACE();
namespace cuopt::mathematical_optimization::io::detail {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

enum scan_mode {
  skip_whitespace,
  until_whitespace,
};

constexpr size_t k_window_bytes = 32;
#if HWY_TARGET_IS_SVE
using window_tag_t = hn::CappedTag<uint8_t, 16>;
#else
using window_tag_t = hn::CappedTag<uint8_t, k_window_bytes>;
#endif
constexpr size_t k_window_vectors = k_window_bytes / hn::MaxLanes(window_tag_t());
static_assert(k_window_vectors * hn::MaxLanes(window_tag_t()) == k_window_bytes);

using scan_tag_t = hn::ScalableTag<uint8_t>;
static_assert(!hwy::IsSigned<hn::TFromD<window_tag_t>>() &&
                !hwy::IsSigned<hn::TFromD<scan_tag_t>>(),
              "signed lanes would classify bytes >= 0x80 (UTF8) as whitespace");

template <class V>
static HWY_INLINE auto printable_mask(V v)
{
  return hn::Gt(v, hn::Set(hn::DFromV<V>(), ' '));  // space/control characters
}

template <class V>
static HWY_INLINE auto stop_mask(V v)
{
  return hn::Or(printable_mask(v), hn::Eq(v, hn::Set(hn::DFromV<V>(), '\n')));
}

// A lane set is passed as two halves (lo, hi): svbool_t is sizeless and cannot be a struct member.
#if HWY_TARGET_IS_SVE
using lane_set_t = svbool_t;
static_assert(hn::MaxLanes(window_tag_t()) == 16, "window_pg() is the SV_VL16 pattern");

// Governs every predicate op: lanes past a 16-byte half are zero-filled and classify as whitespace.
static HWY_INLINE svbool_t window_pg() { return svptrue_pat_b8(SV_VL16); }

// The constant-pattern load lets whitespace_lanes and stop_lanes share one load per half.
template <class Cmp>
static HWY_INLINE void window_lanes(const char* p, Cmp cmp, lane_set_t& lo, lane_set_t& hi)
{
  lo = cmp(svld1_u8(window_pg(), (const uint8_t*)p));
  hi = cmp(svld1_u8(window_pg(), (const uint8_t*)p + hn::MaxLanes(window_tag_t())));
}

static HWY_INLINE bool none(lane_set_t lo, lane_set_t hi)
{
  return !svptest_any(window_pg(), svorr_b_z(window_pg(), lo, hi));
}

static HWY_INLINE size_t first_lane(lane_set_t lo, lane_set_t hi)
{
  cuopt_assert(!none(lo, hi), "first_lane of an empty lane set");
  const svbool_t before_lo = svbrkb_b_z(window_pg(), lo);
  return svcntp_b8(svptrue_b8(), before_lo) +
         svcntp_b8(svptrue_b8(), svbrkpb_b_z(window_pg(), before_lo, hi));
}

static HWY_INLINE void intersect_at_or_after_first(lane_set_t x_lo,
                                                   lane_set_t x_hi,
                                                   lane_set_t s_lo,
                                                   lane_set_t s_hi,
                                                   lane_set_t& out_lo,
                                                   lane_set_t& out_hi)
{
  const svbool_t before_lo = svbrkb_b_z(window_pg(), s_lo);
  out_lo                   = svbic_b_z(window_pg(), x_lo, before_lo);
  out_hi = svbic_b_z(window_pg(), x_hi, svbrkpb_b_z(window_pg(), before_lo, s_hi));
}

static HWY_INLINE void complement(lane_set_t& lo, lane_set_t& hi)
{
  lo = svnot_b_z(window_pg(), lo);
  hi = svnot_b_z(window_pg(), hi);
}
#else
// The whole window is in lo; hi is always 0.
using lane_set_t = uint32_t;

template <class Cmp>
static HWY_INLINE void window_lanes(const char* p, Cmp cmp, lane_set_t& lo, lane_set_t& hi)
{
  const window_tag_t d;
  lo = 0;
  for (size_t v = 0; v < k_window_vectors; ++v) {
    const auto lanes = cmp(hn::LoadU(d, (const uint8_t*)p + v * hn::MaxLanes(d)));
    lo |= (lane_set_t)hn::BitsFromMask(d, lanes) << (v * hn::MaxLanes(d));
  }
  hi = 0;
}

static HWY_INLINE bool none(lane_set_t lo, lane_set_t hi)
{
  cuopt_assert(hi == 0, "word lane sets hold the whole window in lo");
  return lo == 0;
}

static HWY_INLINE size_t first_lane(lane_set_t lo, lane_set_t hi)
{
  cuopt_assert(!none(lo, hi), "first_lane of an empty lane set");
  return std::countr_zero(lo);
}

static HWY_INLINE void intersect_at_or_after_first(lane_set_t x_lo,
                                                   lane_set_t x_hi,
                                                   lane_set_t s_lo,
                                                   lane_set_t s_hi,
                                                   lane_set_t& out_lo,
                                                   lane_set_t& out_hi)
{
  cuopt_assert(x_hi == 0, "word lane sets hold the whole window in lo");
  out_lo = x_lo & (~0u << first_lane(s_lo, s_hi));
  out_hi = 0;
}

static HWY_INLINE void complement(lane_set_t& lo, lane_set_t& hi)
{
  cuopt_assert(hi == 0, "word lane sets hold the whole window in lo");
  lo = ~lo;
}
#endif

static HWY_INLINE void whitespace_lanes(const char* p, lane_set_t& lo, lane_set_t& hi)
{
  window_lanes(p, [](auto v) { return printable_mask(v); }, lo, hi);
  complement(lo, hi);
}

static HWY_INLINE void stop_lanes(const char* p, lane_set_t& lo, lane_set_t& hi)
{
  window_lanes(p, [](auto v) { return stop_mask(v); }, lo, hi);
}

// util to serially scan along an in-memory input buffer
// contains optimized primitives for most parsing operations
struct cursor_t {
  const char* start;
  const char* ptr;
  const char* end;
  const source_location_t* source = nullptr;

  cursor_t(const char* data, std::size_t size, const source_location_t* source = nullptr)
    : start(data), ptr(data), end(data + size), source(source)
  {
  }

  // nothing's owned, copies are fine as they act as views into the input range
  cursor_t(const cursor_t& other)            = default;
  cursor_t& operator=(const cursor_t& other) = default;

  bool done() const { return ptr >= end; }

  [[noreturn]] void error(const char* msg, ...)
  {
    va_list args;
    va_start(args, msg);
    char msg_buf[512];
    std::vsnprintf(msg_buf, sizeof(msg_buf), msg, args);
    va_end(args);
    if (source == nullptr) { mps_parser_fail(error_type_t::ValidationError, "%s", msg_buf); }
    auto [line, col] = source->locate(ptr);
    mps_parser_fail(error_type_t::ValidationError,
                    "%s:%lld:%lld: %s",
                    source->filename().c_str(),
                    (long long)line,
                    (long long)col,
                    msg_buf);
  }

  void warn(const char* msg, ...) const
  {
    va_list args;
    va_start(args, msg);
    char msg_buf[512];
    std::vsnprintf(msg_buf, sizeof(msg_buf), msg, args);
    va_end(args);
    if (source == nullptr) {
      std::fprintf(stderr, "WARNING: %s\n", msg_buf);
      return;
    }
    auto [line, col] = source->locate(ptr);
    std::fprintf(stderr,
                 "WARNING: %s:%lld:%lld: %s\n",
                 source->filename().c_str(),
                 (long long)line,
                 (long long)col,
                 msg_buf);
  }

  void advance(std::size_t n)
  {
    if (ptr + n > end) { mps_parser_fail(error_type_t::ValidationError, "Unexpected end of file"); }
    ptr += n;
  }

  void rewind(std::size_t n)
  {
    assert(ptr - n >= start);
    ptr -= n;
  }

  template <scan_mode mode>
  static const char* scalar_scan(const char* p, const char* end)
  {
    while (p < end) {
      unsigned char c = (unsigned char)*p;
      if constexpr (mode == skip_whitespace) {
        if (c > 32 || c == '\n') return p;
      } else {
        if (c <= 32) return p;
      }
      p++;
    }
    return end;
  }

  // scans for the first non-whitespace (or vice versa)
  template <scan_mode mode>
  static const char* simd_scan(const char* p, const char* end)
  {
    const scan_tag_t d;
    const size_t N = hn::Lanes(d);

    while (p + N <= end) {
      const auto v = hn::LoadU(d, (const uint8_t*)p);
      if constexpr (mode == skip_whitespace) {
        const auto stop = stop_mask(v);
        if (!hn::AllFalse(d, stop)) { return p + hn::FindKnownFirstTrue(d, stop); }
      } else {
        // AVX2 codegen is slightly better like so (one less vpxor in the critical chain)
#if HWY_ARCH_X86
        const auto printable = printable_mask(v);
        if (!hn::AllTrue(d, printable)) {
          return p + hn::FindKnownFirstTrue(d, hn::Not(printable));
        }
#else
        const auto ws = hn::Le(v, hn::Set(d, ' '));
        if (!hn::AllFalse(d, ws)) { return p + hn::FindKnownFirstTrue(d, ws); }
#endif
      }
      p += N;
    }
    return scalar_scan<mode>(p, end);
  }

  void skip_ws() { ptr = simd_scan<skip_whitespace>(ptr, end); }

  // '\r' is plain whitespace, so CRLF records end at the '\n' once trailing whitespace is skipped
  bool eol() const { return ptr >= end || *ptr == '\n'; }

  // cheap CRLF case of skip_ws()
  void skip_cr_before_lf()
  {
    if (ptr + 1 < end && ptr[0] == '\r' && ptr[1] == '\n') { ptr++; }
  }

  void consume_eol()
  {
    if (ptr < end && *ptr == '\n') { ptr++; }
  }

  // could be SIMD but comments are usually rare
  void skip_comment_line()
  {
    while (!done() && *ptr != '\n') {
      ptr++;
    }
    consume_eol();
  }

  void skip_to_eol()
  {
    while (!done() && *ptr != '\n') {
      ptr++;
    }
  }

  // useful for parsing NAME/OBJNAME which may span multiple "fields" according to the MPS spec
  std::string_view read_rest_of_line_trimmed()
  {
    const char* begin    = ptr;
    const char* line_end = begin;
    while (line_end < end && *line_end != '\n') {
      ++line_end;
    }
    ptr = line_end;
    while (begin < line_end && (*begin == ' ' || *begin == '\t' || *begin == '\r')) {
      ++begin;
    }
    while (line_end > begin &&
           (line_end[-1] == ' ' || line_end[-1] == '\t' || line_end[-1] == '\r')) {
      --line_end;
    }
    return std::string_view(begin, (std::size_t)(line_end - begin));
  }

  inline __attribute__((always_inline)) std::string_view read_field()
  {
    if (UNLIKELY(done())) { return {}; }

    const char* field_start = ptr;
    if (UNLIKELY(end - ptr < (ptrdiff_t)k_window_bytes)) {
      ptr                   = scalar_scan<until_whitespace>(ptr, end);
      const char* field_end = ptr;
      if (ptr < end) { skip_ws(); }
      cuopt_assert(field_end <= ptr && ptr <= end, "cursor left the field");
      return std::string_view(field_start, field_end - field_start);
    }

    // all input streams provide trailing padding, so this 32B load is valid
    // whenever end - ptr >= 32
    lane_set_t ws_lo, ws_hi;
    whitespace_lanes(ptr, ws_lo, ws_hi);

    if (UNLIKELY(none(ws_lo, ws_hi))) {
      ptr                   = simd_scan<until_whitespace>(ptr + k_window_bytes, end);
      const char* field_end = ptr;
      if (ptr < end) { skip_ws(); }
      cuopt_assert(field_end <= ptr && ptr <= end, "cursor left the field");
      return std::string_view(field_start, field_end - field_start);
    }

    const char* field_end = ptr + first_lane(ws_lo, ws_hi);

    lane_set_t stop_lo, stop_hi, after_lo, after_hi;
    stop_lanes(ptr, stop_lo, stop_hi);
    intersect_at_or_after_first(stop_lo, stop_hi, ws_lo, ws_hi, after_lo, after_hi);

    if (LIKELY(!none(after_lo, after_hi))) {
      ptr = ptr + first_lane(after_lo, after_hi);
    } else {
      ptr = field_end;
      if (ptr < end) { skip_ws(); }
    }

    cuopt_assert(field_end <= ptr && ptr <= end, "cursor left the field");
    return std::string_view(field_start, field_end - field_start);
  }

  // read but do not consume
  inline __attribute__((always_inline)) std::string_view peek_field()
  {
    if (UNLIKELY(done())) { return {}; }
    const char* field_end = simd_scan<until_whitespace>(ptr, end);
    return std::string_view(ptr, field_end - ptr);
  }

  static inline std::string_view peek_field_at(const char* line_start, const char* section_end)
  {
    cursor_t cursor(line_start, (std::size_t)(section_end - line_start));
    cursor.skip_ws();
    return cursor.peek_field();
  }

  // usually in MPS fields go in pair. these can usually be extracted in a single 32B load
  inline __attribute__((always_inline)) std::pair<std::string_view, std::string_view>
  read_two_fields()
  {
    auto slow = [&] {
      auto f1 = read_field();
      auto f2 = read_field();
      return std::pair<std::string_view, std::string_view>{f1, f2};
    };

    if (UNLIKELY(end - ptr < (ptrdiff_t)k_window_bytes)) { return slow(); }

    const char* field1_start = ptr;

    // Same padded-buffer contract as read_field().
    lane_set_t ws_lo, ws_hi;
    whitespace_lanes(ptr, ws_lo, ws_hi);
    if (UNLIKELY(none(ws_lo, ws_hi))) { return slow(); }
    const size_t field1_end_off = first_lane(ws_lo, ws_hi);

    lane_set_t stop_lo, stop_hi, field2_lo, field2_hi;
    stop_lanes(ptr, stop_lo, stop_hi);
    intersect_at_or_after_first(stop_lo, stop_hi, ws_lo, ws_hi, field2_lo, field2_hi);
    if (UNLIKELY(none(field2_lo, field2_hi))) { return slow(); }
    const size_t field2_start_off = first_lane(field2_lo, field2_hi);
    if (UNLIKELY(ptr[field2_start_off] == '\n')) { return slow(); }

    lane_set_t ws2_lo, ws2_hi;
    intersect_at_or_after_first(ws_lo, ws_hi, field2_lo, field2_hi, ws2_lo, ws2_hi);
    if (UNLIKELY(none(ws2_lo, ws2_hi))) { return slow(); }
    const size_t field2_end_off = first_lane(ws2_lo, ws2_hi);
    cuopt_assert(field1_end_off < field2_start_off && field2_start_off < field2_end_off &&
                   field2_end_off < k_window_bytes,
                 "fields out of order within the window");

    lane_set_t after_lo, after_hi;
    intersect_at_or_after_first(stop_lo, stop_hi, ws2_lo, ws2_hi, after_lo, after_hi);
    if (LIKELY(!none(after_lo, after_hi))) {
      ptr = ptr + first_lane(after_lo, after_hi);
    } else {
      ptr = ptr + field2_end_off;
      skip_ws();
    }

    return {std::string_view(field1_start, field1_end_off),
            std::string_view(field1_start + field2_start_off, field2_end_off - field2_start_off)};
  }
};

static inline void expect(cursor_t& cursor, const char* field)
{
  auto id = cursor.read_field();
  if (UNLIKELY(id != field)) {
    cursor.error("expected '%s', got '%.*s'", field, (int)id.size(), id.data());
  }
}

static inline void accept_comment_line(cursor_t& cursor)
{
  for (;;) {
    while (!cursor.done() && cursor.eol()) {
      cursor.consume_eol();
    }
    if (cursor.done() || cursor.ptr[0] != '*') { return; }
    cursor.skip_comment_line();
  }
}

// common leading indentation of MPS data lines
static constexpr std::string_view common_line_indent = "    ";

static inline void expect_eol(cursor_t& cursor)
{
  if (UNLIKELY(!cursor.eol())) {
    auto got = cursor.peek_field();
    cursor.error("expected end of line, got '%.*s'", (int)got.size(), got.data());
  }

  for (;;) {
    while (!cursor.done() && cursor.eol()) {
      cursor.consume_eol();
    }
    if (UNLIKELY(cursor.done())) { return; }

    if (UNLIKELY(cursor.ptr[0] == '*')) {
      cursor.skip_comment_line();
      continue;
    }

    // mr compiler should compile that down to a DWORD compare
    if (cursor.end - cursor.ptr > (ptrdiff_t)common_line_indent.size() &&
        std::memcmp(cursor.ptr, common_line_indent.data(), common_line_indent.size()) == 0) {
      cursor.ptr += common_line_indent.size();
    }
    if (LIKELY(cursor.ptr[0] == ' ') && LIKELY(cursor.ptr + 1 < cursor.end)) { cursor.ptr += 1; }

    if (UNLIKELY(cursor.done())) { return; }
    char c = cursor.ptr[0];
    if (UNLIKELY(!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')))) {
      cursor.skip_ws();
      if (cursor.eol()) { continue; }
    }
    break;
  }
}

static inline std::string_view peek(cursor_t& cursor) { return cursor.peek_field(); }

static inline bool at_column_one(const cursor_t& cursor)
{
  return cursor.ptr == cursor.start || cursor.ptr[-1] == '\n';
}

static inline bool accept(cursor_t& cursor, const char* field)
{
  if (peek(cursor) == field) {
    expect(cursor, field);
    return true;
  }
  return false;
}

static inline void expect_section(cursor_t& cursor, const char* section)
{
  expect(cursor, section);
  expect_eol(cursor);
}

template <typename f_t>
static inline fp64::fp64_status check_fp_range(fp64::fp64_status status, double value)
{
  if constexpr (!std::same_as<f_t, double>) {
    if (status == fp64::fp64_status::ok && std::isfinite(value) &&
        std::abs(value) > (double)std::numeric_limits<f_t>::max()) {
      return fp64::fp64_status::out_of_range;
    }
  }
  return status;
}

template <typename f_t>
static inline f_t expect_number(cursor_t& cursor)
{
  auto num = cursor.read_field();
  if (num.empty()) { cursor.error("expected number, got empty field"); }
  const char* p            = num.data();
  double value             = 0;
  fp64::fp64_status status = fp64::try_parse_fp64_advance(p, p + num.size(), value);
  status                   = check_fp_range<f_t>(status, value);
  if (UNLIKELY(status != fp64::fp64_status::ok)) {
    cursor.ptr = num.data();
    cursor.error("%s '%.*s'", fp64::fp64_status_message(status), (int)num.size(), num.data());
  }
  return value;
}

template <typename f_t>
static inline f_t expect_fp64_advance(cursor_t& cursor)
{
  const char* token        = cursor.ptr;
  double value             = 0;
  fp64::fp64_status status = fp64::try_parse_fp64_advance(cursor.ptr, cursor.end, value);
  status                   = check_fp_range<f_t>(status, value);
  if (UNLIKELY(status != fp64::fp64_status::ok)) {
    const int len = (int)(cursor.ptr - token);
    cursor.ptr    = token;
    cursor.error("%s '%.*s'", fp64::fp64_status_message(status), len, token);
  }
  return value;
}

template <typename f_t>
static inline bool try_number_fast_pm_one(cursor_t& cursor, f_t& value)
{
  const char* p = cursor.ptr;
  if (cursor.end - p >= 3 && p[0] == '-' && p[1] == '1' && p[2] <= ' ') {
    cursor.ptr = p + 2;
    cursor.skip_ws();
    value = -1.0;
    return true;
  }
  if (cursor.end - p >= 2 && p[0] == '1' && p[1] <= ' ') {
    cursor.ptr = p + 1;
    cursor.skip_ws();
    value = 1.0;
    return true;
  }
  auto num      = cursor.read_field();
  const char* q = num.data();
  double parsed;
  if (num.empty() ||
      fp64::try_parse_fp64_advance(q, q + num.size(), parsed) != fp64::fp64_status::ok) {
    cursor.ptr = p;
    return false;
  }
  if (UNLIKELY(check_fp_range<f_t>(fp64::fp64_status::ok, parsed) != fp64::fp64_status::ok)) {
    cursor.ptr = num.data();
    cursor.error("%s '%.*s'",
                 fp64::fp64_status_message(fp64::fp64_status::out_of_range),
                 (int)num.size(),
                 num.data());
  }
  value = parsed;
  return true;
}

template <typename f_t>
static inline f_t expect_number_fast_pm_one(cursor_t& cursor)
{
  f_t value;
  if (UNLIKELY(!try_number_fast_pm_one(cursor, value))) { return expect_number<f_t>(cursor); }
  return value;
}

static inline bool accept_section(cursor_t& cursor, const char* section)
{
  if (accept(cursor, section)) {
    expect_eol(cursor);
    return true;
  }
  return false;
}

static inline bool accept_comment(cursor_t& cursor)
{
  if (UNLIKELY(!cursor.done() && cursor.ptr[0] == '$')) {
    cursor.skip_to_eol();
    return true;
  }
  return false;
}

}  // namespace HWY_NAMESPACE
}  // namespace cuopt::mathematical_optimization::io::detail
HWY_AFTER_NAMESPACE();

#endif
