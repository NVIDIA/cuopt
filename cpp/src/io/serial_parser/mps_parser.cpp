/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <mps_parser_internal.hpp>

#include <file_to_string.hpp>
#include <utilities/error.hpp>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {
using cuopt::mathematical_optimization::io::coo_canonicalization_scratch_t;
using cuopt::mathematical_optimization::io::coo_entries_t;
using cuopt::mathematical_optimization::io::error_type_t;
using cuopt::mathematical_optimization::io::mps_parser_expects;
using cuopt::mathematical_optimization::io::mps_parser_expects_fatal;

std::vector<char> string_to_buffer(std::string_view input)
{
  std::vector<char> buf(input.begin(), input.end());
  buf.push_back('\0');
  return buf;
}
}  // end namespace

namespace {

/**
 * @brief Reusable scratch for converting (row,col,value) triples to CSR via CSC (double transpose).
 *
 * Avoids `std::vector<std::vector<...>>` per column/row, which is allocation-heavy for large Q
 * blocks (e.g. many QCMATRIX sections in portfolio models).
 */
template <typename i_t, typename f_t>
struct triples_to_csr_scratch_t {
  std::vector<i_t> col_nnz{};
  std::vector<i_t> col_off{};
  std::vector<i_t> col_wr{};
  std::vector<i_t> csc_rows{};
  std::vector<f_t> csc_vals{};
  std::vector<i_t> row_nnz{};
  std::vector<i_t> row_off{};
  std::vector<i_t> row_wr{};
};

/**
 * @brief Build CSR from coordinate triples via CSC (double transpose): column buckets, then CSR
 * with column indices ascending within each row.
 *
 * @param symmetrize_upper_triangular If true (QUADOBJ), each off-diagonal (r,c) also adds (c,r).
 */
template <typename i_t, typename f_t>
void triples_to_csr_flat(const coo_entries_t<i_t, f_t>& entries,
                         i_t num_rows,
                         i_t num_cols,
                         bool symmetrize_upper_triangular,
                         f_t value_scale,
                         triples_to_csr_scratch_t<i_t, f_t>& scratch,
                         std::vector<f_t>& out_values,
                         std::vector<i_t>& out_indices,
                         std::vector<i_t>& out_offsets)
{
  if (entries.empty()) {
    out_values.clear();
    out_indices.clear();
    out_offsets.assign(num_rows + 1, 0);
    return;
  }

  const i_t n_entries = static_cast<i_t>(entries.size());

  scratch.col_nnz.assign(num_cols, 0);
  for (i_t i = 0; i < n_entries; ++i) {
    const i_t r = entries.rows[i];
    const i_t c = entries.cols[i];
    scratch.col_nnz[c]++;
    if (symmetrize_upper_triangular && r != c) { scratch.col_nnz[r]++; }
  }

  scratch.col_off.resize(num_cols + 1);
  scratch.col_off[0] = 0;
  for (i_t c = 0; c < num_cols; ++c) {
    scratch.col_off[c + 1] = scratch.col_off[c] + scratch.col_nnz[c];
  }
  const i_t csc_nnz = scratch.col_off[num_cols];
  scratch.csc_rows.resize(csc_nnz);
  scratch.csc_vals.resize(csc_nnz);
  scratch.col_wr.resize(num_cols);
  std::copy(scratch.col_off.begin(), scratch.col_off.begin() + num_cols, scratch.col_wr.begin());

  for (i_t i = 0; i < n_entries; ++i) {
    const i_t r = entries.rows[i];
    const i_t c = entries.cols[i];
    const f_t v = entries.vals[i];
    {
      const i_t p         = scratch.col_wr[c]++;
      scratch.csc_rows[p] = r;
      scratch.csc_vals[p] = v;
    }
    if (symmetrize_upper_triangular && r != c) {
      const i_t p         = scratch.col_wr[r]++;
      scratch.csc_rows[p] = c;
      scratch.csc_vals[p] = v;
    }
  }

  scratch.row_nnz.assign(num_rows, 0);
  for (i_t cc = 0; cc < num_cols; ++cc) {
    const i_t lo = scratch.col_off[cc];
    const i_t hi = scratch.col_off[cc + 1];
    for (i_t t = lo; t < hi; ++t) {
      const i_t row = scratch.csc_rows[t];
      scratch.row_nnz[row]++;
    }
  }

  scratch.row_off.resize(num_rows + 1);
  scratch.row_off[0] = 0;
  for (i_t r = 0; r < num_rows; ++r) {
    scratch.row_off[r + 1] = scratch.row_off[r] + scratch.row_nnz[r];
  }
  const i_t csr_nnz = scratch.row_off[num_rows];

  out_values.resize(csr_nnz);
  out_indices.resize(csr_nnz);
  scratch.row_wr.resize(num_rows);
  std::copy(scratch.row_off.begin(), scratch.row_off.begin() + num_rows, scratch.row_wr.begin());

  for (i_t cc = 0; cc < num_cols; ++cc) {
    const i_t lo = scratch.col_off[cc];
    const i_t hi = scratch.col_off[cc + 1];
    for (i_t t = lo; t < hi; ++t) {
      const i_t row  = scratch.csc_rows[t];
      const f_t val  = scratch.csc_vals[t];
      const i_t w    = scratch.row_wr[row]++;
      out_indices[w] = cc;
      out_values[w]  = val * value_scale;
    }
  }

  out_offsets = std::move(scratch.row_off);
}

/**
 * @brief One stable counting pass over all entries with keys in [0, key_range).
 * The first pass uses the implicit input order; subsequent passes use the permutation in `order`.
 *
 * @param scratch Second buffer, same size as `order`; the pass writes into it, then swaps.
 * @param count Per-key counters, resized internally.
 */
template <bool first_pass, typename i_t>
void counting_sort_pass(const std::vector<i_t>& key,
                        size_t key_range,
                        std::vector<i_t>& order,
                        std::vector<i_t>& scratch,
                        std::vector<i_t>& count)
{
  const size_t nnz = key.size();
  count.assign(key_range + 1, 0);
  // The histogram is independent of the permutation. Only the scatter must be stable.
  for (auto k : key) {
    count[k + 1]++;
  }
  for (size_t v = 0; v < key_range; ++v) {
    count[v + 1] += count[v];
  }
  for (size_t t = 0; t < nnz; ++t) {
    const i_t entry              = first_pass ? static_cast<i_t>(t) : order[t];
    scratch[count[key[entry]]++] = entry;
  }
  order.swap(scratch);
}

// Smallest b such that 2^b >= v, clamped to at least 1.
inline size_t log2_ceil(size_t v)
{
  if (v <= 1) { return 1; }
  size_t bits = 0;
  for (size_t x = v - 1; x != 0; x >>= 1) {
    ++bits;
  }
  return bits;
}

/**
 * @brief Writes each entry's canonical upper-triangle coordinate into `row_rank` and `col_rank`:
 * min(r, c) and max(r, c), each stored as an integer rank rather than a variable index.
 *
 * @param sorted_values The inverse map, rank -> variable index.
 * @return The number of ranks -- the whole index span (direct branch, so it can cover indices
 * that never occur) or just the distinct indices present (ranking branch).
 */
template <typename i_t>
size_t compress_canonical_pairs(const std::vector<i_t>& rows,
                                const std::vector<i_t>& cols,
                                std::vector<i_t>& row_rank,
                                std::vector<i_t>& col_rank,
                                std::vector<i_t>& sorted_values)
{
  const size_t nnz = rows.size();
  row_rank.resize(nnz);
  col_rank.resize(nnz);

  i_t min_index = rows[0];
  i_t max_index = rows[0];
  for (size_t k = 0; k < nnz; ++k) {
    min_index = std::min({min_index, rows[k], cols[k]});
    max_index = std::max({max_index, rows[k], cols[k]});
  }
  const size_t range = static_cast<size_t>(max_index - min_index) + 1;

  // Both branches produce the same ranks; pick the cheaper. Direct costs ~2*nnz + 2*range (the
  // rank table is zero-filled by `resize`, then overwritten), ranking ~2*nnz*log2(2*nnz). Choosing
  // direct also bounds its range-sized buffers, since it implies range = O(nnz log nnz).
  const size_t direct_cost  = 2 * nnz + 2 * range;
  const size_t ranking_cost = 2 * nnz * log2_ceil(2 * nnz);
  if (direct_cost <= ranking_cost) {
    // Direct: shift by the minimum, no ranking step.
    for (size_t k = 0; k < nnz; ++k) {
      row_rank[k] = std::min(rows[k], cols[k]) - min_index;
      col_rank[k] = std::max(rows[k], cols[k]) - min_index;
    }
    sorted_values.resize(range);
    for (size_t t = 0; t < range; ++t) {
      sorted_values[t] = min_index + static_cast<i_t>(t);
    }
    return range;
  }

  // Ranking: sort + unique the indices that occur, then map each to its rank by binary search.
  sorted_values.clear();
  sorted_values.reserve(2 * nnz);
  sorted_values.insert(sorted_values.end(), rows.begin(), rows.end());
  sorted_values.insert(sorted_values.end(), cols.begin(), cols.end());
  std::sort(sorted_values.begin(), sorted_values.end());
  sorted_values.erase(std::unique(sorted_values.begin(), sorted_values.end()), sorted_values.end());
  const auto rank_of = [&](i_t value) {
    return static_cast<i_t>(std::lower_bound(sorted_values.begin(), sorted_values.end(), value) -
                            sorted_values.begin());
  };
  for (size_t k = 0; k < nnz; ++k) {
    row_rank[k] = rank_of(std::min(rows[k], cols[k]));
    col_rank[k] = rank_of(std::max(rows[k], cols[k]));
  }
  return sorted_values.size();
}

/**
 * @brief Orders the entries by canonical (row, col), leaving the result in `s.order` and the
 * per-entry ranks in `s.row_rank` / `s.col_rank`.
 *
 * Least-significant key first: the stable row pass preserves the column pass.
 *
 * @return The number of ranks, from `compress_canonical_pairs`.
 */
template <typename i_t, typename f_t>
size_t order_by_canonical_pair(const std::vector<i_t>& rows,
                               const std::vector<i_t>& cols,
                               coo_canonicalization_scratch_t<i_t, f_t>& s)
{
  const size_t nnz = rows.size();
  const size_t num_ranks =
    compress_canonical_pairs(rows, cols, s.row_rank, s.col_rank, s.sorted_values);
  s.order.resize(nnz);
  s.pass_scratch.resize(nnz);
  counting_sort_pass<true>(s.col_rank, num_ranks, s.order, s.pass_scratch, s.count);
  counting_sort_pass<false>(s.row_rank, num_ranks, s.order, s.pass_scratch, s.count);
  return num_ranks;
}

// Keep the prefix strictly ordered with at most one adjacent swap per entry.
// Only distinct upper-triangle keys cross, so fallback still sums duplicates in input order.
template <typename i_t, typename f_t>
bool try_order_upper_triangle(f_t eps,
                              std::vector<i_t>& rows,
                              std::vector<i_t>& cols,
                              std::vector<f_t>& vals)
{
  for (size_t k = 0; k < vals.size(); ++k) {
    if (rows[k] > cols[k] || !(std::abs(vals[k]) > eps)) { return false; }
    if (k == 0) { continue; }
    const auto previous = std::tie(rows[k - 1], cols[k - 1]);
    const auto current  = std::tie(rows[k], cols[k]);
    if (previous < current) { continue; }
    if (previous == current || (k > 1 && std::tie(rows[k - 2], cols[k - 2]) >= current)) {
      return false;
    }
    std::swap(rows[k - 1], rows[k]);
    // Diagonal input can share one vector for both indices.
    if (&rows != &cols) { std::swap(cols[k - 1], cols[k]); }
    std::swap(vals[k - 1], vals[k]);
  }
  return true;
}

}  // namespace

namespace cuopt::mathematical_optimization::io {

template <typename i_t>
std::string_view get_next_string(std::string_view line, i_t& pos, i_t& end)
{
  pos = line.find_first_not_of(" \t\r", end);
  if (pos == std::string_view::npos) return "";
  end = line.find_first_of(" \t\n\r", pos);
  if (end == std::string_view::npos) return line.substr(pos);
  return line.substr(pos, end - pos);
}

std::string_view trim(std::string_view str)
{
  auto start = str.find_first_not_of(" \r\t");
  if (start == std::string::npos) { return ""; }
  auto end = str.find_last_not_of(" \r\t");
  return str.substr(start, end - start + 1);
}

constexpr size_t max_numeric_token_length = 63;

template <typename f_t>
static f_t parse_mps_number(std::string_view num)
{
  std::string s(trim(num));
  if (s.size() > max_numeric_token_length) { throw std::invalid_argument(s); }
  std::replace_if(s.begin(), s.end(), [](char c) { return c == 'd' || c == 'D'; }, 'e');
  char* parse_end    = nullptr;
  errno              = 0;
  const double value = std::strtod(s.c_str(), &parse_end);
  if (s.empty() || parse_end != s.c_str() + s.size()) { throw std::invalid_argument(s); }
  // ERANGE may flag underflow or subnormal results; only overflow (±inf) throws
  if (errno == ERANGE && std::isinf(value)) { throw std::out_of_range(s); }
  if (std::isnan(value)) { throw std::invalid_argument(s); }
  if (std::isfinite(value) && std::abs(value) > std::numeric_limits<f_t>::max()) {
    throw std::out_of_range(s);
  }
  return value;
}

template <typename i_t, typename f_t>
static void parse_multiobj_fields(
  std::string_view line, i_t& end, int& priority, f_t& weight, f_t& reltol, f_t& abstol)
{
  i_t pos;
  double fields[4];
  for (size_t k = 0; k < std::size(fields); ++k) {
    const std::string_view num = get_next_string(line, pos, end);
    mps_parser_no_except(
      fields[k] = k == 0 ? parse_mps_number<double>(num) : parse_mps_number<f_t>(num);
      ,
      error_type_t::ValidationError,
      "Bad multi-objective value in ROWS! line=%s, num=%s",
      std::string(line).c_str(),
      std::string(num).c_str());
  }
  mps_parser_expects(
    fields[0] == std::trunc(fields[0]) && std::abs(fields[0]) <= std::numeric_limits<int>::max(),
    error_type_t::ValidationError,
    "Multi-objective priority must be an integer! line=%s",
    std::string(line).c_str());
  priority = (int)fields[0];
  weight   = fields[1];
  reltol   = fields[2];
  abstol   = fields[3];
}

template <typename i_t>
static bool has_bound_value(std::string_view line, i_t start)
{
  return start >= 0 && (size_t)start < line.size() && !trim(line.substr(start)).empty();
}

constexpr int fixed_rows_record_end         = 12;
constexpr int fixed_single_value_record_end = 36;
constexpr int fixed_two_pair_record_end     = 61;

// ordering of the sections of a MPS file.
// rank equal == can appear in any other with other rank-equal sections
static const std::unordered_map<std::string_view, int> section_ranks = {
  {"NAME", -300},
  {"OBJSENSE", -200},
  {"OBJNAME", -100},
  {"ROWS", 0},
  {"LAZYCONS", 50},
  {"COLUMNS", 100},
  {"RHS", 200},
  {"RANGES", 300},
  {"BOUNDS", 400},
  {"QUADOBJ", 500},
  {"QMATRIX", 500},
  {"QCMATRIX", 500},
  {"ENDATA", 600},
};

template <typename i_t>
static void expect_record_end(std::string_view line, i_t end, bool allow_comment = true)
{
  // get_next_string stores npos (-1) when the last field reaches end of line
  if (end < 0) { return; }
  const size_t rest = line.find_first_not_of(" \t\r", (size_t)end);
  if (rest == std::string_view::npos || (allow_comment && line[rest] == '$')) { return; }
  mps_parser_expects(false,
                     error_type_t::ValidationError,
                     "Unexpected trailing field! line=%s, field=%s",
                     std::string(line).c_str(),
                     std::string(line.substr(rest)).c_str());
}

template <typename i_t, typename f_t>
void check_symmetric_offdiagonal_pairs(const std::vector<i_t>& rows,
                                       const std::vector<i_t>& cols,
                                       const std::vector<f_t>& vals,
                                       coo_canonicalization_scratch_t<i_t, f_t>& s)
{
  const size_t nnz = vals.size();
  mps_parser_expects(rows.size() == nnz && cols.size() == nnz,
                     error_type_t::ValidationError,
                     "COO rows/cols/vals length mismatch");
  if (nnz == 0) { return; }

  // Grouping by canonical pair puts the two orientations of an off-diagonal pair adjacent, so one
  // walk over the runs proves the entry set equals its transpose (i.e. Q is symmetric). A valid
  // run is a single diagonal entry, or exactly (i,j) and (j,i); anything else is a duplicate or a
  // missing transpose partner.
  order_by_canonical_pair(rows, cols, s);
  const std::vector<i_t>& order    = s.order;
  const std::vector<i_t>& row_rank = s.row_rank;
  const std::vector<i_t>& col_rank = s.col_rank;

  const f_t eps = std::numeric_limits<f_t>::epsilon();
  for (size_t k = 0; k < nnz;) {
    const size_t a = order[k];
    const i_t row  = row_rank[a];
    const i_t col  = col_rank[a];
    size_t e       = k + 1;
    while (e < nnz && row_rank[order[e]] == row && col_rank[order[e]] == col) {
      ++e;
    }

    if (row == col) {
      // A diagonal entry is its own transpose; any repeat of it is a duplicate.
      mps_parser_expects(e - k == 1,
                         error_type_t::ValidationError,
                         "QCMATRIX duplicate entry (%d,%d)",
                         rows[a],
                         cols[a]);
    } else {
      mps_parser_expects(e - k >= 2,
                         error_type_t::ValidationError,
                         "QCMATRIX off-diagonal (%d,%d) requires a matching (%d,%d) entry",
                         rows[a],
                         cols[a],
                         cols[a],
                         rows[a]);
      const size_t b = order[k + 1];
      // A well-formed run holds one entry per orientation, so the two rows must differ.
      mps_parser_expects(e - k == 2 && rows[a] != rows[b],
                         error_type_t::ValidationError,
                         "QCMATRIX duplicate entry (%d,%d)",
                         rows[b],
                         cols[b]);
      mps_parser_expects(
        std::abs(vals[a] - vals[b]) <= eps,
        error_type_t::ValidationError,
        "QCMATRIX symmetric off-diagonals (%d,%d) and (%d,%d) must match; got %.17g and %.17g",
        rows[a],
        cols[a],
        cols[a],
        rows[a],
        vals[a],
        vals[b]);
    }
    k = e;
  }
}

template <typename i_t, typename f_t>
void canonicalize_coo_matrix(std::vector<i_t>& rows,
                             std::vector<i_t>& cols,
                             std::vector<f_t>& vals,
                             coo_canonicalization_scratch_t<i_t, f_t>& s)
{
  const size_t nnz = vals.size();
  mps_parser_expects(rows.size() == nnz && cols.size() == nnz,
                     error_type_t::ValidationError,
                     "COO rows/cols/vals length mismatch");
  if (nnz == 0) {
    rows.clear();
    cols.clear();
    vals.clear();
    return;
  }

  const f_t eps = std::numeric_limits<f_t>::epsilon();
  if (try_order_upper_triangle(eps, rows, cols, vals)) { return; }

  // Both orientations of an off-diagonal pair share a canonical key, as do exact duplicates, so
  // ordering by it makes every group that must merge contiguous.
  order_by_canonical_pair(rows, cols, s);
  const std::vector<i_t>& order         = s.order;
  const std::vector<i_t>& row_rank      = s.row_rank;
  const std::vector<i_t>& col_rank      = s.col_rank;
  const std::vector<i_t>& sorted_values = s.sorted_values;

  // Entries sharing a canonical key are now adjacent, so one walk sums each run (x^T Q x
  // semantics), maps ranks back to variable indices, and drops coefficients that cancel to ~0.
  s.out_rows.clear();
  s.out_cols.clear();
  s.out_vals.clear();
  s.out_rows.reserve(nnz);
  s.out_cols.reserve(nnz);
  s.out_vals.reserve(nnz);
  for (size_t k = 0; k < nnz;) {
    const i_t row = row_rank[order[k]];
    const i_t col = col_rank[order[k]];
    f_t sum       = vals[order[k]];
    size_t e      = k + 1;
    for (; e < nnz && row_rank[order[e]] == row && col_rank[order[e]] == col; ++e) {
      sum += vals[order[e]];
    }
    if (std::abs(sum) > eps) {
      s.out_rows.push_back(sorted_values[row]);
      s.out_cols.push_back(sorted_values[col]);
      s.out_vals.push_back(sum);
    }
    k = e;
  }

  rows.swap(s.out_rows);
  cols.swap(s.out_cols);
  vals.swap(s.out_vals);
}

BoundType convert(std::string_view str)
{
  if (str == "LO") {
    return LowerBound;
  } else if (str == "UP") {
    return UpperBound;
  } else if (str == "FX") {
    return Fixed;
  } else if (str == "FR") {
    return Free;
  } else if (str == "MI") {
    return LowerBoundNegInf;
  } else if (str == "PL") {
    return UpperBoundInf;
  } else if (str == "BV") {
    return BinaryVariable;
  } else if (str == "LI") {
    return LowerBoundIntegerVariable;
  } else if (str == "UI") {
    return UpperBoundIntegerVariable;
  } else if (str == "SC") {
    return SemiContinuousVariable;
  } else {
    mps_parser_expects(false,
                       error_type_t::ValidationError,
                       "Invalid variable bound type found in BOUNDS section! Bound type=%s",
                       std::string(str).c_str());
    return SemiContinuousVariable;
  }
}

ObjSenseType convert_to_obj_sense(const std::string& str)
{
  if (str == "MIN" || str == "MINIMIZE") {
    return Minimize;
  } else if (str == "MAX" || str == "MAXIMIZE") {
    return Maximize;
  } else {
    mps_parser_expects(false,
                       error_type_t::ValidationError,
                       "Invalid variable bound type found in OBJSENSE section! Objsense type=%s",
                       str.c_str());
    return Minimize;
  }
}

RowType convert_to_row_type(char c)
{
  switch (c) {
    case 'N': return Objective;
    case 'L': return LesserThanOrEqual;
    case 'G': return GreaterThanOrEqual;
    case 'E': return Equality;
    default:
      mps_parser_expects(
        false,
        error_type_t::ValidationError,
        "Invalid row type '%c' (0x%02x) found in ROWS section; expected N, L, G, or E",
        (c >= 0x20 && c < 0x7f) ? c : '?',
        static_cast<unsigned char>(c));
      return Objective;  // unreachable; mps_parser_expects throws
  }
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::fill_problem(mps_data_model_t<i_t, f_t>& problem)
{
  // Row indices that have QCMATRIX blocks (quadratic rows follow linear rows in ROWS under
  // our MPS section rules; names are not required to be QC0..QCN)
  std::unordered_set<i_t> quadratic_row_ids{};
  for (const auto& block : qcmatrix_blocks_) {
    quadratic_row_ids.insert(block.constraint_row_id);
  }
  const auto is_quadratic_row = [&quadratic_row_ids](i_t row) {
    return quadratic_row_ids.count(row);
  };

  {
    std::vector<i_t> h_offsets{}, h_indices{};
    std::vector<f_t> h_values{};

    h_offsets.push_back(0);
    i_t num_linear_rows = 0;
    for (i_t i = 0; i < (i_t)A_indices.size(); ++i) {
      // Quadratic constraint rows are omitted from the linear CSR; linear pieces live in each
      // quadratic_constraint_t bundle.
      if (is_quadratic_row(i)) { continue; }
      ++num_linear_rows;
      for (const auto& idx_itr : A_indices[i]) {
        h_indices.push_back(idx_itr);
      }
      for (const auto& val_itr : A_values[i]) {
        h_values.push_back(val_itr);
      }
      h_offsets.push_back(static_cast<i_t>(h_indices.size()));
    }

    problem.set_csr_constraint_matrix(h_values, h_indices, h_offsets);

    mps_parser_expects(static_cast<size_t>(num_linear_rows) + 1 == h_offsets.size(),
                       error_type_t::ValidationError,
                       "The row indexing vector for the constraint matrix was not constructed "
                       "successfully. Should be size %zu, but was size %zu",
                       static_cast<size_t>(num_linear_rows) + 1,
                       h_offsets.size());
    mps_parser_expects(
      h_indices.size() == h_values.size(),
      error_type_t::ValidationError,
      "The nonzero value vector or the column indexing vector for the constraint "
      "matrix was not constructed "
      "successfully. Should be the same size but nonzeroes were of size %zu and column "
      "indexing vector of size %zu ",
      h_indices.size(),
      h_values.size());
    mps_parser_expects(
      h_offsets[h_offsets.size() - 1] == (i_t)h_values.size(),
      error_type_t::ValidationError,
      "The last row offset for the constraint matrix is not equal to the size of the "
      "nonzero vector. Nonzero has size %zu but the last offset is %d.",
      h_values.size(),
      h_offsets[h_offsets.size() - 1]);
  }

  // Set b & c (RHS entries for quadratic rows are stored only on quadratic_constraint_t)
  std::vector<f_t> b_compacted{};
  b_compacted.reserve(b_values.size());
  for (i_t i = 0; i < (i_t)b_values.size(); ++i) {
    if (!is_quadratic_row(i)) { b_compacted.push_back(b_values[i]); }
  }
  problem.set_constraint_bounds(b_compacted);
  problem.set_objective_coefficients(c_values);

  // Set offset and scaling factor of objective function
  problem.set_objective_scaling_factor(objective_scaling_factor_value);
  problem.set_objective_offset(objective_offset_value);

  // Set lower and upper bounds
  problem.set_variable_lower_bounds(variable_lower_bounds);
  problem.set_variable_upper_bounds(variable_upper_bounds);

  mps_parser_expects(
    (problem.get_variable_lower_bounds().size() == problem.get_variable_upper_bounds().size()) &&
      (problem.get_variable_upper_bounds().size() == problem.get_objective_coefficients().size()),
    error_type_t::ValidationError,
    "Sizes for vectors related to the variables are not the same. The objective "
    "vector has size %zu, the variable lower bounds vector has size %zu and the "
    "variable upper bounds vector has size %zu.",
    problem.get_objective_coefficients().size(),
    problem.get_variable_lower_bounds().size(),
    problem.get_variable_upper_bounds().size());

  // Determine the constraint bounds based on row types (quadratic rows use bundles only, not
  // counted here)
  {
    std::vector<f_t> h_constraint_lower_bounds{};
    std::vector<f_t> h_constraint_upper_bounds{};
    assert(row_types.size() == b_values.size());
    for (i_t i = 0; i < (i_t)row_types.size(); ++i) {
      if (is_quadratic_row(i)) { continue; }
      if (row_types[i] == Equality) {
        h_constraint_lower_bounds.push_back(b_values[i]);
        h_constraint_upper_bounds.push_back(b_values[i]);
        const size_t r = h_constraint_lower_bounds.size() - 1;
        if (ranges_values.size() > 0 &&
            ranges_values[i] != unset_range_value)  // Add range value if specified
        {
          mps_parser_expects(!std::isnan(h_constraint_lower_bounds[r]),
                             error_type_t::ValidationError,
                             "Constraints lower bound %d shouldn't be nan",
                             i);
          mps_parser_expects(!std::isnan(h_constraint_upper_bounds[r]),
                             error_type_t::ValidationError,
                             "Constraints upper bound %d shouldn't be nan",
                             i);
          mps_parser_expects(!std::isnan(ranges_values[i]),
                             error_type_t::ValidationError,
                             "Equality range value %d shouldn't be nan",
                             i);
          if (ranges_values[i] < f_t(0))
            h_constraint_lower_bounds[r] = h_constraint_lower_bounds[r] + ranges_values[i];
          else  // Positive
            h_constraint_upper_bounds[r] = h_constraint_upper_bounds[r] + ranges_values[i];
        }
      } else if (row_types[i] == GreaterThanOrEqual) {
        h_constraint_lower_bounds.push_back(b_values[i]);
        h_constraint_upper_bounds.push_back(std::numeric_limits<f_t>::infinity());
        const size_t r = h_constraint_lower_bounds.size() - 1;
        if (ranges_values.size() > 0 &&
            ranges_values[i] != unset_range_value)  // Add range value if specified
        {
          mps_parser_expects(!std::isnan(h_constraint_lower_bounds[r]),
                             error_type_t::ValidationError,
                             "Constraints lower bound %d shouldn't be nan",
                             i);
          mps_parser_expects(!std::isnan(ranges_values[i]),
                             error_type_t::ValidationError,
                             "Greater range value %d shouldn't be nan",
                             i);
          h_constraint_upper_bounds[r] = h_constraint_lower_bounds[r] + std::abs(ranges_values[i]);
        }
      } else if (row_types[i] == LesserThanOrEqual) {
        h_constraint_lower_bounds.push_back(-std::numeric_limits<f_t>::infinity());
        h_constraint_upper_bounds.push_back(b_values[i]);
        const size_t r = h_constraint_lower_bounds.size() - 1;
        if (ranges_values.size() > 0 &&
            ranges_values[i] != unset_range_value)  // Add range value if specified
        {
          mps_parser_expects(!std::isnan(h_constraint_upper_bounds[r]),
                             error_type_t::ValidationError,
                             "Constraints upper bound %d shouldn't be nan",
                             i);
          mps_parser_expects(!std::isnan(ranges_values[i]),
                             error_type_t::ValidationError,
                             "Lesser range value %d shouldn't be nan",
                             i);
          h_constraint_lower_bounds[r] = h_constraint_upper_bounds[r] - std::abs(ranges_values[i]);
        }
      } else {
        mps_parser_expects(false,
                           error_type_t::ValidationError,
                           "Unsupported row type was passed to the Optimization Problem");
      }
      const size_t r = h_constraint_lower_bounds.size() - 1;
      mps_parser_expects(
        !std::isnan(h_constraint_lower_bounds[r]), error_type_t::ValidationError, "Cannot be nan");
      mps_parser_expects(
        !std::isnan(h_constraint_upper_bounds[r]), error_type_t::ValidationError, "Cannot be nan");
    }

    problem.set_constraint_lower_bounds(h_constraint_lower_bounds);
    problem.set_constraint_upper_bounds(h_constraint_upper_bounds);

    mps_parser_expects(
      (problem.get_constraint_lower_bounds().size() ==
       problem.get_constraint_upper_bounds().size()) &&
        (problem.get_constraint_upper_bounds().size() == problem.get_constraint_bounds().size()),
      error_type_t::ValidationError,
      "Sizes for vectors related to the constraints are not the same. The right hand side "
      "vector has size %zu, the constraint lower bounds vector has size %zu and the "
      "constraint upper bounds vector has size %zu.",
      problem.get_constraint_bounds().size(),
      problem.get_constraint_lower_bounds().size(),
      problem.get_constraint_upper_bounds().size());
  }

  const i_t num_vars_for_quad = static_cast<i_t>(var_names.size());

  problem.set_problem_name(problem_name);
  problem.set_objective_name(objective_name);
  problem.set_variable_names(std::move(var_names));
  problem.set_variable_types(std::move(var_types));
  problem.set_maximize(maximize);

  // Build CSR from (row,col,value) triples via double transpose (CSC then CSR). Uses flat buffers
  // plus reusable scratch to avoid per-column/per-row `std::vector` allocations.
  //
  // value_scale: QUADOBJ/QMATRIX use 0.5 (MPS ½ xᵀQx vs internal xᵀQx); QCMATRIX uses 1.0.
  triples_to_csr_scratch_t<i_t, f_t> triple_csr_scratch{};
  std::vector<f_t> quad_csr_values{};
  std::vector<i_t> quad_csr_indices{};
  std::vector<i_t> quad_csr_offsets{};

  // Process QUADOBJ data if present (upper triangular format)
  if (!quadobj_entries.empty()) {
    constexpr f_t k_mps_quad_half_scale = f_t(0.5);  // MPS ½ xᵀQx vs internal xᵀQx
    triples_to_csr_flat(quadobj_entries,
                        num_vars_for_quad,
                        num_vars_for_quad,
                        true,
                        k_mps_quad_half_scale,
                        triple_csr_scratch,
                        quad_csr_values,
                        quad_csr_indices,
                        quad_csr_offsets);
    problem.set_quadratic_objective_matrix(quad_csr_values, quad_csr_indices, quad_csr_offsets);
  } else if (!qmatrix_entries.empty()) {
    constexpr f_t k_mps_quad_half_scale = f_t(0.5);
    triples_to_csr_flat(qmatrix_entries,
                        num_vars_for_quad,
                        num_vars_for_quad,
                        false,
                        k_mps_quad_half_scale,
                        triple_csr_scratch,
                        quad_csr_values,
                        quad_csr_indices,
                        quad_csr_offsets);
    problem.set_quadratic_objective_matrix(quad_csr_values, quad_csr_indices, quad_csr_offsets);
  }

  // QCMATRIX: one symmetric Q per constraint row (no extra ½ factor vs file coeffs).
  for (const auto& block : qcmatrix_blocks_) {
    const i_t row_id = block.constraint_row_id;
    mps_parser_expects(row_id >= 0 && row_id < static_cast<i_t>(row_types.size()),
                       error_type_t::ValidationError,
                       "QCMATRIX row index %d is out of range for constraints",
                       static_cast<int>(row_id));
    problem.append_quadratic_constraint(row_id,
                                        row_names[row_id],
                                        static_cast<char>(row_types[row_id]),
                                        A_values[row_id],
                                        A_indices[row_id],
                                        b_values[row_id],
                                        block.entries.vals,
                                        block.entries.rows,
                                        block.entries.cols);
  }

  if (!quadratic_row_ids.empty()) {
    std::vector<std::string> linear_row_names{};
    std::vector<char> row_types_linear{};
    linear_row_names.reserve(row_names.size());
    row_types_linear.reserve(row_names.size());
    for (size_t i = 0; i < row_names.size(); ++i) {
      if (!is_quadratic_row(static_cast<i_t>(i))) {
        linear_row_names.push_back(row_names[i]);
        row_types_linear.push_back(static_cast<char>(row_types[i]));
      }
    }
    problem.set_row_names(std::move(linear_row_names));
    problem.set_row_types(row_types_linear);
  } else {
    std::vector<char> row_types_host(row_types.size());
    for (size_t i = 0; i < row_types.size(); ++i) {
      row_types_host[i] = static_cast<char>(row_types[i]);
    }
    problem.set_row_names(std::move(row_names));
    problem.set_row_types(row_types_host);
  }
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_string(char* buf)
{
  // raft::common::nvtx::range fun_scope("parse string");

  // Faster than C++ std::get_line
  char* saveptr    = nullptr;
  char* c_line     = strtok_r(buf, "\n", &saveptr);
  bool skip_line   = false;
  bool endata_seen = false;
  int last_rank    = std::numeric_limits<int>::min();
  std::string_view last_ranked_keyword;

  mps_parser_expects(c_line != nullptr,
                     error_type_t::ValidationError,
                     "Error parsing MPS file! No line return found (\"\\n\")");

  do {
    std::string_view line(c_line);
    // ignore empty lines and comments
    if (line.find_first_not_of(" \t\r") == std::string_view::npos || line[0] == '*' ||
        line[0] == '\n') {
      continue;
    }
    mps_parser_expects(!endata_seen,
                       error_type_t::ValidationError,
                       "Data found after ENDATA! Line=%s",
                       std::string(line).c_str());
    // these lines mark the start of a particular "section"
    if (!isspace(line[0])) {
      skip_line                      = false;
      const size_t keyword_end       = line.find_first_of(" \t\r");
      const std::string_view keyword = line.substr(0, keyword_end);
      if (const auto rank = section_ranks.find(keyword); rank != section_ranks.end()) {
        mps_parser_expects(rank->second >= last_rank,
                           error_type_t::ValidationError,
                           "%s section must precede %s! Line=%s",
                           std::string(keyword).c_str(),
                           std::string(last_ranked_keyword).c_str(),
                           std::string(line).c_str());
        last_rank           = rank->second;
        last_ranked_keyword = keyword;
      }
      const bool header_carries_data = keyword == "NAME" || keyword == "OBJSENSE" ||
                                       keyword == "OBJNAME" || keyword == "QCMATRIX" ||
                                       keyword == "LAZYCONS";
      mps_parser_expects(header_carries_data ||
                           line.find_first_not_of(" \t\r", keyword_end) == std::string_view::npos,
                         error_type_t::ValidationError,
                         "Unexpected data after section header! Line=%s",
                         std::string(line).c_str());
      // Leaving QCMATRIX: any non-QCMATRIX section header ends the current block
      if (inside_qcmatrix_ && keyword != "QCMATRIX") {
        flush_qcmatrix_block();
        inside_qcmatrix_ = false;
      }
      if (keyword == "NAME") {
        mps_parser_expects(encountered_sections.insert("NAME").second,
                           error_type_t::ValidationError,
                           "Duplicate NAME section");
        auto name_start = line.find_first_not_of(" \t", 4);
        if (name_start != std::string::npos) {
          // max of 8 chars allowed
          if (fixed_mps_format) {
            problem_name = std::string(trim(line.substr(name_start, 8)));
          } else {
            problem_name = std::string(trim(line.substr(name_start)));
          }
        }
      } else if (keyword == "ROWS") {
        mps_parser_expects(encountered_sections.insert("ROWS").second,
                           error_type_t::ValidationError,
                           "Duplicate ROWS section");
        inside_rows_     = true;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_objsense_ = false;
        inside_ranges_   = false;
        inside_objname_  = false;
      } else if (keyword == "COLUMNS") {
        mps_parser_expects(encountered_sections.count("ROWS"),
                           error_type_t::ValidationError,
                           "unexpected COLUMNS section");
        mps_parser_expects(encountered_sections.insert("COLUMNS").second,
                           error_type_t::ValidationError,
                           "Duplicate COLUMNS section");
        inside_rows_     = false;
        inside_columns_  = true;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_objsense_ = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        A_indices.resize(row_names.size());
        A_values.resize(row_names.size());
        b_values.resize(row_names.size());
        // Needed if not all rows are mentioned in RHS
        std::fill(b_values.begin(), b_values.end(), f_t(0));
      } else if (keyword == "RHS") {
        mps_parser_expects(encountered_sections.count("COLUMNS"),
                           error_type_t::ValidationError,
                           "unexpected RHS section");
        mps_parser_expects(encountered_sections.insert("RHS").second,
                           error_type_t::ValidationError,
                           "Duplicate RHS section");
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = true;
        inside_bounds_   = false;
        inside_objsense_ = false;
        inside_ranges_   = false;
        inside_objname_  = false;
      } else if (keyword == "BOUNDS") {
        mps_parser_expects(encountered_sections.count("COLUMNS"),
                           error_type_t::ValidationError,
                           "unexpected BOUNDS section");
        mps_parser_expects(encountered_sections.insert("BOUNDS").second,
                           error_type_t::ValidationError,
                           "Duplicate BOUNDS section");
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = true;
        inside_objsense_ = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        variable_lower_bounds.resize(var_names.size());
        variable_upper_bounds.resize(var_names.size());
        std::fill(variable_lower_bounds.begin(), variable_lower_bounds.end(), f_t(0));
        std::fill(variable_upper_bounds.begin(),
                  variable_upper_bounds.end(),
                  +std::numeric_limits<f_t>::infinity());
      } else if (keyword == "RANGES") {
        mps_parser_expects(encountered_sections.count("RHS"),
                           error_type_t::ValidationError,
                           "unexpected RANGES section");
        mps_parser_expects(encountered_sections.insert("RANGES").second,
                           error_type_t::ValidationError,
                           "Duplicate RANGES section");
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_objsense_ = false;
        inside_ranges_   = true;
        inside_objname_  = false;
        ranges_values.resize(row_types.size());
        std::fill(ranges_values.begin(), ranges_values.end(), unset_range_value);
      } else if (keyword == "OBJSENSE") {
        mps_parser_expects(encountered_sections.insert("OBJSENSE").second,
                           error_type_t::ValidationError,
                           "Duplicate OBJSENSE section");
        // Optimization direction is on same line
        if (std::any_of(line.begin() + 8, line.end(), ::isgraph)) {
          parse_objsense(line);
          continue;
        }
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        inside_objsense_ = true;
      } else if (keyword == "OBJNAME") {
        mps_parser_expects(encountered_sections.insert("OBJNAME").second,
                           error_type_t::ValidationError,
                           "Duplicate OBJNAME section");
        // Objective name is on same line
        if (std::any_of(line.begin() + 7, line.end(), ::isgraph)) {
          parse_objname(line);
          continue;
        }
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_ranges_   = false;
        inside_objname_  = true;
        inside_objsense_ = false;
      } else if (keyword == "QUADOBJ") {
        mps_parser_expects(encountered_sections.insert("QUADOBJ").second,
                           error_type_t::ValidationError,
                           "Duplicate QUADOBJ section");
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        inside_objsense_ = false;
        inside_qmatrix_  = false;
        inside_qcmatrix_ = false;
        inside_quadobj_  = true;
      } else if (keyword == "QMATRIX") {
        mps_parser_expects(encountered_sections.insert("QMATRIX").second,
                           error_type_t::ValidationError,
                           "Duplicate QMATRIX section");
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        inside_objsense_ = false;
        inside_quadobj_  = false;
        inside_qmatrix_  = true;
        inside_qcmatrix_ = false;
      } else if (keyword == "QCMATRIX") {
        encountered_sections.insert("QCMATRIX");
        flush_qcmatrix_block();
        inside_rows_     = false;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        inside_objsense_ = false;
        inside_quadobj_  = false;
        inside_qmatrix_  = false;
        inside_qcmatrix_ = true;
        parse_qcmatrix_header(line);
      } else if (keyword == "ENDATA") {
        mps_parser_expects(encountered_sections.insert("ENDATA").second,
                           error_type_t::ValidationError,
                           "Duplicate ENDATA section");
        endata_seen = true;
      }
      // treating lazy constraints as normal constraints
      else if (keyword == "LAZYCONS") {
        mps_parser_expects(encountered_sections.count("ROWS"),
                           error_type_t::ValidationError,
                           "unexpected LAZYCONS section");
        mps_parser_expects(encountered_sections.insert("LAZYCONS").second,
                           error_type_t::ValidationError,
                           "Duplicate LAZYCONS section");
        i_t level_begin, level_end = keyword_end;
        const std::string_view level    = get_next_string(line, level_begin, level_end);
        const std::string_view trailing = get_next_string(line, level_begin, level_end);
        mps_parser_expects(
          (level.empty() || level == "1" || level == "2" || level == "3") && trailing.empty(),
          error_type_t::ValidationError,
          "LAZYCONS laziness level must be 1, 2 or 3! Line=%s",
          std::string(line).c_str());
        if (!level.empty())
          std::fprintf(stderr, "LAZYCONS laziness levels are not supported yet\n");
        inside_rows_     = true;
        inside_columns_  = false;
        inside_rhs_      = false;
        inside_bounds_   = false;
        inside_objsense_ = false;
        inside_ranges_   = false;
        inside_objname_  = false;
        inside_quadobj_  = false;
        inside_qmatrix_  = false;
        inside_qcmatrix_ = false;
      } else {
        mps_parser_expects(false,
                           error_type_t::ValidationError,
                           "Invalid named block found! Line=%s",
                           std::string(line).c_str());
      }
    } else if (skip_line) {
      continue;
    } else if (inside_rows_) {
      parse_rows(line);
    } else if (inside_columns_) {
      parse_columns(line);
    } else if (inside_rhs_) {
      parse_rhs(line);
    } else if (inside_bounds_) {
      parse_bounds(line);
    } else if (inside_ranges_) {
      parse_ranges(line);
    } else if (inside_objsense_) {
      parse_objsense(line);
    } else if (inside_objname_) {
      parse_objname(line);
    } else if (inside_quadobj_) {
      parse_quad(line, true);
    } else if (inside_qmatrix_) {
      parse_quad(line, false);
    } else if (inside_qcmatrix_) {
      parse_qcmatrix_data(line);
    } else {
      mps_parser_expects(false,
                         error_type_t::ValidationError,
                         "Ended up at a bad parser state! Line=%s",
                         std::string(line).c_str());
    }
  } while ((c_line = strtok_r(nullptr, "\n", &saveptr)) != nullptr);
  flush_qcmatrix_block();
  mps_parser_expects(!objective_name.empty(), error_type_t::ValidationError, "No objective found!");

  mps_parser_expects(
    encountered_sections.count("ROWS"), error_type_t::ValidationError, "ROWS section is missing");
  mps_parser_expects(encountered_sections.count("COLUMNS"),
                     error_type_t::ValidationError,
                     "COLUMNS section is missing");
  mps_parser_expects(
    encountered_sections.count("RHS"), error_type_t::ValidationError, "RHS section is missing");

  // Those sections are mandatory according to the MPS format specification, however some test cases
  // rely on their absence Emit a warning in this case
  if (!encountered_sections.count("NAME")) { printf("NAME section is missing\n"); }
  if (!encountered_sections.count("ENDATA")) { printf("ENDATA section is missing\n"); }

  if (variable_upper_bounds.size() == 0)  // No variables bounds given, add the default values
  {
    variable_lower_bounds.resize(var_names.size());
    variable_upper_bounds.resize(var_names.size());
    std::fill(variable_lower_bounds.begin(), variable_lower_bounds.end(), f_t(0));
    std::fill(variable_upper_bounds.begin(),
              variable_upper_bounds.end(),
              +std::numeric_limits<f_t>::infinity());
  }
  mps_parser_expects(variable_lower_bounds.size() == variable_upper_bounds.size() &&
                       variable_upper_bounds.size() == var_names.size(),
                     error_type_t::ValidationError,
                     "MPS Parser Internal Error - Please contact cuOpt team");

  // Set all integer variables with bounds unspecified to [0, 1]
  // Also bounds sanity check
  for (i_t i = 0; i < var_names.size(); ++i) {
    if (!bounds_defined_for_var_id.count(i) && var_types[i] == 'I') {
      variable_lower_bounds[i] = 0;
      variable_upper_bounds[i] = 1;
    }
    if (variable_lower_bounds[i] > variable_upper_bounds[i]) {
      printf("WARNING: Variable %d has crossing bounds: %f > %f\n",
             i,
             variable_lower_bounds[i],
             variable_upper_bounds[i]);
    }
  }
}

template <typename i_t, typename f_t>
mps_parser_t<i_t, f_t>::mps_parser_t(mps_data_model_t<i_t, f_t>& problem,
                                     const std::string& file,
                                     bool _fixed_mps_format)
  : mps_file{file}, fixed_mps_format(_fixed_mps_format)
{
  // raft::common::nvtx::range fun_scope("mps parser");

  std::vector<char> buf = file_to_string(file);
  parse_string(buf.data());
  fill_problem(problem);
}

template <typename i_t, typename f_t>
mps_parser_t<i_t, f_t>::mps_parser_t(mps_data_model_t<i_t, f_t>& problem,
                                     std::string_view input,
                                     bool _fixed_mps_format)
  : mps_file{"<mps string>"}, fixed_mps_format(_fixed_mps_format)
{
  std::vector<char> buf = string_to_buffer(input);

  parse_string(buf.data());

  fill_problem(problem);
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_rows(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse rows");

  RowType type;
  std::string name;

  if (fixed_mps_format) {
    type = convert_to_row_type(line[1]);
    name = trim(line.substr(4, 8));  // max of 8 chars allowed
    expect_record_end(line, fixed_rows_record_end);
  } else {
    std::stringstream ss{std::string(line)};
    std::string type_field;
    ss >> type_field;
    mps_parser_expects(type_field.size() == 1,
                       error_type_t::ValidationError,
                       "Invalid row type '%s'! line=%s",
                       type_field.c_str(),
                       std::string(line).c_str());
    type = convert_to_row_type(type_field[0]);

    ss >> name;
    ss >> std::ws;
    if (type == Objective && ss.peek() != EOF && ss.peek() != '$') {
      i_t end      = (i_t)ss.tellg();
      int priority = 0;
      f_t weight = 0, reltol = 0, abstol = 0;
      parse_multiobj_fields(line, end, priority, weight, reltol, abstol);
      ss.seekg(end < 0 ? (i_t)line.size() : end);
      if (multiobj_row_count++ == 0) {
        std::fprintf(stderr, "WARNING: Multi-objective rows are not supported yet\n");
      }
    }
    std::string extra;
    mps_parser_expects(!(ss >> extra) || extra[0] == '$',
                       error_type_t::ValidationError,
                       "Unexpected trailing field! line=%s, field=%s",
                       std::string(line).c_str(),
                       std::string(extra).c_str());
  }

  if (name.empty()) {
    mps_parser_expects(false,
                       error_type_t::ValidationError,
                       "Empty row name found! line=%s",
                       std::string(line).c_str());
  }

  if (type == Objective) {
    mps_parser_expects(row_names_map.find(name) == row_names_map.end(),
                       error_type_t::ValidationError,
                       "Objective row '%s' has the same name as a constraint row! line=%s",
                       name.c_str(),
                       std::string(line).c_str());
    // Keep only the first name or OBJNAME since it was set before
    if (objective_name.empty()) objective_name = name;
    // aligns with CPLEX/SCIP behavior
    else if (name != objective_name)
      ignored_objective_names.emplace(name);
    // If we wanted to strictly follow MPS definition: a new objective row ('N') should be treated
    // as an unbounded constraints, aka an extra contraints row with lower bound -infinity and upper
    // bound +infinity. Most solver ignore it to simplify the constraint matrix. We keep
    // it in record as ignored to not consider finding it in COLUMNS section as an error.
    return;
  }
  mps_parser_expects(name != objective_name && !ignored_objective_names.count(name),
                     error_type_t::ValidationError,
                     "Constraint row '%s' has the same name as an objective row! line=%s",
                     name.c_str(),
                     std::string(line).c_str());
  mps_parser_expects(row_names_map.find(name) == row_names_map.end(),
                     error_type_t::ValidationError,
                     "Duplicate row named '%s' found! line=%s",
                     name.c_str(),
                     std::string(line).c_str());
  auto n_rows = row_names.size();
  row_names.push_back(name);
  row_names_map.insert(std::make_pair(name, n_rows));
  row_types.push_back(type);
}

template <typename i_t, typename f_t>
i_t mps_parser_t<i_t, f_t>::parse_column_var_name(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse columns var name");

  std::string_view var_name;
  i_t pos;
  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= 25,
                       error_type_t::ValidationError,
                       "COLUMNS should have atleast 3 entities! line=%s",
                       std::string(line).c_str());
    var_name = trim(line.substr(4, 8));  // max of 8 chars allowed

    pos = 14;
  } else {
    i_t end_var = 0;
    var_name    = get_next_string(line, pos, end_var);
    mps_parser_expects(end_var != -1,
                       error_type_t::ValidationError,
                       "Missing row name in COLUMNS! line=%s",
                       std::string(line).c_str());
    pos = end_var;
  }
  i_t field_begin = 0;
  i_t field_end   = fixed_mps_format ? 22 : pos;
  const std::string_view marker =
    fixed_mps_format ? trim(line.substr(14, 8)) : get_next_string(line, field_begin, field_end);
  if (marker == "'MARKER'") {
    const std::string_view keyword = get_next_string(line, field_begin, field_end);
    expect_record_end(line, field_end);
    if (keyword == "'INTORG'") {
      mps_parser_expects(!inside_intcapture_,
                         error_type_t::ValidationError,
                         "Cannot capture an int section while already capturing an int section");
      inside_intcapture_ = true;
    } else if (keyword == "'INTEND'") {
      mps_parser_expects(inside_intcapture_,
                         error_type_t::ValidationError,
                         "Cannot stop int capture when a previous capture is not started");
      inside_intcapture_ = false;
    } else {
      mps_parser_expects(false,
                         error_type_t::ValidationError,
                         "Unknown integer marker type '%s'! line=%s",
                         std::string(keyword).c_str(),
                         std::string(line).c_str());
    }
    return -1;
  }
  char var_type = inside_intcapture_ ? 'I' : 'C';
  if (!var_names.empty()) {
    const auto& last = var_names.back();
    if (last != var_name) {
      mps_parser_expects(var_names_map.find(std::string(var_name)) == var_names_map.end(),
                         error_type_t::ValidationError,
                         "All rows for the column (%s) should occur contiguously! line=%s",
                         std::string(var_name).c_str(),
                         std::string(line).c_str());
      var_names.emplace_back(var_name);
      var_types.emplace_back(var_type);
      var_names_map.insert(std::make_pair(std::string(var_name), var_names.size() - 1));
      c_values.emplace_back(f_t(0));
    }
  } else {
    var_names.emplace_back(var_name);
    var_types.emplace_back(var_type);
    var_names_map.insert(std::make_pair(var_name, var_names.size() - 1));
    c_values.emplace_back(f_t(0));
  }
  return pos;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_column_row_and_value(std::string_view line, i_t pos)
{
  // raft::common::nvtx::range fun_scope("parse column row and value");

  auto var_id = var_names.size() - 1;

  if (fixed_mps_format) {
    pos = read_row_and_value(line, pos, var_id, false);
    if (pos == -1) return;
    pos = 39;
  } else {
    pos = read_row_and_value(line, pos, var_id, false);
    if (pos == -1) return;
  }

  if (line.find_last_not_of(" \r\t\n") > pos) {
    pos = read_row_and_value(line, pos, var_id, true);
    if (fixed_mps_format && pos != -1) { pos = fixed_two_pair_record_end; }
  }
  expect_record_end(line, pos, false);
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_columns(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse columns");

  i_t pos;
  if ((pos = parse_column_var_name(line)) == -1) return;

  parse_column_row_and_value(line, pos);
}

template <typename i_t, typename f_t>
std::tuple<std::string_view, std::string_view, i_t> mps_parser_t<i_t, f_t>::parse_row_name_and_num(
  std::string_view line, i_t start)
{
  // raft::common::nvtx::range fun_scope("parse_row_name_and_num");

  std::string_view row_name;
  std::string_view num;

  if (fixed_mps_format) {
    row_name = trim(line.substr(start, 8));  // max of 8 chars allowed
    num      = line.substr(std::min(line.size(), (size_t)start + 10),
                      12);  // max of 12 chars for numerical values
  } else {
    i_t pos;
    row_name = get_next_string(line, pos, start);
    num      = get_next_string(line, pos, start);
  }

  return std::tuple(row_name, num, start);
}
template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::insert_row_name_and_value(std::string_view line,
                                                       std::string_view row_name,
                                                       std::string_view num,
                                                       i_t var_id)
{
  // raft::common::nvtx::range fun_scope("insert_row_name_and_value");
  static_assert(std::is_same_v<f_t, float> || std::is_same_v<f_t, double>,
                "f_t must be float or double");

  f_t val;
  mps_parser_no_except(val = parse_mps_number<f_t>(num);
                       ,
                       error_type_t::ValidationError,
                       "Bad value found for row=%s in COLUMNS! line=%s. Num is %s",
                       std::string(row_name).c_str(),
                       std::string(line).c_str(),
                       std::string(num).c_str());

  // Value for an ignored objective, can just skip it
  if (ignored_objective_names.find(std::string(row_name)) != ignored_objective_names.end()) return;

  if (row_name == objective_name) {
    c_values[var_id] = val;
    return;
  }
  auto itr = row_names_map.find(std::string(row_name));
  mps_parser_expects(itr != row_names_map.end(),
                     error_type_t::ValidationError,
                     "Bad row name found '%s' in COLUMNS! line=%s",
                     std::string(row_name).c_str(),
                     std::string(line).c_str());
  auto row_id = itr->second;
  A_indices[row_id].emplace_back(var_id);
  A_values[row_id].emplace_back(val);
}

template <typename i_t, typename f_t>
i_t mps_parser_t<i_t, f_t>::read_row_and_value(std::string_view line,
                                               i_t start,
                                               i_t var_id,
                                               bool optional_pair)
{
  // raft::common::nvtx::range fun_scope("read_row_and_value");

  auto [row_name, num, end] = parse_row_name_and_num(line, start);
  if (optional_pair && row_name.starts_with('$')) return -1;
  mps_parser_expects(!row_name.empty() && !row_name.starts_with('$'),
                     error_type_t::ValidationError,
                     "Missing row name in COLUMNS! line=%s",
                     std::string(line).c_str());

  insert_row_name_and_value(line, row_name, num, var_id);

  return end;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_rhs(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse rhs");

  i_t pos = 0;
  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= 25,
                       error_type_t::ValidationError,
                       "RHS should have atleast 3 entities! line=%s",
                       std::string(line).c_str());
    pos = 14;
    pos = read_rhs_row_and_value(line, pos, false);
    if (pos == -1) return;
    pos = 39;
  } else {
    i_t n_fields = 0;
    for (size_t p = line.find_first_not_of(" \t\r\n");
         p != std::string_view::npos && (n_fields == 0 || line[p] != '$');
         p = line.find_first_not_of(" \t\r\n", line.find_first_of(" \t\r\n", p))) {
      ++n_fields;
    }
    // odd field count: leading RHS set name present
    if (n_fields % 2 == 1) {
      i_t rhs_name_begin = 0;
      get_next_string(line, rhs_name_begin, pos);
    }
    pos = read_rhs_row_and_value(line, pos, false);
    if (pos == -1) return;
  }

  if (line.find_last_not_of(" \r\t\n") > pos) {
    pos = read_rhs_row_and_value(line, pos, true);
    if (fixed_mps_format && pos != -1) { pos = fixed_two_pair_record_end; }
  }
  expect_record_end(line, pos, false);
}

template <typename i_t, typename f_t>
i_t mps_parser_t<i_t, f_t>::read_rhs_row_and_value(std::string_view line,
                                                   i_t start,
                                                   bool optional_pair)
{
  static_assert(std::is_same_v<f_t, float> || std::is_same_v<f_t, double>,
                "f_t must be float or double");

  std::string_view row_name;
  std::string_view num;

  if (fixed_mps_format) {
    row_name = trim(line.substr(start, 8));  // max of 8 chars allowed
    num      = line.substr(std::min(line.size(), (size_t)start + 10),
                      12);  // max of 12 chars for numerical values
  } else {
    i_t pos;
    row_name = get_next_string(line, pos, start);
    num      = get_next_string(line, pos, start);
  }
  if (optional_pair && row_name.starts_with('$')) return -1;
  mps_parser_expects(!row_name.empty() && !row_name.starts_with('$'),
                     error_type_t::ValidationError,
                     "Missing row name in RHS! line=%s",
                     std::string(line).c_str());

  f_t val;
  mps_parser_no_except(val = parse_mps_number<f_t>(num);
                       ,
                       error_type_t::ValidationError,
                       "Bad value found for row=%s in RHS! line=%s, num=%s",
                       std::string(row_name).c_str(),
                       std::string(line).c_str(),
                       std::string(num).c_str());
  if (row_name == objective_name) {
    // We treat minus the right hand side of OBJ as the objective offset, in
    // line with what the MPS writer does
    objective_offset_value = -val;
  } else if (!ignored_objective_names.count(std::string(row_name))) {
    auto itr = row_names_map.find(std::string(row_name));
    mps_parser_expects(itr != row_names_map.end(),
                       error_type_t::ValidationError,
                       "Bad row name found '%s' in RHS! line=%s",
                       std::string(row_name).c_str(),
                       std::string(line).c_str());
    auto row_id = itr->second;
    assert(row_id >= 0 && row_id < b_values.size() && "Row ID out of bounds");
    b_values[row_id] = val;
  }

  // Start is now pointing to the end of the val string
  return start;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_bounds(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse bounds");

  BoundType type;
  std::string_view bound_name;
  std::string_view var_name;
  i_t pos;
  i_t end = 0;

  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= 14,
                       error_type_t::ValidationError,
                       "BOUNDS should have atleast 2 entities! line=%s",
                       std::string(line).c_str());
    type       = static_cast<BoundType>(convert(line.substr(1, 2)));
    bound_name = trim(line.substr(4, 8));   // max of 8 chars allowed
    var_name   = trim(line.substr(14, 8));  // max of 8 chars allowed
    end        = 24;
  } else {
    type = static_cast<BoundType>(convert(get_next_string(line, pos, end)));

    bound_name                = get_next_string(line, pos, end);
    i_t pos_after_first_field = pos;
    i_t end_after_first_field = end;
    var_name                  = get_next_string(line, pos, end);

    // If bound_name refers to an existing variable name, assume this row doesn't contain
    // a bound name. This is the case for some older MPS files following the SIF format.
    // c.f.
    // https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=4dd23bcc5afe4c19a5d21c5be86e2aea2b426beb
    if (var_names_map.count(std::string(bound_name)) &&
        !var_names_map.count(std::string(var_name))) {
      var_name = bound_name;
      // go back to before the second field is read
      pos = pos_after_first_field;
      end = end_after_first_field;
    }
  }
  mps_parser_expects(!var_name.empty() && !var_name.starts_with('$'),
                     error_type_t::ValidationError,
                     "Missing variable name in BOUNDS! line=%s",
                     std::string(line).c_str());

  auto itr = var_names_map.find(std::string(var_name));
  // Define a var in bounds
  // Has no impact on objective function but is not an error in itself
  if (itr == var_names_map.end()) {
    var_names.emplace_back(var_name);
    var_names_map.insert(std::make_pair(std::string(var_name), var_names.size() - 1));
    c_values.emplace_back(f_t(0));
    variable_lower_bounds.emplace_back(0);
    variable_upper_bounds.emplace_back(+std::numeric_limits<f_t>::infinity());
    var_types.emplace_back('C');
    itr = var_names_map.find(std::string(var_name));
  }
  i_t var_id = itr->second;

  const i_t value_start = end;
  read_bound_and_value(line, type, var_id, end);
  const bool value_read = end != value_start;
  bounds_defined_for_var_id.insert(var_id);
  if (fixed_mps_format) {
    expect_record_end(line, fixed_single_value_record_end);
  } else {
    expect_record_end(line, end, value_read);
  }
}

template <typename i_t, typename f_t>
i_t mps_parser_t<i_t, f_t>::insert_range_value(std::string_view line,
                                               bool optional_pair,
                                               bool skip_range)
{
  std::string_view row_name;
  f_t value;
  i_t pos;
  i_t end;

  if (fixed_mps_format) {
    // RANGES name is ignored
    // range_name = trim(line.substr(4, 8)); // max of 8 chars allowed
    row_name = trim(line.substr(14, 8));  // max of 8 chars allowed
    end      = 24;                        // Value position
  } else {
    pos = line.find_first_not_of(" \t\r");                   // Skip initial space
    if (skip_range) pos = line.find_first_of(" \t\r", pos);  // Skip inital RANGES name
    end      = pos;
    row_name = get_next_string(line, pos, end);
  }
  if (optional_pair && row_name.starts_with('$')) return -1;
  mps_parser_expects(!row_name.empty() && !row_name.starts_with('$'),
                     error_type_t::ValidationError,
                     "Missing row name in RANGES! line=%s",
                     std::string(line).c_str());
  value = get_numerical_bound<true>(line, end);
  if (fixed_mps_format) { end = 39; }  // Start of potential next section

  auto itr = row_names_map.find(std::string(row_name));
  mps_parser_expects(itr != row_names_map.end(),
                     error_type_t::ValidationError,
                     "Bad row name found '%s' in RANGES! line=%s",
                     std::string(row_name).c_str(),
                     std::string(line).c_str());
  auto row_id = itr->second;
  mps_parser_expects(ranges_values[row_id] == unset_range_value,
                     error_type_t::ValidationError,
                     "Duplicate RANGES entry for row '%s'! line=%s",
                     std::string(row_name).c_str(),
                     std::string(line).c_str());
  ranges_values[row_id] = value;

  return end;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_ranges(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse ranges");

  constexpr i_t length_first_section = 25;

  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= length_first_section,
                       error_type_t::ValidationError,
                       "RANGES should have atleast 2 entities! line=%s",
                       std::string(line).c_str());
  }

  i_t end = insert_range_value(line, false);
  if (end == -1) return;

  if (line.find_last_not_of(" \t\r") > end) {
    if (fixed_mps_format) {
      if (insert_range_value(std::string_view(line.data() + length_first_section,
                                              line.size() - length_first_section),
                             true) == -1) {
        return;
      }
      end = fixed_two_pair_record_end;
    } else {  // false to not skip RANGE as it's only appears in first section
      const i_t second_end =
        insert_range_value(std::string_view(line.data() + end, line.size() - end), true, false);
      if (second_end == -1) { return; }
      end += second_end;
    }
  }
  expect_record_end(line, end, false);
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_objsense(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse objsense");

  if (fixed_mps_format) {
    mps_parser_expects(
      false, error_type_t::ValidationError, "OBJSENSE only exist in Free MPS format");
  } else {
    std::stringstream ss{std::string(line)};
    std::string read_type;
    ObjSenseType type;
    // One-liner OBJSENSE
    if (line.find("OBJSENSE", 0, 8) == 0) ss >> read_type;
    ss >> read_type;
    std::string extra;
    mps_parser_expects(!(ss >> extra),
                       error_type_t::ValidationError,
                       "Unexpected trailing field! line=%s, field=%s",
                       std::string(line).c_str(),
                       extra.c_str());
    type = static_cast<ObjSenseType>(convert_to_obj_sense(read_type));
    if (type == ObjSenseType::Minimize)
      maximize = false;
    else if (type == ObjSenseType::Maximize)
      maximize = true;
  }

  // only one objsense entry allowed, error out if there's another one on the next line by saying
  // we're not longer in objsense
  inside_objsense_ = false;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_objname(std::string_view line)
{
  // raft::common::nvtx::range fun_scope("parse objname");

  if (fixed_mps_format) {
    mps_parser_expects(
      false, error_type_t::ValidationError, "OBJNAME only exist in Free MPS format");
  } else {
    std::stringstream ss{std::string(line)};
    std::string name;
    // One-liner OBJNAME, skip OBJNAME
    if (line.find("OBJNAME", 0, 7) == 0) ss >> name;
    ss >> name;
    std::string extra;
    mps_parser_expects(!(ss >> extra),
                       error_type_t::ValidationError,
                       "Unexpected trailing field! line=%s, field=%s",
                       std::string(line).c_str(),
                       extra.c_str());
    if (!objective_name.empty()) {
      mps_parser_expects(
        false, error_type_t::ValidationError, "OBJNAME section should appear before ROWS section");
    }
    // Since OBJNAME always is before ROWS, this objective name will keep priority
    objective_name = name;
  }
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::flush_qcmatrix_block()
{
  if (qcmatrix_active_row_id_ < 0) { return; }
  if (qcmatrix_current_entries_.empty()) {
    qcmatrix_active_row_id_ = -1;
    return;
  }
  for (const auto& b : qcmatrix_blocks_) {
    mps_parser_expects(b.constraint_row_id != qcmatrix_active_row_id_,
                       error_type_t::ValidationError,
                       "Duplicate QCMATRIX block for the same constraint row (index %d)",
                       static_cast<int>(qcmatrix_active_row_id_));
  }
  check_symmetric_offdiagonal_pairs(qcmatrix_current_entries_.rows,
                                    qcmatrix_current_entries_.cols,
                                    qcmatrix_current_entries_.vals,
                                    qcmatrix_scratch_);
  qcmatrix_raw_block_t block;
  block.constraint_row_id = qcmatrix_active_row_id_;
  block.entries           = std::move(qcmatrix_current_entries_);
  qcmatrix_blocks_.push_back(std::move(block));
  qcmatrix_active_row_id_ = -1;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_qcmatrix_header(std::string_view line)
{
  std::string row_name;
  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= 19,
                       error_type_t::ValidationError,
                       "QCMATRIX header line too short! line=%s",
                       std::string(line).c_str());
    // fixed MPS: constraint name starts in column 12 (1-based) → 0-based index 11, 8 chars
    row_name = std::string(trim(line.substr(11, 8)));
  } else {
    std::stringstream ss{std::string(line)};
    std::string kw;
    ss >> kw;
    mps_parser_expects(kw == "QCMATRIX",
                       error_type_t::ValidationError,
                       "Expected QCMATRIX keyword! line=%s",
                       std::string(line).c_str());
    ss >> row_name;
    mps_parser_expects(!row_name.empty(),
                       error_type_t::ValidationError,
                       "QCMATRIX missing constraint row name! line=%s",
                       std::string(line).c_str());
    std::string trailing;
    mps_parser_expects(!(ss >> trailing),
                       error_type_t::ValidationError,
                       "Unexpected data after QCMATRIX row name! line=%s",
                       std::string(line).c_str());
  }

  auto row_it = row_names_map.find(row_name);
  mps_parser_expects(row_it != row_names_map.end(),
                     error_type_t::ValidationError,
                     "Unknown constraint row name '%s' in QCMATRIX! line=%s",
                     row_name.c_str(),
                     std::string(line).c_str());

  qcmatrix_active_row_id_ = row_it->second;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_qcmatrix_data(std::string_view line)
{
  mps_parser_expects(qcmatrix_active_row_id_ >= 0,
                     error_type_t::ValidationError,
                     "QCMATRIX data line before a valid QCMATRIX header! line=%s",
                     std::string(line).c_str());

  std::string var1_name, var2_name;
  f_t value;

  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= 25,
                       error_type_t::ValidationError,
                       "QCMATRIX data line should have at least 3 entities! line=%s",
                       std::string(line).c_str());

    var1_name = std::string(trim(line.substr(4, 8)));
    var2_name = std::string(trim(line.substr(14, 8)));
    mps_parser_expects(!var1_name.empty() && !var2_name.empty() && !var2_name.starts_with('$'),
                       error_type_t::ValidationError,
                       "QCMATRIX data line missing variable name! line=%s",
                       std::string(line).c_str());

    i_t pos = 24;
    value   = get_numerical_bound<false>(line, pos);
    expect_record_end(line, fixed_single_value_record_end);
  } else {
    i_t pos                        = 0;
    i_t end                        = 0;
    const std::string_view var1_sv = get_next_string(line, pos, end);
    mps_parser_expects(!var1_sv.empty(),
                       error_type_t::ValidationError,
                       "QCMATRIX data line missing first variable name! line=%s",
                       std::string(line).c_str());
    const std::string_view var2_sv = get_next_string(line, pos, end);
    mps_parser_expects(!var2_sv.empty() && !var2_sv.starts_with('$'),
                       error_type_t::ValidationError,
                       "QCMATRIX data line missing second variable name! line=%s",
                       std::string(line).c_str());
    value = get_numerical_bound<false>(line, end);
    expect_record_end(line, end);
    var1_name = std::string(var1_sv);
    var2_name = std::string(var2_sv);
  }

  auto var1_it = var_names_map.find(var1_name);
  auto var2_it = var_names_map.find(var2_name);

  mps_parser_expects(var1_it != var_names_map.end(),
                     error_type_t::ValidationError,
                     "Variable '%s' not found in QCMATRIX! line=%s",
                     var1_name.c_str(),
                     std::string(line).c_str());
  mps_parser_expects(var2_it != var_names_map.end(),
                     error_type_t::ValidationError,
                     "Variable '%s' not found in QCMATRIX! line=%s",
                     var2_name.c_str(),
                     std::string(line).c_str());

  qcmatrix_current_entries_.emplace_back(var1_it->second, var2_it->second, value);
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::parse_quad(std::string_view line, bool is_quadobj)
{
  // Parse QUADOBJ section for quadratic objective terms
  // Format: variable1 variable2 value

  std::string var1_name, var2_name;
  f_t value;

  if (fixed_mps_format) {
    mps_parser_expects(line.size() >= 25,
                       error_type_t::ValidationError,
                       "QUADOBJ should have at least 3 entities! line=%s",
                       std::string(line).c_str());

    var1_name = std::string(trim(line.substr(4, 8)));   // max of 8 chars allowed
    var2_name = std::string(trim(line.substr(14, 8)));  // max of 8 chars allowed
    mps_parser_expects(!var1_name.empty() && !var2_name.empty() && !var2_name.starts_with('$'),
                       error_type_t::ValidationError,
                       "QUADOBJ/QMATRIX data line missing variable name! line=%s",
                       std::string(line).c_str());

    i_t pos = 24;
    value   = get_numerical_bound<false>(line, pos);
    expect_record_end(line, fixed_single_value_record_end);
  } else {
    i_t pos                        = 0;
    i_t end                        = 0;
    const std::string_view var1_sv = get_next_string(line, pos, end);
    mps_parser_expects(!var1_sv.empty(),
                       error_type_t::ValidationError,
                       "QUADOBJ/QMATRIX data line missing first variable name! line=%s",
                       std::string(line).c_str());
    const std::string_view var2_sv = get_next_string(line, pos, end);
    mps_parser_expects(!var2_sv.empty() && !var2_sv.starts_with('$'),
                       error_type_t::ValidationError,
                       "QUADOBJ/QMATRIX data line missing second variable name! line=%s",
                       std::string(line).c_str());
    value = get_numerical_bound<false>(line, end);
    expect_record_end(line, end);
    var1_name = std::string(var1_sv);
    var2_name = std::string(var2_sv);
  }

  // Find variable indices
  auto var1_it = var_names_map.find(var1_name);
  auto var2_it = var_names_map.find(var2_name);

  mps_parser_expects(var1_it != var_names_map.end(),
                     error_type_t::ValidationError,
                     "Variable '%s' not found in QUADOBJ! line=%s",
                     var1_name.c_str(),
                     std::string(line).c_str());
  mps_parser_expects(var2_it != var_names_map.end(),
                     error_type_t::ValidationError,
                     "Variable '%s' not found in QUADOBJ! line=%s",
                     var2_name.c_str(),
                     std::string(line).c_str());

  i_t var1_id = var1_it->second;
  i_t var2_id = var2_it->second;

  // Store quadratic objective entry
  if (is_quadobj) {
    quadobj_entries.emplace_back(var1_id, var2_id, value);
  } else {
    qmatrix_entries.emplace_back(var1_id, var2_id, value);
  }
}

template <typename i_t, typename f_t>
template <bool bounds_or_ranges, int fixed_length>
f_t mps_parser_t<i_t, f_t>::get_numerical_bound(std::string_view line, i_t& start)
{
  f_t val;
  std::string_view num;

  if (fixed_mps_format) {
    num = line.substr(start, fixed_length);
  } else {
    // Go to beginning of value
    i_t pos;
    num = get_next_string(line, pos, start);
  }
  if constexpr (bounds_or_ranges) {
    mps_parser_no_except(val = parse_mps_number<f_t>(num);,
                                                          error_type_t::ValidationError,
                                                          "Bad value found in RANGES! line=%s",
                                                          std::string(line).c_str());
  } else {
    mps_parser_no_except(val = parse_mps_number<f_t>(num);,
                                                          error_type_t::ValidationError,
                                                          "Bad value found in BOUNDS! line=%s",
                                                          std::string(line).c_str());
  }
  return val;
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::skip_ignored_bound_value(std::string_view line,
                                                      const char* bound_type,
                                                      i_t& start)
{
  if (!has_bound_value(line, start)) { return; }
  get_numerical_bound(line, start);
  if (bound_warning_count++ < 10) {
    std::fprintf(stderr,
                 "WARNING: Value field for %s bound is ignored! line=%s\n",
                 bound_type,
                 std::string(line).c_str());
  }
}

template <typename i_t, typename f_t>
void mps_parser_t<i_t, f_t>::read_bound_and_value(std::string_view line,
                                                  BoundType bound_type,
                                                  i_t var_id,
                                                  i_t& start)
{
  auto try_set_bound =
    [&](std::unordered_set<i_t>& defined_for_var_id, std::vector<f_t>& bounds, f_t value) {
      if (!defined_for_var_id.insert(var_id).second) {
        if (bound_warning_count++ < 10) {
          std::fprintf(stderr,
                       "WARNING: Duplicate bound for %s ignored! line=%s\n",
                       var_names[var_id].c_str(),
                       std::string(line).c_str());
        }
        return;
      }
      bounds[var_id] = value;
    };
  switch (bound_type) {
    case LowerBound: {
      try_set_bound(
        lower_bounds_defined_for_var_id, variable_lower_bounds, get_numerical_bound(line, start));
      break;
    }
    case UpperBound: {
      const f_t val = get_numerical_bound(line, start);
      try_set_bound(upper_bounds_defined_for_var_id, variable_upper_bounds, val);
      // From CPLEX MPS reference:
      // > If an upper bound of less than 0 is specified and no
      // > other bound is specified, the lower bound is automatically set to -∞
      if (!bounds_defined_for_var_id.count(var_id) && val < f_t(0)) {
        variable_lower_bounds[var_id] = -std::numeric_limits<f_t>::infinity();
      }
      break;
    }
    case Fixed: {
      const f_t val = get_numerical_bound(line, start);
      try_set_bound(lower_bounds_defined_for_var_id, variable_lower_bounds, val);
      try_set_bound(upper_bounds_defined_for_var_id, variable_upper_bounds, val);
      break;
    }
    case Free: {
      skip_ignored_bound_value(line, "FR", start);
      try_set_bound(lower_bounds_defined_for_var_id,
                    variable_lower_bounds,
                    -std::numeric_limits<f_t>::infinity());
      try_set_bound(upper_bounds_defined_for_var_id,
                    variable_upper_bounds,
                    +std::numeric_limits<f_t>::infinity());
      break;
    }
    case LowerBoundNegInf:
      skip_ignored_bound_value(line, "MI", start);
      try_set_bound(lower_bounds_defined_for_var_id,
                    variable_lower_bounds,
                    -std::numeric_limits<f_t>::infinity());
      break;
    case UpperBoundInf:
      skip_ignored_bound_value(line, "PL", start);
      try_set_bound(upper_bounds_defined_for_var_id,
                    variable_upper_bounds,
                    +std::numeric_limits<f_t>::infinity());
      return;
    case BinaryVariable:
      // mps spec says either blank or 1.0
      if (has_bound_value(line, start)) {
        mps_parser_expects(get_numerical_bound(line, start) == f_t(1),
                           error_type_t::ValidationError,
                           "BV bound value must be 1 or blank! Line=%s",
                           std::string(line).c_str());
      }
      try_set_bound(lower_bounds_defined_for_var_id, variable_lower_bounds, f_t(0));
      try_set_bound(upper_bounds_defined_for_var_id, variable_upper_bounds, f_t(1));
      var_types[var_id] = 'I';
      break;
    case LowerBoundIntegerVariable: {
      // CPLEX MPS file references seems to imply that integer variables default to an upper bound
      // of +inf when only the lower bound is defined
      if (!bounds_defined_for_var_id.count(var_id)) {
        variable_upper_bounds[var_id] = +std::numeric_limits<f_t>::infinity();
      }
      const f_t val = get_numerical_bound(line, start);
      mps_parser_expects(std::trunc(val) == val,
                         error_type_t::ValidationError,
                         "LI bound value must be an integer! Line=%s",
                         std::string(line).c_str());
      try_set_bound(lower_bounds_defined_for_var_id, variable_lower_bounds, val);
      var_types[var_id] = 'I';
      break;
    }
    case UpperBoundIntegerVariable: {
      const f_t val = get_numerical_bound(line, start);
      mps_parser_expects(std::trunc(val) == val,
                         error_type_t::ValidationError,
                         "UI bound value must be an integer! Line=%s",
                         std::string(line).c_str());
      try_set_bound(upper_bounds_defined_for_var_id, variable_upper_bounds, val);
      // From CPLEX MPS reference:
      // > If an upper bound of less than 0 is specified and no
      // > other bound is specified, the lower bound is automatically set to -∞
      if (!bounds_defined_for_var_id.count(var_id) && val < f_t(0)) {
        variable_lower_bounds[var_id] = -std::numeric_limits<f_t>::infinity();
      }
      var_types[var_id] = 'I';
      break;
    }
    case SemiContinuousVariable:
      // SC bound type: value is the upper bound U.
      mps_parser_expects(has_bound_value(line, start),
                         error_type_t::ValidationError,
                         "SC bound requires an upper bound value! Line=%s",
                         std::string(line).c_str());
      try_set_bound(
        upper_bounds_defined_for_var_id, variable_upper_bounds, get_numerical_bound(line, start));
      var_types[var_id] = 'S';
      break;
    default:
      mps_parser_expects(false,
                         error_type_t::ValidationError,
                         "Invalid bound type found! Line=%s",
                         std::string(line).c_str());
      break;
  }
}

// NOTE: Explicitly instantiate all types here in order to avoid linker error
template class mps_parser_t<int, float>;

template class mps_parser_t<int, double>;

template class mps_parser_t<int64_t, double>;

template void check_symmetric_offdiagonal_pairs<int, float>(
  const std::vector<int>&,
  const std::vector<int>&,
  const std::vector<float>&,
  coo_canonicalization_scratch_t<int, float>&);
template void check_symmetric_offdiagonal_pairs<int, double>(
  const std::vector<int>&,
  const std::vector<int>&,
  const std::vector<double>&,
  coo_canonicalization_scratch_t<int, double>&);
template void check_symmetric_offdiagonal_pairs<int64_t, float>(
  const std::vector<int64_t>&,
  const std::vector<int64_t>&,
  const std::vector<float>&,
  coo_canonicalization_scratch_t<int64_t, float>&);
template void check_symmetric_offdiagonal_pairs<int64_t, double>(
  const std::vector<int64_t>&,
  const std::vector<int64_t>&,
  const std::vector<double>&,
  coo_canonicalization_scratch_t<int64_t, double>&);

template void canonicalize_coo_matrix<int, float>(std::vector<int>&,
                                                  std::vector<int>&,
                                                  std::vector<float>&,
                                                  coo_canonicalization_scratch_t<int, float>&);
template void canonicalize_coo_matrix<int, double>(std::vector<int>&,
                                                   std::vector<int>&,
                                                   std::vector<double>&,
                                                   coo_canonicalization_scratch_t<int, double>&);
template void canonicalize_coo_matrix<int64_t, float>(
  std::vector<int64_t>&,
  std::vector<int64_t>&,
  std::vector<float>&,
  coo_canonicalization_scratch_t<int64_t, float>&);
template void canonicalize_coo_matrix<int64_t, double>(
  std::vector<int64_t>&,
  std::vector<int64_t>&,
  std::vector<double>&,
  coo_canonicalization_scratch_t<int64_t, double>&);

}  // namespace cuopt::mathematical_optimization::io
