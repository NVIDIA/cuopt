/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/export.hpp>

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>

#include <stdarg.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cuopt::mathematical_optimization::io {

/**
 * Sparse COO (coordinate) entries for a matrix: parallel row/col/val vectors.
 */
template <typename i_t, typename f_t>
struct coo_entries_t {
  std::vector<i_t> rows{};
  std::vector<i_t> cols{};
  std::vector<f_t> vals{};

  void emplace_back(i_t r, i_t c, f_t v)
  {
    rows.push_back(r);
    cols.push_back(c);
    vals.push_back(v);
  }
  bool empty() const { return rows.empty(); }
  size_t size() const { return rows.size(); }
  void clear()
  {
    rows.clear();
    cols.clear();
    vals.clear();
  }
};

/**
 * @brief Reusable scratch for the two COO canonicalization entry points below.
 *
 * Declare one before a loop over quadratic constraints and pass it to every call, so that a model
 * with many small constraints does not pay a fresh set of allocations per constraint. Buffers only
 * grow; every one is fully overwritten before it is read.
 */
template <typename i_t, typename f_t>
struct coo_canonicalization_scratch_t {
  std::vector<i_t> row_rank{};       // canonical row of each entry, as a dense rank
  std::vector<i_t> col_rank{};       // canonical column of each entry, as a dense rank
  std::vector<i_t> sorted_values{};  // rank -> original variable index
  std::vector<i_t> order{};          // entry order produced by the counting passes
  std::vector<i_t> pass_scratch{};   // second buffer the counting passes swap with order
  std::vector<i_t> count{};          // per-key counters for the counting passes
  std::vector<i_t> out_rows{};       // canonicalize_coo_matrix output staging
  std::vector<i_t> out_cols{};
  std::vector<f_t> out_vals{};
};

/**
 * @brief Validate MPS QCMATRIX COO entries before canonicalization.
 *
 * - Reject duplicate (row, col) indices.
 * - Require each off-diagonal pair as matching (i,j,v) and (j,i,v) entries.
 */
template <typename i_t, typename f_t>
void check_symmetric_offdiagonal_pairs(const std::vector<i_t>& rows,
                                       const std::vector<i_t>& cols,
                                       const std::vector<f_t>& vals,
                                       coo_canonicalization_scratch_t<i_t, f_t>& scratch);

/**
 * @brief Canonicalize a symmetric matrix in COO form to upper-triangular storage.
 *
 * - Merges duplicate (row, col) indices by summing coefficients.
 * - Merges each off-diagonal variable pair into one (min,max) entry with coefficient
 *   Q[min,max]+Q[max,min] (x^T Q x semantics).
 * - Sorts output by (row, col).
 * - Orders upper-triangular input in place if a single forward pass of adjacent swaps
 *   gives strictly increasing keys and every coefficient's magnitude exceeds machine epsilon.
 */
template <typename i_t, typename f_t>
CUOPT_EXPORT void canonicalize_coo_matrix(std::vector<i_t>& rows,
                                          std::vector<i_t>& cols,
                                          std::vector<f_t>& vals,
                                          coo_canonicalization_scratch_t<i_t, f_t>& scratch);

/**
 * @brief Different possible types of 'ROWS'
 */
enum RowType {
  Objective          = 'N',
  LesserThanOrEqual  = 'L',
  GreaterThanOrEqual = 'G',
  Equality           = 'E',
};  // enum RowType

/**
 * @brief Different possible types of 'BOUNDS'
 */
enum BoundType {
  LowerBound,
  UpperBound,
  Fixed,
  Free,
  LowerBoundNegInf,
  UpperBoundInf,
  BinaryVariable,
  LowerBoundIntegerVariable,
  UpperBoundIntegerVariable,
  SemiContinuousVariable,
};  // enum BoundType

/**
 * @brief Different possible types of 'OBJSENSE'
 */
enum ObjSenseType {
  Minimize,
  Maximize,
};  // enum ObjSenseType

/**
 * @brief Main parser class for MPS files
 *
 * @tparam f_t  data type of the weights and variables
 *
 * @note this parser assumes that the sections occur in the following order:
 *       `NAME -> ROWS -> COLUMNS -> RHS`
 */
template <typename i_t, typename f_t>
class mps_parser_t {
 public:
  /**
   * @brief Ctor. Parses the MPS file and generates the internal representation
   *        of the equations, which can then be used to convert to `standard_form`
   *
   * @param[out] problem Problem representation that will be filled after parsing the MPS file
   * @param[in] file Path to the MPS file to be parsed
   * @param[in] fixed_mps_format Bool which describes whether the MPS file is in fixed format or
   * not. Default is true.
   */
  mps_parser_t(mps_data_model_t<i_t, f_t>& problem,
               const std::string& file,
               bool fixed_mps_format = true);

  /**
   * @brief Ctor. Parses the MPS text and generates the internal representation.
   *
   * @param[out] problem Problem representation that will be filled after parsing the MPS text
   * @param[in] input MPS text to be parsed
   * @param[in] fixed_mps_format Bool which describes whether the MPS file is in fixed format or
   * not. Default is true.
   */
  mps_parser_t(mps_data_model_t<i_t, f_t>& problem,
               std::string_view input,
               bool fixed_mps_format = true);

  /** path to the mps file being parsed */
  std::string mps_file{};
  /** whether the MPS file is in fixed format or not */
  bool fixed_mps_format;
  /** name of the problem as found in the MPS file */
  std::string problem_name{};
  /** names of each of the rows (aka constraints or objective) in the LP */
  std::vector<std::string> row_names{};
  /** types of each rows in the LP (excluding the objective) */
  std::vector<RowType> row_types{};
  /** name of the objective */
  std::string objective_name;
  /** names of each of the variables in the LP */
  std::vector<std::string> var_names{};
  /** types of variables 'I' or 'C' */
  std::vector<char> var_types{};
  /** every variable that is part of each row */
  std::vector<std::vector<i_t>> A_indices{};
  /** values of the constraint matrix A */
  std::vector<std::vector<f_t>> A_values{};
  /** values of the RHS of the constraints */
  std::vector<f_t> b_values{};
  /** weights used in the objective */
  std::vector<f_t> c_values{};
  /** scaling factor used in the objective */
  f_t objective_scaling_factor_value{1};
  /** offset factor used in the objective */
  f_t objective_offset_value{0};
  /** weights for the upper bound of variable value */
  std::vector<f_t> variable_upper_bounds{};
  /** weights for the lower bound of variable value */
  std::vector<f_t> variable_lower_bounds{};
  /** ranges values for each constraint */
  std::vector<f_t> ranges_values{};
  /** Objection function sense (maximize of minimize) */
  bool maximize{false};

  // QPS-specific data for quadratic programming
  /** Quadratic objective matrix entries */
  coo_entries_t<i_t, f_t> quadobj_entries{};
  coo_entries_t<i_t, f_t> qmatrix_entries{};

 private:
  bool inside_rows_{false};
  bool inside_columns_{false};
  bool inside_rhs_{false};
  bool inside_bounds_{false};
  bool inside_ranges_{false};
  bool inside_objsense_{false};
  bool inside_intcapture_{false};
  bool inside_objname_{false};
  // QPS-specific parsing states
  bool inside_quadobj_{false};
  bool inside_qmatrix_{false};
  bool inside_qcmatrix_{false};

  /** (free-format) QCMATRIX: finalized blocks (row id + triples) */
  struct qcmatrix_raw_block_t {
    i_t constraint_row_id{};
    coo_entries_t<i_t, f_t> entries{};
  };
  std::vector<qcmatrix_raw_block_t> qcmatrix_blocks_{};
  /** Triples for the QCMATRIX block currently being read (-1 row id means none) */
  i_t qcmatrix_active_row_id_{-1};
  coo_entries_t<i_t, f_t> qcmatrix_current_entries_{};
  /** Reused across QCMATRIX blocks by flush_qcmatrix_block(). */
  coo_canonicalization_scratch_t<i_t, f_t> qcmatrix_scratch_{};

  std::unordered_set<std::string> encountered_sections{};
  std::unordered_map<std::string, i_t> row_names_map{};
  std::unordered_map<std::string, i_t> var_names_map{};
  std::unordered_set<std::string> ignored_objective_names{};
  std::unordered_set<i_t> bounds_defined_for_var_id{};
  i_t multiobj_row_count{0};
  i_t bound_warning_count{0};
  std::unordered_set<i_t> lower_bounds_defined_for_var_id{};
  std::unordered_set<i_t> upper_bounds_defined_for_var_id{};
  static constexpr f_t unset_range_value = std::numeric_limits<f_t>::infinity();

  void fill_problem(mps_data_model_t<i_t, f_t>& problem);
  void parse_string(char* buf);
  void parse_rows(std::string_view line);
  void parse_columns(std::string_view line);
  i_t parse_column_var_name(std::string_view line);
  std::tuple<std::string_view, std::string_view, i_t> parse_row_name_and_num(std::string_view line,
                                                                             i_t start);
  void insert_row_name_and_value(std::string_view line,
                                 std::string_view row_name,
                                 std::string_view num,
                                 i_t var_id);
  void parse_column_row_and_value(std::string_view line, i_t pos);
  i_t read_row_and_value(std::string_view line, i_t start, i_t var_id, bool optional_pair);
  void parse_rhs(std::string_view line);
  template <bool bounds_or_ranges = false, int fixed_length = 12>
  f_t get_numerical_bound(std::string_view line, i_t& start);
  void skip_ignored_bound_value(std::string_view line, const char* bound_type, i_t& start);
  i_t read_rhs_row_and_value(std::string_view line, i_t start, bool optional_pair);
  void parse_bounds(std::string_view line);
  void parse_objsense(std::string_view line);
  void parse_objname(std::string_view line);
  void read_bound_and_value(std::string_view line, BoundType type, i_t var_id, i_t& start);
  void parse_ranges(std::string_view line);
  i_t insert_range_value(std::string_view line, bool optional_pair, bool skip_range = true);

  // QPS-specific parsing methods
  void parse_quad(std::string_view line, bool is_quadobj);

  // QCMATRIX-specific parsing methods
  void flush_qcmatrix_block();
  void parse_qcmatrix_header(std::string_view line);
  void parse_qcmatrix_data(std::string_view line);

};  // class mps_parser_t

}  // namespace cuopt::mathematical_optimization::io
