/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/export.hpp>
#include <cuopt/mathematical_optimization/io/mps_writer.hpp>

#include <cuopt/mathematical_optimization/io/data_model_view.hpp>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <mps_parser_internal.hpp>
#include <utilities/error.hpp>
#include <utilities/sparse_matrix_helpers.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <unordered_set>
#include <vector>

namespace cuopt::mathematical_optimization::io {

namespace {

template <typename f_t>
char linear_row_type_from_bounds(f_t cl, f_t cu)
{
  if (cl == cu) { return 'E'; }
  if (std::isinf(cu)) { return 'G'; }
  return 'L';
}

}  // namespace

template <typename i_t, typename f_t>
mps_writer_t<i_t, f_t>::mps_writer_t(const data_model_view_t<i_t, f_t>& problem) : problem_(problem)
{
}

template <typename i_t, typename f_t>
data_model_view_t<i_t, f_t> mps_writer_t<i_t, f_t>::create_view(
  const mps_data_model_t<i_t, f_t>& model)
{
  data_model_view_t<i_t, f_t> view;

  // Set basic data
  view.set_maximize(model.get_sense());

  // Constraint matrix
  const auto& A_values  = model.get_constraint_matrix_values();
  const auto& A_indices = model.get_constraint_matrix_indices();
  const auto& A_offsets = model.get_constraint_matrix_offsets();
  if (!A_offsets.empty()) {
    view.set_csr_constraint_matrix(A_values.data(),
                                   static_cast<i_t>(A_values.size()),
                                   A_indices.data(),
                                   static_cast<i_t>(A_indices.size()),
                                   A_offsets.data(),
                                   static_cast<i_t>(A_offsets.size()));
  }

  // Constraint bounds
  const auto& b = model.get_constraint_bounds();
  if (!b.empty()) { view.set_constraint_bounds(b.data(), static_cast<i_t>(b.size())); }

  // Objective coefficients
  const auto& c = model.get_objective_coefficients();
  if (!c.empty()) { view.set_objective_coefficients(c.data(), static_cast<i_t>(c.size())); }

  view.set_objective_scaling_factor(model.get_objective_scaling_factor());
  view.set_objective_offset(model.get_objective_offset());

  // Variable bounds
  const auto& lb = model.get_variable_lower_bounds();
  const auto& ub = model.get_variable_upper_bounds();
  if (!lb.empty()) { view.set_variable_lower_bounds(lb.data(), static_cast<i_t>(lb.size())); }
  if (!ub.empty()) { view.set_variable_upper_bounds(ub.data(), static_cast<i_t>(ub.size())); }

  // Variable types
  const auto& var_types = model.get_variable_types();
  if (!var_types.empty()) {
    view.set_variable_types(var_types.data(), static_cast<i_t>(var_types.size()));
  }

  // Row types
  const auto& row_types = model.get_row_types();
  if (!row_types.empty()) {
    view.set_row_types(row_types.data(), static_cast<i_t>(row_types.size()));
  }

  // Constraint bounds (lower/upper)
  const auto& cl = model.get_constraint_lower_bounds();
  const auto& cu = model.get_constraint_upper_bounds();
  if (!cl.empty()) { view.set_constraint_lower_bounds(cl.data(), static_cast<i_t>(cl.size())); }
  if (!cu.empty()) { view.set_constraint_upper_bounds(cu.data(), static_cast<i_t>(cu.size())); }

  // Names
  view.set_problem_name(model.get_problem_name());
  view.set_objective_name(model.get_objective_name());
  view.set_variable_names(model.get_variable_names());
  view.set_row_names(model.get_row_names());

  // Quadratic objective
  const auto& Q_values  = model.get_quadratic_objective_values();
  const auto& Q_indices = model.get_quadratic_objective_indices();
  const auto& Q_offsets = model.get_quadratic_objective_offsets();
  if (!Q_values.empty()) {
    view.set_quadratic_objective_matrix(Q_values.data(),
                                        static_cast<i_t>(Q_values.size()),
                                        Q_indices.data(),
                                        static_cast<i_t>(Q_indices.size()),
                                        Q_offsets.data(),
                                        static_cast<i_t>(Q_offsets.size()));
  }

  if (model.has_quadratic_constraints()) {
    view.set_quadratic_constraints(
      std::vector<typename mps_data_model_t<i_t, f_t>::quadratic_constraint_t>(
        model.get_quadratic_constraints()));
  }

  return view;
}

template <typename i_t, typename f_t>
mps_writer_t<i_t, f_t>::mps_writer_t(const mps_data_model_t<i_t, f_t>& problem)
  : owned_view_(std::make_unique<data_model_view_t<i_t, f_t>>(create_view(problem))),
    problem_(*owned_view_)
{
}

template <typename i_t, typename f_t>
void mps_writer_t<i_t, f_t>::write(const std::string& mps_file_path)
{
  i_t n_variables = problem_.get_variable_lower_bounds().size();
  i_t n_constraints;
  if (problem_.get_constraint_bounds().size() > 0)
    n_constraints = problem_.get_constraint_bounds().size();
  else
    n_constraints = problem_.get_constraint_lower_bounds().size();
  const auto& A_offsets = problem_.get_constraint_matrix_offsets();
  mps_parser_expects(A_offsets.size() == static_cast<size_t>(n_constraints) + 1 ||
                       (n_constraints == 0 && A_offsets.empty()),
                     error_type_t::ValidationError,
                     "Constraint matrix offsets must have one entry per row plus one");
  const auto& quadratic_constraints = problem_.get_quadratic_constraints();
  const i_t n_quadratic_constraints = static_cast<i_t>(quadratic_constraints.size());

  // Validate every variable index before opening the file, so that a rejected model never truncates
  // or partially overwrites an existing file.
  const auto is_variable = [n_variables](i_t j) { return j >= 0 && j < n_variables; };
  const auto A_indices   = problem_.get_constraint_matrix_indices();
  mps_parser_expects(
    std::all_of(A_indices.data(), A_indices.data() + A_indices.size(), is_variable),
    error_type_t::ValidationError,
    "Constraint matrix has a column index out of range");
  if (problem_.has_quadratic_objective() && problem_.get_quadratic_objective_values().size() > 0) {
    const auto Q_indices = problem_.get_quadratic_objective_indices();
    const auto Q_offsets = problem_.get_quadratic_objective_offsets();
    const size_t q_rows  = Q_offsets.size() == 0 ? 0 : Q_offsets.size() - 1;
    mps_parser_expects(q_rows <= static_cast<size_t>(n_variables),
                       error_type_t::ValidationError,
                       "Quadratic objective matrix has more rows than there are variables");
    const i_t n_cols = problem_.is_Q_symmetrized() ? n_variables : static_cast<i_t>(q_rows);
    mps_parser_expects(std::all_of(Q_indices.data(),
                                   Q_indices.data() + Q_indices.size(),
                                   [n_cols](i_t j) { return j >= 0 && j < n_cols; }),
                       error_type_t::ValidationError,
                       "Quadratic objective matrix has a column index out of range");
  }
  for (const auto& qc : quadratic_constraints) {
    mps_parser_expects(std::all_of(qc.linear_indices.begin(), qc.linear_indices.end(), is_variable),
                       error_type_t::ValidationError,
                       "Quadratic constraint has a linear variable index out of range");
    mps_parser_expects(std::all_of(qc.rows.begin(), qc.rows.end(), is_variable) &&
                         std::all_of(qc.cols.begin(), qc.cols.end(), is_variable),
                       error_type_t::ValidationError,
                       "Quadratic constraint matrix has a variable index out of range");
  }

  std::ofstream mps_file(mps_file_path);

  mps_parser_expects(mps_file.is_open(),
                     error_type_t::ValidationError,
                     "Error creating output MPS file! Given path: %s",
                     mps_file_path.c_str());

  std::vector<f_t> objective_coefficients(problem_.get_objective_coefficients().size());
  std::vector<f_t> constraint_lower_bounds(n_constraints);
  std::vector<f_t> constraint_upper_bounds(n_constraints);
  std::vector<f_t> constraint_bounds(problem_.get_constraint_bounds().size());
  std::vector<f_t> variable_lower_bounds(problem_.get_variable_lower_bounds().size());
  std::vector<f_t> variable_upper_bounds(problem_.get_variable_upper_bounds().size());
  // Default unset variable types to continuous ('C'); API models often omit set_variable_types.
  std::vector<char> variable_types(static_cast<size_t>(n_variables), 'C');
  {
    const auto& src_types = problem_.get_variable_types();
    const size_t n_copy   = std::min(src_types.size(), variable_types.size());
    for (size_t j = 0; j < n_copy; ++j) {
      variable_types[j] = src_types[j];
    }
  }
  std::vector<char> row_types(problem_.get_row_types().size());
  std::vector<i_t> constraint_matrix_offsets(problem_.get_constraint_matrix_offsets().size());
  std::vector<i_t> constraint_matrix_indices(problem_.get_constraint_matrix_indices().size());
  std::vector<f_t> constraint_matrix_values(problem_.get_constraint_matrix_values().size());

  std::copy(
    problem_.get_objective_coefficients().data(),
    problem_.get_objective_coefficients().data() + problem_.get_objective_coefficients().size(),
    objective_coefficients.data());
  std::copy(problem_.get_constraint_bounds().data(),
            problem_.get_constraint_bounds().data() + problem_.get_constraint_bounds().size(),
            constraint_bounds.data());
  std::copy(
    problem_.get_variable_lower_bounds().data(),
    problem_.get_variable_lower_bounds().data() + problem_.get_variable_lower_bounds().size(),
    variable_lower_bounds.data());
  std::copy(
    problem_.get_variable_upper_bounds().data(),
    problem_.get_variable_upper_bounds().data() + problem_.get_variable_upper_bounds().size(),
    variable_upper_bounds.data());
  std::copy(problem_.get_row_types().data(),
            problem_.get_row_types().data() + problem_.get_row_types().size(),
            row_types.data());
  std::copy(problem_.get_constraint_matrix_offsets().data(),
            problem_.get_constraint_matrix_offsets().data() +
              problem_.get_constraint_matrix_offsets().size(),
            constraint_matrix_offsets.data());
  std::copy(problem_.get_constraint_matrix_indices().data(),
            problem_.get_constraint_matrix_indices().data() +
              problem_.get_constraint_matrix_indices().size(),
            constraint_matrix_indices.data());
  std::copy(
    problem_.get_constraint_matrix_values().data(),
    problem_.get_constraint_matrix_values().data() + problem_.get_constraint_matrix_values().size(),
    constraint_matrix_values.data());

  if (problem_.get_constraint_lower_bounds().size() == 0 ||
      problem_.get_constraint_upper_bounds().size() == 0) {
    for (size_t i = 0; i < (size_t)n_constraints; i++) {
      constraint_lower_bounds[i] = constraint_bounds[i];
      constraint_upper_bounds[i] = constraint_bounds[i];
      if (row_types[i] == 'L') {
        constraint_lower_bounds[i] = -std::numeric_limits<f_t>::infinity();
      } else if (row_types[i] == 'G') {
        constraint_upper_bounds[i] = std::numeric_limits<f_t>::infinity();
      }
    }
  } else {
    std::copy(
      problem_.get_constraint_lower_bounds().data(),
      problem_.get_constraint_lower_bounds().data() + problem_.get_constraint_lower_bounds().size(),
      constraint_lower_bounds.data());
    std::copy(
      problem_.get_constraint_upper_bounds().data(),
      problem_.get_constraint_upper_bounds().data() + problem_.get_constraint_upper_bounds().size(),
      constraint_upper_bounds.data());
  }

  // save coefficients with full precision
  mps_file << std::setprecision(std::numeric_limits<f_t>::max_digits10);

  const std::string& pname = problem_.get_problem_name();
  mps_file << "NAME          " << (pname.empty() ? "cuopt" : pname) << "\n";

  if (problem_.get_sense()) { mps_file << "OBJSENSE\n MAXIMIZE\n"; }

  // Missing or empty names fall back to R<k> / C<j> / QC<q>. A fallback is made unique against
  // every other row (or column) name so the reader cannot mistake one for another or for the
  // objective, e.g. a user row that is already called "R1".
  std::vector<std::string> linear_row_names(static_cast<size_t>(n_constraints));
  std::vector<std::string> quadratic_row_names(quadratic_constraints.size());
  {
    std::unordered_set<std::string> used_names;
    used_names.insert(problem_.get_objective_name().empty() ? "OBJ"
                                                            : problem_.get_objective_name());
    for (size_t k = 0; k < linear_row_names.size(); ++k) {
      if (k < problem_.get_row_names().size() && !problem_.get_row_names()[k].empty()) {
        linear_row_names[k] = problem_.get_row_names()[k];
        used_names.insert(linear_row_names[k]);
      }
    }
    for (const auto& qc : quadratic_constraints) {
      if (!qc.constraint_row_name.empty()) { used_names.insert(qc.constraint_row_name); }
    }
    for (size_t k = 0; k < linear_row_names.size(); ++k) {
      if (!linear_row_names[k].empty()) { continue; }
      std::string name = "R" + std::to_string(k);
      while (used_names.count(name) != 0) {
        name += "_";
      }
      used_names.insert(name);
      linear_row_names[k] = std::move(name);
    }
    for (size_t q = 0; q < quadratic_constraints.size(); ++q) {
      std::string name = quadratic_constraints[q].constraint_row_name;
      if (name.empty()) {
        name = "QC" + std::to_string(q);
        while (used_names.count(name) != 0) {
          name += "_";
        }
        used_names.insert(name);
      }
      quadratic_row_names[q] = std::move(name);
    }
  }
  std::vector<std::string> column_names(static_cast<size_t>(n_variables));
  {
    std::unordered_set<std::string> used_names;
    for (size_t j = 0; j < column_names.size(); ++j) {
      if (j < problem_.get_variable_names().size() && !problem_.get_variable_names()[j].empty()) {
        column_names[j] = problem_.get_variable_names()[j];
        used_names.insert(column_names[j]);
      }
    }
    for (size_t j = 0; j < column_names.size(); ++j) {
      if (!column_names[j].empty()) { continue; }
      std::string name = "C" + std::to_string(j);
      while (used_names.count(name) != 0) {
        name += "_";
      }
      used_names.insert(name);
      column_names[j] = std::move(name);
    }
  }

  // ROWS section
  mps_file << "ROWS\n";
  mps_file << " N  "
           << (problem_.get_objective_name().empty() ? "OBJ" : problem_.get_objective_name())
           << "\n";
  for (size_t k = 0; k < static_cast<size_t>(n_constraints); ++k) {
    const std::string& row_name = linear_row_names[k];
    char const type =
      linear_row_type_from_bounds(constraint_lower_bounds[k], constraint_upper_bounds[k]);
    mps_file << " " << type << "  " << row_name << "\n";
  }
  for (size_t q = 0; q < quadratic_constraints.size(); ++q) {
    const auto& qc              = quadratic_constraints[q];
    const std::string& row_name = quadratic_row_names[q];
    char const type             = qc.constraint_row_type;
    mps_file << " " << type << "  " << row_name << "\n";
  }

  // COLUMNS section
  mps_file << "COLUMNS\n";

  // Keep a single integer section marker by going over constraints twice and writing out
  // integral/nonintegral nonzeros ordered map
  std::vector<bool> var_in_constraint(n_variables, false);
  std::map<i_t, std::vector<std::pair<i_t, f_t>>> integral_col_nnzs;
  std::map<i_t, std::vector<std::pair<i_t, f_t>>> continuous_col_nnzs;

  // iterate over the constraint matrix and add the nonzeros to the integral and continuous col_nnzs
  // maps
  for (size_t csr_row = 0; csr_row < (size_t)n_constraints; csr_row++) {
    const i_t row_id = static_cast<i_t>(csr_row);
    for (size_t k = (size_t)constraint_matrix_offsets[csr_row];
         k < (size_t)constraint_matrix_offsets[csr_row + 1];
         k++) {
      size_t var = (size_t)constraint_matrix_indices[k];
      if (variable_types[var] == 'I') {
        integral_col_nnzs[var].emplace_back(row_id, constraint_matrix_values[k]);
      } else {
        continuous_col_nnzs[var].emplace_back(row_id, constraint_matrix_values[k]);
      }
      var_in_constraint[var] = true;
    }
  }

  // Quadratic constraint rows omit linear coefficients from global A; add them from QC bundles.
  // QP/QCQP models are continuous-only (no integer variables).
  if (problem_.has_quadratic_constraints()) {
    for (size_t q = 0; q < quadratic_constraints.size(); ++q) {
      const auto& qc      = quadratic_constraints[q];
      const size_t row_id = n_constraints + q;
      for (size_t t = 0; t < qc.linear_indices.size(); ++t) {
        i_t var = qc.linear_indices[t];
        f_t val = qc.linear_values[t];
        continuous_col_nnzs[var].emplace_back(row_id, val);
        var_in_constraint[var] = true;
      }
    }
  }

  // Record and explicitely declared variables not contained in any constraint.
  std::vector<i_t> orphan_continuous_vars;
  std::vector<i_t> orphan_integer_vars;
  for (i_t var = 0; var < n_variables; ++var) {
    if (!var_in_constraint[var]) {
      if (variable_types[var] == 'I') {
        orphan_integer_vars.push_back(var);
      } else {
        orphan_continuous_vars.push_back(var);
      }
    }
  }

  for (size_t is_integral = 0; is_integral < 2; is_integral++) {
    auto& col_map     = is_integral ? integral_col_nnzs : continuous_col_nnzs;
    auto& orphan_vars = is_integral ? orphan_integer_vars : orphan_continuous_vars;
    if (is_integral) mps_file << "    MARK0001  'MARKER'                 'INTORG'\n";
    for (auto& var_id : orphan_vars) {
      const std::string& col_name = column_names[var_id];
      // Write that column even if it is orphan as has a zero objective coefficient.
      // Some tools require variables to be declared in "COLUMNS" before any "BOUNDS" statements.
      mps_file << "    " << col_name << " "
               << (problem_.get_objective_name().empty() ? "OBJ" : problem_.get_objective_name())
               << " " << objective_coefficients[var_id] << "\n";
    }
    for (auto& [var_id, nnzs] : col_map) {
      const std::string& col_name = column_names[var_id];
      for (auto& nnz : nnzs) {
        std::string row_name;
        if (nnz.first < static_cast<size_t>(n_constraints)) {
          // Linear rows: do not use row-name count here—names are optional; row id is 0..m-1.
          row_name = linear_row_names[nnz.first];
        } else if (nnz.first < static_cast<size_t>(n_constraints) + quadratic_constraints.size()) {
          const size_t q = nnz.first - static_cast<size_t>(n_constraints);
          row_name       = quadratic_row_names[q];
        } else {
          row_name = "R" + std::to_string(nnz.first);
        }
        mps_file << "    " << col_name << " " << row_name << " " << nnz.second << "\n";
      }
      // Write objective coefficients
      if (objective_coefficients[var_id] != 0.0) {
        mps_file << "    " << col_name << " "
                 << (problem_.get_objective_name().empty() ? "OBJ" : problem_.get_objective_name())
                 << " " << objective_coefficients[var_id] << "\n";
      }
    }
    if (is_integral) mps_file << "    MARK0001  'MARKER'                 'INTEND'\n";
  }

  // RHS section
  mps_file << "RHS\n";
  for (size_t k = 0; k < static_cast<size_t>(n_constraints); ++k) {
    const std::string& row_name = linear_row_names[k];
    // Match the sense emitted in ROWS, including L rows with a finite range.
    char const type =
      linear_row_type_from_bounds(constraint_lower_bounds[k], constraint_upper_bounds[k]);
    f_t const rhs = type == 'L' ? constraint_upper_bounds[k] : constraint_lower_bounds[k];
    if (std::isfinite(rhs) && rhs != 0.0) {
      mps_file << "    RHS1      " << row_name << " " << rhs << "\n";
    }
  }
  for (size_t q = 0; q < quadratic_constraints.size(); ++q) {
    const auto& qc              = quadratic_constraints[q];
    const std::string& row_name = quadratic_row_names[q];
    const f_t rhs               = qc.rhs_value;
    if (std::isfinite(rhs) && rhs != 0.0) {
      mps_file << "    RHS1      " << row_name << " " << rhs << "\n";
    }
  }
  if (std::isfinite(problem_.get_objective_offset()) && problem_.get_objective_offset() != 0.0) {
    mps_file << "    RHS1      "
             << (problem_.get_objective_name().empty() ? "OBJ" : problem_.get_objective_name())
             << " " << -problem_.get_objective_offset() << "\n";
  }

  // RANGES section if needed
  bool has_ranges = false;
  for (size_t i = 0; i < (size_t)n_constraints; i++) {
    if (constraint_lower_bounds[i] != -std::numeric_limits<f_t>::infinity() &&
        constraint_upper_bounds[i] != std::numeric_limits<f_t>::infinity() &&
        constraint_lower_bounds[i] != constraint_upper_bounds[i]) {
      if (!has_ranges) {
        mps_file << "RANGES\n";
        has_ranges = true;
      }
      const std::string& row_name = linear_row_names[i];
      mps_file << "    RNG1      " << row_name << " "
               << (constraint_upper_bounds[i] - constraint_lower_bounds[i]) << "\n";
    }
  }

  // BOUNDS section
  mps_file << "BOUNDS\n";
  for (size_t j = 0; j < (size_t)n_variables; j++) {
    const std::string& col_name = column_names[j];
    std::string lower_bound_str = variable_types[j] == 'I' ? "LI" : "LO";
    std::string upper_bound_str = variable_types[j] == 'I' ? "UI" : "UP";

    if (variable_lower_bounds[j] == -std::numeric_limits<f_t>::infinity() &&
        variable_upper_bounds[j] == std::numeric_limits<f_t>::infinity()) {
      mps_file << " FR BOUND1    " << col_name << "\n";
    }
    // Ambiguity exists in the spec about the case where upper_bound == 0 and lower_bound == 0, and
    // only UP is specified. Handle fixed variables explicitely to avoid this pitfall.
    else if (variable_lower_bounds[j] == variable_upper_bounds[j]) {
      mps_file << " FX BOUND1    " << col_name << " " << variable_lower_bounds[j] << "\n";
    } else {
      if (variable_lower_bounds[j] != 0.0) {
        if (variable_lower_bounds[j] == -std::numeric_limits<f_t>::infinity()) {
          mps_file << " MI BOUND1    " << col_name << "\n";
        } else {
          mps_file << " " << lower_bound_str << " BOUND1    " << col_name << " "
                   << variable_lower_bounds[j] << "\n";
        }
      }
      // Integer variables get different default bounds compared to continuous variables
      if (variable_upper_bounds[j] != std::numeric_limits<f_t>::infinity() ||
          variable_types[j] == 'I') {
        mps_file << " " << upper_bound_str << " BOUND1    " << col_name << " "
                 << variable_upper_bounds[j] << "\n";
      }
    }
  }

  // QUADOBJ section for quadratic objective terms (if present)
  // MPS format: QUADOBJ stores upper triangular elements (row <= col)
  // MPS uses (1/2) x^T H x, cuOpt uses x^T Q x
  // For equivalence: H[i,j] = Q[i,j] + Q[j,i] (works for both diagonal and off-diagonal)
  // We symmetrize Q first (H = Q + Q^T), then extract upper triangular
  if (problem_.has_quadratic_objective()) {
    auto Q_values_span  = problem_.get_quadratic_objective_values();
    auto Q_indices_span = problem_.get_quadratic_objective_indices();
    auto Q_offsets_span = problem_.get_quadratic_objective_offsets();

    // Copy span data to local vectors for indexed access
    std::vector<f_t> Q_values(Q_values_span.data(), Q_values_span.data() + Q_values_span.size());
    std::vector<i_t> Q_indices(Q_indices_span.data(),
                               Q_indices_span.data() + Q_indices_span.size());
    std::vector<i_t> Q_offsets(Q_offsets_span.data(),
                               Q_offsets_span.data() + Q_offsets_span.size());

    if (Q_values.size() > 0) {
      // Symmetrize Q: compute H = Q + Q^T
      std::vector<f_t> H_values;
      std::vector<i_t> H_indices;
      std::vector<i_t> H_offsets;

      if (problem_.is_Q_symmetrized()) {
        H_values  = std::move(Q_values);
        H_indices = std::move(Q_indices);
        H_offsets = std::move(Q_offsets);
      } else {
        cuopt::symmetrize_csr<i_t, f_t>(
          Q_values, Q_indices, Q_offsets, H_values, H_indices, H_offsets);
      }

      i_t n_rows = static_cast<i_t>(H_offsets.size()) - 1;

      mps_file << "QUADOBJ\n";

      // Write upper triangular entries from symmetric H
      for (i_t i = 0; i < n_rows; ++i) {
        std::string row_name = column_names[i];

        for (i_t p = H_offsets[i]; p < H_offsets[i + 1]; ++p) {
          i_t j = H_indices[p];
          f_t v = H_values[p];

          // Only write upper triangular (i <= j)
          if (i <= j && v != f_t(0)) {
            std::string col_name = column_names[j];
            mps_file << "    " << row_name << " " << col_name << " " << v << "\n";
          }
        }
      }
    }
  }

  // QCMATRIX sections for quadratic constraints (QCQP)
  if (problem_.has_quadratic_constraints()) {
    coo_canonicalization_scratch_t<i_t, f_t> qc_scratch;
    size_t qc_index = 0;
    for (const auto& qc : problem_.get_quadratic_constraints()) {
      mps_file << "QCMATRIX   " << quadratic_row_names[qc_index++] << "\n";
      typename mps_data_model_t<i_t, f_t>::quadratic_constraint_t qc_canon = qc;
      canonicalize_coo_matrix(qc_canon.rows, qc_canon.cols, qc_canon.vals, qc_scratch);
      const i_t nnz = static_cast<i_t>(qc_canon.vals.size());
      for (i_t p = 0; p < nnz; ++p) {
        const i_t i              = qc_canon.rows[p];
        const i_t j              = qc_canon.cols[p];
        f_t v                    = qc_canon.vals[p];
        std::string row_var_name = column_names[i];
        std::string col_var_name = column_names[j];
        if (v != 0) {
          if (i != j) {
            // MPS QCMATRIX uses symmetric halves for cross terms.
            const f_t half = v / f_t(2);
            mps_file << "    " << row_var_name << " " << col_var_name << " " << half << "\n";
            mps_file << "    " << col_var_name << " " << row_var_name << " " << half << "\n";
          } else {
            mps_file << "    " << row_var_name << " " << col_var_name << " " << v << "\n";
          }
        }
      }
    }
  }

  mps_file << "ENDATA\n";
  mps_file.close();
}

template class CUOPT_EXPORT mps_writer_t<int, float>;
template class CUOPT_EXPORT mps_writer_t<int, double>;

}  // namespace cuopt::mathematical_optimization::io
