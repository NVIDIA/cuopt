/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

/**
 * Builds small unconstrained QPs as optimization_problem_t, writes MPS via write_to_file, and
 * checks QUADOBJ coefficients against the symmetric Hessian H = Q + Q^T stored internally (MPS uses
 * (1/2) x^T H x for the quadratic part).
 */

#include <utilities/common_utils.hpp>

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/io/mps_writer.hpp>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/optimization_problem.hpp>
#include <cuopt/mathematical_optimization/optimization_problem_interface.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

struct temp_mps_file_guard_t {
  explicit temp_mps_file_guard_t(std::string p) : path(std::move(p)) {}
  std::string path;
  ~temp_mps_file_guard_t()
  {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

std::string read_entire_file(std::string const& file_path)
{
  std::ifstream in(file_path);
  if (!in) { return {}; }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

/** Text between the line after "QUADOBJ" and "ENDATA". */
std::string extract_quadobj_body(std::string const& content)
{
  auto pos = content.find("QUADOBJ");
  if (pos == std::string::npos) { return {}; }
  pos = content.find('\n', pos);
  if (pos == std::string::npos) { return {}; }
  ++pos;
  auto const end = content.find("ENDATA", pos);
  if (end == std::string::npos) { return content.substr(pos); }
  return content.substr(pos, end - pos);
}

/** One QUADOBJ line: default variable names are C0, C1, ... */
struct quadobj_entry_t {
  int row{};
  int col{};
  double value{};
};

bool parse_default_c_index(std::string const& name, int& index_out)
{
  if (name.size() < 2 || name[0] != 'C') { return false; }
  try {
    index_out = std::stoi(name.substr(1));
    return true;
  } catch (...) {
    return false;
  }
}

std::vector<quadobj_entry_t> parse_quadobj_entries(std::string const& quad_body)
{
  std::vector<quadobj_entry_t> entries;
  std::istringstream stream(quad_body);
  std::string line;
  while (std::getline(stream, line)) {
    if (line.empty()) { continue; }
    std::istringstream ls(line);
    std::string row_name;
    std::string col_name;
    if (!(ls >> row_name >> col_name)) { continue; }
    std::string tok;
    std::string last;
    while (ls >> tok) {
      last = tok;
    }
    if (last.empty()) { continue; }
    char* endptr   = nullptr;
    double const v = std::strtod(last.c_str(), &endptr);
    if (endptr == last.c_str()) { continue; }
    int row = 0;
    int col = 0;
    if (!parse_default_c_index(row_name, row) || !parse_default_c_index(col_name, col)) {
      continue;
    }
    entries.push_back({row, col, v});
  }
  return entries;
}

void sort_quadobj_entries_lex(std::vector<quadobj_entry_t>& entries)
{
  std::sort(entries.begin(), entries.end(), [](quadobj_entry_t const& a, quadobj_entry_t const& b) {
    return std::tie(a.row, a.col) < std::tie(b.row, b.col);
  });
}

/** Two-variable QP with no constraints (same pattern as no_constraints.cu). */
template <typename Op>
void setup_two_var_unconstrained_qp(Op& op)
{
  double A_values_host[] = {};
  int A_indices_host[]   = {};
  int A_offsets_host[]   = {0};
  op.set_csr_constraint_matrix(A_values_host, 0, A_indices_host, 0, A_offsets_host, 1);

  double lb_host[] = {0.0, 0.0};
  double ub_host[] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
  op.set_variable_lower_bounds(lb_host, 2);
  op.set_variable_upper_bounds(ub_host, 2);

  cuopt::mathematical_optimization::var_t const var_types_host[] = {
    cuopt::mathematical_optimization::var_t::CONTINUOUS,
    cuopt::mathematical_optimization::var_t::CONTINUOUS};
  op.set_variable_types(var_types_host, 2);

  double c_host[] = {0.0, 0.0};
  op.set_objective_coefficients(c_host, 2);
}

/** Three-variable unconstrained QP; same structure as the 2-variable helper. */
template <typename Op>
void setup_three_var_unconstrained_qp(Op& op)
{
  double A_values_host[] = {};
  int A_indices_host[]   = {};
  int A_offsets_host[]   = {0};
  op.set_csr_constraint_matrix(A_values_host, 0, A_indices_host, 0, A_offsets_host, 1);

  double lb_host[] = {0.0, 0.0, 0.0};
  double ub_host[] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
  op.set_variable_lower_bounds(lb_host, 3);
  op.set_variable_upper_bounds(ub_host, 3);

  cuopt::mathematical_optimization::var_t const var_types_host[] = {
    cuopt::mathematical_optimization::var_t::CONTINUOUS,
    cuopt::mathematical_optimization::var_t::CONTINUOUS,
    cuopt::mathematical_optimization::var_t::CONTINUOUS};
  op.set_variable_types(var_types_host, 3);

  double c_host[] = {0.0, 0.0, 0.0};
  op.set_objective_coefficients(c_host, 3);
}

}  // namespace

namespace cuopt::mathematical_optimization {

TEST(mps_writer_op, write_to_mps_diagonal_qp_quadobj_matches_symmetrized_hessian)
{
  raft::handle_t handle;

  // minimize x1^2 + x2^2  =>  Q = diag(1,1) in CSR; symmetrized H = Q + Q^T has H_ii = 2.
  auto op = optimization_problem_t<int, double>(&handle);
  setup_two_var_unconstrained_qp(op);

  double Q_values_host[] = {1.0, 1.0};
  int Q_indices_host[]   = {0, 1};
  int Q_offsets_host[]   = {0, 1, 2};
  op.set_quadratic_objective_matrix(Q_values_host, 2, Q_indices_host, 2, Q_offsets_host, 3);

  std::string const path = std::string(::testing::TempDir()) + "qp_diag_write.mps";
  temp_mps_file_guard_t guard(path);
  op.write_to_file(path, file_format_t::mps);

  std::string const content = read_entire_file(path);
  ASSERT_FALSE(content.empty()) << "MPS file was empty or could not be read";

  std::string const quad_body = extract_quadobj_body(content);
  ASSERT_FALSE(quad_body.empty()) << "No QUADOBJ section in:\n" << content;

  auto entries = parse_quadobj_entries(quad_body);
  ASSERT_EQ(entries.size(), 2u)
    << "Expected two upper-triangular QUADOBJ entries for 2x2 diagonal H";
  sort_quadobj_entries_lex(entries);

  EXPECT_EQ(entries[0].row, 0);
  EXPECT_EQ(entries[0].col, 0);
  EXPECT_NEAR(entries[0].value, 2.0, 1e-9);
  EXPECT_EQ(entries[1].row, 1);
  EXPECT_EQ(entries[1].col, 1);
  EXPECT_NEAR(entries[1].value, 2.0, 1e-9);
}

TEST(mps_writer_op, write_to_mps_nonsymmetric_Q_quadobj_matches_Q_plus_Q_transpose)
{
  raft::handle_t handle;

  // Non-symmetric 3x3 Q; zeros at (0,2) and (2,0) omitted from CSR.
  // Dense Q:
  //   [ 1  2  0 ]
  //   [ 3  4  5 ]
  //   [ 0  7  8 ]
  // H = Q + Q^T has upper-triangle nonzeros 2, 5, 8, 12, 16 (H(0,2)=0 is not written to QUADOBJ).
  auto op = optimization_problem_t<int, double>(&handle);
  setup_three_var_unconstrained_qp(op);

  double Q_values_host[] = {1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0};
  int Q_indices_host[]   = {0, 1, 0, 1, 2, 1, 2};
  int Q_offsets_host[]   = {0, 2, 5, 7};
  op.set_quadratic_objective_matrix(Q_values_host, 7, Q_indices_host, 7, Q_offsets_host, 4);

  std::string const path = std::string(::testing::TempDir()) + "qp_nonsym_sparse_write.mps";
  temp_mps_file_guard_t guard(path);
  op.write_to_file(path, file_format_t::mps);

  std::string const content = read_entire_file(path);
  ASSERT_FALSE(content.empty()) << "MPS file was empty or could not be read";

  std::string const quad_body = extract_quadobj_body(content);
  ASSERT_FALSE(quad_body.empty()) << "No QUADOBJ section in:\n" << content;

  auto entries = parse_quadobj_entries(quad_body);
  ASSERT_EQ(entries.size(), 5u)
    << "Expected five nonzero upper-triangular QUADOBJ entries (H(0,2)=0 skipped)";
  sort_quadobj_entries_lex(entries);

  std::vector<quadobj_entry_t> const expected = {
    {0, 0, 2.0},
    {0, 1, 5.0},
    {1, 1, 8.0},
    {1, 2, 12.0},
    {2, 2, 16.0},
  };
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(entries[i].row, expected[i].row) << "entry " << i;
    EXPECT_EQ(entries[i].col, expected[i].col) << "entry " << i;
    EXPECT_NEAR(entries[i].value, expected[i].value, 1e-9) << "entry " << i;
  }
}

TEST(mps_writer_op, write_to_mps_empty_names_get_unique_defaults)
{
  // Empty names are treated like missing ones, and a default never collides with a user name.
  double const inf = std::numeric_limits<double>::infinity();
  raft::handle_t handle;
  auto op                    = optimization_problem_t<int, double>(&handle);
  std::vector<double> values = {1.0, 1.0, 1.0};
  std::vector<int> indices   = {0, 1, 2};
  std::vector<int> offsets   = {0, 1, 2, 3};
  std::vector<double> c      = {1.0, 1.0, 1.0};
  std::vector<double> lb     = {0.0, 0.0, 0.0};
  std::vector<double> ub     = {inf, inf, inf};
  std::vector<double> row_lb = {1.0, 1.0, 1.0};
  std::vector<double> row_ub = {inf, inf, inf};
  op.set_csr_constraint_matrix(
    values.data(), values.size(), indices.data(), indices.size(), offsets.data(), offsets.size());
  op.set_objective_coefficients(c.data(), c.size());
  op.set_variable_lower_bounds(lb.data(), lb.size());
  op.set_variable_upper_bounds(ub.data(), ub.size());
  op.set_constraint_lower_bounds(row_lb.data(), row_lb.size());
  op.set_constraint_upper_bounds(row_ub.data(), row_ub.size());
  op.set_variable_names({"", "C0", ""});
  op.set_row_names({"R1", "", ""});
  std::string const path = std::string(::testing::TempDir()) + "empty_names_unique_defaults.mps";
  temp_mps_file_guard_t guard(path);
  op.write_to_mps(path);
  auto parsed = io::read_mps<int, double>(path);
  EXPECT_EQ(parsed.get_variable_names(), (std::vector<std::string>{"C0_", "C0", "C2"}));
  EXPECT_EQ(parsed.get_row_names(), (std::vector<std::string>{"R1", "R1_", "R2"}));
}

TEST(mps_writer, quadratic_objective_with_default_names_round_trip)
{
  io::mps_data_model_t<int, double> model;
  std::vector<double> const c{1.0, 1.0}, lb{0.0, 0.0}, ub{10.0, 10.0}, q{2.0, 3.0};
  std::vector<int> const indices{0, 1}, offsets{0, 1, 2};
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lb);
  model.set_variable_upper_bounds(ub);
  model.set_quadratic_objective_matrix(q, indices, offsets);
  std::string const path = std::string(::testing::TempDir()) + "quadratic_default_names.mps";
  temp_mps_file_guard_t guard(path);
  io::mps_writer_t<int, double>(model).write(path);
  auto parsed = io::read_mps<int, double>(path);
  EXPECT_EQ(parsed.get_variable_names(), (std::vector<std::string>{"C0", "C1"}));
  // QUADOBJ holds H = Q + Q^T and the reader halves it back to Q
  EXPECT_EQ(parsed.get_quadratic_objective_values(), (std::vector<double>{2.0, 3.0}));
}

TEST(mps_writer, rejects_quadratic_indices_without_a_matching_variable)
{
  std::vector<double> const c{0.0, 0.0}, lb{0.0, 0.0}, ub{10.0, 10.0}, values{2.0, 3.0};
  std::vector<int> const good{0, 1}, too_large{0, 7}, negative{-1, 1}, offsets{0, 1, 2};
  std::string const path = std::string(::testing::TempDir()) + "quadratic_bad_index.mps";
  temp_mps_file_guard_t guard(path);
  auto expect_rejected = [&](bool with_bounds, auto&& add_quadratic_terms) {
    io::mps_data_model_t<int, double> model;
    if (with_bounds) {
      model.set_objective_coefficients(c);
      model.set_variable_lower_bounds(lb);
      model.set_variable_upper_bounds(ub);
    }
    add_quadratic_terms(model);
    EXPECT_THROW((io::mps_writer_t<int, double>(model).write(path)), std::logic_error);
  };
  for (auto const& [with_bounds, indices] :
       {std::pair{true, too_large}, std::pair{true, negative}, std::pair{false, good}}) {
    expect_rejected(with_bounds, [&](auto& model) {
      model.set_quadratic_objective_matrix(values, indices, offsets);
    });
    expect_rejected(with_bounds, [&](auto& model) {
      model.append_quadratic_constraint(0, "", 'L', {}, {}, 5.0, values, indices, good);
    });
  }
}

TEST(mps_writer, rejected_model_leaves_the_target_file_untouched)
{
  std::vector<double> const c{0.0, 0.0}, lb{0.0, 0.0}, ub{10.0, 10.0}, values{2.0, 3.0};
  std::vector<int> const good{0, 1}, too_large{0, 7}, negative{-1, 1}, offsets{0, 2};
  std::string const path = std::string(::testing::TempDir()) + "rejected_model.mps";
  temp_mps_file_guard_t guard(path);
  auto expect_untouched = [&](auto&& add_terms) {
    {
      std::ofstream(path) << "previous content";
    }
    io::mps_data_model_t<int, double> model;
    model.set_objective_coefficients(c);
    model.set_variable_lower_bounds(lb);
    model.set_variable_upper_bounds(ub);
    add_terms(model);
    EXPECT_THROW((io::mps_writer_t<int, double>(model).write(path)), std::logic_error);
    std::ifstream file(path);
    std::string const content{std::istreambuf_iterator<char>(file), {}};
    EXPECT_EQ(content, "previous content");
  };
  for (auto const& indices : {too_large, negative}) {
    // Linear constraint matrix
    expect_untouched([&](auto& model) {
      model.set_csr_constraint_matrix(values, indices, offsets);
      model.set_constraint_lower_bounds(std::vector<double>{0.0});
      model.set_constraint_upper_bounds(std::vector<double>{1.0});
    });
    // Linear part of a quadratic constraint
    expect_untouched([&](auto& model) {
      model.append_quadratic_constraint(0, "", 'L', values, indices, 5.0, values, good, good);
    });
    // Quadratic part of a quadratic constraint
    expect_untouched([&](auto& model) {
      model.append_quadratic_constraint(0, "", 'L', {}, {}, 5.0, values, indices, good);
    });
  }
}

TEST(mps_writer, accepts_a_model_with_empty_index_vectors)
{
  std::vector<double> const c{1.0, 2.0}, lb{0.0, 0.0}, ub{10.0, 10.0};
  std::string const path = std::string(::testing::TempDir()) + "empty_indices_model.mps";
  temp_mps_file_guard_t guard(path);
  io::mps_data_model_t<int, double> model;
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lb);
  model.set_variable_upper_bounds(ub);
  io::mps_writer_t<int, double>(model).write(path);
  auto parsed = io::read_mps<int, double>(path);
  EXPECT_EQ(parsed.get_n_variables(), 2);
  EXPECT_EQ(parsed.get_objective_coefficients(), c);
  EXPECT_EQ(parsed.get_variable_lower_bounds(), lb);
  EXPECT_EQ(parsed.get_variable_upper_bounds(), ub);
}

class MpsWriterBoundsTest : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(MpsWriterBoundsTest, constraint_bounds_round_trip)
{
  auto const [named, with_rhs] = GetParam();
  double const inf             = std::numeric_limits<double>::infinity();
  // Includes positive/negative intervals, zero endpoints, equality and one-sided rows.
  std::vector<double> const lower      = {85.5, -3.0, 0.0, -1.0, 2.0, -inf, 4.0};
  std::vector<double> const upper      = {86.5, -2.0, 1.0, 0.0, 2.0, 3.0, inf};
  std::vector<double> const rhs        = {85.5, -2.0, 0.0, 0.0, 2.0, 3.0, 4.0};
  std::vector<char> const senses       = {'G', 'L', 'E', 'E', 'E', 'L', 'G'};
  std::vector<std::string> const names = {
    "positive", "negative", "zero_lower", "zero_upper", "equal", "upper_only", "lower_only"};
  raft::handle_t handle;
  auto op = optimization_problem_t<int, double>(&handle);
  std::vector<double> values(lower.size(), 1.0);
  std::vector<int> indices(lower.size(), 0);
  std::vector<int> offsets = {0, 1, 2, 3, 4, 5, 6, 7};
  op.set_csr_constraint_matrix(
    values.data(), values.size(), indices.data(), indices.size(), offsets.data(), offsets.size());
  double const c[] = {1.0}, lb[] = {-inf}, ub[] = {inf};
  op.set_objective_coefficients(c, 1);
  op.set_variable_lower_bounds(lb, 1);
  op.set_variable_upper_bounds(ub, 1);
  op.set_constraint_lower_bounds(lower.data(), lower.size());
  op.set_constraint_upper_bounds(upper.data(), upper.size());
  if (with_rhs) {
    op.set_constraint_bounds(rhs.data(), rhs.size());
    op.set_row_types(senses.data(), senses.size());
  }
  if (named) { op.set_row_names(names); }
  std::string const path = std::string(::testing::TempDir()) + "constraint_bounds_round_trip.mps";
  temp_mps_file_guard_t guard(path);
  op.write_to_file(path, file_format_t::mps);
  auto parsed = io::read_mps<int, double>(path);
  EXPECT_EQ(parsed.get_constraint_lower_bounds(), lower);
  EXPECT_EQ(parsed.get_constraint_upper_bounds(), upper);
  if (named) { EXPECT_EQ(parsed.get_row_names(), names); }
}

INSTANTIATE_TEST_SUITE_P(BoundsRepresentations,
                         MpsWriterBoundsTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()),
                         [](const ::testing::TestParamInfo<MpsWriterBoundsTest::ParamType>& info) {
                           return std::string(std::get<0>(info.param) ? "Named" : "DefaultNames") +
                                  (std::get<1>(info.param) ? "WithRhs" : "BoundsOnly");
                         });

}  // namespace cuopt::mathematical_optimization
