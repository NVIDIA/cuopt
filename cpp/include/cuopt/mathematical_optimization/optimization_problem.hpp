/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/export.hpp>
#include <cuopt/mathematical_optimization/optimization_problem_interface.hpp>
#include <cuopt/mathematical_optimization/utilities/internals.hpp>

#include <cuda/stream>
#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cuopt {
namespace CUOPT_EXPORT mathematical_optimization {

// Forward declarations
template <typename i_t, typename f_t>
class pdlp_solver_settings_t;
template <typename i_t, typename f_t>
class mip_solver_settings_t;
template <typename i_t, typename f_t>
class lp_solution_interface_t;
template <typename i_t, typename f_t>
class mip_solution_interface_t;

/**
 * @brief A representation of a linear programming (LP) optimization problem
 *
 * @tparam i_t  Integer type for indices
 * @tparam f_t  Data type of the variables and their weights in the equations
 *
 * This implementation stores all data in GPU memory using rmm::device_uvector.
 * It implements both device getters (returning rmm::device_uvector references)
 * and host getters (returning std::vector by copying from GPU to CPU).
 *
 * This structure stores all the information necessary to represent the
 * following LP:
 *
 * <pre>
 * Minimize:
 *   dot(c, x)
 * Subject to:
 *   matmul(A, x) (= or >= or)<= b
 * Where:
 *   x = n-dim vector
 *   A = mxn-dim sparse matrix
 *   n = number of variables
 *   m = number of constraints
 *
 * </pre>
 *
 * @note: By default this assumes objective minimization.
 *
 * Objective value can be scaled and offset accordingly:
 * objective_scaling_factor * (dot(c, x) + objective_offset)
 * please refer to the `set_objective_scaling_factor()` and
 * `set_objective_offset()` methods.
 */
template <typename i_t, typename f_t>
class optimization_problem_t : public optimization_problem_interface_t<i_t, f_t> {
 public:
  static_assert(std::is_integral<i_t>::value,
                "'optimization_problem_t' accepts only integer types for indexes");
  static_assert(std::is_floating_point<f_t>::value,
                "'optimization_problem_t' accepts only floating point types for weights");

  // nvcc does not always find base typedefs in derived class scope; inject explicitly.
  using typename optimization_problem_interface_t<i_t, f_t>::quadratic_constraint_t;

  /**
   * @brief A device-side view of the `optimization_problem_t` structure with
   * the RAII stuffs stripped out, to make it easy to work inside kernels
   *
   * @note It is assumed that the pointers are NOT owned by this class, but
   * rather by the encompassing `optimization_problem_t` class via RAII
   * abstractions like `rmm::device_uvector`
   */
  struct view_t {
    /** number of variables */
    i_t n_vars;
    /** number of constraints in the LP representation */
    i_t n_constraints;
    /** number of non-zero elements in the constraint matrix */
    int64_t nnz;
    /**
     * constraint matrix in the CSR format
     * @{
     */
    raft::device_span<f_t> A;
    raft::device_span<const i_t> A_indices;
    raft::device_span<const int64_t> A_offsets;
    /** @} */
    /** RHS of the constraints */
    raft::device_span<const f_t> b;
    /** array of weights used in the objective function */
    raft::device_span<const f_t> c;
    /** array of lower bounds for the variables */
    raft::device_span<const f_t> variable_lower_bounds;
    /** array of upper bounds for the variables */
    raft::device_span<const f_t> variable_upper_bounds;
    /** variable types */
    raft::device_span<const var_t> variable_types;
    /** array of lower bounds for the constraint */
    raft::device_span<const f_t> constraint_lower_bounds;
    /** array of upper bounds for the constraint */
    raft::device_span<const f_t> constraint_upper_bounds;
  };  // struct view_t

  explicit optimization_problem_t(raft::handle_t const* handle_ptr);
  optimization_problem_t(const optimization_problem_t<i_t, f_t>& other);
  optimization_problem_t(optimization_problem_t<i_t, f_t>&&) noexcept            = default;
  optimization_problem_t& operator=(optimization_problem_t<i_t, f_t>&&) noexcept = default;

  /**
   * @brief Release all device buffers while retaining dimensions and host metadata.
   *
   * Use after transferring model data to a solver that still references this object's
   * metadata. Device views are invalidated and the model data must be populated again
   * before solving, exporting, or converting this object to another precision.
   * Deallocation is ordered on the problem's stream.
   */
  void clear();

  std::vector<internals::base_solution_callback_t*> mip_callbacks_;

  // ============================================================================
  // Setters
  // ============================================================================

  /**
   * @brief Set the sense of optimization to maximize.
   * @note Setting before calling the solver is optional, default is false (minimize).
   * @param[in] maximize true means to maximize the objective function, else minimize.
   */
  void set_maximize(bool maximize) override;

  /**
   * @brief Set the constraint matrix (A) in CSR format.
   * @note Setting before calling the solver is mandatory.
   * Data is copied to GPU memory on the stream of the RAFT handle passed to the problem.
   * @param[in] A_values Values of the CSR representation (device or host pointer)
   * @param size_values Size of the A_values array
   * @param[in] A_indices Indices of the CSR representation (device or host pointer)
   * @param size_indices Size of the A_indices array
   * @param[in] A_offsets Offsets of the CSR representation (device or host pointer)
   * @param size_offsets Size of the A_offsets array
   */
  void set_csr_constraint_matrix(const f_t* A_values,
                                 i_t size_values,
                                 const i_t* A_indices,
                                 i_t size_indices,
                                 const i_t* A_offsets,
                                 i_t size_offsets) override;

  /**
   * @brief Set the linear CSR matrix with 64-bit row offsets and counts.
   * @note This setter is a stopgap until the C and Python APIs fully migrate to 64-bit CSR row
   * offsets and nonzero counts.
   */
  void set_csr_constraint_matrix_64(const f_t* A_values,
                                    int64_t size_values,
                                    const i_t* A_indices,
                                    int64_t size_indices,
                                    const int64_t* A_offsets,
                                    int64_t size_offsets);

  /**
   * @brief Set the constraint bounds (b / right-hand side) array.
   * @note Setting before calling the solver is mandatory.
   * @param[in] b Device or host memory pointer to a floating point array of size size.
   * @param size Size of the b array.
   */
  void set_constraint_bounds(const f_t* b, i_t size) override;

  /**
   * @brief Set the objective coefficients (c) array.
   * @note Setting before calling the solver is mandatory.
   * @param[in] c Device or host memory pointer to a floating point array of size size.
   * @param size Size of the c array.
   */
  void set_objective_coefficients(const f_t* c, i_t size) override;

  /**
   * @brief Set the scaling factor of the objective function (scaling_factor * objective_value).
   * @note Setting before calling the solver is optional, default value is 1.
   * @param objective_scaling_factor Objective scaling factor value.
   */
  void set_objective_scaling_factor(f_t objective_scaling_factor) override;

  /**
   * @brief Set the offset of the objective function (objective_offset + objective_value).
   * @note Setting before calling the solver is optional, default value is 0.
   * @param objective_offset Objective offset value.
   */
  void set_objective_offset(f_t objective_offset) override;

  /**
   * @brief Set per-climber objective offsets for batch PDLP.
   *
   * When non-empty, the size must match the fixed_batch_size that will be used for batch PDLP.
   * Empty means the scalar `objective_offset_` is replicated across climbers (default behavior).
   *
   * @param[in] offsets Host-side vector of per-climber offsets.
   */
  void set_batch_objective_offsets(const std::vector<f_t>& offsets);

  /**
   * @brief Set the quadratic objective matrix (Q) in CSR format.
   * @note Used for quadratic programming: objective is x^T * Q * x + c^T * x
   * @param[in] Q_values Values of the CSR representation
   * @param size_values Size of the Q_values array
   * @param[in] Q_indices Indices of the CSR representation
   * @param size_indices Size of the Q_indices array
   * @param[in] Q_offsets Offsets of the CSR representation
   * @param size_offsets Size of the Q_offsets array
   * @param validate_positive_semi_definite Whether to validate PSD property
   */
  void set_quadratic_objective_matrix(const f_t* Q_values,
                                      i_t size_values,
                                      const i_t* Q_indices,
                                      i_t size_indices,
                                      const i_t* Q_offsets,
                                      i_t size_offsets,
                                      bool validate_positive_semi_definite = false) override;

  void set_quadratic_constraints(std::vector<quadratic_constraint_t> constraints) override;
  void add_quadratic_constraint(char constraint_row_type,
                                f_t rhs_value,
                                std::span<const i_t> row_index,
                                std::span<const i_t> col_index,
                                std::span<const f_t> coeff,
                                std::span<const f_t> linear_values,
                                std::span<const i_t> linear_indices) override;

  /** @copydoc optimization_problem_interface_t::set_variable_lower_bounds */
  void set_variable_lower_bounds(const f_t* variable_lower_bounds, i_t size) override;
  /** @copydoc optimization_problem_interface_t::set_variable_upper_bounds */
  void set_variable_upper_bounds(const f_t* variable_upper_bounds, i_t size) override;
  /** @copydoc optimization_problem_interface_t::set_variable_types */
  void set_variable_types(const var_t* variable_types, i_t size) override;
  /** @copydoc optimization_problem_interface_t::set_problem_category */
  void set_problem_category(const problem_category_t& category) override;
  /** @copydoc optimization_problem_interface_t::set_constraint_lower_bounds */
  void set_constraint_lower_bounds(const f_t* constraint_lower_bounds, i_t size) override;
  /** @copydoc optimization_problem_interface_t::set_constraint_upper_bounds */
  void set_constraint_upper_bounds(const f_t* constraint_upper_bounds, i_t size) override;
  /** @copydoc optimization_problem_interface_t::set_row_types */
  void set_row_types(const char* row_types, i_t size) override;
  /** @copydoc optimization_problem_interface_t::set_objective_name */
  void set_objective_name(const std::string& objective_name) override;
  /** @copydoc optimization_problem_interface_t::set_problem_name */
  void set_problem_name(const std::string& problem_name) override;
  /** @copydoc optimization_problem_interface_t::set_variable_names */
  void set_variable_names(const std::vector<std::string>& variable_names) override;
  /** @copydoc optimization_problem_interface_t::set_row_names */
  void set_row_names(const std::vector<std::string>& row_names) override;

  // ============================================================================
  // Device getters
  // ============================================================================

  i_t get_n_variables() const override;
  i_t get_n_constraints() const override;
  int64_t get_nnz() const override;
  i_t get_n_integers() const override;
  const rmm::device_uvector<f_t>& get_constraint_matrix_values() const override;
  rmm::device_uvector<f_t>& get_constraint_matrix_values() override;
  const rmm::device_uvector<i_t>& get_constraint_matrix_indices() const override;
  rmm::device_uvector<i_t>& get_constraint_matrix_indices() override;
  const rmm::device_uvector<int64_t>& get_constraint_matrix_offsets() const override;
  rmm::device_uvector<int64_t>& get_constraint_matrix_offsets() override;
  const rmm::device_uvector<f_t>& get_constraint_bounds() const override;
  rmm::device_uvector<f_t>& get_constraint_bounds() override;
  const rmm::device_uvector<f_t>& get_objective_coefficients() const override;
  rmm::device_uvector<f_t>& get_objective_coefficients() override;
  f_t get_objective_scaling_factor() const override;
  f_t get_objective_offset() const override;
  /**
   * @brief Get the per-climber objective offsets host vector. Size 0 means none were set.
   */
  const std::vector<f_t>& get_batch_objective_offsets() const noexcept;
  std::vector<f_t>& get_batch_objective_offsets() noexcept;
  const rmm::device_uvector<f_t>& get_variable_lower_bounds() const override;
  rmm::device_uvector<f_t>& get_variable_lower_bounds() override;
  const rmm::device_uvector<f_t>& get_variable_upper_bounds() const override;
  rmm::device_uvector<f_t>& get_variable_upper_bounds() override;
  const rmm::device_uvector<f_t>& get_constraint_lower_bounds() const override;
  rmm::device_uvector<f_t>& get_constraint_lower_bounds() override;
  const rmm::device_uvector<f_t>& get_constraint_upper_bounds() const override;
  rmm::device_uvector<f_t>& get_constraint_upper_bounds() override;
  const rmm::device_uvector<char>& get_row_types() const override;
  const rmm::device_uvector<var_t>& get_variable_types() const override;
  bool get_sense() const override;
  bool empty() const override;
  std::string get_objective_name() const override;
  std::string get_problem_name() const override;
  problem_category_t get_problem_category() const override;
  bool has_semi_continuous_variables() const noexcept;
  const std::vector<std::string>& get_variable_names() const override;
  const std::vector<std::string>& get_row_names() const override;
  const std::vector<i_t>& get_quadratic_objective_offsets() const override;
  const std::vector<i_t>& get_quadratic_objective_indices() const override;
  const std::vector<f_t>& get_quadratic_objective_values() const override;
  const std::vector<quadratic_constraint_t>& get_quadratic_constraints() const override;
  bool has_quadratic_objective() const override;
  bool has_quadratic_constraints() const override;

  // ============================================================================
  // Host getters
  // ============================================================================

  std::vector<f_t> get_constraint_matrix_values_host() const override;
  std::vector<i_t> get_constraint_matrix_indices_host() const override;
  std::vector<i_t> get_constraint_matrix_offsets_host() const override;
  std::vector<f_t> get_constraint_bounds_host() const override;
  std::vector<f_t> get_objective_coefficients_host() const override;
  std::vector<f_t> get_variable_lower_bounds_host() const override;
  std::vector<f_t> get_variable_upper_bounds_host() const override;
  std::vector<f_t> get_constraint_lower_bounds_host() const override;
  std::vector<f_t> get_constraint_upper_bounds_host() const override;
  std::vector<char> get_row_types_host() const override;
  std::vector<var_t> get_variable_types_host() const override;

  // ============================================================================
  // File I/O
  // ============================================================================

  /**
   * @brief Write the optimization problem to a file.
   * @param[in] file_path Path to the output file
   * @param[in] format    File format to write (MPS or LP)
   */
  void write_to_file(const std::string& file_path, file_format_t format) override;

  /* Print scaling information */
  void print_scaling_information() const;

  // ============================================================================
  // Comparison
  // ============================================================================

  /**
   * @brief Check if this problem is equivalent to another optimization_problem_t.
   * @param[in] other The other optimization problem to compare against
   * @return true if the problems are equivalent (up to permutation of variables/constraints)
   */
  bool is_equivalent(const optimization_problem_t<i_t, f_t>& other) const;

  /**
   * @brief Check if this problem is equivalent to another problem (via interface).
   * @param[in] other The other optimization problem to compare against
   * @return true if the problems are equivalent (up to permutation of variables/constraints)
   */
  bool is_equivalent(const optimization_problem_interface_t<i_t, f_t>& other) const override;

  // ============================================================================
  // Conversion
  // ============================================================================

  /**
   * @brief Convert this problem to a different floating-point precision.
   *
   * @tparam other_f_t  Target floating-point type (e.g. float when this is double)
   */
  template <typename other_f_t>
  optimization_problem_t<i_t, other_f_t> convert_to_other_prec(cuda::stream_ref stream) const;

  // ============================================================================
  // C API support: Copy to host (polymorphic)
  // ============================================================================

  void copy_objective_coefficients_to_host(f_t* output, i_t size) const override;
  void copy_constraint_matrix_to_host(f_t* values,
                                      i_t* indices,
                                      i_t* offsets,
                                      i_t num_values,
                                      i_t num_indices,
                                      i_t num_offsets) const override;
  void copy_row_types_to_host(char* output, i_t size) const override;
  void copy_constraint_bounds_to_host(f_t* output, i_t size) const override;
  void copy_constraint_lower_bounds_to_host(f_t* output, i_t size) const override;
  void copy_constraint_upper_bounds_to_host(f_t* output, i_t size) const override;
  void copy_variable_lower_bounds_to_host(f_t* output, i_t size) const override;
  void copy_variable_upper_bounds_to_host(f_t* output, i_t size) const override;
  void copy_variable_types_to_host(var_t* output, i_t size) const override;

  raft::handle_t const* get_handle_ptr() const noexcept;

  /**
   * @brief Gets the device-side view (with raw pointers), for ease of access
   *        inside cuda kernels
   */
  view_t view() const;

 private:
  void set_csr_entries(const f_t* values,
                       size_t num_values,
                       const i_t* indices,
                       size_t num_indices);

  raft::handle_t const* handle_ptr_{nullptr};
  cuda::stream_ref stream_view_;

  problem_category_t problem_category_ = problem_category_t::LP;
  bool has_semi_continuous_variables_{false};
  bool maximize_{false};
  i_t n_vars_{0};
  i_t n_constraints_{0};

  // GPU memory storage
  rmm::device_uvector<f_t> A_;
  rmm::device_uvector<i_t> A_indices_;
  rmm::device_uvector<int64_t> A_offsets_;
  rmm::device_uvector<f_t> b_;
  rmm::device_uvector<f_t> c_;
  f_t objective_scaling_factor_{1};
  f_t objective_offset_{0};
  // Per-climber objective offsets for batch PDLP. Empty means the scalar `objective_offset_` is
  // replicated across climbers (default behavior).
  std::vector<f_t> batch_objective_offsets_{};

  std::vector<i_t> Q_offsets_;
  std::vector<i_t> Q_indices_;
  std::vector<f_t> Q_values_;

  /** QCQP: quadratic constraints **/
  std::vector<quadratic_constraint_t> quadratic_constraints_{};

  rmm::device_uvector<f_t> variable_lower_bounds_;
  rmm::device_uvector<f_t> variable_upper_bounds_;
  rmm::device_uvector<f_t> constraint_lower_bounds_;
  rmm::device_uvector<f_t> constraint_upper_bounds_;
  rmm::device_uvector<char> row_types_;
  rmm::device_uvector<var_t> variable_types_;

  std::string objective_name_;
  std::string problem_name_;
  std::vector<std::string> var_names_{};
  std::vector<std::string> row_names_{};
};

/**
 * @brief Convert a problem to a GPU-backed optimization_problem_t.
 *
 * For optimization_problem_t (GPU): returns nullptr (already is one).
 * For cpu_optimization_problem_t: creates a new GPU problem, copies data, returns it.
 *
 * Usage pattern:
 *   auto temp = to_optimization_problem(problem, &handle);
 *   optimization_problem_t& op = temp ? *temp : static_cast<optimization_problem_t&>(problem);
 *
 * A free function rather than a virtual member so that cpu_optimization_problem_t's vtable
 * carries no GPU-defined entry; see optimization_problem_interface.hpp.
 *
 * @param problem     The problem to convert.
 * @param handle_ptr  RAFT handle with CUDA resources. Required for CPU->GPU conversion.
 * @return unique_ptr to a new GPU problem, or nullptr if it already is one.
 */
template <typename i_t, typename f_t>
std::unique_ptr<optimization_problem_t<i_t, f_t>> to_optimization_problem(
  optimization_problem_interface_t<i_t, f_t>& problem, raft::handle_t const* handle_ptr = nullptr);

}  // namespace CUOPT_EXPORT mathematical_optimization
}  // namespace cuopt
