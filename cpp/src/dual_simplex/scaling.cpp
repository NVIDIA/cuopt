/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <dual_simplex/scaling.hpp>
#include <linear_algebra/sparse_matrix.hpp>

#include <cmath>

namespace cuopt::mathematical_optimization::simplex {

namespace {

// row_norm[i] = max_j |A(i,j)|, the infinity norm of row i of A.
template <typename i_t, typename f_t>
void compute_row_inf_norms(const csc_matrix_t<i_t, f_t>& A, std::vector<f_t>& row_norm)
{
  row_norm.assign(A.m, 0.0);
  const i_t nz = A.col_start[A.n];
  for (i_t p = 0; p < nz; ++p) {
    row_norm[A.i[p]] = std::max(row_norm[A.i[p]], std::abs(A.x[p]));
  }
}

}  // namespace

template <typename i_t, typename f_t>
i_t scaling(const lp_problem_t<i_t, f_t>& unscaled,
            const simplex_solver_settings_t<i_t, f_t>& settings,
            lp_problem_t<i_t, f_t>& scaled,
            std::vector<f_t>& column_scaling,
            std::vector<f_t>& row_scaling)
{
  scaled = unscaled;
  i_t m  = scaled.num_rows;
  i_t n  = scaled.num_cols;

  row_scaling.assign(m, 1.0);

  // =========================================================================
  // Ruiz equilibration for SOCP (and QP) problems
  // =========================================================================
  // For SOCP and QP problems, apply Ruiz equilibration to bring the
  // constraint matrix A and Hessian Q close to equilibrium. This improves
  // the conditioning of the KKT system. The skip heuristic considers
  // imbalance in both A and Q.
  if (!unscaled.second_order_cone_dims.empty() || unscaled.Q.n > 0) {
    // col_scale and row_scale accumulate reciprocal scale factors during Ruiz iterations.
    std::vector<f_t> col_scale(n, 1.0);
    // row inf-norms, used for both the skip heuristic and the Ruiz iterations.
    std::vector<f_t> r;

    // Decide whether Ruiz scaling is needed by checking row- and column-norm
    // imbalance. If both max_norm / min_norm ratios are small, the matrix is
    // already well-conditioned and scaling can hurt (e.g. by amplifying tiny
    // noise coefficients).
    compute_row_inf_norms(scaled.A, r);
    f_t max_row_norm = 0;
    f_t min_row_norm = std::numeric_limits<f_t>::max();
    for (i_t i = 0; i < m; ++i) {
      const f_t row_norm = r[i];
      if (row_norm > 0) {
        max_row_norm = std::max(max_row_norm, row_norm);
        min_row_norm = std::min(min_row_norm, row_norm);
      }
    }
    f_t row_norm_ratio = (min_row_norm > 0) ? max_row_norm / min_row_norm : 1.0;

    f_t max_col_norm = 0;
    f_t min_col_norm = std::numeric_limits<f_t>::max();
    for (i_t j = 0; j < n; ++j) {
      f_t col_norm = 0;
      for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
        f_t a = std::abs(scaled.A.x[p]);
        if (a > col_norm) col_norm = a;
      }
      if (col_norm > 0) {
        max_col_norm = std::max(max_col_norm, col_norm);
        min_col_norm = std::min(min_col_norm, col_norm);
      }
    }
    f_t col_norm_ratio = (min_col_norm > 0) ? max_col_norm / min_col_norm : 1.0;

    // Check coefficient-magnitude spread of Q for the skip heuristic.
    f_t max_q_coeff = 0;
    f_t min_q_coeff = std::numeric_limits<f_t>::max();
    if (scaled.Q.n > 0) {
      for (i_t p = 0; p < scaled.Q.row_start[scaled.Q.m]; ++p) {
        f_t a = std::abs(scaled.Q.x[p]);
        if (a > 0) {
          max_q_coeff = std::max(max_q_coeff, a);
          min_q_coeff = std::min(min_q_coeff, a);
        }
      }
    }
    f_t q_ratio = (min_q_coeff <= max_q_coeff) ? max_q_coeff / min_q_coeff : 1.0;

    // qcqp_ruiz_equilibration: -1 automatic (imbalance heuristic), 0 force off, 1 force on.
    const i_t ruiz_mode  = settings.qcqp_ruiz_equilibration;
    const bool balanced  = row_norm_ratio < 100.0 && col_norm_ratio < 5e4 && q_ratio < 100.0;
    const bool skip_ruiz = (ruiz_mode == 0) || (ruiz_mode < 0 && balanced);

    if (skip_ruiz) {
      if (ruiz_mode == 0) {
        settings.log.printf("Skipping Ruiz equilibration (qcqp_hyper_ruiz_equilibration = 0)\n");
      } else {
        settings.log.printf(
          "Skipping Ruiz equilibration (row norm ratio %.1f, column norm ratio %.1f < 5e4, Q coeff "
          "ratio "
          "%.1f < 100)\n",
          row_norm_ratio,
          col_norm_ratio,
          q_ratio);
      }
      column_scaling.assign(n, 1.0);
      return 0;
    }
    if (ruiz_mode > 0) {
      settings.log.printf(
        "Applying Ruiz equilibration (qcqp_hyper_ruiz_equilibration = 1, row norm ratio %.1f, "
        "column norm ratio %.1f, Q coeff ratio %.1f)\n",
        row_norm_ratio,
        col_norm_ratio,
        q_ratio);
    }

    // -----------------------------------------------------------------------
    // Bound-magnitude column pre-scaling.
    // -----------------------------------------------------------------------
    // Ruiz equilibration only balances the *coefficient* magnitudes of A and Q.
    // On problems whose variable BOUNDS span many orders of magnitude (e.g. a
    // network-flow QP with |bound| ranging from ~1e4 to ~1e11), the constraint
    // matrix can already be perfectly balanced (all +/-1) while the variables
    // themselves live at wildly different scales. The interior-point diagonal
    // D = z/x then spans those same many orders of magnitude, which degrades
    // the conditioning of the KKT factorization and can stall convergence.
    //
    // We fix this by first scaling each column so that the variable it
    // represents becomes O(1): c0[j] = (geometric mean of the finite bound
    // magnitudes of x_j). Substituting x_j = c0[j] * x'_j leaves the feasible
    // region shape unchanged but brings every variable to a common scale, which
    // Ruiz then finishes off on the coefficient side. Columns with no finite,
    // nonzero bound are left at scale 1.
    //
    // Bounds use +/-inf for unbounded sides (see types.hpp). Finite bounds at
    // or beyond finite_bound_limit are treated as unbounded for scaling so we
    // do not overflow when dividing a huge limit by a small scale factor.
    constexpr f_t finite_bound_limit = 1e20;
    {
      std::vector<f_t> c0(n, 1.0);
      std::vector<char> has_bound(n, 0);
      const i_t cone_start0 = unscaled.second_order_cone_dims.empty() ? n : unscaled.cone_var_start;
      f_t geo_sum           = 0.0;
      i_t geo_count         = 0;
      for (i_t j = 0; j < cone_start0; ++j) {
        f_t lo = std::abs(scaled.lower[j]);
        f_t hi = std::abs(scaled.upper[j]);
        f_t mag;
        const bool has_nonzero_finite_lower = scaled.lower[j] > -finite_bound_limit && lo > 0;
        const bool has_nonzero_finite_upper = scaled.upper[j] < finite_bound_limit && hi > 0;
        if (has_nonzero_finite_lower && has_nonzero_finite_upper) {
          mag = std::sqrt(lo * hi);
        } else if (has_nonzero_finite_lower) {
          mag = lo;
        } else if (has_nonzero_finite_upper) {
          mag = hi;
        } else {
          continue;  // free / one-sided-zero: leave at scale 1
        }
        c0[j]        = mag;
        has_bound[j] = 1;
        geo_sum += std::log(mag);
        geo_count++;
      }
      if (geo_count > 0) {
        // Normalize so the average column scale is 1, keeping the overall
        // problem magnitude centered rather than uniformly shrinking it.
        const f_t geo_mean = std::exp(geo_sum / static_cast<f_t>(geo_count));
        for (i_t j = 0; j < cone_start0; ++j) {
          if (has_bound[j]) c0[j] /= geo_mean;
        }
        // Apply x_j = c0[j] * x'_j : A(:,j) *= c0[j], obj[j] *= c0[j],
        // bounds /= c0[j], Q(i,j) *= c0[i]*c0[j], accumulate into col_scale.
        for (i_t j = 0; j < n; ++j) {
          if (c0[j] == 1.0) continue;
          for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
            scaled.A.x[p] *= c0[j];
          }
          scaled.objective[j] *= c0[j];
          if (scaled.lower[j] > -finite_bound_limit) scaled.lower[j] /= c0[j];
          if (scaled.upper[j] < finite_bound_limit) scaled.upper[j] /= c0[j];
          col_scale[j] *= c0[j];
        }
        if (scaled.Q.n > 0) {
          for (i_t row = 0; row < scaled.Q.m; ++row) {
            for (i_t p = scaled.Q.row_start[row]; p < scaled.Q.row_start[row + 1]; ++p) {
              i_t col = scaled.Q.j[p];
              scaled.Q.x[p] *= c0[row] * c0[col];
            }
          }
        }
        // A changed, so refresh the row norms the first Ruiz pass reuses.
        compute_row_inf_norms(scaled.A, r);
      }
    }

    // Apply Ruiz equilibration
    constexpr i_t max_ruiz_iterations = 10;
    // Stop once every row and column inf-norm is within the convergence tolerance of 1.
    constexpr f_t ruiz_convergence_tol = 0.1;
    for (i_t iter = 0; iter < max_ruiz_iterations; ++iter) {
      f_t max_deviation = 0.0;

      // --- Row scaling: scale each row by 1/sqrt(max|a_ij|) ---
      // On entry r already holds the row inf-norms of the current A (computed above), so
      // only recompute once this loop has scaled A.
      if (iter > 0) { compute_row_inf_norms(scaled.A, r); }
      for (i_t i = 0; i < m; ++i) {
        const f_t rm  = r[i];
        r[i]          = rm > 0 ? 1.0 / std::sqrt(rm) : 1.0;
        max_deviation = std::max(max_deviation, std::abs(rm - 1.0));
      }
      for (i_t j = 0; j < n; ++j) {
        for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
          scaled.A.x[p] *= r[scaled.A.i[p]];
        }
      }
      for (i_t i = 0; i < m; ++i) {
        scaled.rhs[i] *= r[i];
        row_scaling[i] *= r[i];
      }

      // --- Column scaling: scale each column by 1/sqrt(max|a_ij|) ---
      // For cone variables, use a uniform scale per cone block to preserve SOC structure.
      std::vector<f_t> c(n);
      const i_t cone_start = unscaled.second_order_cone_dims.empty() ? n : unscaled.cone_var_start;

      // Linear columns: scale independently. Include the Hessian Q's
      // contribution (row j of Q, symmetric) alongside A's column j, so that
      // large quadratic coefficients are equilibrated too, not just the
      // constraint matrix.
      for (i_t j = 0; j < cone_start; ++j) {
        f_t cm = 0.0;
        for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
          f_t a = std::abs(scaled.A.x[p]);
          if (a > cm) cm = a;
        }
        if (scaled.Q.n > 0) {
          for (i_t p = scaled.Q.row_start[j]; p < scaled.Q.row_start[j + 1]; ++p) {
            f_t a = std::abs(scaled.Q.x[p]);
            if (a > cm) cm = a;
          }
        }
        c[j]          = cm > 0 ? 1.0 / std::sqrt(cm) : 1.0;
        max_deviation = std::max(max_deviation, std::abs(cm - 1.0));
      }

      // Cone columns: uniform scale per cone block
      i_t cone_off = cone_start;
      for (i_t k = 0; k < static_cast<i_t>(unscaled.second_order_cone_dims.size()); ++k) {
        i_t q_k = unscaled.second_order_cone_dims[k];
        // Find max column inf-norm across all columns in this cone
        f_t cone_max = 0.0;
        for (i_t j = cone_off; j < cone_off + q_k; ++j) {
          for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
            f_t a = std::abs(scaled.A.x[p]);
            if (a > cone_max) cone_max = a;
          }
        }
        f_t cone_scale = cone_max > 0 ? 1.0 / std::sqrt(cone_max) : 1.0;
        max_deviation  = std::max(max_deviation, std::abs(cone_max - 1.0));
        for (i_t j = cone_off; j < cone_off + q_k; ++j) {
          c[j] = cone_scale;
        }
        cone_off += q_k;
      }
      for (i_t j = 0; j < n; ++j) {
        for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
          scaled.A.x[p] *= c[j];
        }
      }
      for (i_t j = 0; j < n; ++j) {
        scaled.objective[j] *= c[j];
        col_scale[j] *= c[j];
      }
      for (i_t j = 0; j < n; ++j) {
        if (scaled.lower[j] > -finite_bound_limit) scaled.lower[j] /= c[j];
        if (scaled.upper[j] < finite_bound_limit) scaled.upper[j] /= c[j];
      }
      if (scaled.Q.n > 0) {
        for (i_t row = 0; row < scaled.Q.m; ++row) {
          for (i_t p = scaled.Q.row_start[row]; p < scaled.Q.row_start[row + 1]; ++p) {
            i_t col = scaled.Q.j[p];
            scaled.Q.x[p] *= c[row] * c[col];
          }
        }
      }
      if (max_deviation < ruiz_convergence_tol) break;
    }

    // Ruiz col_scale/row_scaling accumulate reciprocals (c[j] = 1/sqrt(norm)).
    // Invert to match the output convention: C(j,j) = 1/column_scaling[j],
    // R(i,i) = 1/row_scaling[i].
    column_scaling.resize(n);
    for (i_t j = 0; j < n; ++j) {
      column_scaling[j] = f_t(1) / col_scale[j];
    }
    for (i_t i = 0; i < m; ++i) {
      row_scaling[i] = f_t(1) / row_scaling[i];
    }

    f_t a_min = std::numeric_limits<f_t>::max();
    f_t a_max = 0;
    for (i_t p = 0; p < scaled.A.col_start[n]; ++p) {
      f_t a = std::abs(scaled.A.x[p]);
      if (a > 0) {
        a_min = std::min(a_min, a);
        a_max = std::max(a_max, a);
      }
    }
    settings.log.printf("Ruiz equilibration: coefficient range [%e, %e]\n", a_min, a_max);
    return 0;
  }

  if (!settings.scale_columns) {
    settings.log.printf("Skipping column scaling\n");
    column_scaling.resize(n, 1.0);
    return 0;
  }

  // MIP performs integer-aware row scaling before presolve, while QP and SOCP
  // use the Ruiz path above. Apply this simpler equilibration only to LPs.
  const bool use_lp_row_scaling = settings.scale_rows && !settings.inside_mip &&
                                  unscaled.second_order_cone_dims.empty() && unscaled.Q.n == 0;
  if (use_lp_row_scaling) {
    std::vector<f_t> row_norm(m, 1.0);
    for (i_t j = 0; j < n; ++j) {
      for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
        const i_t i = scaled.A.i[p];
        row_norm[i] = std::max(row_norm[i], std::abs(scaled.A.x[p]));
      }
    }
    f_t max_row_norm = 0.0;
    f_t min_row_norm = inf;
    for (i_t i = 0; i < m; ++i) {
      max_row_norm = std::max(max_row_norm, row_norm[i]);
      min_row_norm = std::min(min_row_norm, row_norm[i]);
    }
    if (min_row_norm > 0.0 && max_row_norm / min_row_norm > 10.0) {
      settings.log.printf("Applying row scaling. Maximum row norm %e, minimum row norm %e\n",
                          max_row_norm,
                          min_row_norm);
      for (i_t j = 0; j < n; ++j) {
        for (i_t p = scaled.A.col_start[j]; p < scaled.A.col_start[j + 1]; ++p) {
          scaled.A.x[p] /= row_norm[scaled.A.i[p]];
        }
      }
      for (i_t i = 0; i < m; ++i) {
        scaled.rhs[i] /= row_norm[i];
        row_scaling[i] = row_norm[i];
      }
    }
  }

  column_scaling.resize(n);
  f_t max = 0;
  f_t min = std::numeric_limits<f_t>::max();
  for (i_t j = 0; j < n; ++j) {
    const i_t col_start = scaled.A.col_start[j];
    const i_t col_end   = scaled.A.col_start[j + 1];
    f_t sum             = 0.0;
    for (i_t p = col_start; p < col_end; ++p) {
      const f_t x = scaled.A.x[p];
      sum += x * x;
    }
    f_t col_norm_j = column_scaling[j] = sum > 0 ? std::sqrt(sum) : 1.0;
    max                                = std::max(col_norm_j, max);
    min                                = std::min(col_norm_j, min);
  }
  settings.log.printf("Scaling matrix. Maximum column norm %e, minimum column norm %e\n", max, min);
  // C(j, j) = 1/column_scaling(j)

  // scaled_A = unscaled_A * C
  for (i_t j = 0; j < n; ++j) {
    const i_t col_start = scaled.A.col_start[j];
    const i_t col_end   = scaled.A.col_start[j + 1];
    for (i_t p = col_start; p < col_end; ++p) {
      scaled.A.x[p] /= column_scaling[j];
    }
  }
  // scaled_obj = C*unscaled_obj
  for (i_t j = 0; j < n; ++j) {
    scaled.objective[j] /= column_scaling[j];
  }
  // scaled_lower = C^{-1} * unscaled_lower
  // scaled_upper = C^{-1} * unscaled_upper
  for (i_t j = 0; j < n; ++j) {
    scaled.lower[j] *= column_scaling[j];
    scaled.upper[j] *= column_scaling[j];
  }

  for (i_t i = 0; i < unscaled.Q.n; ++i) {
    const i_t row_start = unscaled.Q.row_start[i];
    const i_t row_end   = unscaled.Q.row_start[i + 1];
    i_t row             = i;
    for (i_t p = row_start; p < row_end; ++p) {
      i_t col       = unscaled.Q.j[p];
      scaled.Q.x[p] = unscaled.Q.x[p] / (column_scaling[row] * column_scaling[col]);
    }
  }
  return 0;
}

template <typename i_t, typename f_t>
void unscale_solution(const std::vector<f_t>& column_scaling,
                      const std::vector<f_t>& row_scaling,
                      const std::vector<f_t>& scaled_x,
                      const std::vector<f_t>& scaled_y,
                      const std::vector<f_t>& scaled_z,
                      std::vector<f_t>& unscaled_x,
                      std::vector<f_t>& unscaled_y,
                      std::vector<f_t>& unscaled_z)
{
  const i_t n = scaled_x.size();
  unscaled_x.resize(n);
  unscaled_z.resize(n);
  for (i_t j = 0; j < n; ++j) {
    unscaled_x[j] = scaled_x[j] / column_scaling[j];
    unscaled_z[j] = scaled_z[j] * column_scaling[j];
  }

  const i_t m = scaled_y.size();
  unscaled_y.resize(m);
  // R(i,i) = 1/row_scaling[i], so y_orig = y_scaled / row_scaling
  for (i_t i = 0; i < m; ++i) {
    unscaled_y[i] = scaled_y[i] / row_scaling[i];
  }
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE

template int scaling<int, double>(const lp_problem_t<int, double>& unscaled,
                                  const simplex_solver_settings_t<int, double>& settings,
                                  lp_problem_t<int, double>& scaled,
                                  std::vector<double>& column_scaling,
                                  std::vector<double>& row_scaling);

template void unscale_solution<int, double>(const std::vector<double>& column_scaling,
                                            const std::vector<double>& row_scaling,
                                            const std::vector<double>& scaled_x,
                                            const std::vector<double>& scaled_y,
                                            const std::vector<double>& scaled_z,
                                            std::vector<double>& unscaled_x,
                                            std::vector<double>& unscaled_y,
                                            std::vector<double>& unscaled_z);

#endif

}  // namespace cuopt::mathematical_optimization::simplex
