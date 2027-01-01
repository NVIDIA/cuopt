/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <branch_and_bound/worker.hpp>

namespace cuopt::mathematical_optimization::mip {

// If the objective is integral or must move in steps than
// the lower bound will be different from the leaf objective.
// We use the leaf objective for RINS (on_optimal_callback)
// and if we are integer feasible (handle_integer_solution).
// We use the lower bound to decide if we should fathom the
// node or branch.
template <typename i_t, typename f_t>
void snap_to_lattice(const simplex::lp_problem_t<i_t, f_t>& lp,
                     const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                     mip_node_t<i_t, f_t>* node_ptr,
                     f_t leaf_obj);

// Largest objective value of a solution that improves on upper_bound. This is the value just
// below upper_bound on the objective lattice if the objective is integral or moves in steps.
template <typename i_t, typename f_t>
f_t compute_node_cutoff(const simplex::lp_problem_t<i_t, f_t>& lp,
                        const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                        f_t upper_bound);

// Apply symmetry-based bound reductions (orbital fixing and, when
// settings_.symmetry == 2, lexical reduction) to the current node.
// Tightens leaf_problem bounds and updates stats. Returns false
// if lexical reduction proves the node infeasible.
template <typename i_t, typename f_t>
bool apply_symmetry_reductions(branch_and_bound_worker_t<i_t, f_t>* worker,
                               const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                               mip_node_t<i_t, f_t>* node_ptr,
                               branch_and_bound_stats_t<i_t, f_t>& stats);

template <typename i_t, typename f_t>
simplex::dual_status_t solve_node_lp(branch_and_bound_worker_t<i_t, f_t>* worker,
                                     const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
                                     mip_node_t<i_t, f_t>* node_ptr,
                                     branch_and_bound_stats_t<i_t, f_t>& stats,
                                     simplex::logger_t& log,
                                     int64_t iter_limit,
                                     f_t start_time,
                                     f_t upper_bound);

}  // namespace cuopt::mathematical_optimization::mip
