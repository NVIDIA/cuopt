/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Device-facing members of solver_settings_t, split out of solver_settings.cu.
//
// Everything else in that class is host-only parameter handling, so the remainder now
// builds as solver_settings.cpp into the CUDA-free cuopt_client library. Only these
// members take a cuda::stream_ref or hand back a device_uvector, so they are the
// only ones that must stay in a CUDA TU inside libcuopt.
//
// solver_settings.cpp deliberately has no `template class` at all -- that would instantiate
// the constructor, which needs CUDA (see the note there) -- so it cannot emit these members
// either. The `template class` below covers the class as a whole for libcuopt; members
// defined in the CUDA-free TU are instantiated individually there.

#include <cuopt/mathematical_optimization/solver_settings.hpp>

#include <cuda/stream>
#include <rmm/device_uvector.hpp>

#include <mip_heuristics/mip_constants.hpp>

namespace cuopt {
namespace CUOPT_EXPORT mathematical_optimization {

template <typename i_t, typename f_t>
void solver_settings_t<i_t, f_t>::set_initial_pdlp_primal_solution(const f_t* solution,
                                                                   i_t size,
                                                                   cuda::stream_ref stream)
{
  pdlp_settings.set_initial_primal_solution(solution, size, stream);
}

template <typename i_t, typename f_t>
void solver_settings_t<i_t, f_t>::set_initial_pdlp_dual_solution(const f_t* solution,
                                                                 i_t size,
                                                                 cuda::stream_ref stream)
{
  pdlp_settings.set_initial_dual_solution(solution, size, stream);
}

template <typename i_t, typename f_t>
void solver_settings_t<i_t, f_t>::set_pdlp_warm_start_data(
  const f_t* current_primal_solution,
  const f_t* current_dual_solution,
  const f_t* initial_primal_average,
  const f_t* initial_dual_average,
  const f_t* current_ATY,
  const f_t* sum_primal_solutions,
  const f_t* sum_dual_solutions,
  const f_t* last_restart_duality_gap_primal_solution,
  const f_t* last_restart_duality_gap_dual_solution,
  i_t primal_size,
  i_t dual_size,
  f_t initial_primal_weight,
  f_t initial_step_size,
  i_t total_pdlp_iterations,
  i_t total_pdhg_iterations,
  f_t last_candidate_kkt_score,
  f_t last_restart_kkt_score,
  f_t sum_solution_weight,
  i_t iterations_since_last_restart)
{
  pdlp_settings.set_pdlp_warm_start_data(current_primal_solution,
                                         current_dual_solution,
                                         initial_primal_average,
                                         initial_dual_average,
                                         current_ATY,
                                         sum_primal_solutions,
                                         sum_dual_solutions,
                                         last_restart_duality_gap_primal_solution,
                                         last_restart_duality_gap_dual_solution,
                                         primal_size,
                                         dual_size,
                                         initial_primal_weight,
                                         initial_step_size,
                                         total_pdlp_iterations,
                                         total_pdhg_iterations,
                                         last_candidate_kkt_score,
                                         last_restart_kkt_score,
                                         sum_solution_weight,
                                         iterations_since_last_restart);
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& solver_settings_t<i_t, f_t>::get_initial_pdlp_primal_solution()
  const
{
  return pdlp_settings.get_initial_primal_solution();
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& solver_settings_t<i_t, f_t>::get_initial_pdlp_dual_solution() const
{
  return pdlp_settings.get_initial_dual_solution();
}

template <typename i_t, typename f_t>
void solver_settings_t<i_t, f_t>::add_initial_mip_solution(const f_t* solution,
                                                           i_t size,
                                                           cuda::stream_ref stream)
{
  mip_settings.add_initial_solution(solution, size, stream);
}

// The constructor is here, not in solver_settings.cpp, and its body is a red herring: it
// only builds parameter tables. What forces the placement is the member it default-
// constructs. pdlp_solver_settings_t holds a pdlp_warm_start_data_t by value, and that
// type's default ctor -- defined in pdlp/pdlp_warm_start_data.cu -- constructs nine
// rmm::device_uvectors on cudaStreamDefault. Compiling this constructor into the CUDA-free
// cuopt_client would therefore leave libcuopt_client.so with an undefined reference that
// only surfaces at call time.
//
// Giving pdlp_warm_start_data_t a default ctor that does not touch device memory would let
// this move to the host translation unit.
template <typename i_t, typename f_t>
solver_settings_t<i_t, f_t>::solver_settings_t() : pdlp_settings(), mip_settings()
{
  // clang-format off
  // Float parameters
  float_parameters = {
    {CUOPT_MIP_HYPER_HEURISTIC_RINS_TIME_LIMIT, &deprecated_rins_time_limit, -std::numeric_limits<f_t>::infinity(), std::numeric_limits<f_t>::infinity(), f_t(3.0), "deprecated; has no effect", true},
    {CUOPT_MIP_HYPER_HEURISTIC_RINS_MAX_TIME_LIMIT, &deprecated_rins_max_time_limit, -std::numeric_limits<f_t>::infinity(), std::numeric_limits<f_t>::infinity(), f_t(20.0), "deprecated; has no effect", true},
    {CUOPT_MIP_HYPER_HEURISTIC_RINS_FIX_RATE, &deprecated_rins_fix_rate, -std::numeric_limits<f_t>::infinity(), std::numeric_limits<f_t>::infinity(), f_t(0.5), "deprecated; has no effect", true},
    {CUOPT_TIME_LIMIT, &mip_settings.time_limit, f_t(0.0), std::numeric_limits<f_t>::infinity(), std::numeric_limits<f_t>::infinity()},
    {CUOPT_TIME_LIMIT, &pdlp_settings.time_limit, f_t(0.0), std::numeric_limits<f_t>::infinity(), std::numeric_limits<f_t>::infinity()},
    {CUOPT_WORK_LIMIT, &mip_settings.work_limit, f_t(0.0), std::numeric_limits<f_t>::infinity(), std::numeric_limits<f_t>::infinity()},
    {CUOPT_ABSOLUTE_DUAL_TOLERANCE, &pdlp_settings.tolerances.absolute_dual_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_RELATIVE_DUAL_TOLERANCE, &pdlp_settings.tolerances.relative_dual_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_ABSOLUTE_PRIMAL_TOLERANCE, &pdlp_settings.tolerances.absolute_primal_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_RELATIVE_PRIMAL_TOLERANCE, &pdlp_settings.tolerances.relative_primal_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_ABSOLUTE_GAP_TOLERANCE, &pdlp_settings.tolerances.absolute_gap_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_RELATIVE_GAP_TOLERANCE, &pdlp_settings.tolerances.relative_gap_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_MIP_ABSOLUTE_TOLERANCE, &mip_settings.tolerances.absolute_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-6)},
    {CUOPT_MIP_RELATIVE_TOLERANCE, &mip_settings.tolerances.relative_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-12)},
    {CUOPT_MIP_INTEGRALITY_TOLERANCE, &mip_settings.tolerances.integrality_tolerance, f_t(0.0), f_t(1e-1), f_t(1e-5)},
    {CUOPT_MIP_ABSOLUTE_GAP, &mip_settings.tolerances.absolute_mip_gap, f_t(0.0), std::numeric_limits<f_t>::infinity(), std::max(f_t(1e-10), std::numeric_limits<f_t>::epsilon())},
    {CUOPT_MIP_RELATIVE_GAP, &mip_settings.tolerances.relative_mip_gap, f_t(0.0), f_t(1e-1), f_t(1e-4)},
    {CUOPT_PRIMAL_INFEASIBLE_TOLERANCE, &pdlp_settings.tolerances.primal_infeasible_tolerance, f_t(0.0), f_t(1e-1), std::max(f_t(1e-10), std::numeric_limits<f_t>::epsilon())},
    {CUOPT_DUAL_INFEASIBLE_TOLERANCE, &pdlp_settings.tolerances.dual_infeasible_tolerance, f_t(0.0), f_t(1e-1), std::max(f_t(1e-10), std::numeric_limits<f_t>::epsilon())},
    {CUOPT_MIP_CUT_CHANGE_THRESHOLD, &mip_settings.cut_change_threshold, f_t(-1.0), std::numeric_limits<f_t>::infinity(), f_t(-1.0)},
    {CUOPT_MIP_CUT_MIN_ORTHOGONALITY, &mip_settings.cut_min_orthogonality, f_t(0.0), f_t(1.0), f_t(0.5)},
    {CUOPT_BARRIER_PRIMAL_REGULARIZATION, &pdlp_settings.barrier_primal_regularization, f_t(-1.0), std::numeric_limits<f_t>::infinity(), f_t(-1.0), "initial primal regularization for the augmented system; -1 automatic"},
    {CUOPT_BARRIER_DUAL_REGULARIZATION, &pdlp_settings.barrier_dual_regularization, f_t(-1.0), std::numeric_limits<f_t>::infinity(), f_t(-1.0), "initial dual regularization for the augmented system; -1 automatic"},
    {CUOPT_BARRIER_STEP_SCALE, &pdlp_settings.barrier_step_scale, f_t(0.5), f_t(0.9999), f_t(0.9)},
    {CUOPT_BARRIER_INITIAL_POINT_SAFEGUARD, &pdlp_settings.barrier_initial_point_safeguard, f_t(0.0), std::numeric_limits<f_t>::infinity(), f_t(10.0), "margin pushing the barrier initial iterate into the interior of the nonnegative orthant / SOC"},
    // MIP heuristic hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_HEURISTIC_ROOT_LP_TIME_RATIO, &mip_settings.mip_hyper_params.heuristic_root_lp_time_ratio, f_t(0.0), f_t(1.0), f_t(0.1), "fraction of total time for root LP"},
    {CUOPT_MIP_HYPER_HEURISTIC_ROOT_LP_MAX_TIME, &mip_settings.mip_hyper_params.heuristic_root_lp_max_time, f_t(0.0), std::numeric_limits<f_t>::infinity(), f_t(15.0), "hard cap on root LP seconds"},
    {CUOPT_MIP_HYPER_HEURISTIC_INITIAL_INFEASIBILITY_WEIGHT, &mip_settings.mip_hyper_params.heuristic_initial_infeasibility_weight, f_t(1e-9), std::numeric_limits<f_t>::infinity(), f_t(1000.0), "constraint violation penalty seed"},
    {CUOPT_MIP_HYPER_HEURISTIC_RELAXED_LP_TIME_LIMIT, &mip_settings.mip_hyper_params.heuristic_relaxed_lp_time_limit, f_t(1e-9), std::numeric_limits<f_t>::infinity(), f_t(1.0), "base relaxed LP time cap in heuristics"},
    {CUOPT_MIP_HYPER_HEURISTIC_RELATED_VARS_TIME_LIMIT, &mip_settings.mip_hyper_params.heuristic_related_vars_time_limit, f_t(1e-9), std::numeric_limits<f_t>::infinity(), f_t(2.0), "time for related-variable structure build"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_VALUE_PARAM, &mip_settings.mip_hyper_params.heuristic_fix_propagate_value_param, f_t(0.0), f_t(1.0), f_t(0.0), "reduced-cost or fraction threshold of the fix-and-propagate value strategy"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_TIME_RATIO, &mip_settings.mip_hyper_params.heuristic_fix_propagate_time_ratio, f_t(0.0), f_t(1.0), f_t(0.1), "per-call share of the time limit for the LP-guided fix-and-propagate"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_MAX_TIME, &mip_settings.mip_hyper_params.heuristic_fix_propagate_max_time, f_t(0.0), std::numeric_limits<f_t>::infinity(), f_t(60.0), "per-call cap in seconds for the LP-guided fix-and-propagate"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_CONTINUOUS_MIN_IMPROVEMENT, &mip_settings.mip_hyper_params.heuristic_fix_propagate_continuous_min_improvement, f_t(0.0), std::numeric_limits<f_t>::infinity(), f_t(0.3), "minimum relative domain shrink for a continuous bound tightening in the CPU fix-and-propagate (0 keeps every tightening, above 1 disables them)"},
    {CUOPT_MIP_SEMICONTINUOUS_BIG_M, &mip_settings.semi_continuous_big_m, f_t(1.0), std::numeric_limits<f_t>::infinity(), f_t(1e10), "big-M value for semi-continuous variables with no finite upper bound"},
    // Diving heuristic hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_DIVING_ITERATION_LIMIT_FACTOR, &mip_settings.mip_hyper_params.diving_iteration_limit_factor, f_t(0.0), f_t(1.0), f_t(0.05), "fraction of best-first iterations allowed per dive"},
    // Recursive sub-MIP (RINS) hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_SUBMIP_BASE_TARGET_FIXRATE, &mip_settings.mip_hyper_params.submip_base_target_fixrate, f_t(0.0), f_t(1.0), f_t(0.6), "base target fix rate for the RINS neighbourhood"},
    {CUOPT_MIP_HYPER_SUBMIP_MIN_FIXRATE, &mip_settings.mip_hyper_params.submip_min_fixrate, f_t(0.0), f_t(1.0), f_t(0.25), "minimum fix rate for accepting the RINS neighbourhood"},
    {CUOPT_MIP_HYPER_SUBMIP_MIN_FIXRATE_CAP, &mip_settings.mip_hyper_params.submip_min_fixrate_cap, f_t(0.0), f_t(1.0), f_t(0.1), "hard cap on the minimum fix rate for solving a sub-MIP"},
    {CUOPT_MIP_HYPER_SUBMIP_TARGET_MIP_GAP, &mip_settings.mip_hyper_params.submip_target_mip_gap, f_t(0.0), f_t(1.0), f_t(0.01), "MIP gap target for the sub-MIP"},
    {CUOPT_MIP_HYPER_SUBMIP_ITERATION_LIMIT_RATIO, &mip_settings.mip_hyper_params.submip_iteration_limit_ratio, f_t(0.0), f_t(1.0), f_t(0.8), "sub-MIP simplex-iteration limit as a factor of parent B&B iterations"},
    {CUOPT_MIP_HYPER_SUBMIP_ROUND_CLOSE_RATIO, &mip_settings.mip_hyper_params.submip_round_close_ratio, f_t(0.0), f_t(1.0), f_t(0.8), "share of the still-unfixed integers left for later neighbourhood rounds (0 reaches the target fix rate in a single round)"},
    // Branch-and-bound hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_BNB_BFS_WORKERS_RATIO, &mip_settings.mip_hyper_params.bnb_bfs_workers_ratio, f_t(0.0), f_t(1.0), f_t(0.5), "best-first search workers as a fraction of the B&B threads (at least 1)"},
    {CUOPT_MIP_HYPER_BNB_DIVING_WORKERS_RATIO, &mip_settings.mip_hyper_params.bnb_diving_workers_ratio, f_t(0.0), f_t(1.0), f_t(0.5), "diving workers as a fraction of the B&B threads (at least 1)"},
    {CUOPT_MIP_HYPER_BNB_SUBMIP_WORKERS_RATIO, &mip_settings.mip_hyper_params.bnb_submip_workers_ratio, f_t(0.0), f_t(1.0), f_t(0.125), "sub-MIP workers as a fraction of the B&B threads (at least 1)"},
    {CUOPT_MIP_HYPER_BNB_STEAL_CHANCE, &mip_settings.mip_hyper_params.bnb_steal_chance, f_t(0.0), f_t(1.0), f_t(0.05), "probability that a best-first worker steals nodes from another worker"},
    // Bound propagation hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_BOUND_PROP_MIN_DOMAIN_REDUCTION, &mip_settings.mip_hyper_params.bound_prop_min_domain_reduction, f_t(0.0), f_t(1.0), f_t(0.3), "fraction of the domain a new continuous bound must cut off"},
    {CUOPT_MIP_HYPER_BOUND_PROP_MIN_ABS_STEP_FACTOR, &mip_settings.mip_hyper_params.bound_prop_min_abs_step_factor, f_t(0.0), std::numeric_limits<f_t>::infinity(), f_t(1e3), "smallest change accepted for a continuous bound, in units of the primal tolerance"},
    {CUOPT_MIP_HYPER_BOUND_PROP_MIN_REL_INTEGER_STEP, &mip_settings.mip_hyper_params.bound_prop_min_rel_integer_step, f_t(0.0), f_t(1.0), f_t(1e-3), "smallest change accepted for an integer bound, relative to the bound's magnitude"},
   };

  // Int parameters
  // TODO should we have Stable2 and Methodolical1 here?
  int_parameters = {
    {CUOPT_ITERATION_LIMIT, &pdlp_settings.iteration_limit, 0, std::numeric_limits<i_t>::max(), std::numeric_limits<i_t>::max()},
    {CUOPT_NODE_LIMIT, &mip_settings.node_limit, 0, std::numeric_limits<i_t>::max(), std::numeric_limits<i_t>::max()},
    {CUOPT_PDLP_SOLVER_MODE, reinterpret_cast<int*>(&pdlp_settings.pdlp_solver_mode), CUOPT_PDLP_SOLVER_MODE_STABLE1, CUOPT_PDLP_SOLVER_MODE_STABLE3, CUOPT_PDLP_SOLVER_MODE_STABLE3},
    {CUOPT_METHOD, reinterpret_cast<int*>(&pdlp_settings.method), CUOPT_METHOD_CONCURRENT, CUOPT_METHOD_PRIMAL_SIMPLEX, CUOPT_METHOD_CONCURRENT},
    {CUOPT_METHOD, reinterpret_cast<int*>(&mip_settings.method), CUOPT_METHOD_CONCURRENT, CUOPT_METHOD_PRIMAL_SIMPLEX, CUOPT_METHOD_CONCURRENT},
    {CUOPT_LARGE_NNZ_THRESHOLD, &pdlp_settings.large_nnz_threshold, -1, std::numeric_limits<i_t>::max(), 50'000'000, "at or above this reduced NNZ, skip Barrier and dual simplex in concurrent solves and enable automatic PDLP column reduction when supported. With -1, concurrent solves use their normal solver selection regardless of nonzeros and PDLP column reduction is off unless explicitly enabled"},
    {CUOPT_LARGE_NNZ_THRESHOLD, &mip_settings.large_nnz_threshold, -1, std::numeric_limits<i_t>::max(), 50'000'000, "at or above this reduced NNZ, skip Barrier and dual simplex in concurrent solves and enable automatic PDLP column reduction when supported. With -1, concurrent solves use their normal solver selection regardless of nonzeros and PDLP column reduction is off unless explicitly enabled"},
    {CUOPT_NUM_CPU_THREADS, &mip_settings.num_cpu_threads, -1, std::numeric_limits<i_t>::max(), -1},
    {CUOPT_AUGMENTED, &pdlp_settings.augmented, -1, 1, -1},
    {CUOPT_FOLDING, &pdlp_settings.folding, -1, 1, -1},
    {CUOPT_DUALIZE, &pdlp_settings.dualize, -1, 1, -1},
    {CUOPT_ORDERING, &pdlp_settings.ordering, -1, 1, -1},
    {CUOPT_CUDSS_ND_NLEVELS, &pdlp_settings.cudss_nd_nlevels, -1, std::numeric_limits<i_t>::max(), -1},
    {CUOPT_CUDSS_HYBRID_EXECUTE_MODE, &pdlp_settings.cudss_hybrid_execute_mode, -1, 1, -1},
    {CUOPT_DUAL_SIMPLEX_INITIAL_PERTURBATION, &pdlp_settings.initial_perturbation, -1, 1, -1},
    {CUOPT_DUAL_SIMPLEX_REMOVE_PERTURBATION, &pdlp_settings.remove_perturbation, -1, 1, -1},
    {CUOPT_PRIMAL_SIMPLEX_PRICING, &pdlp_settings.primal_pricing, 0, 1, 1},
    {CUOPT_BARRIER_DUAL_INITIAL_POINT, reinterpret_cast<int*>(&pdlp_settings.barrier_dual_initial_point), -1, 2, -1},
    {CUOPT_BARRIER_ITERATIVE_REFINEMENT, &pdlp_settings.barrier_iterative_refinement, -1, 2, -1},
    {CUOPT_POSTSOLVE_INFO, &pdlp_settings.postsolve_info, -1, 1, -1},
    {CUOPT_MIP_CUT_PASSES, &mip_settings.max_cut_passes, -1, std::numeric_limits<i_t>::max(), 10},
    {CUOPT_MIP_MIXED_INTEGER_ROUNDING_CUTS, &mip_settings.mir_cuts, -1, 1, -1},
    {CUOPT_MIP_MIXED_INTEGER_GOMORY_CUTS, &mip_settings.mixed_integer_gomory_cuts, -1, 1, -1},
    {CUOPT_MIP_KNAPSACK_CUTS, &mip_settings.knapsack_cuts, -1, 1, -1},
    {CUOPT_MIP_FLOW_COVER_CUTS, &mip_settings.flow_cover_cuts, -1, 1, -1},
    {CUOPT_MIP_CLIQUE_CUTS, &mip_settings.clique_cuts, -1, 1, -1},
    {CUOPT_MIP_ZERO_HALF_CUTS, &mip_settings.zero_half_cuts, -1, 1, -1},
    {CUOPT_MIP_IMPLIED_BOUND_CUTS, &mip_settings.implied_bound_cuts, -1, 1, -1},
    {CUOPT_MIP_STRONG_CHVATAL_GOMORY_CUTS, &mip_settings.strong_chvatal_gomory_cuts, -1, 1, -1},
    {CUOPT_MIP_REDUCED_COST_STRENGTHENING, &mip_settings.reduced_cost_strengthening, -1, std::numeric_limits<i_t>::max(), -1},
    {CUOPT_MIP_DUAL_DEGENERATE_FEASIBILITY_PUMP, &mip_settings.dual_degenerate_feasibility_pump, -1, 1, -1},
    {CUOPT_MIP_PRIMAL_DEGENERATE_PIVOTS, &mip_settings.primal_degenerate_pivots, -1, 1, -1},
    {CUOPT_MIP_DUAL_DEGENERATE_PIVOTS, &mip_settings.dual_degenerate_pivots, -1, 2, -1},
    {CUOPT_MIP_RINS, &mip_settings.mip_hyper_params.submip_rins, -1, 1, -1},
    {CUOPT_MIP_RENS, &mip_settings.mip_hyper_params.submip_rens, -1, 1, -1},
    {CUOPT_MIP_MUTATION, &mip_settings.mip_hyper_params.submip_mutation, -1, 1, -1},
    {CUOPT_MIP_OBJECTIVE_STEP, &mip_settings.objective_step, 0, 1, 1},
    {CUOPT_NUM_GPUS, &pdlp_settings.num_gpus, -1, 72, 1},
    {CUOPT_NUM_GPUS, &mip_settings.num_gpus, -1, 72, 1},
    {CUOPT_MIP_BATCH_PDLP_STRONG_BRANCHING, &mip_settings.mip_batch_pdlp_strong_branching, 0, 2, 0},
    {CUOPT_MIP_BATCH_PDLP_RELIABILITY_BRANCHING, &mip_settings.mip_batch_pdlp_reliability_branching, 0, 2, 0},
    {CUOPT_MIP_STRONG_BRANCHING_SIMPLEX_ITERATION_LIMIT, &mip_settings.strong_branching_simplex_iteration_limit, -1,std::numeric_limits<i_t>::max(), -1},
    {CUOPT_PRESOLVE, reinterpret_cast<int*>(&pdlp_settings.presolver), CUOPT_PRESOLVE_DEFAULT, CUOPT_PRESOLVE_PSLP, CUOPT_PRESOLVE_DEFAULT},
    {CUOPT_PRESOLVE, reinterpret_cast<int*>(&mip_settings.presolver), CUOPT_PRESOLVE_DEFAULT, CUOPT_PRESOLVE_PSLP, CUOPT_PRESOLVE_DEFAULT},
    {CUOPT_MULTIGPU_PDLP_PARTITIONER, reinterpret_cast<int*>(&pdlp_settings.multigpu_pdlp_partitioner), CUOPT_MULTIGPU_PDLP_PARTITIONER_AUTO, CUOPT_MULTIGPU_PDLP_PARTITIONER_ROUND_ROBIN, CUOPT_MULTIGPU_PDLP_PARTITIONER_AUTO},
    {CUOPT_MIP_DETERMINISM_MODE, &mip_settings.determinism_mode, CUOPT_MODE_OPPORTUNISTIC, CUOPT_MODE_DETERMINISTIC, CUOPT_MODE_OPPORTUNISTIC},
    {CUOPT_RANDOM_SEED, &mip_settings.seed, -1, std::numeric_limits<i_t>::max(), -1},
    {CUOPT_MIP_RELIABILITY_BRANCHING, &mip_settings.reliability_branching, -1, std::numeric_limits<i_t>::max(), -1},
    {CUOPT_PDLP_PRECISION, reinterpret_cast<int*>(&pdlp_settings.pdlp_precision), CUOPT_PDLP_DEFAULT_PRECISION, CUOPT_PDLP_MIXED_PRECISION, CUOPT_PDLP_DEFAULT_PRECISION},
    {CUOPT_PDLP_HYPER_REDUCED_MATRIX, reinterpret_cast<int*>(&pdlp_settings.hyper_params.reduced_matrix), CUOPT_PDLP_REDUCED_MATRIX_DEFAULT, CUOPT_PDLP_REDUCED_MATRIX_COLUMN_REDUCTION, CUOPT_PDLP_REDUCED_MATRIX_DEFAULT, "reduced-matrix mode: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_SYMMETRY, &mip_settings.symmetry, -1, 2, -1},
    {CUOPT_MIP_SCALING, &mip_settings.mip_scaling, CUOPT_MIP_SCALING_OFF, CUOPT_MIP_SCALING_NO_OBJECTIVE, CUOPT_MIP_SCALING_NO_OBJECTIVE},
    // MIP heuristic hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_HEURISTIC_POPULATION_SIZE, &mip_settings.mip_hyper_params.heuristic_population_size, 1, std::numeric_limits<i_t>::max(), 32, "max solutions in pool"},
    {CUOPT_MIP_HYPER_HEURISTIC_NUM_CPUFJ_THREADS, &mip_settings.mip_hyper_params.heuristic_num_cpufj_threads, 0, std::numeric_limits<i_t>::max(), 8, "parallel CPU FJ climbers"},
    {CUOPT_MIP_HYPER_HEURISTIC_PRESOLVE_MAX_ROUNDS, &mip_settings.mip_hyper_params.presolve_max_rounds, -1, std::numeric_limits<i_t>::max(), -1, "Papilo presolve rounds cap (<0 derives it from the problem, 0 keeps Papilo default)"},
    {CUOPT_MIP_HYPER_HEURISTIC_PAPILO_PROBING_MAX_BADGESIZE, &mip_settings.mip_hyper_params.presolve_papilo_probing_max_badgesize, -1, std::numeric_limits<i_t>::max(), -1, "ceiling on Papilo probing.minbadgesize (<0 derives it from the problem, 0 leaves it uncapped)"},
    {CUOPT_MIP_HYPER_HEURISTIC_STAGNATION_TRIGGER, &mip_settings.mip_hyper_params.heuristic_stagnation_trigger, 1, std::numeric_limits<i_t>::max(), 3, "FP loops w/o improvement before recombination"},
    {CUOPT_MIP_HYPER_HEURISTIC_MAX_ITERS_WITHOUT_IMPROVEMENT, &mip_settings.mip_hyper_params.heuristic_max_iterations_without_improvement, 1, std::numeric_limits<i_t>::max(), 8, "diversity step depth after stagnation"},
    {CUOPT_MIP_HYPER_HEURISTIC_N_OF_MINIMUMS_FOR_EXIT, &mip_settings.mip_hyper_params.heuristic_n_of_minimums_for_exit, 1, std::numeric_limits<i_t>::max(), 7000, "FJ baseline local-minima exit threshold"},
    {CUOPT_MIP_HYPER_HEURISTIC_ENABLED_RECOMBINERS, &mip_settings.mip_hyper_params.heuristic_enabled_recombiners, 0, 15, 15, "bitmask: 1=BP 2=FP 4=LS 8=SubMIP"},
    {CUOPT_MIP_HYPER_HEURISTIC_CYCLE_DETECTION_LENGTH, &mip_settings.mip_hyper_params.heuristic_cycle_detection_length, 1, std::numeric_limits<i_t>::max(), 30, "FP assignment cycle ring buffer length"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE, &mip_settings.mip_hyper_params.heuristic_fix_propagate, 0, 1, 1, "LP-guided fix-and-propagate on the root LP point (0 off, 1 on)"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_REPAIR, &mip_settings.mip_hyper_params.heuristic_fix_propagate_repair, 0, 1, 1, "fix-and-propagate repair of a pattern left infeasible: 0 none, 1 feasibility jump"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_VARIABLE_STRATEGY, &mip_settings.mip_hyper_params.heuristic_fix_propagate_variable_strategy, 0, 4, 1, "fixing order: 0 fractionality, 1 LP value, 2 reduced cost, 3 largest |reduced cost|, 4 type (binaries first, formulation order)"},
    {CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_VALUE_STRATEGY, &mip_settings.mip_hyper_params.heuristic_fix_propagate_value_strategy, 0, 8, 2, "fixing value: 0 upper bound, 1 lower bound, 2 round up, 3 round up or negative reduced cost, 4 round up above a fraction threshold, 5 round up with probability equal to the fractional part, 6 toward the objective, 7 against the objective, 8 random bound"},
    // Diving heuristic hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_DIVING_LINE_SEARCH, &mip_settings.mip_hyper_params.diving_line_search, -1, 1, -1, "line-search diving toggle: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_HYPER_DIVING_PSEUDOCOST, &mip_settings.mip_hyper_params.diving_pseudocost, -1, 1, -1, "pseudocost diving toggle: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_HYPER_DIVING_GUIDED, &mip_settings.mip_hyper_params.diving_guided, -1, 1, -1, "guided diving toggle: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_HYPER_DIVING_COEFFICIENT, &mip_settings.mip_hyper_params.diving_coefficient, -1, 1, -1, "coefficient diving toggle: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_HYPER_DIVING_FARKAS, &mip_settings.mip_hyper_params.diving_farkas, -1, 1, -1, "Farkas diving toggle: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_HYPER_DIVING_VECTOR_LENGTH, &mip_settings.mip_hyper_params.diving_vector_length, -1, 1, -1, "vector-length diving toggle: -1 automatic, 0 disabled, 1 enabled"},
    {CUOPT_MIP_HYPER_DIVING_NODE_LIMIT, &mip_settings.mip_hyper_params.diving_node_limit, 0, std::numeric_limits<i_t>::max(), 500, "maximum nodes explored per dive"},
    {CUOPT_MIP_HYPER_DIVING_BACKTRACK_LIMIT, &mip_settings.mip_hyper_params.diving_backtrack_limit, 0, std::numeric_limits<int16_t>::max(), 5, "maximum backtracking allowed per dive"},
    // Recursive sub-MIP (RINS) hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_SUBMIP_NODE_LIMIT_OFFSET, &mip_settings.mip_hyper_params.submip_node_limit_offset, 0, std::numeric_limits<i_t>::max(), 200, "base node limit for the sub-MIP"},
    {CUOPT_MIP_HYPER_SUBMIP_ITERATION_LIMIT_OFFSET, &mip_settings.mip_hyper_params.submip_iteration_limit_offset, 0, std::numeric_limits<i_t>::max(), 10000, "base sub-MIP simplex-iteration limit for root heuristics"},
    {CUOPT_MIP_HYPER_SUBMIP_MAX_LEVEL, &mip_settings.mip_hyper_params.submip_max_level, 0, std::numeric_limits<i_t>::max(), 10, "maximum sub-MIP recursion level"},
    // Branch-and-bound hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_BNB_NODES_PER_STEAL, &mip_settings.mip_hyper_params.bnb_nodes_per_steal, 1, std::numeric_limits<i_t>::max(), 10, "nodes taken from the victim in each steal attempt"},
    {CUOPT_MIP_HYPER_BNB_MAX_STEAL_ATTEMPTS, &mip_settings.mip_hyper_params.bnb_max_steal_attempts, 0, std::numeric_limits<i_t>::max(), 3, "steal attempts before giving up"},
    {CUOPT_MIP_HYPER_BNB_ROOT_HEURISTICS, &mip_settings.mip_hyper_params.bnb_root_heuristics, -1, 1, -1, "root heuristics toggle: -1 automatic, 0 disabled, 1 enabled"},
    // Bound propagation hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_BOUND_PROP_MAX_TIGHTENINGS_PER_VAR, &mip_settings.mip_hyper_params.bound_prop_max_tightenings_per_var, 1, std::numeric_limits<i_t>::max(), 50, "tightenings of one variable in a propagation call before it is no longer queued"},
    {CUOPT_BARRIER_PRESOLVE_BOUND_FREE_VARIABLES, &pdlp_settings.barrier_presolve_bound_free_variables, -1, 1, -1, "Bound free variables during barrier presolve: -1 automatic (default behavior), 0 disabled, 1 enabled"},
    {CUOPT_BARRIER_ADAPTIVE_REGULARIZATION, &pdlp_settings.barrier_adaptive_regularization, -1, 1, -1, "Adaptive regularization for barrier method: -1 automatic (default behavior), 0 disabled, 1 enabled"},
    // QCQP (barrier) scaling hyper-parameter
    {CUOPT_QCQP_HYPER_RUIZ_EQUILIBRATION, &pdlp_settings.qcqp_ruiz_equilibration, -1, 1, -1, "Ruiz equilibration for QCQP barrier scaling: -1 automatic (row/column imbalance heuristic), 0 disabled, 1 enabled"},
    {CUOPT_BARRIER_HYPER_GPU_RUIZ_NNZ_THRESHOLD, &pdlp_settings.gpu_ruiz_nnz_threshold, 0, std::numeric_limits<i_t>::max(), 500000, "nnz(A)+nnz(Q) at or above which barrier Ruiz equilibration runs on GPU instead of CPU"},
    // Overrides the pdlp_solver_mode preset when not -1 (hidden: name contains "hyper_")
    {CUOPT_PDLP_HYPER_PROJECT_INITIAL_PRIMAL, &pdlp_settings.project_initial_primal_override, -1, 1, -1, "project the initial primal onto its bounds: -1 solver-mode preset, 0 off, 1 on"},
  };

    // Bool parameters
  bool_parameters = {
    {CUOPT_INFEASIBILITY_DETECTION, &pdlp_settings.detect_infeasibility, false},
    {CUOPT_STRICT_INFEASIBILITY, &pdlp_settings.strict_infeasibility, false},
    {CUOPT_PER_CONSTRAINT_RESIDUAL, &pdlp_settings.per_constraint_residual, false},
    {CUOPT_SAVE_BEST_PRIMAL_SO_FAR, &pdlp_settings.save_best_primal_so_far, false},
    {CUOPT_FIRST_PRIMAL_FEASIBLE, &pdlp_settings.first_primal_feasible, false},
    {CUOPT_LOG_TO_CONSOLE, &pdlp_settings.log_to_console, true},
    {CUOPT_LOG_TO_CONSOLE, &mip_settings.log_to_console, true},
    {CUOPT_CROSSOVER, &pdlp_settings.crossover, false},
    {CUOPT_ELIMINATE_DENSE_COLUMNS, &pdlp_settings.eliminate_dense_columns, true},
    {CUOPT_CUDSS_DETERMINISTIC, &pdlp_settings.cudss_deterministic, false},
    {CUOPT_DUAL_POSTSOLVE, &pdlp_settings.dual_postsolve, true},
    {CUOPT_SEQUENCE_SOLVE, &pdlp_settings.sequence_solve, false},
    {CUOPT_BARRIER_ADAPTIVE_ITERATIVE_REFINEMENT, &pdlp_settings.barrier_adaptive_iterative_refinement, false},
    {CUOPT_MIP_PROBING, &mip_settings.probing, true},
    {CUOPT_MIP_HEURISTICS_ONLY, &deprecated_heuristics_only, false, "deprecated; has no effect", true},
    // Diving heuristic hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_HEURISTIC_SHOW_TYPE, &mip_settings.mip_hyper_params.heuristic_show_type, false, "log the diving, sub-MIP or CPU FJ heuristic type when it finds a new incumbent"},
    // Recursive sub-MIP (RINS) hyper-parameters (hidden from default --help: name contains "hyper_")
    {CUOPT_MIP_HYPER_SUBMIP_ENABLE_CPUFJ, &mip_settings.mip_hyper_params.submip_enable_cpufj, true, "run CPU FJ over the sub-MIP"},
    {CUOPT_MIP_HYPER_BLOCK_BVE, &mip_settings.mip_hyper_params.presolve_block_bve, true, "eliminate blocks of binaries in cuOpt's MIP presolve (needs " CUOPT_MIP_PROBING ")"},
    {CUOPT_MIP_HYPER_PRESOLVE_INDICATOR_STRENGTHENING, &mip_settings.mip_hyper_params.presolve_indicator_strengthening, true, "append implied indicator rows and lift capacity rows before Papilo presolve"},
    {CUOPT_MIP_HYPER_ROOT_PDLP_DUAL_BOUND, &mip_settings.mip_hyper_params.bnb_root_pdlp_dual_bound, false, "report the root PDLP dual bound every 1000 iterations"},
    // PDLP scaling hyper-parameter (hidden from default --help: name contains "hyper_")
    {CUOPT_PDLP_HYPER_ENABLE_CURTIS_REID_SCALING, &pdlp_settings.hyper_params.do_curtis_reid_scaling, true, "Curtis-Reid prescaling, run before Ruiz/Pock-Chambolle scaling"},
  };
  // String parameters
  string_parameters = {
    {CUOPT_LOG_FILE,  &mip_settings.log_file, ""},
    {CUOPT_LOG_FILE,  &pdlp_settings.log_file, ""},
    {CUOPT_SOLUTION_FILE,  &mip_settings.sol_file, ""},
    {CUOPT_SOLUTION_FILE,  &pdlp_settings.sol_file, ""},
    {CUOPT_USER_PROBLEM_FILE, &mip_settings.user_problem_file, ""},
    {CUOPT_USER_PROBLEM_FILE, &pdlp_settings.user_problem_file, ""},
    {CUOPT_PRESOLVE_FILE, &mip_settings.presolve_file, ""},
    {CUOPT_PRESOLVE_FILE, &pdlp_settings.presolve_file, ""},
  };
  // clang-format on
}

#if MIP_INSTANTIATE_FLOAT
// Emits the ctor/dtor/copy for the whole class; solver_settings.cpp deliberately does not,
// because those need CUDA (see the note there).
template class CUOPT_EXPORT solver_settings_t<int, float>;
#endif

#if MIP_INSTANTIATE_DOUBLE
// Emits the ctor/dtor/copy for the whole class; solver_settings.cpp deliberately does not,
// because those need CUDA (see the note there).
template class CUOPT_EXPORT solver_settings_t<int, double>;
#endif

}  // namespace CUOPT_EXPORT mathematical_optimization
}  // namespace cuopt
