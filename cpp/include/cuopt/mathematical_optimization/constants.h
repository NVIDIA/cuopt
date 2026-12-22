/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#ifndef CUOPT_CONSTANTS_H
#define CUOPT_CONSTANTS_H

#ifdef __cplusplus
#include <limits>
#else
#include <math.h>
#endif

#define CUOPT_INSTANTIATE_FLOAT  0
#define CUOPT_INSTANTIATE_DOUBLE 1
#define CUOPT_INSTANTIATE_INT32  1
#define CUOPT_INSTANTIATE_INT64  0

/* @brief LP/MIP parameter string constants */
#define CUOPT_ABSOLUTE_DUAL_TOLERANCE               "absolute_dual_tolerance"
#define CUOPT_RELATIVE_DUAL_TOLERANCE               "relative_dual_tolerance"
#define CUOPT_ABSOLUTE_PRIMAL_TOLERANCE             "absolute_primal_tolerance"
#define CUOPT_RELATIVE_PRIMAL_TOLERANCE             "relative_primal_tolerance"
#define CUOPT_ABSOLUTE_GAP_TOLERANCE                "absolute_gap_tolerance"
#define CUOPT_RELATIVE_GAP_TOLERANCE                "relative_gap_tolerance"
#define CUOPT_INFEASIBILITY_DETECTION               "infeasibility_detection"
#define CUOPT_STRICT_INFEASIBILITY                  "strict_infeasibility"
#define CUOPT_PRIMAL_INFEASIBLE_TOLERANCE           "primal_infeasible_tolerance"
#define CUOPT_DUAL_INFEASIBLE_TOLERANCE             "dual_infeasible_tolerance"
#define CUOPT_ITERATION_LIMIT                       "iteration_limit"
#define CUOPT_TIME_LIMIT                            "time_limit"
#define CUOPT_WORK_LIMIT                            "work_limit"
#define CUOPT_NODE_LIMIT                            "node_limit"
#define CUOPT_PDLP_SOLVER_MODE                      "pdlp_solver_mode"
#define CUOPT_METHOD                                "method"
#define CUOPT_LARGE_NNZ_THRESHOLD                   "large_nnz_threshold"
#define CUOPT_PER_CONSTRAINT_RESIDUAL               "per_constraint_residual"
#define CUOPT_SAVE_BEST_PRIMAL_SO_FAR               "save_best_primal_so_far"
#define CUOPT_FIRST_PRIMAL_FEASIBLE                 "first_primal_feasible"
#define CUOPT_LOG_FILE                              "log_file"
#define CUOPT_LOG_TO_CONSOLE                        "log_to_console"
#define CUOPT_CROSSOVER                             "crossover"
#define CUOPT_FOLDING                               "folding"
#define CUOPT_AUGMENTED                             "augmented"
#define CUOPT_DUALIZE                               "dualize"
#define CUOPT_ORDERING                              "ordering"
#define CUOPT_BARRIER_DUAL_INITIAL_POINT            "barrier_dual_initial_point"
#define CUOPT_POSTSOLVE_INFO                        "postsolve_info"
#define CUOPT_BARRIER_PRESOLVE_BOUND_FREE_VARIABLES "barrier_presolve_bound_free_variables"
#define CUOPT_BARRIER_ITERATIVE_REFINEMENT          "barrier_iterative_refinement"
#define CUOPT_BARRIER_ADAPTIVE_ITERATIVE_REFINEMENT "barrier_adaptive_iterative_refinement"
#define CUOPT_BARRIER_ADAPTIVE_REGULARIZATION       "barrier_adaptive_regularization"
#define CUOPT_BARRIER_PRIMAL_REGULARIZATION         "barrier_primal_regularization"
#define CUOPT_BARRIER_DUAL_REGULARIZATION           "barrier_dual_regularization"
#define CUOPT_BARRIER_STEP_SCALE                    "barrier_step_scale"
#define CUOPT_ELIMINATE_DENSE_COLUMNS               "eliminate_dense_columns"
#define CUOPT_CUDSS_DETERMINISTIC                   "cudss_deterministic"
#define CUOPT_CUDSS_ND_NLEVELS                      "cudss_nd_nlevels"
#define CUOPT_CUDSS_HYBRID_EXECUTE_MODE             "cudss_hybrid_execute_mode"
#define CUOPT_PRESOLVE                              "presolve"
#define CUOPT_DUAL_SIMPLEX_INITIAL_PERTURBATION     "dual_simplex_initial_perturbation"
#define CUOPT_DUAL_SIMPLEX_REMOVE_PERTURBATION      "dual_simplex_remove_perturbation"
#define CUOPT_PRIMAL_SIMPLEX_PRICING                "primal_simplex_pricing"
#define CUOPT_MIP_PROBING                           "mip_probing"
#define CUOPT_DUAL_POSTSOLVE                        "dual_postsolve"
#define CUOPT_SEQUENCE_SOLVE                        "sequence_solve"
#define CUOPT_MIP_DETERMINISM_MODE                  "mip_determinism_mode"
#define CUOPT_MIP_ABSOLUTE_TOLERANCE                "mip_absolute_tolerance"
#define CUOPT_MIP_RELATIVE_TOLERANCE                "mip_relative_tolerance"
#define CUOPT_MIP_INTEGRALITY_TOLERANCE             "mip_integrality_tolerance"
#define CUOPT_MIP_ABSOLUTE_GAP                      "mip_absolute_gap"
#define CUOPT_MIP_RELATIVE_GAP                      "mip_relative_gap"
#define CUOPT_MIP_SCALING                           "mip_scaling"
#define CUOPT_MIP_PRESOLVE                          "mip_presolve"
#define CUOPT_MIP_SYMMETRY                          "mip_symmetry"
#define CUOPT_MIP_RELIABILITY_BRANCHING             "mip_reliability_branching"
#define CUOPT_MIP_CUT_PASSES                        "mip_cut_passes"
#define CUOPT_MIP_MIXED_INTEGER_ROUNDING_CUTS       "mip_mixed_integer_rounding_cuts"
#define CUOPT_MIP_MIXED_INTEGER_GOMORY_CUTS         "mip_mixed_integer_gomory_cuts"
#define CUOPT_MIP_KNAPSACK_CUTS                     "mip_knapsack_cuts"
#define CUOPT_MIP_FLOW_COVER_CUTS                   "mip_flow_cover_cuts"
#define CUOPT_MIP_IMPLIED_BOUND_CUTS                "mip_implied_bound_cuts"
#define CUOPT_MIP_CLIQUE_CUTS                       "mip_clique_cuts"
#define CUOPT_MIP_ZERO_HALF_CUTS                    "mip_zero_half_cuts"
#define CUOPT_MIP_STRONG_CHVATAL_GOMORY_CUTS        "mip_strong_chvatal_gomory_cuts"
#define CUOPT_MIP_REDUCED_COST_STRENGTHENING        "mip_reduced_cost_strengthening"
#define CUOPT_MIP_DUAL_DEGENERATE_FEASIBILITY_PUMP  "mip_dual_degenerate_feasibility_pump"
#define CUOPT_MIP_PRIMAL_DEGENERATE_PIVOTS          "mip_primal_degenerate_pivots"
#define CUOPT_MIP_DUAL_DEGENERATE_PIVOTS            "mip_dual_degenerate_pivots"
#define CUOPT_MIP_RINS                              "mip_rins"
#define CUOPT_MIP_RENS                              "mip_rens"
#define CUOPT_MIP_MUTATION                          "mip_mutation"
#define CUOPT_MIP_OBJECTIVE_STEP                    "mip_objective_step"
#define CUOPT_MIP_CUT_CHANGE_THRESHOLD              "mip_cut_change_threshold"
#define CUOPT_MIP_CUT_MIN_ORTHOGONALITY             "mip_cut_min_orthogonality"
#define CUOPT_MIP_BATCH_PDLP_STRONG_BRANCHING       "mip_batch_pdlp_strong_branching"
#define CUOPT_MIP_BATCH_PDLP_RELIABILITY_BRANCHING  "mip_batch_pdlp_reliability_branching"
#define CUOPT_MIP_STRONG_BRANCHING_SIMPLEX_ITERATION_LIMIT \
  "mip_strong_branching_simplex_iteration_limit"

#define CUOPT_SOLUTION_FILE             "solution_file"
#define CUOPT_NUM_CPU_THREADS           "num_cpu_threads"
#define CUOPT_NUM_GPUS                  "num_gpus"
#define CUOPT_MULTIGPU_PDLP_PARTITIONER "multigpu_pdlp_partitioner"
#define CUOPT_USER_PROBLEM_FILE         "user_problem_file"
#define CUOPT_PRESOLVE_FILE             "presolve_file"
#define CUOPT_RANDOM_SEED               "random_seed"
#define CUOPT_PDLP_PRECISION            "pdlp_precision"
#define CUOPT_MIP_SEMICONTINUOUS_BIG_M  "mip_semi_continuous_big_m"

#define CUOPT_MIP_HYPER_HEURISTIC_POPULATION_SIZE     "mip_hyper_heuristic_population_size"
#define CUOPT_MIP_HYPER_HEURISTIC_NUM_CPUFJ_THREADS   "mip_hyper_heuristic_num_cpufj_threads"
#define CUOPT_MIP_HYPER_HEURISTIC_PRESOLVE_MAX_ROUNDS "mip_hyper_heuristic_presolve_max_rounds"
#define CUOPT_MIP_HYPER_HEURISTIC_PAPILO_PROBING_MAX_BADGESIZE \
  "mip_hyper_heuristic_papilo_probing_max_badgesize"
#define CUOPT_MIP_HYPER_HEURISTIC_ROOT_LP_TIME_RATIO "mip_hyper_heuristic_root_lp_time_ratio"
#define CUOPT_MIP_HYPER_HEURISTIC_ROOT_LP_MAX_TIME   "mip_hyper_heuristic_root_lp_max_time"
#define CUOPT_MIP_HYPER_HEURISTIC_STAGNATION_TRIGGER "mip_hyper_heuristic_stagnation_trigger"
#define CUOPT_MIP_HYPER_HEURISTIC_MAX_ITERS_WITHOUT_IMPROVEMENT \
  "mip_hyper_heuristic_max_iterations_without_improvement"
#define CUOPT_MIP_HYPER_HEURISTIC_INITIAL_INFEASIBILITY_WEIGHT \
  "mip_hyper_heuristic_initial_infeasibility_weight"
#define CUOPT_MIP_HYPER_HEURISTIC_N_OF_MINIMUMS_FOR_EXIT \
  "mip_hyper_heuristic_n_of_minimums_for_exit"
#define CUOPT_MIP_HYPER_HEURISTIC_ENABLED_RECOMBINERS "mip_hyper_heuristic_enabled_recombiners"
#define CUOPT_MIP_HYPER_HEURISTIC_CYCLE_DETECTION_LENGTH \
  "mip_hyper_heuristic_cycle_detection_length"
#define CUOPT_MIP_HYPER_HEURISTIC_RELAXED_LP_TIME_LIMIT "mip_hyper_heuristic_relaxed_lp_time_limit"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE         "mip_hyper_heuristic_fix_propagate"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_VARIABLE_STRATEGY \
  "mip_hyper_heuristic_fix_propagate_variable_strategy"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_VALUE_STRATEGY \
  "mip_hyper_heuristic_fix_propagate_value_strategy"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_VALUE_PARAM \
  "mip_hyper_heuristic_fix_propagate_value_param"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_TIME_RATIO \
  "mip_hyper_heuristic_fix_propagate_time_ratio"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_MAX_TIME \
  "mip_hyper_heuristic_fix_propagate_max_time"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_CONTINUOUS_MIN_IMPROVEMENT \
  "mip_hyper_heuristic_fix_propagate_continuous_min_improvement"
#define CUOPT_MIP_HYPER_HEURISTIC_FIX_PROPAGATE_REPAIR "mip_hyper_heuristic_fix_propagate_repair"
#define CUOPT_MIP_HYPER_HEURISTIC_RELATED_VARS_TIME_LIMIT \
  "mip_hyper_heuristic_related_vars_time_limit"

/* @brief Diving heuristic toggles: -1 automatic, 0 disabled, 1 enabled */
#define CUOPT_MIP_HYPER_DIVING_LINE_SEARCH   "mip_hyper_diving_line_search"
#define CUOPT_MIP_HYPER_DIVING_PSEUDOCOST    "mip_hyper_diving_pseudocost"
#define CUOPT_MIP_HYPER_DIVING_GUIDED        "mip_hyper_diving_guided"
#define CUOPT_MIP_HYPER_DIVING_COEFFICIENT   "mip_hyper_diving_coefficient"
#define CUOPT_MIP_HYPER_DIVING_FARKAS        "mip_hyper_diving_farkas"
#define CUOPT_MIP_HYPER_DIVING_VECTOR_LENGTH "mip_hyper_diving_vector_length"
/* @brief Diving heuristic limits */
#define CUOPT_MIP_HYPER_DIVING_NODE_LIMIT             "mip_hyper_diving_node_limit"
#define CUOPT_MIP_HYPER_DIVING_ITERATION_LIMIT_FACTOR "mip_hyper_diving_iteration_limit_factor"
#define CUOPT_MIP_HYPER_DIVING_BACKTRACK_LIMIT        "mip_hyper_diving_backtrack_limit"
/* @brief Show per-strategy diving/sub-MIP/FJ symbol in logs instead of a generic 'D'/'S'/'H' */
#define CUOPT_MIP_HYPER_HEURISTIC_SHOW_TYPE "mip_hyper_heuristic_show_type"

/* @brief Recursive sub-MIP (RINS) hyper-parameters */
#define CUOPT_MIP_HYPER_SUBMIP_BASE_TARGET_FIXRATE    "mip_hyper_submip_base_target_fixrate"
#define CUOPT_MIP_HYPER_SUBMIP_MIN_FIXRATE            "mip_hyper_submip_min_fixrate"
#define CUOPT_MIP_HYPER_SUBMIP_MIN_FIXRATE_CAP        "mip_hyper_submip_min_fixrate_cap"
#define CUOPT_MIP_HYPER_SUBMIP_TARGET_MIP_GAP         "mip_hyper_submip_target_mip_gap"
#define CUOPT_MIP_HYPER_SUBMIP_NODE_LIMIT_OFFSET      "mip_hyper_submip_node_limit_offset"
#define CUOPT_MIP_HYPER_SUBMIP_ITERATION_LIMIT_OFFSET "mip_hyper_submip_iteration_limit_offset"
#define CUOPT_MIP_HYPER_SUBMIP_MAX_LEVEL              "mip_hyper_submip_max_level"
#define CUOPT_MIP_HYPER_SUBMIP_ITERATION_LIMIT_RATIO  "mip_hyper_submip_iteration_limit_ratio"
#define CUOPT_MIP_HYPER_SUBMIP_ROUND_CLOSE_RATIO      "mip_hyper_submip_round_close_ratio"
#define CUOPT_MIP_HYPER_SUBMIP_ENABLE_CPUFJ           "mip_hyper_submip_enable_cpufj"

/* @brief Branch-and-bound hyper-parameters */
#define CUOPT_MIP_HYPER_BNB_BFS_WORKERS_RATIO    "mip_hyper_bnb_bfs_workers_ratio"
#define CUOPT_MIP_HYPER_BNB_DIVING_WORKERS_RATIO "mip_hyper_bnb_diving_workers_ratio"
#define CUOPT_MIP_HYPER_BNB_SUBMIP_WORKERS_RATIO "mip_hyper_bnb_submip_workers_ratio"
#define CUOPT_MIP_HYPER_BNB_STEAL_CHANCE         "mip_hyper_bnb_steal_chance"
#define CUOPT_MIP_HYPER_BNB_NODES_PER_STEAL      "mip_hyper_bnb_nodes_per_steal"
#define CUOPT_MIP_HYPER_BNB_MAX_STEAL_ATTEMPTS   "mip_hyper_bnb_max_steal_attempts"
#define CUOPT_MIP_HYPER_BNB_ROOT_HEURISTICS      "mip_hyper_bnb_root_heuristics"

/* @brief Bound propagation hyper-parameters */
#define CUOPT_MIP_HYPER_BOUND_PROP_MIN_DOMAIN_REDUCTION "mip_hyper_bound_prop_min_domain_reduction"
#define CUOPT_MIP_HYPER_BOUND_PROP_MIN_ABS_STEP_FACTOR  "mip_hyper_bound_prop_min_abs_step_factor"
#define CUOPT_MIP_HYPER_BOUND_PROP_MIN_REL_INTEGER_STEP "mip_hyper_bound_prop_min_rel_integer_step"
#define CUOPT_MIP_HYPER_BOUND_PROP_MAX_TIGHTENINGS_PER_VAR \
  "mip_hyper_bound_prop_max_tightenings_per_var"

/* @brief Block bounded-variable-elimination step of cuOpt's internal MIP presolve */
#define CUOPT_MIP_HYPER_BLOCK_BVE "mip_hyper_block_bve"

/* @brief Indicator-strengthening step that runs before Papilo presolve on MIPs */
#define CUOPT_MIP_HYPER_PRESOLVE_INDICATOR_STRENGTHENING \
  "mip_hyper_presolve_indicator_strengthening"

/* @brief Report the root PDLP dual bound every 1000 iterations while the root LP is solving */
#define CUOPT_MIP_HYPER_ROOT_PDLP_DUAL_BOUND "mip_hyper_root_pdlp_dual_bound"

/* @brief QCQP (barrier) scaling hyper-parameters */
#define CUOPT_QCQP_HYPER_RUIZ_EQUILIBRATION "qcqp_hyper_ruiz_equilibration"

/* @brief Barrier scaling hyper-parameter: CPU/GPU Ruiz crossover */
#define CUOPT_BARRIER_HYPER_GPU_RUIZ_NNZ_THRESHOLD "barrier_hyper_gpu_ruiz_nnz_threshold"

/* @brief PDLP scaling hyper-parameter: Curtis-Reid prescaling toggle */
#define CUOPT_PDLP_HYPER_ENABLE_CURTIS_REID_SCALING "pdlp_hyper_enable_curtis_reid_scaling"

/* @brief PDLP reduced-matrix mode */
#define CUOPT_PDLP_HYPER_REDUCED_MATRIX "pdlp_hyper_reduced_matrix"

/* @brief PDLP hyper-parameter: -1 solver-mode preset, 0 off, 1 on */
#define CUOPT_PDLP_HYPER_PROJECT_INITIAL_PRIMAL "pdlp_hyper_project_initial_primal"

/* @brief Barrier initial point safeguard */
#define CUOPT_BARRIER_INITIAL_POINT_SAFEGUARD "barrier_initial_point_safeguard"

/* @brief Deprecated: accepted and ignored */
#define CUOPT_MIP_HEURISTICS_ONLY                     "mip_heuristics_only"
#define CUOPT_MIP_HYPER_HEURISTIC_RINS_TIME_LIMIT     "mip_hyper_heuristic_rins_time_limit"
#define CUOPT_MIP_HYPER_HEURISTIC_RINS_MAX_TIME_LIMIT "mip_hyper_heuristic_rins_max_time_limit"
#define CUOPT_MIP_HYPER_HEURISTIC_RINS_FIX_RATE       "mip_hyper_heuristic_rins_fix_rate"

/* @brief MIP determinism mode constants */
#define CUOPT_MODE_OPPORTUNISTIC 0
#define CUOPT_MODE_DETERMINISTIC 1

/* @brief LP/MIP termination status constants */
#define CUOPT_TERMINATION_STATUS_NO_TERMINATION          0
#define CUOPT_TERMINATION_STATUS_OPTIMAL                 1
#define CUOPT_TERMINATION_STATUS_INFEASIBLE              2
#define CUOPT_TERMINATION_STATUS_UNBOUNDED               3
#define CUOPT_TERMINATION_STATUS_ITERATION_LIMIT         4
#define CUOPT_TERMINATION_STATUS_TIME_LIMIT              5
#define CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR         6
#define CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE         7
#define CUOPT_TERMINATION_STATUS_FEASIBLE_FOUND          8
#define CUOPT_TERMINATION_STATUS_CONCURRENT_LIMIT        9
#define CUOPT_TERMINATION_STATUS_WORK_LIMIT              10
#define CUOPT_TERMINATION_STATUS_UNBOUNDED_OR_INFEASIBLE 11

/* @brief The objective sense constants */
#define CUOPT_MINIMIZE 1
#define CUOPT_MAXIMIZE -1

/* @brief The constraint sense constants */
#define CUOPT_LESS_THAN    'L'
#define CUOPT_GREATER_THAN 'G'
#define CUOPT_EQUAL        'E'

/* @brief The variable type constants */
#define CUOPT_CONTINUOUS      'C'
#define CUOPT_INTEGER         'I'
#define CUOPT_SEMI_CONTINUOUS 'S'

/* @brief The infinity constant */
#ifdef __cplusplus
// Use the C++11 standard library for INFINITY
#define CUOPT_INFINITY std::numeric_limits<double>::infinity()
#else
// Use the C99 standard macro for INFINITY
#define CUOPT_INFINITY INFINITY
#endif

#define CUOPT_PDLP_SOLVER_MODE_STABLE1     0
#define CUOPT_PDLP_SOLVER_MODE_STABLE2     1
#define CUOPT_PDLP_SOLVER_MODE_METHODICAL1 2
#define CUOPT_PDLP_SOLVER_MODE_FAST1       3
#define CUOPT_PDLP_SOLVER_MODE_STABLE3     4

#define CUOPT_METHOD_CONCURRENT     0
#define CUOPT_METHOD_PDLP           1
#define CUOPT_METHOD_DUAL_SIMPLEX   2
#define CUOPT_METHOD_BARRIER        3
#define CUOPT_METHOD_PRIMAL_SIMPLEX 4
#define CUOPT_METHOD_UNSET          5

#define CUOPT_BARRIER_DUAL_INITIAL_POINT_AUTOMATIC             -1
#define CUOPT_BARRIER_DUAL_INITIAL_POINT_LUSTIG_MARSTEN_SHANNO 0
#define CUOPT_BARRIER_DUAL_INITIAL_POINT_LEAST_SQUARES         1
#define CUOPT_BARRIER_DUAL_INITIAL_POINT_SEDUMI_MU             2

/* @brief PDLP precision mode constants */
#define CUOPT_PDLP_DEFAULT_PRECISION -1
#define CUOPT_PDLP_SINGLE_PRECISION  0
#define CUOPT_PDLP_DOUBLE_PRECISION  1
#define CUOPT_PDLP_MIXED_PRECISION   2

/* @brief PDLP reduced-matrix mode constants */
#define CUOPT_PDLP_REDUCED_MATRIX_DEFAULT          -1
#define CUOPT_PDLP_REDUCED_MATRIX_OFF              0
#define CUOPT_PDLP_REDUCED_MATRIX_COLUMN_REDUCTION 1

/* @brief File format constants for problem I/O */
#define CUOPT_FILE_FORMAT_MPS 0
#define CUOPT_FILE_FORMAT_LP  1

/* @brief Status codes constants -- shared with cuopt::client, defined in status_codes.h */
#include "cuopt/status_codes.h"

#define CUOPT_PRESOLVE_DEFAULT -1
#define CUOPT_PRESOLVE_OFF     0
#define CUOPT_PRESOLVE_PAPILO  1
#define CUOPT_PRESOLVE_PSLP    2

/* @brief multigpu_pdlp_partitioner values.
 * Auto: pick automatically (RoundRobin on 1 GPU, KaMinPar otherwise).
 * KaMinPar: multi-threaded KaMinPar graph partitioner.
 * RoundRobin: round-robin assignment, no graph. */
#define CUOPT_MULTIGPU_PDLP_PARTITIONER_AUTO        0
#define CUOPT_MULTIGPU_PDLP_PARTITIONER_KAMINPAR    1
#define CUOPT_MULTIGPU_PDLP_PARTITIONER_ROUND_ROBIN 2

/* @brief MIP scaling mode constants */
#define CUOPT_MIP_SCALING_OFF          0
#define CUOPT_MIP_SCALING_ON           1
#define CUOPT_MIP_SCALING_NO_OBJECTIVE 2

/* @brief Iterative refinement for barrier method */
#define CUOPT_BARRIER_ITERATIVE_REFINEMENT_DEFAULT -1
#define CUOPT_BARRIER_ITERATIVE_REFINEMENT_OFF     0
#define CUOPT_BARRIER_ITERATIVE_REFINEMENT_ALWAYS  1
#define CUOPT_BARRIER_ITERATIVE_REFINEMENT_DYNAMIC 2

/* @brief Scalar problem attribute selectors
 * Passed as cuopt_int_t; the valid set depends on the accessor's value type. */
#define CUOPT_ATTR_NUM_VARIABLES             0
#define CUOPT_ATTR_NUM_CONSTRAINTS           1
#define CUOPT_ATTR_NUM_NONZEROS              2
#define CUOPT_ATTR_NUM_INTEGERS              3
#define CUOPT_ATTR_OBJECTIVE_SENSE           4
#define CUOPT_ATTR_OBJECTIVE_OFFSET          5
#define CUOPT_ATTR_OBJECTIVE_SCALING_FACTOR  6
#define CUOPT_ATTR_PROBLEM_CATEGORY          7
#define CUOPT_ATTR_IS_MIP                    8
#define CUOPT_ATTR_HAS_QUADRATIC_OBJECTIVE   9
#define CUOPT_ATTR_HAS_QUADRATIC_CONSTRAINTS 10
#define CUOPT_ATTR_NUM_LINEAR_CONSTRAINTS    11
#define CUOPT_ATTR_NUM_QUADRATIC_CONSTRAINTS 12

/* @brief Numeric/char array problem attribute selectors
 * (see cuOptGetProblem{Float,Char}ArrayAttribute; sized by num_variables / num_constraints).
 * Passed as cuopt_int_t. Numbered in a separate range from the scalar selectors for safety.
 */
#define CUOPT_ARRAY_ATTR_OBJECTIVE_COEFFICIENTS  100
#define CUOPT_ARRAY_ATTR_VARIABLE_LOWER_BOUNDS   101
#define CUOPT_ARRAY_ATTR_VARIABLE_UPPER_BOUNDS   102
#define CUOPT_ARRAY_ATTR_CONSTRAINT_LOWER_BOUNDS 103
#define CUOPT_ARRAY_ATTR_CONSTRAINT_UPPER_BOUNDS 104
#define CUOPT_ARRAY_ATTR_CONSTRAINT_RHS          105
#define CUOPT_ARRAY_ATTR_CONSTRAINT_SENSE        106
#define CUOPT_ARRAY_ATTR_VARIABLE_TYPES          107

/* @brief String-array problem attribute selectors (see cuOptGetProblemStringArrayAttribute).
 * Passed as cuopt_int_t; numbered in a separate range from the scalar and array selectors. */
#define CUOPT_STRING_ARRAY_VARIABLE_NAMES 200
#define CUOPT_STRING_ARRAY_ROW_NAMES      201

/* @brief Scalar solution attribute selectors
 * (see cuOptGetSolution{Int,Float}Attribute). Passed as cuopt_int_t; numbered in a separate
 * range from the problem selectors.
 *
 * Which of these a solution carries depends on the class of problem that produced it; the
 * accessors return CUOPT_INVALID_ARGUMENT for one that does not apply. Use CUOPT_ATTR_IS_MIP on
 * the originating problem to determine the class.
 */
#define CUOPT_SOLUTION_ATTR_LP_PRIMAL_RESIDUAL               300
#define CUOPT_SOLUTION_ATTR_LP_DUAL_RESIDUAL                 301
#define CUOPT_SOLUTION_ATTR_LP_GAP                           302
#define CUOPT_SOLUTION_ATTR_LP_NUM_ITERATIONS                303
#define CUOPT_SOLUTION_ATTR_LP_SOLVED_BY                     304
#define CUOPT_SOLUTION_ATTR_MIP_PRESOLVE_TIME                305
#define CUOPT_SOLUTION_ATTR_MIP_NUM_NODES                    306
#define CUOPT_SOLUTION_ATTR_MIP_NUM_SIMPLEX_ITERATIONS       307
#define CUOPT_SOLUTION_ATTR_MIP_MAX_CONSTRAINT_VIOLATION     308
#define CUOPT_SOLUTION_ATTR_MIP_MAX_INT_VIOLATION            309
#define CUOPT_SOLUTION_ATTR_MIP_MAX_VARIABLE_BOUND_VIOLATION 310

#endif  // CUOPT_CONSTANTS_H
