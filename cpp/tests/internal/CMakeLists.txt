# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# Single binary for all numopt tests that require internal symbols (cuopt_static).
# Add new internal numopt tests here instead of creating separate STATIC_LIB targets.
ConfigureTest(NUMOPT_INTERNAL_TEST
    ${CUOPT_TEST_DIR}/internal/main.cu
    # utilities
    ${CUOPT_TEST_DIR}/utilities/test_timer.cpp
    # dual_simplex
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/solve.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/primal.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/domain_propagation.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/solve_barrier.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/device_sparse_matrix_test.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/right_looking_ldlt.cpp
    # linear_programming
    ${CUOPT_TEST_DIR}/linear_programming/pdlp_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/pdlp_memory_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/optimization_problem_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/reduced_matrix_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/presolve_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/parser_test.cpp
    # mip
    ${CUOPT_TEST_DIR}/mip/lns_test.cu
    ${CUOPT_TEST_DIR}/mip/miplib_test.cu
    ${CUOPT_TEST_DIR}/mip/mip_node_test.cpp
    ${CUOPT_TEST_DIR}/mip/problem_test.cu
    ${CUOPT_TEST_DIR}/mip/population_test.cu
    ${CUOPT_TEST_DIR}/mip/elim_var_remap_test.cu
    ${CUOPT_TEST_DIR}/mip/bounds_standardization_test.cu
    ${CUOPT_TEST_DIR}/mip/multi_probe_test.cu
    ${CUOPT_TEST_DIR}/mip/cuts_test.cu
    ${CUOPT_TEST_DIR}/mip/unit_test.cu
    ${CUOPT_TEST_DIR}/mip/integer_with_real_bounds.cu
    ${CUOPT_TEST_DIR}/mip/empty_fixed_problems_test.cu
    ${CUOPT_TEST_DIR}/mip/presolve_test.cu
    ${CUOPT_TEST_DIR}/mip/block_bve_test.cu
    ${CUOPT_TEST_DIR}/mip/bhw_coeff_reduce_test.cpp
    ${CUOPT_TEST_DIR}/mip/gf2_presolve_test.cpp
    ${CUOPT_TEST_DIR}/mip/indicator_strengthening_test.cpp
    ${CUOPT_TEST_DIR}/mip/probing_implied_bound_test.cpp
    ${CUOPT_TEST_DIR}/mip/arc_flow_test.cu
    ${CUOPT_TEST_DIR}/mip/single_lock_dual_aggregation_test.cpp
    ${CUOPT_TEST_DIR}/mip/termination_test.cu
    ${CUOPT_TEST_DIR}/mip/determinism_test.cu
    # qp
    ${CUOPT_TEST_DIR}/qp/unit_tests/mps_ranged_rows_test.cu
    # socp
    ${CUOPT_TEST_DIR}/socp/barrier_kernels_test.cu
    ${CUOPT_TEST_DIR}/socp/second_order_cone_kernels.cu
    ${CUOPT_TEST_DIR}/socp/sparse_augmented_kkt_test.cu
    ${CUOPT_TEST_DIR}/socp/solve_barrier_socp.cu
    ${CUOPT_TEST_DIR}/socp/general_quadratic_test.cu
    ${CUOPT_TEST_DIR}/socp/scaling_test.cu
    LABELS numopt
    STATIC_LIB)
