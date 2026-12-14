# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

set(BRANCH_AND_BOUND_SRC_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/branch_and_bound.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/degenerate_pivots.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/pseudo_costs.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/diving_heuristics.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/domain_propagation.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/solve_node.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/heuristic_worker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/recursive_submip.cu
)


set(BRANCH_AND_BOUND_SRC_FILES ${BRANCH_AND_BOUND_SRC_FILES} PARENT_SCOPE)
set(CUOPT_SRC_FILES ${CUOPT_SRC_FILES}
        ${BRANCH_AND_BOUND_SRC_FILES} PARENT_SCOPE)
