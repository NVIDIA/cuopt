# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

set(papilo_patch "${CMAKE_CURRENT_LIST_DIR}/papilo_parallel_integrality_guard.patch")

# FetchContent can rerun the patch step with an already patched checkout.
execute_process(
        COMMAND git -C "${PAPILO_SOURCE_DIR}" apply --reverse --check "${papilo_patch}"
        RESULT_VARIABLE reverse_check
        OUTPUT_QUIET
        ERROR_QUIET
)

if (NOT reverse_check STREQUAL "0")
    execute_process(
            COMMAND git -C "${PAPILO_SOURCE_DIR}" apply "${papilo_patch}"
            COMMAND_ERROR_IS_FATAL ANY
    )
endif ()
