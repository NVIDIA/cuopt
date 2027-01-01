# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

function(find_and_configure_cccl)
        set(CCCL_ENABLE_UNSTABLE ON CACHE BOOL "Enable CCCL unstable components (cudax)" FORCE)
        include(${rapids-cmake-dir}/cpm/cccl.cmake)
        rapids_cpm_cccl(BUILD_EXPORT_SET cuopt-exports)
endfunction()

find_and_configure_cccl()
