#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

package_dir=$1
wheel_dir_relative_path=$2

RAPIDS_CUDA_MAJOR="${RAPIDS_CUDA_VERSION%%.*}"

cd "${package_dir}"

rapids-logger "validate packages with 'pydistcheck'"

PYDISTCHECK_ARGS=(
    --inspect
)

# PyPI hard limit is 1GiB, but keep these as small as possible.
#
# Pull-request builds compile with '-DDEFINE_ASSERT=True' (see ci/build_wheel_libcuopt_*.sh),
# which makes them larger than nightly/release builds, so we set different limits for PR builds.
if [[ "${RAPIDS_BUILD_TYPE:-}" == "pull-request" ]]; then
    IS_PR_BUILD=1
else
    IS_PR_BUILD=0
fi

if [[ "${package_dir}" == "python/libcuopt" ]]; then
    PYDISTCHECK_ARGS+=(
        --max-allowed-size-compressed '50Mi'
    )
elif [[ "${package_dir}" == "python/libcuopt_routing" ]]; then
    if [[ "${RAPIDS_CUDA_MAJOR}" == "12" ]]; then
        max_size=$(( IS_PR_BUILD == 1 ? 300 : 190 ))
    else
        max_size=$(( IS_PR_BUILD == 1 ? 230 : 150 ))
    fi
    PYDISTCHECK_ARGS+=(
        --max-allowed-size-compressed "${max_size}Mi"
    )
elif [[ "${package_dir}" == "python/libcuopt_mathopt" ]]; then
    if [[ "${RAPIDS_CUDA_MAJOR}" == "12" ]]; then
        max_size=235
    else
        max_size=185
    fi
    PYDISTCHECK_ARGS+=(
        --max-allowed-size-compressed "${max_size}Mi"
    )
elif [[ "${package_dir}" == "python/libcuopt_client" ]]; then
    PYDISTCHECK_ARGS+=(
        --max-allowed-size-compressed '15Mi'
    )
elif [[ "${package_dir}" != "python/cuopt" ]] && \
     [[ "${package_dir}" != "python/cuopt/cuopt/linear_programming" ]] && \
     [[ "${package_dir}" != "python/cuopt_server" ]] && \
     [[ "${package_dir}" != "python/cuopt_self_hosted" ]]; then
    rapids-echo-stderr "unrecognized package_dir: '${package_dir}'"
    exit 1
fi

pydistcheck \
    "${PYDISTCHECK_ARGS[@]}" \
    "$(echo "${wheel_dir_relative_path}"/*.whl)"

rapids-logger "validate packages with 'twine'"

twine check \
    --strict \
    "$(echo "${wheel_dir_relative_path}"/*.whl)"

rapids-logger "validate packages with 'abi3audit'"

# 'abi3audit' fails on wheels with DSOs that lack an ABI tag (e.g. 'lib*' wheels).
# Filtering by '*abi*' avoids those.
find \
    "${wheel_dir_relative_path}" \
    -type f \
    -name '*abi*' \
    -exec abi3audit --strict --summary --verbose '{}' \+
