/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <math_optimization/tic_toc.hpp>

#include <chrono>

namespace cuopt::mathematical_optimization {

double tic()
{
  // Monotonic, so that a change of the system clock does not affect elapsed times and limits.
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double toc(double start)
{
  double now = tic();
  return (now - start);
}

}  // namespace cuopt::mathematical_optimization
