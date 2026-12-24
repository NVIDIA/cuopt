/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <math_optimization/tic_toc.hpp>
#include <utilities/timer.hpp>

#include <gtest/gtest.h>

#include <chrono>

namespace cuopt::test {

namespace {

double monotonic_now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

TEST(timer, tic_uses_the_monotonic_clock)
{
  const double before = monotonic_now();
  const double now    = mathematical_optimization::tic();
  const double after  = monotonic_now();
  EXPECT_LE(before, now);
  EXPECT_LE(now, after);
}

TEST(timer, tic_start_matches_tic)
{
  const double before = mathematical_optimization::tic();
  const timer_t timer(10.0);
  const double after = mathematical_optimization::tic();
  EXPECT_LE(before, timer.get_tic_start());
  EXPECT_LE(timer.get_tic_start(), after);
}

}  // namespace cuopt::test
