/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <pdlp/ordinary_iteration_graph_observer.hpp>

namespace cuopt::mathematical_optimization::pdlp::detail {
namespace {
thread_local ordinary_iteration_graph_stats_t* iteration_graph_stats_sink = nullptr;
}  // namespace

scoped_ordinary_iteration_graph_observer_t::scoped_ordinary_iteration_graph_observer_t(
  ordinary_iteration_graph_stats_t& stats) noexcept
  : previous_{iteration_graph_stats_sink}
{
  stats                      = {};
  iteration_graph_stats_sink = &stats;
}

scoped_ordinary_iteration_graph_observer_t::~scoped_ordinary_iteration_graph_observer_t() noexcept
{
  iteration_graph_stats_sink = previous_;
}

void record_ordinary_iteration_graph_stats(uint64_t launches,
                                           uint64_t iterations,
                                           uint64_t recoveries) noexcept
{
  if (auto* stats = iteration_graph_stats_sink) {
    ++stats->reports;
    stats->launches += launches;
    stats->iterations += iterations;
    stats->recoveries += recoveries;
  }
}

}  // namespace cuopt::mathematical_optimization::pdlp::detail
