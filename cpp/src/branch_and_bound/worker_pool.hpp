/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <branch_and_bound/worker.hpp>
#include <utilities/circular_deque.hpp>

namespace cuopt::mathematical_optimization::mip {

template <typename WorkerType>
class worker_pool_t {
 public:
  using i_t = typename WorkerType::int_type;
  using f_t = typename WorkerType::float_type;

  void init(i_t num_workers,
            const simplex::lp_problem_t<i_t, f_t>& original_lp,
            const csr_matrix_t<i_t, f_t>& Arow,
            const std::vector<simplex::variable_type_t>& var_type,
            mip_symmetry_t<i_t, f_t>* symmetry,
            const probing_implied_bound_t<i_t, f_t>* implied_bounds,
            const clique_table_t<i_t, f_t>* clique_table,
            const simplex::simplex_solver_settings_t<i_t, f_t>& settings,
            pseudo_costs_t<i_t, f_t>& pc,
            const std::vector<f_t>& root_solution,
            const std::vector<f_t>& root_edge_norm,
            const std::vector<i_t>& new_slacks,
            f_t work_estimate,
            branch_and_bound_t<i_t, f_t>* branch_and_bound_ptr,
            splitmix64_t& seed_gen)
  {
    assert(!is_initialized_);
    assert(num_workers > 0);

    workers_.resize(num_workers);
    num_idle_workers_ = num_workers;
    idle_workers_.clear_resize(num_workers);
    for (i_t i = 0; i < num_workers; ++i) {
      workers_[i] = std::make_unique<WorkerType>(i,
                                                 original_lp,
                                                 Arow,
                                                 var_type,
                                                 settings,
                                                 pc,
                                                 root_solution,
                                                 root_edge_norm,
                                                 new_slacks,
                                                 branch_and_bound_ptr,
                                                 seed_gen);
      idle_workers_.push_back(i);
      // Propagate the (possibly null) symmetry pointer; workers lazily build
      // their orbital_fixing/lexical_reduction state via ensure_orbital_fixing().
      workers_[i]->symmetry_ptr                      = symmetry;
      workers_[i]->domain_propagation.implied_bounds = implied_bounds;
      workers_[i]->domain_propagation.clique_table   = clique_table;
      workers_[i]->work_estimate                     = work_estimate;
    }

    is_initialized_.store(true, std::memory_order::release);
  }

  WorkerType* pop_idle_worker()
  {
    std::lock_guard lock(mutex_);
    if (idle_workers_.empty()) {
      return nullptr;
    } else {
      i_t idx = idle_workers_.front();
      idle_workers_.pop_front();
      num_idle_workers_--;
      assert(idle_workers_.size() ==
             static_cast<size_t>(num_idle_workers_.load(std::memory_order::relaxed)));
      assert(idx >= 0 && static_cast<size_t>(idx) < workers_.size());
      return workers_[idx].get();
    }
  }

  void return_worker_to_pool(WorkerType* worker)
  {
    assert(worker != nullptr);
    worker->cleanup();
    assert(!worker->is_active.load(std::memory_order::relaxed));

    if (!is_initialized()) return;

    std::lock_guard lock(mutex_);
    assert(workers_[worker->worker_id].get() == worker);
    assert(static_cast<size_t>(num_idle_workers_.load(std::memory_order::relaxed)) ==
           idle_workers_.size());
    assert(idle_workers_.size() <= workers_.size());

    idle_workers_.push_back(worker->worker_id);
    num_idle_workers_++;
  }

  WorkerType* operator[](i_t id)
  {
    assert(id >= 0 && static_cast<size_t>(id) < workers_.size());
    assert(workers_[id] != nullptr);
    return workers_[id].get();
  }
  WorkerType* operator[](i_t id) const
  {
    assert(id >= 0 && static_cast<size_t>(id) < workers_.size());
    assert(workers_[id] != nullptr);
    return workers_[id].get();
  }

  bool is_initialized() const { return is_initialized_.load(std::memory_order::acquire); }

  i_t num_idle() const { return num_idle_workers_; }
  i_t size() const { return workers_.size(); }

 private:
  std::vector<std::unique_ptr<WorkerType>> workers_;
  omp_atomic_t<bool> is_initialized_{false};

  omp_mutex_t mutex_;
  circular_deque_t<i_t> idle_workers_;
  omp_atomic_t<i_t> num_idle_workers_{0};
};

template <typename i_t, typename f_t>
using bfs_worker_pool_t = worker_pool_t<bfs_worker_t<i_t, f_t>>;

template <typename i_t, typename f_t>
using diving_worker_pool_t = worker_pool_t<diving_worker_t<i_t, f_t>>;

}  // namespace cuopt::mathematical_optimization::mip
