/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once
#include <cuopt/mathematical_optimization/pdlp/pdlp_hyper_params.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <pdlp/cusparse_view.hpp>
#include <pdlp/pdlp_climber_strategy.hpp>
#include <pdlp/reduced_matrix.cuh>
#include <pdlp/saddle_point.hpp>
#include <pdlp/swap_and_resize_helper.cuh>
#include <pdlp/utilities/ping_pong_graph.cuh>

#include <cuda/stream>
#include <raft/core/handle.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <tuple>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp {

// Forward-declared to avoid include cycle: multi_gpu_engine.hpp itself includes pdhg.hpp
// (engine calls per-shard pdhg compute_*). pdhg.cu does the full include.
template <typename i_t, typename f_t>
struct multi_gpu_engine_t;

// Forward-declared for the same reason: distributed_state.hpp includes this header.
template <typename i_t, typename f_t>
struct distributed_state_t;

template <typename i_t, typename f_t>
class pdhg_solver_t {
 public:
  pdhg_solver_t(raft::handle_t const* handle_ptr,
                mip::problem_t<i_t, f_t>& op_problem,
                bool is_legacy_batch_mode,
                const std::vector<pdlp_climber_strategy_t>& climber_strategies,
                const pdlp::pdlp_hyper_params_t& hyper_params,
                const std::vector<std::tuple<i_t, i_t, f_t, f_t>>& new_bounds,
                int reduced_matrix_nnz_cutoff,
                bool enable_mixed_precision_spmv = false,
                bool is_distributed              = false);

  saddle_point_state_t<i_t, f_t>& get_saddle_point_state();
  cusparse_view_t<i_t, f_t>& get_cusparse_view();
  void redirect_reduced_csr_structure(const mip::problem_t<i_t, f_t>& original_problem);
  rmm::device_uvector<f_t>& get_primal_tmp_resource();
  rmm::device_uvector<f_t>& get_dual_tmp_resource();
  rmm::device_uvector<f_t>& get_potential_next_primal_solution();
  rmm::device_uvector<f_t>& get_dual_slack();
  const rmm::device_uvector<f_t>& get_potential_next_primal_solution() const;
  rmm::device_uvector<f_t>& get_potential_next_dual_solution();
  const rmm::device_uvector<f_t>& get_potential_next_dual_solution() const;
  rmm::device_uvector<f_t>& get_reflected_dual();
  rmm::device_uvector<f_t>& get_reflected_primal();
  const rmm::device_uvector<f_t>& get_reflected_dual() const;
  const rmm::device_uvector<f_t>& get_reflected_primal() const;
  i_t get_total_pdhg_iterations();
  rmm::device_scalar<i_t>& get_d_total_pdhg_iterations();
  rmm::device_uvector<f_t>& get_primal_solution();
  rmm::device_uvector<f_t>& get_dual_solution();
  i_t get_primal_size() const;
  i_t get_dual_size() const;

  void swap_context(const thrust::universal_host_pinned_vector<swap_pair_t<i_t>>& swap_pairs);
  void resize_and_swap_new_bounds_context(
    const thrust::universal_host_pinned_vector<swap_pair_t<i_t>>& swap_pairs, i_t new_size);
  void resize_context(i_t new_size);
  ping_pong_graph_t<i_t>& get_graph_all();

  rmm::device_uvector<i_t>& get_new_bounds_climber_id() { return new_bounds_climber_id_; }
  rmm::device_uvector<i_t>& get_new_bounds_idx() { return new_bounds_idx_; }
  rmm::device_uvector<f_t>& get_new_bounds_lower() { return new_bounds_lower_; }
  rmm::device_uvector<f_t>& get_new_bounds_upper() { return new_bounds_upper_; }

  void take_step(rmm::device_uvector<f_t>& primal_step_size,
                 rmm::device_uvector<f_t>& dual_step_size,
                 const rmm::device_uvector<f_t>& bound_rescaling,  // Only used in batch mode
                 rmm::device_uvector<f_t>& initial_primal,         // Only used if reflected
                 rmm::device_uvector<f_t>& initial_dual,           // Only used if reflected
                 i_t iterations_since_last_restart,
                 const i_t* d_iterations_since_last_restart,
                 bool last_restart_was_average,
                 i_t total_pdlp_iterations,
                 bool is_major_iteration);
  // Run iterations_per_graph fixed-step iterations without crossing a checkpoint.
  void run_iteration_graph(manual_cuda_graph_t& graph,
                           i_t iterations_per_graph,
                           rmm::device_uvector<f_t>& primal_step_size,
                           rmm::device_uvector<f_t>& dual_step_size,
                           rmm::device_uvector<f_t>& initial_primal,
                           rmm::device_uvector<f_t>& initial_dual,
                           i_t* d_iterations_since_last_restart,
                           rmm::device_uvector<f_t>& graph_halpern_weights);
  void update_solution(cusparse_view_t<i_t, f_t>& current_op_problem_evaluation_cusparse_view_);
  void refine_initial_primal_projection(const rmm::device_uvector<f_t>& bound_rescaling);

  // SpMV primitives. Public so the multi-GPU engine can drive them per-shard
  // after halo-exchanging the relevant vector.
  //
  // If set_multi_gpu_engine() has been called, these dispatch to the engine
  // (halo exchange + per-shard SpMV). Otherwise they run the single-GPU
  // cusparse path on the local matrix.
  void compute_At_y();
  void compute_A_x();

  void spmvop_At_y();
  void spmvop_A_x();

  // Parameterized SpMVs used by the multi-GPU engine. Thin wrappers around
  // cusparsespmv on this shard's local A / A^T
  void spmv_At_into(cusparseDnVecDescr_t in_desc, cusparseDnVecDescr_t out_desc);
  void spmv_A_into(cusparseDnVecDescr_t in_desc, cusparseDnVecDescr_t out_desc);

  bool is_reduced_matrix_enabled() const { return reduced_matrix_.enabled(); }

  void update_reduced_matrix(f_t relative_kkt,
                             bool restarted,
                             rmm::device_uvector<f_t>& restart_primal);

  // Pure cub-transform extractions. Allows for clearer containment of the calls and ensures
  // the single-GPU vs multi-GPU uses the same calls
  void primal_reflected_major_projection_transform(rmm::device_uvector<f_t>& primal_step_size,
                                                   rmm::device_uvector<f_t>& initial_primal);
  void dual_reflected_major_projection_transform(rmm::device_uvector<f_t>& dual_step_size,
                                                 rmm::device_uvector<f_t>& initial_dual);
  void primal_reflected_projection_transform(rmm::device_uvector<f_t>& primal_step_size,
                                             rmm::device_uvector<f_t>& initial_primal);
  void dual_reflected_projection_transform(rmm::device_uvector<f_t>& dual_step_size,
                                           rmm::device_uvector<f_t>& initial_dual);

  // Master PDLP wires the engine pointer here after the engine is built. Only
  // the master's pdhg_solver_ holds a non-null engine; shards leave it null and
  // run single-GPU SpMV on their local matrix.
  void set_multi_gpu_engine(multi_gpu_engine_t<i_t, f_t>* engine) { mgpu_engine_ = engine; }
  multi_gpu_engine_t<i_t, f_t>* get_mgpu_engine() const { return mgpu_engine_; }

  // True only on the master pdhg of a multi-GPU run (the one wired to the
  // engine, which orchestrates the shards).
  // Shards report false.
  // Single-GPU PDHG reports false.
  bool is_distributed_master() const { return mgpu_engine_ != nullptr; }

  // Multi-process (MPI + NCCL) wiring: the owning pdlp_solver_t hands its
  // distributed_state_t here. Non-null means this pdhg is one rank of a multi-process solve:
  // it runs the normal single-GPU code on its local slice, except that the SpMVs
  // (compute_A_x / compute_At_y) halo-exchange their input first.
  // Null for single-GPU and for SP-mGPU shards.
  void set_distributed_state(distributed_state_t<i_t, f_t>* dist) { dist_ = dist; }
  bool is_distributed_rank() const { return dist_ != nullptr; }
  distributed_state_t<i_t, f_t>* get_distributed_state() const { return dist_; }

  i_t total_pdhg_iterations_;

 private:
  void enqueue_ordinary_iteration_graph(i_t iterations_per_graph,
                                        rmm::device_uvector<f_t>& primal_step_size,
                                        rmm::device_uvector<f_t>& dual_step_size,
                                        rmm::device_uvector<f_t>& initial_primal,
                                        rmm::device_uvector<f_t>& initial_dual,
                                        i_t* d_iterations_since_last_restart,
                                        rmm::device_uvector<f_t>& graph_halpern_weights);

  void compute_next_primal_dual_solution(rmm::device_uvector<f_t>& primal_step_size,
                                         i_t iterations_since_last_restart,
                                         bool last_restart_was_average,
                                         rmm::device_uvector<f_t>& dual_step_size,
                                         i_t total_pdlp_iterations);
  void compute_next_dual_solution(rmm::device_uvector<f_t>& dual_step_size);
  void compute_next_primal_dual_solution_reflected(
    rmm::device_uvector<f_t>& primal_step_size,
    rmm::device_uvector<f_t>& dual_step_size,
    const rmm::device_uvector<f_t>& bound_rescaling,  // Only used in batch mode
    rmm::device_uvector<f_t>& initial_primal,
    rmm::device_uvector<f_t>& initial_dual,
    const i_t* d_iterations_since_last_restart,
    bool should_major);

  // Fills d_halpern_weight_ from (k+1)/(k+2) on device. On the multi-GPU
  // master this dispatches to each shard; shards and single-GPU run the transform.
  void refresh_halpern_weight(const i_t* d_iterations_since_last_restart);

  void compute_primal_projection_with_gradient(rmm::device_uvector<f_t>& primal_step_size);
  void compute_primal_projection(rmm::device_uvector<f_t>& primal_step_size);

  // The reflected projections fold the Halpern update in, overwriting the iterate they read.
  // The new_bounds re-projection that follows still needs that pre-Halpern iterate, so save it
  // for those entries before the projection runs.
  void save_new_bounds_primal();
  void reset_iteration_graphs();

  bool batch_mode_{false};
  raft::handle_t const* handle_ptr_{nullptr};
  cuda::stream_ref stream_view_;

  mip::problem_t<i_t, f_t>* problem_ptr;

  i_t primal_size_h_;
  i_t dual_size_h_;

  rmm::device_uvector<f_t> tmp_primal_;
  rmm::device_uvector<f_t> tmp_dual_;

  saddle_point_state_t<i_t, f_t> current_saddle_point_state_;

  rmm::device_uvector<f_t> potential_next_primal_solution_;
  rmm::device_uvector<f_t> potential_next_dual_solution_;

  rmm::device_uvector<f_t> dual_slack_;
  rmm::device_uvector<f_t> reflected_primal_;
  rmm::device_uvector<f_t> reflected_dual_;

  // Important that vectors passed down to the cusparse_view are allocated before
  cusparse_view_t<i_t, f_t> cusparse_view_;
  reduced_matrix_t<i_t, f_t> reduced_matrix_;

  const rmm::device_scalar<f_t> reusable_device_scalar_value_1_;
  const rmm::device_scalar<f_t> reusable_device_scalar_value_0_;
  const rmm::device_scalar<f_t> reusable_device_scalar_value_neg_1_;
  rmm::device_scalar<f_t> reusable_device_scalar_1_;

  // Different graphs for each case
  // Either compute the whole next primal step
  // Or skip the SpMV (most cases) if it was done at the previous iteration.
  // The reflected primal/dual path branches on `should_major`, and the two branches build
  // different graph topologies. They get separate ping-pong caches so each branch can key its
  // 2-slot cache on `total_pdlp_iterations` parity (the swap state of the primal/dual buffers
  // baked into the captured graph) without colliding with the other branch's topology.
  // graph_all serves the non-reflected path and the major reflected branch (mutually exclusive
  // at runtime); graph_all_non_major serves the non-major reflected branch.
  ping_pong_graph_t<i_t> graph_all;
  ping_pong_graph_t<i_t> graph_prim_proj_gradient_dual;

  // Needed for faster graph launch
  // Passing the host value each time would require updating the graph each time
  rmm::device_scalar<i_t> d_total_pdhg_iterations_;
  // Filled on device from iterations_since_last_restart; projection kernels capture this
  // stable pointer and dereference the current weight at execution time.
  rmm::device_scalar<f_t> d_halpern_weight_;

  const std::vector<pdlp_climber_strategy_t>& climber_strategies_;
  const pdlp::pdlp_hyper_params_t& hyper_params_;
  rmm::device_uvector<i_t> new_bounds_climber_id_;
  rmm::device_uvector<i_t> new_bounds_idx_;
  rmm::device_uvector<f_t> new_bounds_lower_;
  rmm::device_uvector<f_t> new_bounds_upper_;
  // z at the new_bounds entries, saved before the projection overwrites the iterate with the
  // Halpern update. One entry per new_bounds entry, in the same order.
  rmm::device_uvector<f_t> new_bounds_primal_;
  cuda::fast_mod_div<size_t> batch_size_divisor_;

  // Non-owning. Set on the master pdhg_solver_ in multi-GPU mode; null
  // (default) means single-GPU path.
  multi_gpu_engine_t<i_t, f_t>* mgpu_engine_{nullptr};
  distributed_state_t<i_t, f_t>* dist_{nullptr};  // not owned (lives in pdlp_solver_t)
};

}  // namespace cuopt::mathematical_optimization::pdlp
