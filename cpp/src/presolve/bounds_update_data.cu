/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <mip_heuristics/mip_constants.hpp>

#include <utilities/copy_helpers.hpp>
#include "bounds_update_data.cuh"

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
bounds_update_data_t<i_t, f_t>::bounds_update_data_t(problem_t<i_t, f_t>& problem)
  : bounds_changed(problem.handle_ptr->get_stream()),
    min_activity(problem.n_constraints, problem.handle_ptr->get_stream()),
    min_activity_infinite_count(problem.n_constraints, problem.handle_ptr->get_stream()),
    max_activity(problem.n_constraints, problem.handle_ptr->get_stream()),
    max_activity_infinite_count(problem.n_constraints, problem.handle_ptr->get_stream()),
    lb(problem.n_variables, problem.handle_ptr->get_stream()),
    ub(problem.n_variables, problem.handle_ptr->get_stream()),
    changed_constraints(problem.n_constraints, problem.handle_ptr->get_stream()),
    next_changed_constraints(problem.n_constraints, problem.handle_ptr->get_stream()),
    changed_variables(problem.n_variables, problem.handle_ptr->get_stream()),
    var_state(problem.n_variables, problem.handle_ptr->get_stream()),
    candidate_bound_scale(f_t(0))
{
  thrust::fill(
    problem.handle_ptr->get_thrust_policy(), var_state.begin(), var_state.end(), no_candidate);
}

template <typename i_t, typename f_t>
void bounds_update_data_t<i_t, f_t>::resize(problem_t<i_t, f_t>& problem)
{
  min_activity.resize(problem.n_constraints, problem.handle_ptr->get_stream());
  min_activity_infinite_count.resize(problem.n_constraints, problem.handle_ptr->get_stream());
  max_activity.resize(problem.n_constraints, problem.handle_ptr->get_stream());
  max_activity_infinite_count.resize(problem.n_constraints, problem.handle_ptr->get_stream());
  lb.resize(problem.n_variables, problem.handle_ptr->get_stream());
  ub.resize(problem.n_variables, problem.handle_ptr->get_stream());
  changed_constraints.resize(problem.n_constraints, problem.handle_ptr->get_stream());
  next_changed_constraints.resize(problem.n_constraints, problem.handle_ptr->get_stream());
  changed_variables.resize(problem.n_variables, problem.handle_ptr->get_stream());
  var_state.resize(problem.n_variables, problem.handle_ptr->get_stream());
  thrust::fill(
    problem.handle_ptr->get_thrust_policy(), var_state.begin(), var_state.end(), no_candidate);
}

template <typename i_t, typename f_t>
typename bounds_update_data_t<i_t, f_t>::view_t bounds_update_data_t<i_t, f_t>::view()
{
  view_t v;
  v.bounds_changed              = bounds_changed.data();
  v.min_activity                = make_span(min_activity);
  v.min_activity_infinite_count = make_span(min_activity_infinite_count);
  v.max_activity                = make_span(max_activity);
  v.max_activity_infinite_count = make_span(max_activity_infinite_count);
  v.lb                          = make_span(lb);
  v.ub                          = make_span(ub);
  v.changed_constraints         = make_span(changed_constraints);
  v.next_changed_constraints    = make_span(next_changed_constraints);
  v.changed_variables           = make_span(changed_variables);
  v.var_state                   = make_span(var_state);
  v.candidate_bound_scale       = candidate_bound_scale;
  return v;
}

template <typename i_t, typename f_t>
void bounds_update_data_t<i_t, f_t>::init_changed_constraints(const raft::handle_t* handle_ptr)
{
  thrust::fill(
    handle_ptr->get_thrust_policy(), changed_variables.begin(), changed_variables.end(), 1);
  thrust::fill(
    handle_ptr->get_thrust_policy(), changed_constraints.begin(), changed_constraints.end(), 1);
  thrust::fill(handle_ptr->get_thrust_policy(),
               next_changed_constraints.begin(),
               next_changed_constraints.end(),
               0);
}

template <typename i_t, typename f_t>
void bounds_update_data_t<i_t, f_t>::prepare_for_next_iteration(const raft::handle_t* handle_ptr)
{
  std::swap(changed_constraints, next_changed_constraints);
  handle_ptr->sync_stream();
  thrust::fill(handle_ptr->get_thrust_policy(),
               next_changed_constraints.begin(),
               next_changed_constraints.end(),
               0);
  thrust::fill(
    handle_ptr->get_thrust_policy(), changed_variables.begin(), changed_variables.end(), 0);
}

#if MIP_INSTANTIATE_FLOAT
template class bounds_update_data_t<int, float>;
#endif

#if MIP_INSTANTIATE_DOUBLE
template class bounds_update_data_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::mip
