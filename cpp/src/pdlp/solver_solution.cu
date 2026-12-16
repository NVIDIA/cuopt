/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/export.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>

#include <math_optimization/solution_writer.hpp>

#include <mip_heuristics/mip_constants.hpp>

#include <utilities/logger.hpp>
#include <utilities/macros.cuh>

#include <cuda/stream>
#include <raft/core/nvtx.hpp>
#include <raft/util/cudart_utils.hpp>

#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization {

template <typename i_t, typename f_t>
optimization_problem_solution_t<i_t, f_t>::optimization_problem_solution_t(
  pdlp_termination_status_t termination_status, cuda::stream_ref stream_view)
  : primal_solution_{0, stream_view},
    dual_solution_{0, stream_view},
    reduced_cost_{0, stream_view},
    termination_status_{termination_status},
    error_status_(cuopt::logic_error("", cuopt::error_type_t::Success))
{
  cuopt_assert(termination_stats_.size() == termination_status_.size(),
               "Termination statistics and status vectors must have the same size");
}

template <typename i_t, typename f_t>
optimization_problem_solution_t<i_t, f_t>::optimization_problem_solution_t(
  cuopt::logic_error error_status_, cuda::stream_ref stream_view)
  : primal_solution_{0, stream_view},
    dual_solution_{0, stream_view},
    reduced_cost_{0, stream_view},
    termination_status_{pdlp_termination_status_t::NoTermination},
    error_status_(error_status_)
{
  cuopt_assert(termination_stats_.size() == termination_status_.size(),
               "Termination statistics and status vectors must have the same size");
}

template <typename i_t, typename f_t>
optimization_problem_solution_t<i_t, f_t>::optimization_problem_solution_t(
  rmm::device_uvector<f_t>& final_primal_solution,
  rmm::device_uvector<f_t>& final_dual_solution,
  rmm::device_uvector<f_t>& final_reduced_cost,
  pdlp_warm_start_data_t<i_t, f_t>&& warm_start_data,
  const std::string objective_name,
  const std::vector<std::string>& var_names,
  const std::vector<std::string>& row_names,
  std::vector<additional_termination_information_t>&& termination_stats,
  std::vector<pdlp_termination_status_t>&& termination_status)
  : primal_solution_(std::move(final_primal_solution)),
    dual_solution_(std::move(final_dual_solution)),
    reduced_cost_(std::move(final_reduced_cost)),
    pdlp_warm_start_data_(std::move(warm_start_data)),
    objective_name_(objective_name),
    var_names_(std::move(var_names)),
    row_names_(std::move(row_names)),
    termination_stats_(std::move(termination_stats)),
    termination_status_(std::move(termination_status)),
    error_status_(cuopt::logic_error("", cuopt::error_type_t::Success))
{
  cuopt_assert(termination_stats_.size() == termination_status_.size(),
               "Termination statistics and status vectors must have the same size");
}

template <typename i_t, typename f_t>
optimization_problem_solution_t<i_t, f_t>::optimization_problem_solution_t(
  rmm::device_uvector<f_t>& final_primal_solution,
  rmm::device_uvector<f_t>& final_dual_solution,
  rmm::device_uvector<f_t>& final_reduced_cost,
  const std::string objective_name,
  const std::vector<std::string>& var_names,
  const std::vector<std::string>& row_names,
  std::vector<additional_termination_information_t>&& termination_stats,
  std::vector<pdlp_termination_status_t>&& termination_status)
  : primal_solution_(std::move(final_primal_solution)),
    dual_solution_(std::move(final_dual_solution)),
    reduced_cost_(std::move(final_reduced_cost)),
    objective_name_(objective_name),
    var_names_(std::move(var_names)),
    row_names_(std::move(row_names)),
    termination_stats_(std::move(termination_stats)),
    termination_status_(std::move(termination_status)),
    error_status_(cuopt::logic_error("", cuopt::error_type_t::Success))
{
  cuopt_assert(termination_stats_.size() == termination_status_.size(),
               "Termination statistics and status vectors must have the same size");
}

template <typename i_t, typename f_t>
optimization_problem_solution_t<i_t, f_t>::optimization_problem_solution_t(
  rmm::device_uvector<f_t>& final_primal_solution,
  rmm::device_uvector<f_t>& final_dual_solution,
  rmm::device_uvector<f_t>& final_reduced_cost,
  const std::string objective_name,
  const std::vector<std::string>& var_names,
  const std::vector<std::string>& row_names,
  additional_termination_information_t& termination_stats,
  pdlp_termination_status_t termination_status,
  const raft::handle_t* handler_ptr,
  [[maybe_unused]] bool deep_copy)
  : primal_solution_(final_primal_solution, handler_ptr->get_stream()),
    dual_solution_(final_dual_solution, handler_ptr->get_stream()),
    reduced_cost_(final_reduced_cost, handler_ptr->get_stream()),
    objective_name_(objective_name),
    var_names_(var_names),
    row_names_(row_names),
    termination_stats_{termination_stats},
    termination_status_{termination_status},
    error_status_(cuopt::logic_error("", cuopt::error_type_t::Success))
{
  cuopt_assert(termination_stats_.size() == termination_status_.size(),
               "Termination statistics and status vectors must have the same size");
}

template <typename i_t, typename f_t>
void optimization_problem_solution_t<i_t, f_t>::copy_from(
  const raft::handle_t* handle_ptr, const optimization_problem_solution_t<i_t, f_t>& other)
{
  // Resize to make sure they are of same size
  primal_solution_.resize(other.primal_solution_.size(), handle_ptr->get_stream());
  dual_solution_.resize(other.dual_solution_.size(), handle_ptr->get_stream());
  reduced_cost_.resize(other.reduced_cost_.size(), handle_ptr->get_stream());

  // Copy the data
  raft::copy(primal_solution_.data(),
             other.primal_solution_.data(),
             primal_solution_.size(),
             handle_ptr->get_stream());
  raft::copy(dual_solution_.data(),
             other.dual_solution_.data(),
             dual_solution_.size(),
             handle_ptr->get_stream());
  raft::copy(reduced_cost_.data(),
             other.reduced_cost_.data(),
             reduced_cost_.size(),
             handle_ptr->get_stream());
  termination_stats_  = other.termination_stats_;
  termination_status_ = other.termination_status_;
  objective_name_     = other.objective_name_;
  var_names_          = other.var_names_;
  row_names_          = other.row_names_;
  // We do not copy the warm start info. As it is not needed for this purpose.
  handle_ptr->sync_stream();
}

template <typename i_t, typename f_t>
void optimization_problem_solution_t<i_t, f_t>::write_additional_termination_statistics_to_file(
  std::ofstream& myfile)
{
  cuopt_expects(termination_stats_.size() == 1,
                error_type_t::ValidationError,
                "Write to file only supported in non batch mode");

  const auto& termination_stats = termination_stats_[0];

  myfile << "\t\"Additional termination information\" : { " << std::endl;
  myfile << "\t\"Number of steps taken\" : " << termination_stats.number_of_steps_taken << ","
         << std::endl;
  if (termination_stats.solved_by == method_t::PDLP) {
    myfile << "\t\"Total number of attempted steps\" : "
           << termination_stats.total_number_of_attempted_steps << "," << std::endl;
  }
  myfile << "\t\"Total solve time\" : " << termination_stats.solve_time;
  if (termination_stats.solved_by == method_t::PDLP) {
    myfile << "," << std::endl;
    myfile << "\t\t\"Convergence measures\" : { " << std::endl;
    myfile << "\t\t\t\"Absolute primal residual\" : " << termination_stats.l2_primal_residual << ","
           << std::endl;
    myfile << "\t\t\t\"Relative primal residual\" : "
           << termination_stats.l2_relative_primal_residual << "," << std::endl;
    myfile << "\t\t\t\"Absolute dual residual\" : " << termination_stats.l2_dual_residual << ","
           << std::endl;
    myfile << "\t\t\t\"Relative dual residual\" : " << termination_stats.l2_relative_dual_residual
           << "," << std::endl;
    myfile << "\t\t\t\"Primal objective value\" : " << termination_stats.primal_objective << ","
           << std::endl;
    myfile << "\t\t\t\"Dual objective value\" : " << termination_stats.dual_objective << ","
           << std::endl;
    myfile << "\t\t\t\"Gap\" : " << termination_stats.gap << "," << std::endl;
    myfile << "\t\t\t\"Relative gap\" : " << termination_stats.relative_gap << std::endl;
    myfile << "\t\t}, " << std::endl;
    myfile << "\t\t\"Infeasibility measures\" : {" << std::endl;
    myfile << "\t\t\t\"Maximum error for the linear constraints and sign constraints\" : "
           << termination_stats.max_primal_ray_infeasibility << "," << std::endl;
    myfile << "\t\t\t\"Objective value for the extreme primal ray\" : "
           << termination_stats.primal_ray_linear_objective << "," << std::endl;
    myfile << "\t\t\t\"Maximum constraint error\" : "
           << termination_stats.max_dual_ray_infeasibility << "," << std::endl;
    myfile << "\t\t\t\"Objective value for the extreme dual ray\" : "
           << termination_stats.dual_ray_linear_objective << std::endl;
    myfile << "\t\t} " << std::endl;
  } else
    myfile << std::endl;

  myfile << "\t} " << std::endl;
}

template <typename i_t, typename f_t>
void optimization_problem_solution_t<i_t, f_t>::write_to_file(std::string_view filename,
                                                              cuda::stream_ref stream_view,
                                                              bool generate_variable_values)
{
  raft::common::nvtx::range fun_scope("write final solution to file");

  cuopt_expects(termination_stats_.size() == 1,
                error_type_t::ValidationError,
                "Write to file only supported in non batch mode");

  std::ofstream myfile(filename.data());
  myfile.precision(std::numeric_limits<f_t>::digits10 + 1);

  if (termination_status_[0] == pdlp_termination_status_t::NumericalError) {
    myfile << "{ " << std::endl;
    myfile << "\t\"Termination reason\" : \"" << get_termination_status_string() << "\"}"
           << std::endl;
    return;
  }
  std::vector<f_t> primal_solution;
  std::vector<f_t> dual_solution;
  std::vector<f_t> reduced_cost;
  primal_solution.resize(primal_solution_.size());
  dual_solution.resize(dual_solution_.size());
  reduced_cost.resize(reduced_cost_.size());
  raft::copy(
    primal_solution.data(), primal_solution_.data(), primal_solution_.size(), stream_view.get());
  raft::copy(dual_solution.data(), dual_solution_.data(), dual_solution_.size(), stream_view.get());
  raft::copy(reduced_cost.data(), reduced_cost_.data(), reduced_cost_.size(), stream_view.get());
  stream_view.sync();

  myfile << "{ " << std::endl;
  myfile << "\t\"Termination reason\" : \"" << get_termination_status_string() << "\","
         << std::endl;
  myfile << "\t\"Objective value for " << objective_name_ << "\" : " << get_objective_value(0)
         << "," << std::endl;
  if (!var_names_.empty() && generate_variable_values) {
    myfile << "\t\"Primal variables\" : {" << std::endl;
    for (size_t i = 0; i < primal_solution.size() - 1; i++) {
      myfile << "\t\t\"" << var_names_[i] << "\" : " << primal_solution[i] << "," << std::endl;
    }
    myfile << "\t\t\"" << var_names_[primal_solution.size() - 1]
           << "\" : " << primal_solution[primal_solution.size() - 1] << std::endl;
    myfile << "}, " << std::endl;
    myfile << "\t\"Dual variables\" : {" << std::endl;
    for (size_t i = 0; i < dual_solution.size() - 1; i++) {
      myfile << "\t\t\"" << row_names_[i] << "\" : " << dual_solution[i] << "," << std::endl;
    }
    myfile << "\t\t\"" << row_names_[dual_solution.size() - 1]
           << "\" : " << dual_solution[dual_solution.size() - 1] << std::endl;
    myfile << "\t}, " << std::endl;
    myfile << "\t\"Reduced costs\" : {" << std::endl;
    for (size_t i = 0; i < reduced_cost.size() - 1; i++) {
      myfile << "\t\t\"" << i << "\" : " << reduced_cost[i] << "," << std::endl;
    }
    myfile << "\t\t\"" << reduced_cost.size() - 1
           << "\" : " << reduced_cost[reduced_cost.size() - 1] << std::endl;
    myfile << "\t}, " << std::endl;
  }

  write_additional_termination_statistics_to_file(myfile);
  myfile << "} " << std::endl;

  myfile.close();
}

template <typename i_t, typename f_t>
void optimization_problem_solution_t<i_t, f_t>::set_solve_time(double ms)
{
  // TODO later batch mode: shouldn't we have a different solve time per climber?
  // Currently the issue is that we would need one solve time per climber and one overall solve time
  std::for_each(termination_stats_.begin(), termination_stats_.end(), [ms](auto& termination) {
    termination.solve_time = ms;
  });
}

template <typename i_t, typename f_t>
void optimization_problem_solution_t<i_t, f_t>::set_termination_status(
  pdlp_termination_status_t termination_status)
{
  cuopt_assert(termination_stats_.size() == 1,
               "Set termination status only supported in non batch mode");
  termination_status_[0] = termination_status;
}

template <typename i_t, typename f_t>
double optimization_problem_solution_t<i_t, f_t>::get_solve_time() const
{
  // TODO later batch mode: shouldn't we have a different solve time per climber?
  // Currently the issue is that we would need one solve time per climber and one overall solve tim
  cuopt_assert(termination_stats_.size() > 0, "Should never happen");
  return termination_stats_[0].solve_time;
}

template <typename i_t, typename f_t>
std::string optimization_problem_solution_t<i_t, f_t>::get_termination_status_string(
  pdlp_termination_status_t termination_status)
{
  switch (termination_status) {
    case pdlp_termination_status_t::Optimal: return "Optimal";
    case pdlp_termination_status_t::PrimalInfeasible: return "Primal Infeasible";
    case pdlp_termination_status_t::DualInfeasible: return "Dual Infeasible";
    case pdlp_termination_status_t::IterationLimit: return "Iteration Limit";
    case pdlp_termination_status_t::TimeLimit: return "Time Limit";
    case pdlp_termination_status_t::NumericalError: return "A numerical error was encountered.";
    case pdlp_termination_status_t::PrimalFeasible: return "Primal Feasible";
    case pdlp_termination_status_t::ConcurrentLimit: return "Concurrent Limit";
    case pdlp_termination_status_t::UnboundedOrInfeasible: return "UnboundedOrInfeasible";
    case pdlp_termination_status_t::NoTermination:
      return "NoTermination";
      // Do not implement default case to trigger compile time error if new enum is added
  }
  return std::string();
}

template <typename i_t, typename f_t>
std::string optimization_problem_solution_t<i_t, f_t>::get_termination_status_string(i_t id) const
{
  cuopt_assert(id < termination_status_.size(), "id too big for batch size");
  return get_termination_status_string(termination_status_[id]);
}

template <typename i_t, typename f_t>
f_t optimization_problem_solution_t<i_t, f_t>::get_objective_value(i_t id) const
{
  cuopt_assert(id < termination_stats_.size(), "id too big for batch size");
  return termination_stats_[id].primal_objective;
}

template <typename i_t, typename f_t>
f_t optimization_problem_solution_t<i_t, f_t>::get_dual_objective_value(i_t id) const
{
  cuopt_assert(id < termination_stats_.size(), "id too big for batch size");
  return termination_stats_[id].dual_objective;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& optimization_problem_solution_t<i_t, f_t>::get_primal_solution()
{
  return primal_solution_;
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& optimization_problem_solution_t<i_t, f_t>::get_primal_solution()
  const
{
  return primal_solution_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& optimization_problem_solution_t<i_t, f_t>::get_dual_solution()
{
  return dual_solution_;
}

template <typename i_t, typename f_t>
const rmm::device_uvector<f_t>& optimization_problem_solution_t<i_t, f_t>::get_dual_solution() const
{
  return dual_solution_;
}

template <typename i_t, typename f_t>
rmm::device_uvector<f_t>& optimization_problem_solution_t<i_t, f_t>::get_reduced_cost()
{
  return reduced_cost_;
}

template <typename i_t, typename f_t>
pdlp_termination_status_t optimization_problem_solution_t<i_t, f_t>::get_termination_status(
  i_t id) const
{
  cuopt_assert(id < termination_status_.size(), "id too big for batch size");
  return termination_status_[id];
}

template <typename i_t, typename f_t>
std::vector<pdlp_termination_status_t>&
optimization_problem_solution_t<i_t, f_t>::get_terminations_status()
{
  return termination_status_;
}

template <typename i_t, typename f_t>
cuopt::logic_error optimization_problem_solution_t<i_t, f_t>::get_error_status() const
{
  return error_status_;
}

template <typename i_t, typename f_t>
typename optimization_problem_solution_t<i_t, f_t>::additional_termination_information_t
optimization_problem_solution_t<i_t, f_t>::get_additional_termination_information(i_t id) const
{
  cuopt_assert(id < termination_stats_.size(), "id too big for batch size");
  return termination_stats_[id];
}

template <typename i_t, typename f_t>
std::vector<
  typename optimization_problem_solution_t<i_t, f_t>::additional_termination_information_t>
optimization_problem_solution_t<i_t, f_t>::get_additional_termination_informations() const
{
  return termination_stats_;
}

template <typename i_t, typename f_t>
std::vector<
  typename optimization_problem_solution_t<i_t, f_t>::additional_termination_information_t>&
optimization_problem_solution_t<i_t, f_t>::get_additional_termination_informations()
{
  return termination_stats_;
}

template <typename i_t, typename f_t>
pdlp_warm_start_data_t<i_t, f_t>&
optimization_problem_solution_t<i_t, f_t>::get_pdlp_warm_start_data()
{
  return pdlp_warm_start_data_;
}

// Same names as the Python LPTerminationStatus enum
static std::string sol_file_status_string(pdlp_termination_status_t termination_status)
{
  switch (termination_status) {
    case pdlp_termination_status_t::Optimal: return "Optimal";
    case pdlp_termination_status_t::PrimalInfeasible: return "PrimalInfeasible";
    case pdlp_termination_status_t::DualInfeasible: return "DualInfeasible";
    case pdlp_termination_status_t::IterationLimit: return "IterationLimit";
    case pdlp_termination_status_t::TimeLimit: return "TimeLimit";
    case pdlp_termination_status_t::NumericalError: return "NumericalError";
    case pdlp_termination_status_t::PrimalFeasible: return "PrimalFeasible";
    case pdlp_termination_status_t::ConcurrentLimit: return "ConcurrentLimit";
    case pdlp_termination_status_t::UnboundedOrInfeasible: return "UnboundedOrInfeasible";
    case pdlp_termination_status_t::NoTermination:
      return "NoTermination";
      // Do not implement default case to trigger compile time error if new enum is added
  }
  return std::string();
}

template <typename i_t, typename f_t>
void optimization_problem_solution_t<i_t, f_t>::write_to_sol_file(
  std::string_view filename, cuda::stream_ref stream_view) const
{
  cuopt_expects(termination_stats_.size() == 1,
                error_type_t::ValidationError,
                "Write to file only supported in non batch mode");

  const bool has_solution = termination_status_[0] == pdlp_termination_status_t::Optimal ||
                            termination_status_[0] == pdlp_termination_status_t::PrimalFeasible;

  auto objective_value = get_objective_value(0);
  std::vector<f_t> solution;
  solution.resize(primal_solution_.size());
  raft::copy(solution.data(), primal_solution_.data(), primal_solution_.size(), stream_view.get());
  stream_view.sync();
  solution_writer_t::write_solution_to_sol_file(std::string(filename),
                                                sol_file_status_string(termination_status_[0]),
                                                has_solution,
                                                objective_value,
                                                var_names_,
                                                solution);
}

#if MIP_INSTANTIATE_FLOAT || PDLP_INSTANTIATE_FLOAT
template class CUOPT_EXPORT optimization_problem_solution_t<int, float>;
#endif

#if MIP_INSTANTIATE_DOUBLE
template class CUOPT_EXPORT optimization_problem_solution_t<int, double>;
#endif
}  // namespace cuopt::mathematical_optimization
