# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# cython: profile=False
# distutils: language = c++
# cython: embedsignature = True
# cython: language_level = 3
# cython: cdivision=True

from pylibraft.common.handle cimport *

from datetime import date, datetime

from dateutil.relativedelta import relativedelta

from cuopt.utilities import type_cast

from libc.stdint cimport uintptr_t, uint32_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, strcpy, strlen
from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.pair cimport pair
from libcpp.string cimport string
from libcpp.utility cimport move
from libcpp.vector cimport vector

from cpython.pycapsule cimport (
    PyCapsule_Destructor,
    PyCapsule_GetPointer,
    PyCapsule_IsValid,
    PyCapsule_New,
)

from rmm.pylibrmm.device_buffer cimport DeviceBuffer

from cuopt.linear_programming.data_model.data_model cimport data_model_view_t
from cuopt.linear_programming.data_model.data_model_wrapper cimport DataModel
from cuopt.linear_programming.solver.solver cimport (
    call_batch_solve,
    call_solve,
    error_type_t,
    get_cpu_lp_solutions,
    get_cpu_mip_solution,
    get_gpu_lp_solutions,
    get_gpu_mip_solution,
    linear_programming_ret_t,
    lp_cpu_solutions_t,
    lp_gpu_solutions_t,
    barrier_cache_t,
    mip_ret_t,
    mip_termination_status_t,
    pdlp_solver_mode_t,
    pdlp_termination_status_t,
    problem_category_t,
    solver_ret_t,
    solver_settings_t,
)

import math
import sys
import warnings
from enum import IntEnum

import cupy as cp
import numpy as np
from numba import cuda

import cudf

from cuopt.linear_programming.solver_settings.solver_settings import (
    PDLPSolverMode,
    SolverMethod,
)
from cuopt.linear_programming.solver_settings.solver_settings cimport (
    SolverSettings,
)
from cuopt.utilities import InputValidationError, get_data_ptr, series_from_buf

import pyarrow as pa


cdef extern from "cuopt/mathematical_optimization/utilities/internals.hpp" namespace "cuopt::internals": # noqa
    cdef cppclass base_solution_callback_t


cdef extern from "cuopt/mathematical_optimization/utilities/barrier_cache.hpp":
    """
    static void cuopt_barrier_cache_capsule_dtor(PyObject *cap) noexcept
    {
      void *p = PyCapsule_GetPointer(cap, "cuopt.barrier_cache");
      if (p != nullptr) {
        delete reinterpret_cast<cuopt::mathematical_optimization::barrier_cache_t<int, double> *>(p);
      }
    }
    """
    void cuopt_barrier_cache_capsule_dtor(object cap) noexcept


cdef extern from "driver_types.h":
    cdef uint32_t cudaStreamNonBlocking


class MILPTerminationStatus(IntEnum):
    NoTermination = mip_termination_status_t.NoTermination
    Optimal = mip_termination_status_t.Optimal
    FeasibleFound = mip_termination_status_t.FeasibleFound
    Infeasible = mip_termination_status_t.Infeasible
    Unbounded = mip_termination_status_t.Unbounded
    TimeLimit = mip_termination_status_t.TimeLimit
    UnboundedOrInfeasible = mip_termination_status_t.UnboundedOrInfeasible


class LPTerminationStatus(IntEnum):
    NoTermination = pdlp_termination_status_t.NoTermination
    NumericalError = pdlp_termination_status_t.NumericalError
    Optimal = pdlp_termination_status_t.Optimal
    PrimalInfeasible = pdlp_termination_status_t.PrimalInfeasible
    DualInfeasible = pdlp_termination_status_t.DualInfeasible
    IterationLimit = pdlp_termination_status_t.IterationLimit
    TimeLimit = pdlp_termination_status_t.TimeLimit
    PrimalFeasible = pdlp_termination_status_t.PrimalFeasible
    UnboundedOrInfeasible = pdlp_termination_status_t.UnboundedOrInfeasible


# Statuses that come with a solution; any other status returns NaN values.
_LP_SOLUTION_STATUSES = frozenset(
    {LPTerminationStatus.Optimal, LPTerminationStatus.PrimalFeasible}
)
_MIP_SOLUTION_STATUSES = frozenset(
    {MILPTerminationStatus.Optimal, MILPTerminationStatus.FeasibleFound}
)


class ErrorStatus(IntEnum):
    Success = error_type_t.Success
    ValidationError = error_type_t.ValidationError
    OutOfMemoryError = error_type_t.OutOfMemoryError
    RuntimeError = error_type_t.RuntimeError


class ProblemCategory(IntEnum):
    LP = problem_category_t.LP
    MIP = problem_category_t.MIP
    IP = problem_category_t.IP


cdef char* c_get_string(string in_str):
    cdef char* c_string = <char *> malloc((in_str.length()+1) * sizeof(char))
    if not c_string:
        return NULL  # malloc failed
    # copy except the terminating char
    strcpy(c_string, in_str.c_str())
    return c_string


cdef object _vector_to_numpy(const vector[double]& vec):
    """Convert C++ std::vector<double> to numpy array"""
    cdef Py_ssize_t size = vec.size()
    if size == 0:
        return np.array([], dtype=np.float64)
    cdef const double* data_ptr = vec.data()
    return np.asarray(<double[:size]> data_ptr, dtype=np.float64).copy()


def _vars_dict(variable_names, primal_solution):
    # Returns a function that builds the dict: Solution.vars builds it on
    # first access.
    if len(primal_solution) == 0:
        # No primal vector (infeasible/unbounded/etc.): match prior
        # behavior (implemented as dict(zip(names, primal)) before
        # refactor for gRPC, which yielded {}).
        return {}
    if variable_names is None or len(variable_names) == 0:
        return lambda: {f"x{i}": v for i, v in enumerate(primal_solution)}
    if len(variable_names) != len(primal_solution):
        raise ValueError(
            f"variable_names length ({len(variable_names)}) does not match "
            f"solution size ({len(primal_solution)})"
        )
    return lambda: dict(zip(variable_names, primal_solution))


def _nan_values(values, size=0):
    # Keeps the solver output's length; size is used when it returned none.
    n = len(values) if len(values) > 0 else size
    return np.full(n, np.nan, dtype=np.float64)


def type_cast(cudf_obj, np_type, name):
    if isinstance(cudf_obj, cudf.Series):
        cudf_type = cudf_obj.dtype
    elif isinstance(cudf_obj, np.ndarray):
        cudf_type = cudf_obj.dtype
    elif isinstance(cudf_obj, cudf.DataFrame):
        if all([np.issubdtype(dtype, np.number) for dtype in cudf_obj.dtypes]):  # noqa
            cudf_type = cudf_obj.dtypes[0]
        else:
            msg = "All columns in " + name + " should be numeric"
            raise Exception(msg)
    if ((np.issubdtype(np_type, np.floating) and
         (not np.issubdtype(cudf_type, np.floating)))
       or (np.issubdtype(np_type, np.integer) and
           (not np.issubdtype(cudf_type, np.integer)))
       or (np.issubdtype(np_type, np.bool_) and
           (not np.issubdtype(cudf_type, np.bool_)))
       or (np.issubdtype(np_type, np.int8) and
           (not np.issubdtype(cudf_type, np.int8)))):
        msg = "Casting " + name + " from " + str(cudf_type) + " to " + str(np.dtype(np_type))  # noqa
        warnings.warn(msg)
    cudf_obj = cudf_obj.astype(np.dtype(np_type))
    return cudf_obj


cdef set_solver_setting(
        SolverSettings settings,
        DataModel data_model_obj=None,
        mip=False):
    """Apply settings for one solve using the reset-replay invariant.

    Discards the current C++ ``solver_settings_t`` and repopulates it from
    Python-side state via :meth:`SolverSettings.set_c_solver_settings`. See
    that method for the source-of-truth contract (``settings_dict``,
    ``pdlp_warm_start_data``, ``mip_callbacks``).
    """
    # Reset-replay: fresh C++ object every Solve/BatchSolve; do not treat
    # settings.c_solver_settings as long-lived state (see set_c_solver_settings).
    settings.c_solver_settings.reset(new solver_settings_t[int, double]())
    if settings.get_pdlp_warm_start_data() is not None:  # noqa
        if len(data_model_obj.get_objective_coefficients()) != len(
            settings.get_pdlp_warm_start_data().current_primal_solution
        ):
            raise Exception(
                "Invalid PDLPWarmStart data. Passed problem and PDLPWarmStart " # noqa
                "data should have the same amount of variables."
            )
        if len(data_model_obj.get_constraint_matrix_offsets()) - 1 != len( # noqa
            settings.get_pdlp_warm_start_data().current_dual_solution
        ):
            raise Exception(
                "Invalid PDLPWarmStart data. Passed problem and PDLPWarmStart " # noqa
                "data should have the same amount of constraints."
            )
    # Replay Python state into the new C++ settings object.
    settings.set_c_solver_settings()

    cdef solver_settings_t[int, double]* c_solver_settings = settings.c_solver_settings.get()

    # Set initial solution on the C++ side if set on the Python side
    cdef uintptr_t c_initial_primal_solution = (
        0 if data_model_obj is None else get_data_ptr(data_model_obj.get_initial_primal_solution())  # noqa
    )
    cdef uintptr_t c_initial_dual_solution = (
        0 if data_model_obj is None else get_data_ptr(data_model_obj.get_initial_dual_solution())  # noqa
    )

    cdef uintptr_t callback_ptr = 0
    cdef uintptr_t callback_user_data = 0
    if mip:
        if data_model_obj is not None and data_model_obj.get_initial_primal_solution().shape[0] != 0:  # noqa
            c_solver_settings.add_initial_mip_solution(
                <const double *> c_initial_primal_solution,
                data_model_obj.get_initial_primal_solution().shape[0]
            )

        callbacks = settings.get_mip_callbacks()
        for callback in callbacks:
            if callback:
                callback_ptr = callback.get_native_callback()
                callback_user_data = (
                    callback.get_user_data_ptr()
                    if hasattr(callback, "get_user_data_ptr")
                    else 0
                )

                c_solver_settings.set_mip_callback(
                    <base_solution_callback_t*>callback_ptr,
                    <void*>callback_user_data
                )
    else:
        if data_model_obj is not None and data_model_obj.get_initial_primal_solution().shape[0] != 0:  # noqa
            c_solver_settings.set_initial_pdlp_primal_solution(
                <const double *> c_initial_primal_solution,
                data_model_obj.get_initial_primal_solution().shape[0]
            )
        if data_model_obj is not None and data_model_obj.get_initial_dual_solution().shape[0] != 0: # noqa
            c_solver_settings.set_initial_pdlp_dual_solution(
                <const double *> c_initial_dual_solution,
                data_model_obj.get_initial_dual_solution().shape[0]
            )

cdef object _compute_slack_csr(const double[::1] rhs,
                               const signed char[::1] sense,
                               const double[::1] values,
                               const int[::1] indices,
                               const int[::1] indptr,
                               const double[::1] primal_solution):
    """
    Classical LP slack/surplus (+ EQ residual).

    LE ('L'): rhs - lhs; GE ('G'): lhs - rhs; EQ ('E'): rhs - lhs.

    ``sense`` is signed char, not plain char: NumPy exposes an ``S1`` array as
    format ``1s``, which Cython matches against signed char. Plain char is
    unsigned on aarch64, so the buffer would be rejected there.
    """
    cdef Py_ssize_t m = indptr.shape[0] - 1
    cdef Py_ssize_t i, k, start, end
    cdef double lhs
    cdef signed char s
    cdef double[::1] out = np.empty(m, dtype=np.float64)

    with nogil:
        for i in range(m):
            start = indptr[i]
            end = indptr[i + 1]
            lhs = 0.0
            for k in range(start, end):
                lhs = lhs + values[k] * primal_solution[indices[k]]
            s = sense[i]
            if s == b'G':
                out[i] = lhs - rhs[i]
            elif s == b'L':
                out[i] = rhs[i] - lhs
            else:
                out[i] = rhs[i] - lhs

    return np.asarray(out)


cdef object _compute_row_activity_csr(const double[::1] values,
                                      const int[::1] indices,
                                      const int[::1] indptr,
                                      const double[::1] primal_solution):
    """Row activity ``A @ x`` for a CSR matrix."""
    cdef Py_ssize_t m = indptr.shape[0] - 1
    cdef Py_ssize_t i, k
    cdef double lhs
    cdef double[::1] out = np.empty(m, dtype=np.float64)

    with nogil:
        for i in range(m):
            lhs = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                lhs = lhs + values[k] * primal_solution[indices[k]]
            out[i] = lhs

    return np.asarray(out)


cdef object _slack_from_data_model(object data_model_obj,
                                   object primal_solution):
    """Classical LE/GE slack/surplus (EQ residual) from the solved DataModel."""
    # gRPC result path has no DataModel; empty primal means no usable solution.
    if data_model_obj is None or primal_solution is None:
        return None
    if len(primal_solution) == 0:
        return None

    cdef DataModel dm = <DataModel>data_model_obj
    offsets = dm.get_constraint_matrix_offsets()
    if len(offsets) == 0:
        return np.empty(0, dtype=np.float64)

    cdef Py_ssize_t m = len(offsets) - 1
    values = np.ascontiguousarray(
        dm.get_constraint_matrix_values(), dtype=np.float64
    )
    indices = np.ascontiguousarray(
        dm.get_constraint_matrix_indices(), dtype=np.int32
    )
    offsets = np.ascontiguousarray(offsets, dtype=np.int32)
    primal = np.ascontiguousarray(primal_solution, dtype=np.float64)

    # A DataModel carries the rows either as lower and upper bounds or as rhs
    # and row types, and the bounds take priority when both are set. Only a
    # representation that was set has m entries.
    lower = np.asarray(dm.get_constraint_lower_bounds(), dtype=np.float64)
    upper = np.asarray(dm.get_constraint_upper_bounds(), dtype=np.float64)
    if len(lower) == m and len(upper) == m:
        # Distance to the nearest finite bound, which matches the LE and GE
        # definitions for one-sided rows; equality rows keep ``rhs - lhs``.
        lhs = _compute_row_activity_csr(values, indices, offsets, primal)
        slack = np.minimum(lhs - lower, upper - lhs)
        is_equality = lower == upper
        slack[is_equality] = lower[is_equality] - lhs[is_equality]
        return slack

    rhs = dm.get_constraint_bounds()
    # The setter stores one int8 code per row, so a plain ``str`` such as
    # "GL" keeps its length (np.asarray(..., dtype="S1") would truncate it).
    sense = dm.get_ascii_row_types()
    if len(rhs) == m and len(sense) == m:
        return _compute_slack_csr(
            np.ascontiguousarray(rhs, dtype=np.float64),
            np.ascontiguousarray(sense, dtype=np.int8),
            values,
            indices,
            offsets,
            primal,
        )

    return None


cdef create_solution(unique_ptr[solver_ret_t] sol_ret_ptr,
                     DataModel data_model_obj,
                     is_batch=False):
    return create_solution_with_names(
        move(sol_ret_ptr),
        data_model_obj.get_variable_names(),
        is_batch,
        data_model_obj,
    )


cdef create_solution_with_names(unique_ptr[solver_ret_t] sol_ret_ptr,
                                object variable_names,
                                bint is_batch=False,
                                object data_model_obj=None):

    from cuopt.linear_programming.solution.solution import Solution

    cdef solver_ret_t* sol_ret = sol_ret_ptr.get()

    cdef mip_ret_t* mip_ptr
    cdef linear_programming_ret_t* lp_ptr
    cdef lp_gpu_solutions_t* gpu_sols
    cdef lp_cpu_solutions_t* cpu_sols

    if sol_ret.problem_type == ProblemCategory.MIP or sol_ret.problem_type == ProblemCategory.IP: # noqa
        mip_ptr = &sol_ret.mip_ret

        # Extract solution vector — branch only for the buffer type
        if mip_ptr.is_gpu():
            solution_buf = DeviceBuffer.c_from_unique_ptr(move(get_gpu_mip_solution(mip_ptr[0]))) # noqa
            solution = series_from_buf(solution_buf, pa.float64()).to_numpy()
        else:
            solution = _vector_to_numpy(get_cpu_mip_solution(mip_ptr[0]))

        mip_status = MILPTerminationStatus(mip_ptr.termination_status_)
        objective = mip_ptr.objective_
        if mip_status not in _MIP_SOLUTION_STATUSES:
            if data_model_obj is not None:
                num_vars = len(data_model_obj.get_objective_coefficients())
            else:
                num_vars = 0 if variable_names is None else len(variable_names)
            solution = _nan_values(solution, num_vars)
            objective = np.nan

        return Solution(
            ProblemCategory(sol_ret.problem_type),
            _vars_dict(variable_names, solution),
            mip_ptr.total_solve_time_,
            primal_solution=solution,
            termination_status=mip_status,
            error_status=ErrorStatus(mip_ptr.error_status_),
            error_message=mip_ptr.error_message_.decode('utf-8'),
            primal_objective=objective,
            mip_gap=mip_ptr.mip_gap_,
            solution_bound=mip_ptr.solution_bound_,
            presolve_time=mip_ptr.presolve_time_,
            max_variable_bound_violation=mip_ptr.max_variable_bound_violation_,
            max_int_violation=mip_ptr.max_int_violation_,
            max_constraint_violation=mip_ptr.max_constraint_violation_,
            num_nodes=mip_ptr.nodes_,
            num_simplex_iterations=mip_ptr.simplex_iterations_,
            slack=_slack_from_data_model(data_model_obj, solution),
        )

    else:
        lp_ptr = &sol_ret.lp_ret

        # Extract solution vectors — branch only for the buffer type
        if lp_ptr.is_gpu():
            gpu_sols = &get_gpu_lp_solutions(lp_ptr[0])

            primal_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.primal_solution_)) # noqa
            primal_solution = series_from_buf(primal_buf, pa.float64()).to_numpy() # noqa

            dual_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.dual_solution_)) # noqa
            dual_solution = series_from_buf(dual_buf, pa.float64()).to_numpy()

            reduced_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.reduced_cost_)) # noqa
            reduced_cost = series_from_buf(reduced_buf, pa.float64()).to_numpy()

            if not is_batch:
                if gpu_sols.current_primal_solution_.get() != NULL and gpu_sols.current_primal_solution_.get()[0].size() > 0: # noqa
                    current_primal_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.current_primal_solution_)) # noqa
                    current_primal = series_from_buf(current_primal_buf, pa.float64()).to_numpy() # noqa

                    current_dual_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.current_dual_solution_)) # noqa
                    current_dual = series_from_buf(current_dual_buf, pa.float64()).to_numpy() # noqa

                    initial_primal_avg_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.initial_primal_average_)) # noqa
                    initial_primal_avg = series_from_buf(initial_primal_avg_buf, pa.float64()).to_numpy() # noqa

                    initial_dual_avg_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.initial_dual_average_)) # noqa
                    initial_dual_avg = series_from_buf(initial_dual_avg_buf, pa.float64()).to_numpy() # noqa

                    current_ATY_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.current_ATY_)) # noqa
                    current_ATY = series_from_buf(current_ATY_buf, pa.float64()).to_numpy() # noqa

                    sum_primal_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.sum_primal_solutions_)) # noqa
                    sum_primal = series_from_buf(sum_primal_buf, pa.float64()).to_numpy() # noqa

                    sum_dual_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.sum_dual_solutions_)) # noqa
                    sum_dual = series_from_buf(sum_dual_buf, pa.float64()).to_numpy() # noqa

                    last_restart_primal_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.last_restart_duality_gap_primal_solution_)) # noqa
                    last_restart_primal = series_from_buf(last_restart_primal_buf, pa.float64()).to_numpy() # noqa

                    last_restart_dual_buf = DeviceBuffer.c_from_unique_ptr(move(gpu_sols.last_restart_duality_gap_dual_solution_)) # noqa
                    last_restart_dual = series_from_buf(last_restart_dual_buf, pa.float64()).to_numpy() # noqa
                else:
                    current_primal = None
                    current_dual = None
                    initial_primal_avg = None
                    initial_dual_avg = None
                    current_ATY = None
                    sum_primal = None
                    sum_dual = None
                    last_restart_primal = None
                    last_restart_dual = None

        else:
            cpu_sols = &get_cpu_lp_solutions(lp_ptr[0])

            primal_solution = _vector_to_numpy(cpu_sols.primal_solution_)
            dual_solution = _vector_to_numpy(cpu_sols.dual_solution_)
            reduced_cost = _vector_to_numpy(cpu_sols.reduced_cost_)

            if not is_batch:
                if cpu_sols.current_primal_solution_.size() > 0:
                    current_primal = _vector_to_numpy(cpu_sols.current_primal_solution_) # noqa
                    current_dual = _vector_to_numpy(cpu_sols.current_dual_solution_) # noqa
                    initial_primal_avg = _vector_to_numpy(cpu_sols.initial_primal_average_) # noqa
                    initial_dual_avg = _vector_to_numpy(cpu_sols.initial_dual_average_) # noqa
                    current_ATY = _vector_to_numpy(cpu_sols.current_ATY_) # noqa
                    sum_primal = _vector_to_numpy(cpu_sols.sum_primal_solutions_) # noqa
                    sum_dual = _vector_to_numpy(cpu_sols.sum_dual_solutions_) # noqa
                    last_restart_primal = _vector_to_numpy(cpu_sols.last_restart_duality_gap_primal_solution_) # noqa
                    last_restart_dual = _vector_to_numpy(cpu_sols.last_restart_duality_gap_dual_solution_) # noqa
                else:
                    current_primal = None
                    current_dual = None
                    initial_primal_avg = None
                    initial_dual_avg = None
                    current_ATY = None
                    sum_primal = None
                    sum_dual = None
                    last_restart_primal = None
                    last_restart_dual = None

        lp_status = LPTerminationStatus(lp_ptr.termination_status_)
        primal_objective = lp_ptr.primal_objective_
        dual_objective = lp_ptr.dual_objective_
        if lp_status not in _LP_SOLUTION_STATUSES:
            if data_model_obj is not None:
                num_vars = len(data_model_obj.get_objective_coefficients())
                num_rows = max(
                    len(data_model_obj.get_constraint_matrix_offsets()) - 1, 0
                )
            else:
                num_vars = 0 if variable_names is None else len(variable_names)
                num_rows = 0
            primal_solution = _nan_values(primal_solution, num_vars)
            dual_solution = _nan_values(dual_solution, num_rows)
            reduced_cost = _nan_values(reduced_cost, num_vars)
            primal_objective = np.nan
            dual_objective = np.nan

        # Shared scalar access — written once regardless of GPU/CPU backend
        if not is_batch:
            return Solution(
                ProblemCategory(sol_ret.problem_type),
                _vars_dict(variable_names, primal_solution),
                lp_ptr.solve_time_,
                primal_solution,
                dual_solution,
                reduced_cost,
                current_primal,
                current_dual,
                initial_primal_avg,
                initial_dual_avg,
                current_ATY,
                sum_primal,
                sum_dual,
                last_restart_primal,
                last_restart_dual,
                lp_ptr.initial_primal_weight_,
                lp_ptr.initial_step_size_,
                lp_ptr.total_pdlp_iterations_,
                lp_ptr.total_pdhg_iterations_,
                lp_ptr.last_candidate_kkt_score_,
                lp_ptr.last_restart_kkt_score_,
                lp_ptr.sum_solution_weight_,
                lp_ptr.iterations_since_last_restart_,
                lp_status,
                ErrorStatus(lp_ptr.error_status_),
                lp_ptr.error_message_.decode('utf-8'),
                lp_ptr.l2_primal_residual_,
                lp_ptr.l2_dual_residual_,
                primal_objective,
                dual_objective,
                lp_ptr.gap_,
                lp_ptr.nb_iterations_,
                lp_ptr.solved_by_,
                slack=_slack_from_data_model(data_model_obj, primal_solution),
            )
        else:
            return Solution(
                problem_category=ProblemCategory(sol_ret.problem_type),
                vars=_vars_dict(variable_names, primal_solution),
                solve_time=lp_ptr.solve_time_,
                primal_solution=primal_solution,
                dual_solution=dual_solution,
                reduced_cost=reduced_cost,
                termination_status=lp_status,
                error_status=ErrorStatus(lp_ptr.error_status_),
                error_message=lp_ptr.error_message_.decode('utf-8'),
                primal_residual=lp_ptr.l2_primal_residual_,
                dual_residual=lp_ptr.l2_dual_residual_,
                primal_objective=primal_objective,
                dual_objective=dual_objective,
                gap=lp_ptr.gap_,
                nb_iterations=lp_ptr.nb_iterations_,
                solved_by=lp_ptr.solved_by_,
                slack=_slack_from_data_model(data_model_obj, primal_solution),
            )


cdef object build_solution_from_unique_ptr(
        unique_ptr[solver_ret_t] sol_ret_ptr,
        object variable_names):
    return create_solution_with_names(move(sol_ret_ptr), variable_names, False)


def prepare_solver_settings(SolverSettings settings, data_model=None, mip=False):
    """Populate C++ solver settings from Python state for the next solve/submit."""
    set_solver_setting(settings, data_model, mip)


def Solve(py_data_model_obj, SolverSettings settings, mip=False):

    cdef DataModel data_model_obj = <DataModel>py_data_model_obj
    cdef barrier_cache_t[int, double]* cache_in = NULL
    cdef barrier_cache_t[int, double]* cache_out = NULL
    cdef solver_ret_t* sol_ret

    if (
        settings.get_parameter("sequence_solve")
        and data_model_obj.barrier_cache_capsule is not None
    ):
        if not PyCapsule_IsValid(
            data_model_obj.barrier_cache_capsule,
            b"cuopt.barrier_cache",
        ):
            raise ValueError("Invalid barrier cache stored on DataModel.")
        cache_in = <barrier_cache_t[int, double]*>PyCapsule_GetPointer(
            data_model_obj.barrier_cache_capsule,
            b"cuopt.barrier_cache",
        )

    data_model_obj.variable_types = type_cast(
        data_model_obj.variable_types, "S1", "variable_types"
    )

    set_solver_setting(
        settings, data_model_obj, mip
    )
    data_model_obj.set_data_model_view()

    cdef unique_ptr[solver_ret_t] sol_ret_ptr
    with nogil:
        sol_ret_ptr = move(call_solve(
            data_model_obj.c_data_model_view.get(),
            settings.c_solver_settings.get(),
            cudaStreamNonBlocking,
            False,
            cache_in,
        ))

    sol_ret = sol_ret_ptr.get()
    if (
        sol_ret.problem_type == ProblemCategory.LP
        and sol_ret.lp_ret.barrier_cache != NULL
    ):
        cache_out = sol_ret.lp_ret.barrier_cache
        sol_ret.lp_ret.barrier_cache = NULL
        data_model_obj.barrier_cache_capsule = PyCapsule_New(
            <void*>cache_out,
            b"cuopt.barrier_cache",
            <PyCapsule_Destructor>cuopt_barrier_cache_capsule_dtor,
        )

    return create_solution(move(sol_ret_ptr), data_model_obj)


cdef set_and_insert_vector(
        DataModel data_model_obj,
        vector[data_model_view_t[int, double] *]& data_model_views):
    data_model_obj.set_data_model_view()
    data_model_views.push_back(data_model_obj.c_data_model_view.get())


def BatchSolve(py_data_model_list, SolverSettings settings):

    if settings.get_pdlp_warm_start_data() is not None:  # noqa
        raise Exception("Cannot use warmstart data with Batch Solve")
    set_solver_setting(settings)

    cdef vector[data_model_view_t[int, double] *] data_model_views

    for data_model_obj in py_data_model_list:
        set_and_insert_vector(<DataModel>data_model_obj, data_model_views)

    cdef pair[
        vector[unique_ptr[solver_ret_t]],
        double] batch_solve_result
    with nogil:
        batch_solve_result = move(call_batch_solve(data_model_views, settings.c_solver_settings.get()))  # noqa

    cdef vector[unique_ptr[solver_ret_t]] c_solutions = (
        move(batch_solve_result.first)
    )
    cdef double solve_time = batch_solve_result.second

    solutions = [] * len(py_data_model_list)
    for i in range(c_solutions.size()):
        solutions.append(
            create_solution(
                move(c_solutions[i]),
                <DataModel>py_data_model_list[i],
                True
            )
        )

    return solutions, solve_time
