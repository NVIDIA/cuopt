# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# cython: profile=False
# distutils: language = c++
# cython: embedsignature = True
# cython: language_level = 3

from .data_model cimport data_model_view_t, mps_data_model_t, write_lp, write_mps

import warnings

import numpy as np

from cuopt.utilities import get_data_ptr

from libc.stddef cimport size_t
from libc.stdint cimport uintptr_t
from libcpp.memory cimport unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move
from libcpp.vector cimport vector

cdef extern from "<span>" namespace "std" nogil:
    cdef cppclass span[T]:
        span()
        span(T* data, size_t count)

ctypedef const double const_double
ctypedef const int const_int

cdef extern from "Python.h":
    bint PyCapsule_IsValid(object cap, const char* name)
    void* PyCapsule_GetPointer(object cap, const char* name)

cdef extern from "cuopt/mathematical_optimization/utilities/barrier_cache.hpp" namespace "cuopt::mathematical_optimization":  # noqa
    cdef cppclass barrier_cache_t[i_t, f_t]:
        void update_linear_objective(const f_t* c, i_t n) except +
        void update_rhs(const f_t* b, i_t m) except +
        void update_quadratic_objective(
            span[const f_t] values,
            span[const i_t] indices,
            span[const i_t] offsets,
        ) except +


ctypedef fused _buffer_type:
    double
    int


cdef inline uintptr_t _buffer_data_ptr(const _buffer_type[::1] array) except? 0:
    if array is None:
        raise TypeError("Expected an array, got None")
    return <uintptr_t>&array[0]


def type_cast(np_obj, np_type, name):
    if not isinstance(np_obj, np.ndarray):
        np_obj = np.asarray(np_obj)
    obj_type = np_obj.dtype

    if ((np.issubdtype(np_type, np.floating) and
         (not np.issubdtype(obj_type, np.floating)))
       or (np.issubdtype(np_type, np.integer) and
           (not np.issubdtype(obj_type, np.integer)))):
        msg = "Casting " + name + " from " + str(obj_type) + " to " + str(np.dtype(np_type))  # noqa
        warnings.warn(msg)
    np_obj = np_obj.astype(np.dtype(np_type))
    return np_obj


cdef class DataModel:

    def __init__(self):
        self.c_data_model_view.reset(new data_model_view_t[int, double]())
        self.barrier_cache_capsule = None

        self.maximize = False
        self.A_values = np.array([])
        self.A_indices = np.array([])
        self.A_offsets = np.array([])
        self.b = np.array([])
        self.c = np.array([])
        self.objective_scaling_factor = 1.0
        self.objective_offset = 0.0
        self.Q_values = np.array([])
        self.Q_indices = np.array([])
        self.Q_offsets = np.array([])
        self.variable_lower_bounds = np.array([])
        self.variable_upper_bounds = np.array([])
        self.constraint_lower_bounds = np.array([])
        self.constraint_upper_bounds = np.array([])
        self.initial_primal_solution = np.array([])
        self.initial_dual_solution = np.array([])
        self.host_row_types = np.array([], dtype='U1')
        self.ascii_row_types = np.array([])
        self.objective_name = ""
        self.problem_name = ""
        self.variable_types = np.array([])
        self.variable_names = np.array([])
        self.row_names = np.array([])
        self.quadratic_constraints = []

    def clear_quadratic_constraints(self):
        self.quadratic_constraints = []

    def _get_n_linear_constraints(self):
        if self.b.shape[0] != 0:
            return self.b.shape[0]
        if self.A_offsets.shape[0] > 0:
            return self.A_offsets.shape[0] - 1
        if self.host_row_types.shape[0] != 0:
            return self.host_row_types.shape[0]
        return 0

    def add_quadratic_constraint(
        self,
        constraint_row_name="",
        linear_values=None,
        linear_indices=None,
        rhs_value=0.0,
        vals=None,
        rows=None,
        cols=None,
        constraint_row_type="L",
    ):
        linear_values = (
            np.array([], dtype=np.float64)
            if linear_values is None
            else type_cast(linear_values, np.float64, "linear_values")
        )
        linear_indices = (
            np.array([], dtype=np.int32)
            if linear_indices is None
            else type_cast(linear_indices, np.int32, "linear_indices")
        )
        if linear_values.shape[0] != linear_indices.shape[0]:
            raise ValueError("linear_values and linear_indices must have the same length")
        vals = (
            np.array([], dtype=np.float64)
            if vals is None
            else type_cast(vals, np.float64, "vals")
        )
        rows = (
            np.array([], dtype=np.int32)
            if rows is None
            else type_cast(rows, np.int32, "rows")
        )
        cols = (
            np.array([], dtype=np.int32)
            if cols is None
            else type_cast(cols, np.int32, "cols")
        )
        if not (vals.shape[0] == rows.shape[0] == cols.shape[0]):
            raise ValueError("vals, rows, and cols must have the same length")
        row_type = str(constraint_row_type)
        if row_type == "E":
            raise ValueError("Equality constraints are not supported.")
        if row_type not in ("L", "G"):
            raise ValueError(
                f"Invalid constraint_row_type {row_type!r}; use 'L' or 'G' like set_row_types."
            )
        self.clear_barrier_cache()
        constraint_row_index = (
            self._get_n_linear_constraints() + len(self.quadratic_constraints)
        )
        self.quadratic_constraints.append(
            {
                "constraint_row_index": int(constraint_row_index),
                "constraint_row_name": str(constraint_row_name),
                "constraint_row_type": row_type,
                "linear_values": linear_values,
                "linear_indices": linear_indices,
                "rhs_value": float(rhs_value),
                "vals": vals,
                "rows": rows,
                "cols": cols,
            }
        )

    def set_maximize(self, maximize):
        self.clear_barrier_cache()
        self.maximize = maximize

    def set_csr_constraint_matrix(self, A_values, A_indices, A_offsets):
        self.clear_barrier_cache()
        self.A_values = type_cast(A_values, np.float64, "A_values")
        self.A_indices = type_cast(A_indices, np.int32, "A_indices")
        self.A_offsets = type_cast(A_offsets, np.int32, "A_offsets")

    def set_constraint_bounds(self, b):
        self.clear_barrier_cache()
        self.b = type_cast(b, np.float64, "b")

    def set_objective_coefficients(self, c):
        self.clear_barrier_cache()
        self.c = type_cast(c, np.float64, "c")

    def clear_barrier_cache(self):
        """Release the barrier cache so the next solve runs in full."""
        self.barrier_cache_capsule = None

    def update_linear_objective(self, coefficients):
        """Update linear objective coefficients on this DataModel.

        Always writes the DataModel objective. If this model owns a solver
        cache from a prior Barrier solve, also crushes ``coefficients`` into
        the cached ``iteration_data_t`` and sets ``linear_objective_dirty``
        so a later reuse can skip convert/presolve. Crush runs first so a
        length error leaves the DataModel coefficients unchanged.
        """
        cdef barrier_cache_t[int, double]* cache
        cdef double[::1] c_view
        new_c = type_cast(coefficients, np.float64, "coefficients")
        if self.barrier_cache_capsule is not None:
            if not PyCapsule_IsValid(
                self.barrier_cache_capsule, b"cuopt.barrier_cache"
            ):
                raise ValueError("Invalid barrier cache stored on DataModel.")
            cache = <barrier_cache_t[int, double]*>PyCapsule_GetPointer(
                self.barrier_cache_capsule,
                b"cuopt.barrier_cache",
            )
            c_view = np.ascontiguousarray(new_c, dtype=np.float64)
            if c_view.shape[0] == 0:
                cache.update_linear_objective(<const double*>NULL, 0)
            else:
                cache.update_linear_objective(&c_view[0], <int>c_view.shape[0])
        self.c = new_c

    def update_rhs(self, b):
        """Update constraint right-hand sides (user-space ``b``).

        Always writes the DataModel RHS and explicit bounds, and additionally
        crushes ``b`` into the barrier cache when this model owns one. Crush
        runs first so an error leaves the DataModel unchanged.
        """
        cdef barrier_cache_t[int, double]* cache
        cdef double[::1] b_view
        new_b = type_cast(b, np.float64, "b")
        new_bounds = None
        lower = self.constraint_lower_bounds
        upper = self.constraint_upper_bounds
        if lower.shape[0] != 0:
            if new_b.shape[0] != lower.shape[0]:
                raise ValueError(
                    f"update_rhs: b has length {new_b.shape[0]} but the "
                    f"model has {lower.shape[0]} constraint bounds."
                )
            # Outside range rows, every finite bound equals the row's RHS.
            is_range = (
                np.isfinite(lower) & np.isfinite(upper) & (lower != upper)
            )
            changed = (
                new_b != self.b if self.b.shape == new_b.shape else True
            )
            if np.any(is_range & changed):
                raise ValueError(
                    "update_rhs cannot change the RHS of a range row; set "
                    "its bounds with set_constraint_lower_bounds and "
                    "set_constraint_upper_bounds."
                )
            new_bounds = (
                np.where(np.isfinite(lower) & ~is_range, new_b, lower),
                np.where(np.isfinite(upper) & ~is_range, new_b, upper),
            )
        if self.barrier_cache_capsule is not None:
            if not PyCapsule_IsValid(
                self.barrier_cache_capsule, b"cuopt.barrier_cache"
            ):
                raise ValueError("Invalid barrier cache stored on DataModel.")
            cache = <barrier_cache_t[int, double]*>PyCapsule_GetPointer(
                self.barrier_cache_capsule,
                b"cuopt.barrier_cache",
            )
            b_view = np.ascontiguousarray(new_b, dtype=np.float64)
            if b_view.shape[0] == 0:
                cache.update_rhs(<const double*>NULL, 0)
            else:
                cache.update_rhs(&b_view[0], <int>b_view.shape[0])
        self.b = new_b
        if new_bounds is not None:
            self.constraint_lower_bounds, self.constraint_upper_bounds = (
                new_bounds
            )

    def update_quadratic_objective(self, Q_values, Q_indices, Q_offsets):
        """Update user-space CSR ``Q`` and crush it into the barrier cache if owned."""
        cdef barrier_cache_t[int, double]* cache
        cdef double[::1] values_view
        cdef int[::1] indices_view
        cdef int[::1] offsets_view
        cdef const double* values_ptr = NULL
        cdef const int* indices_ptr = NULL
        cdef const int* offsets_ptr = NULL
        new_values = type_cast(Q_values, np.float64, "Q_values")
        new_indices = type_cast(Q_indices, np.int32, "Q_indices")
        new_offsets = type_cast(Q_offsets, np.int32, "Q_offsets")
        if len(new_indices) != len(new_values):
            raise ValueError("Q_indices and Q_values must have the same length.")
        if self.barrier_cache_capsule is not None:
            if not PyCapsule_IsValid(
                self.barrier_cache_capsule, b"cuopt.barrier_cache"
            ):
                raise ValueError("Invalid barrier cache stored on DataModel.")
            cache = <barrier_cache_t[int, double]*>PyCapsule_GetPointer(
                self.barrier_cache_capsule,
                b"cuopt.barrier_cache",
            )
            values_view = np.ascontiguousarray(new_values, dtype=np.float64)
            indices_view = np.ascontiguousarray(new_indices, dtype=np.int32)
            offsets_view = np.ascontiguousarray(new_offsets, dtype=np.int32)
            if values_view.shape[0] > 0:
                values_ptr = &values_view[0]
                indices_ptr = &indices_view[0]
            if offsets_view.shape[0] > 0:
                offsets_ptr = &offsets_view[0]
            cache.update_quadratic_objective(
                span[const_double](values_ptr, values_view.shape[0]),
                span[const_int](indices_ptr, indices_view.shape[0]),
                span[const_int](offsets_ptr, offsets_view.shape[0]),
            )
        self.Q_values = new_values
        self.Q_indices = new_indices
        self.Q_offsets = new_offsets

    def set_objective_scaling_factor(self, objective_scaling_factor):
        self.clear_barrier_cache()
        self.objective_scaling_factor = objective_scaling_factor

    def set_objective_offset(self, objective_offset):
        self.clear_barrier_cache()
        self.objective_offset = objective_offset

    def set_quadratic_objective_matrix(self, Q_values, Q_indices, Q_offsets):
        self.clear_barrier_cache()
        self.Q_values = type_cast(Q_values, np.float64, "Q_values")
        self.Q_indices = type_cast(Q_indices, np.int32, "Q_indices")
        self.Q_offsets = type_cast(Q_offsets, np.int32, "Q_offsets")

    def set_variable_lower_bounds(self, variable_lower_bounds):
        self.clear_barrier_cache()
        self.variable_lower_bounds = type_cast(
            variable_lower_bounds, np.float64, "variable_lower_bounds"
        )

    def set_variable_upper_bounds(self, variable_upper_bounds):
        self.clear_barrier_cache()
        self.variable_upper_bounds = type_cast(
            variable_upper_bounds, np.float64, "variable_upper_bounds"
        )

    def set_constraint_lower_bounds(self, constraint_lower_bounds):
        self.clear_barrier_cache()
        self.constraint_lower_bounds = type_cast(
            constraint_lower_bounds, np.float64, "constraint_lower_bounds"
        )

    def set_constraint_upper_bounds(self, constraint_upper_bounds):
        self.clear_barrier_cache()
        self.constraint_upper_bounds = type_cast(
            constraint_upper_bounds, np.float64, "constraint_upper_bounds"
        )

    def set_row_types(self, row_types):
        self.clear_barrier_cache()
        self.host_row_types = row_types
        ascii_values = [ord(char) for char in row_types]
        self.ascii_row_types = np.array(ascii_values, dtype=np.int8)

    def set_initial_primal_solution(self, initial_primal_solution):
        self.initial_primal_solution = type_cast(
            initial_primal_solution, np.float64, "initial_primal_solution"
        )

    def set_initial_dual_solution(self, initial_dual_solution):
        self.initial_dual_solution = type_cast(
            initial_dual_solution, np.float64, "initial_dual_solution"
        )

    def set_variable_types(self, variable_types):
        self.clear_barrier_cache()
        self.variable_types = variable_types

    def set_variable_names(self, variables_names):
        self.variable_names = variables_names

    def set_row_names(self, row_names):
        self.row_names = row_names

    def set_objective_name(self, objective_name):
        self.objective_name = objective_name

    def set_problem_name(self, problem_name):
        self.problem_name = problem_name

    def get_sense(self):
        return self.maximize

    def get_constraint_matrix_values(self):
        return self.A_values

    def get_constraint_matrix_indices(self):
        return self.A_indices

    def get_constraint_matrix_offsets(self):
        return self.A_offsets

    def get_constraint_bounds(self):
        return self.b

    def get_objective_coefficients(self):
        return self.c

    def get_objective_scaling_factor(self):
        return self.objective_scaling_factor

    def get_objective_offset(self):
        return self.objective_offset

    def get_quadratic_objective_values(self):
        return self.Q_values

    def get_quadratic_objective_indices(self):
        return self.Q_indices

    def get_quadratic_objective_offsets(self):
        return self.Q_offsets

    def get_variable_lower_bounds(self):
        return self.variable_lower_bounds

    def get_variable_upper_bounds(self):
        return self.variable_upper_bounds

    def get_constraint_lower_bounds(self):
        return self.constraint_lower_bounds

    def get_constraint_upper_bounds(self):
        return self.constraint_upper_bounds

    def get_row_types(self):
        return self.host_row_types

    def get_ascii_row_types(self):
        return self.ascii_row_types

    def get_initial_primal_solution(self):
        return self.initial_primal_solution

    def get_initial_dual_solution(self):
        return self.initial_dual_solution

    def get_variable_names(self):
        return self.variable_names

    def get_variable_types(self):
        return self.variable_types

    def get_row_names(self):
        return self.row_names

    def get_objective_name(self):
        return self.objective_name

    def get_problem_name(self):
        return self.problem_name

    def set_data_model_view(self):
        # Rebind from scratch so optional fields that were previously set but
        # are now empty (e.g. Q after QP -> LP) do not stick in the C++ view.
        self.c_data_model_view.reset(new data_model_view_t[int, double]())
        cdef data_model_view_t[int, double]* c_data_model_view = (
            self.c_data_model_view.get()
        )

        # Set self.fields on the C++ side if set on the Python side
        cdef uintptr_t c_A_values = (
            get_data_ptr(self.get_constraint_matrix_values())
        )
        cdef uintptr_t c_A_indices = (
            get_data_ptr(self.get_constraint_matrix_indices())
        )
        cdef uintptr_t c_A_offsets = (
            get_data_ptr(self.get_constraint_matrix_offsets())
        )
        if self.get_constraint_matrix_offsets().shape[0] != 0:
            c_data_model_view.set_csr_constraint_matrix(
                <const double *> c_A_values,
                self.get_constraint_matrix_values().shape[0],
                <const int *> c_A_indices,
                self.get_constraint_matrix_indices().shape[0],
                <const int *> c_A_offsets,
                self.get_constraint_matrix_offsets().shape[0]
            )

        cdef uintptr_t c_b = (
            get_data_ptr(self.get_constraint_bounds())
        )
        if self.get_constraint_bounds().shape[0] != 0:
            c_data_model_view.set_constraint_bounds(
                <const double *> c_b,
                self.get_constraint_bounds().shape[0]
            )

        cdef uintptr_t c_c = (
            get_data_ptr(self.get_objective_coefficients())
        )
        if self.get_objective_coefficients().shape[0] != 0:
            c_data_model_view.set_objective_coefficients(
                <const double *> c_c,
                self.get_objective_coefficients().shape[0]
            )

        c_data_model_view.set_objective_scaling_factor(
            <double> self.get_objective_scaling_factor()
        )
        c_data_model_view.set_objective_offset(
            <double> self.get_objective_offset()
        )

        # Set self.fields on the C++ side if set on the Python side
        cdef uintptr_t c_Q_values = (
            get_data_ptr(self.get_quadratic_objective_values())
        )
        cdef uintptr_t c_Q_indices = (
            get_data_ptr(self.get_quadratic_objective_indices())
        )
        cdef uintptr_t c_Q_offsets = (
            get_data_ptr(self.get_quadratic_objective_offsets())
        )
        if self.get_quadratic_objective_values().shape[0] != 0 and self.get_quadratic_objective_indices().shape[0] != 0 and self.get_quadratic_objective_offsets().shape[0] != 0: # noqa
            c_data_model_view.set_quadratic_objective_matrix(
                <const double *> c_Q_values,
                self.get_quadratic_objective_values().shape[0],
                <const int *> c_Q_indices,
                self.get_quadratic_objective_indices().shape[0],
                <const int *> c_Q_offsets,
                self.get_quadratic_objective_offsets().shape[0]
            )

        c_data_model_view.set_maximize(<bool> self.maximize)

        cdef uintptr_t c_variable_lower_bounds = (
            get_data_ptr(self.get_variable_lower_bounds())
        )
        if self.get_variable_lower_bounds().shape[0] != 0:
            c_data_model_view.set_variable_lower_bounds(
                <const double *> c_variable_lower_bounds,
                self.get_variable_lower_bounds().shape[0]
            )

        cdef uintptr_t c_variable_upper_bounds = (
            get_data_ptr(self.get_variable_upper_bounds())
        )
        if self.get_variable_upper_bounds().shape[0] != 0:
            c_data_model_view.set_variable_upper_bounds(
                <const double *> c_variable_upper_bounds,
                self.get_variable_upper_bounds().shape[0]
            )
        cdef uintptr_t c_constraint_lower_bounds = (
            get_data_ptr(self.get_constraint_lower_bounds())
        )
        if self.get_constraint_lower_bounds().shape[0] != 0:
            c_data_model_view.set_constraint_lower_bounds(
                <const double *> c_constraint_lower_bounds,
                self.get_constraint_lower_bounds().shape[0]
            )
        cdef uintptr_t c_constraint_upper_bounds = (
            get_data_ptr(self.get_constraint_upper_bounds())
        )
        if self.get_constraint_upper_bounds().shape[0] != 0:
            c_data_model_view.set_constraint_upper_bounds(
                <const double *> c_constraint_upper_bounds,
                self.get_constraint_upper_bounds().shape[0]
            )
        cdef uintptr_t c_row_types = (
            get_data_ptr(self.get_ascii_row_types())
        )
        if self.get_ascii_row_types().shape[0] != 0:
            c_data_model_view.set_row_types(
                <const char *> c_row_types,
                self.get_ascii_row_types().shape[0]
            )

        cdef uintptr_t c_var_types = (
            get_data_ptr(self.get_variable_types())
        )
        if self.get_variable_types().shape[0] != 0:
            c_data_model_view.set_variable_types(
                <const char *> c_var_types,
                self.get_variable_types().shape[0]
            )

        cdef vector[string] c_var_names
        for s in self.get_variable_names():
            c_var_names.push_back(s.encode())

        if len(self.get_variable_names()) != 0:
            c_data_model_view.set_variable_names(
                c_var_names
            )

        cdef vector[string] c_row_names
        for s in self.get_row_names():
            c_row_names.push_back(s.encode())

        if len(self.get_row_names()) != 0:
            c_data_model_view.set_row_names(
                c_row_names
            )

        if self.get_problem_name():
            c_data_model_view.set_problem_name(
                self.get_problem_name().encode()
            )

        if self.get_objective_name():
            c_data_model_view.set_objective_name(
                self.get_objective_name().encode()
            )

        # Set initial solution on the C++ side if set on the Python side
        cdef uintptr_t c_initial_primal_solution = (
            get_data_ptr(self.get_initial_primal_solution())
        )
        if self.get_initial_primal_solution().shape[0] != 0:
            c_data_model_view.set_initial_primal_solution(
                <const double *> c_initial_primal_solution,
                self.get_initial_primal_solution().shape[0]
            )
        cdef uintptr_t c_initial_dual_solution = (
            get_data_ptr(self.get_initial_dual_solution())
        )
        if self.get_initial_dual_solution().shape[0] != 0:
            c_data_model_view.set_initial_dual_solution(
                <const double *> c_initial_dual_solution,
                self.get_initial_dual_solution().shape[0]
            )

        if self.quadratic_constraints:
            self._set_cpp_quadratic_constraints(c_data_model_view)

    cdef void _set_cpp_quadratic_constraints(
        self, data_model_view_t[int, double]* c_data_model_view
    ):
        cdef vector[mps_data_model_t[int, double].quadratic_constraint_t] constraints
        cdef mps_data_model_t[int, double].quadratic_constraint_t qc
        cdef dict item
        cdef size_t i
        cdef uintptr_t c_linear_values
        cdef uintptr_t c_linear_indices
        cdef uintptr_t c_vals
        cdef uintptr_t c_rows
        cdef uintptr_t c_cols
        cdef size_t linear_nnz
        cdef size_t quadratic_nnz

        for item in self.quadratic_constraints:
            qc.constraint_row_index = item["constraint_row_index"]
            qc.constraint_row_name = item["constraint_row_name"].encode("utf-8")
            qc.constraint_row_type = ord(item.get("constraint_row_type", "L"))
            qc.rhs_value = item["rhs_value"]

            linear_nnz = item["linear_values"].shape[0]
            qc.linear_values.resize(linear_nnz)
            qc.linear_indices.resize(linear_nnz)
            if linear_nnz > 0:
                c_linear_values = _buffer_data_ptr[double](item["linear_values"])
                c_linear_indices = _buffer_data_ptr[int](item["linear_indices"])
                for i in range(linear_nnz):
                    qc.linear_values[i] = (<double*>c_linear_values)[i]
                    qc.linear_indices[i] = (<int*>c_linear_indices)[i]

            quadratic_nnz = item["vals"].shape[0]
            qc.vals.resize(quadratic_nnz)
            qc.rows.resize(quadratic_nnz)
            qc.cols.resize(quadratic_nnz)
            if quadratic_nnz > 0:
                c_vals = _buffer_data_ptr[double](item["vals"])
                c_rows = _buffer_data_ptr[int](item["rows"])
                c_cols = _buffer_data_ptr[int](item["cols"])
                for i in range(quadratic_nnz):
                    qc.vals[i] = (<double*>c_vals)[i]
                    qc.rows[i] = (<int*>c_rows)[i]
                    qc.cols[i] = (<int*>c_cols)[i]

            constraints.push_back(qc)

        c_data_model_view.set_quadratic_constraints(constraints)

    def _prepare_data_model_view_for_write(self):
        n_vars = self.get_variable_lower_bounds().shape[0]
        n_types = len(self.variable_types)
        if n_types == 0 and n_vars > 0:
            self.variable_types = np.array(["C"] * n_vars, dtype="S1")
        else:
            if n_types != 0 and n_types != n_vars:
                raise ValueError(
                    f"variable_types has {n_types} entries but the model has "
                    f"{n_vars} variables; provide one type per variable or "
                    "leave variable_types empty for all-continuous."
                )
            self.variable_types = type_cast(
                self.variable_types, "S1", "variable_types"
            )
        self.set_data_model_view()

    def writeMPS(self, user_problem_file):
        self._prepare_data_model_view_for_write()
        write_mps(self.c_data_model_view.get()[0],
                  user_problem_file.encode('utf-8'))

    def _write_lp(self, user_problem_file):
        self._prepare_data_model_view_for_write()
        write_lp(self.c_data_model_view.get()[0],
                 user_problem_file.encode('utf-8'))
