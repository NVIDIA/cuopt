# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import time
import warnings

import numpy as np

from cuopt.utilities import InputValidationError

from . import data_model_wrapper
from .utilities import catch_cuopt_exception


class DataModel(data_model_wrapper.DataModel):
    """
    Initialize a DataModel which represents a Linear Program.

    A linear programming optimization problem is defined as follows:
    Minimize :

      dot(c, x)

    Subject to :

      matmul(A, x) (= or >= or)<= b

    Where :

      x : Decision Variables

      c : Objective Coefficients

      A : Constraint Matrix

      b : Constraint Bounds

    With :

      n = number of variables

      m = number of constraints

      x = n-dim vector

      c = n-dim vector

      A = mxn-dim sparse matrix

      b = m-dim vector


    Notes
    -----
    By default, this assumes objective minimization.
    To solve a maximization problem, see set_maximization()

    Objective value can be scaled and offseted accordingly:
    objective_scaling_factor * (dot(c, x) + objective_offset)
    please refer to to the `set_objective_scaling_factor()`
    and `set_objective_offset()` method.

    Examples
    --------
    Minimize:

        cost = 0.2 * VAR1 + 0.1 * VAR2

    Subject to

        3   * VAR1 + 4    * VAR2 <= 5.4

        2.7 * VAR1 + 10.1 * VAR2 <= 4.9

        0 <= VAR1 <= 2

        0 <= VAR2 <= inf

    >>> from cuopt import linear_programming
    >>>
    >>> import numpy as np
    >>>
    >>> data_model = linear_programming.DataModel()
    >>>
    >>> # Set the CSR matrix representation, for more information about CSR
    >>> # checkout:
    >>> # https://docs.nvidia.com/cuda/cusparse/index.html
    #compressed-sparse-row-csr
    >>>
    >>> # Define the different np.array for the CSR representation
    >>> # The 4 values of the constraint matrix (A)
    >>> A_values = np.array([3.0, 4.0, 2.7, 10.1], dtype=np.float64)
    >>>
    >>> # The CSR index vector
    >>> # Here we associate each value in the A_values to its variable index
    >>> # First value correspond to the first variable
    >>> # (3.0 -> variable[*0*], constraint[0])
    >>> # Second value correspond to the second variable
    >>> # (4.0 -> variable[*1*], constraint[0])
    >>> # Third value correspond to the first variable
    >>> # (2.7 -> variable[*0*], constraint[1])
    >>> # Fourth value correspond to the second variable
    >>> # (10.1 -> variable[*1*], constraint[1])
    >>> A_indices = np.array([0, 1, 0, 1], dtype=np.int32)
    >>>
    >>> # The CSR offset vector
    >>> # Here we specify the range of values for each constraint
    >>> # [0, 2) corresponds to the range of values for the first constraints,
    >>> # here [0:3.0, 1:4.0]
    >>> # [2, 4) corresponds to the range of values for the second constraint,
    >>> # here [1:2.7, 2:10.1]
    >>> A_offsets = np.array([0, 2, 4], dtype=np.int32)
    >>>
    >>> data_model.set_csr_constraint_matrix(A_values, A_indices, A_offsets)
    >>>
    >>> # The constraint bounds (b / right-hand side) array
    >>> b = np.array([5.4, 4.9], dtype=np.float64)
    >>>
    >>> # Set the objective coefficient (c) array.
    >>> c = np.array([0.2, 0.1], dtype=np.float64)
    >>> data_model.set_objective_coefficients(c)
    >>>
    >>> # Set the constraints/rows equalities, either using the row_type format
    >>> # or by directly setting the bounds
    >>>
    >>> # Method 0: constraints/rows type. Sets b and the row types together
    >>> # Set both constraints/rows to less-than (<=)
    >>> row_types = np.array(['L', 'L'])
    >>> data_model.set_constraint_rows_from_rhs(b, row_types)
    >>>
    >>> # Method 1: directly set bounds. Sets both bounds together
    >>> # Set lower bounds to -infinity and upper bounds to b
    >>> constraint_lower_bounds = np.array([-np.inf, -np.inf],
    >>>                                       dtype=np.float64)
    >>> constraint_upper_bounds = np.array(b, dtype=np.float64)
    >>> data_model.set_constraint_rows_from_bounds(
    >>>     constraint_lower_bounds, constraint_upper_bounds)
    >>>
    >>>
    >>> # Set variable lower and upper bounds
    >>> variable_lower_bounds = np.array([0.0, 0.0], dtype=np.float64)
    >>> variable_upper_bounds = np.array([2.0, np.inf], dtype=np.float64)
    >>> data_model.set_variable_lower_bounds(variable_lower_bounds)
    >>> data_model.set_variable_upper_bounds(variable_upper_bounds)
    """

    def __init__(self):
        if os.environ.get("CUOPT_EXTRA_TIMESTAMPS", False) in (
            True,
            "True",
            "true",
        ):
            print(f"CUOPT_CREATE_PROBLEM: {time.time()}")
        super().__init__()

    @catch_cuopt_exception
    def set_maximize(self, maximize):
        """
        Set the sense of optimization to maximize.

        Parameters
        ----------
        maximize : bool
            True means to maximize the objective function, else minimize.

        Notes
        -----
        Setting before calling the solver is optional, default value if false
        (minimize).
        """
        super().set_maximize(maximize)

    @catch_cuopt_exception
    def set_csr_constraint_matrix(self, A_values, A_indices, A_offsets):
        """
        Set the constraint matrix (A) in CSR format.
        For more information about CSR checkout:
        https://docs.nvidia.com/cuda/cusparse/index.html#compressed-sparse-row-csr #noqa

        Parameters
        ----------
        A_values : np.array dtype - float64
            Values of the CSR representation of the constraint matrix as a
            device floating point array.
        A_indices : np.array dtype - int32
            Indices of the CSR representation of the constraint matrix as a
            device integer array.
        A_offsets : np.array dtype - int32
            Offsets of the CSR representation of the constraint matrix as a
            device integer array.

        Notes
        -----
        Setting before calling the solver is mandatory.

        """
        super().set_csr_constraint_matrix(A_values, A_indices, A_offsets)

    @catch_cuopt_exception
    def set_constraint_bounds(self, b):
        """
        Set the constraint bounds (b / right-hand side) array.

        Parameters
        ----------
        b : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Before solving, the constraints need either this right-hand side
        (together with ``set_row_types``) or lower and upper bounds.

        .. deprecated:: 26.12
            Use :meth:`set_constraint_rows_from_rhs`, which sets the
            right-hand side and row types together and clears any
            lower/upper bounds. This setter still works and does not warn.

        """
        super().set_constraint_bounds(b)

    @catch_cuopt_exception
    def set_objective_coefficients(self, c):
        """
        Set the objective coefficients (c) array.

        Parameters
        ----------
        c : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is mandatory.

        """
        super().set_objective_coefficients(c)

    @catch_cuopt_exception
    def update_linear_objective(self, coefficients):
        """
        Update the linear objective coefficients for a sequence re-solve.
        Writes ``coefficients`` onto this DataModel. If a barrier cache is
        present, also maps them into the presolved space and marks
        it dirty. ``set_*`` calls release the cache.

        Parameters
        ----------
        coefficients : array-like of float64
            Linear objective coefficients, length equal to the number of
            variables on the first ``CUOPT_SEQUENCE_SOLVE`` solve.
        """
        super().update_linear_objective(coefficients)

    @catch_cuopt_exception
    def update_rhs(self, b):
        """
        Update the linear-equality constraint right-hand side (b) for a sequence re-solve.

        Writes ``b`` onto this DataModel. If a barrier cache is present, also
        maps ``b`` into the presolved space and marks it dirty. ``set_*``
        calls release the cache. Explicit constraint bounds, if set, are
        updated to match ``b``.

        Range rows and folding in the first solve are not supported and raise;
        run a full solve for those models. Rows that presolve dropped as empty
        are allowed: if the new ``b`` makes one infeasible, the next solve
        reports infeasible without rerunning barrier.

        Parameters
        ----------
        b : array-like of float64
            Linear equality constraint right-hand sides, length equal to the number of
            constraints on the first ``sequence_solve``.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If this DataModel holds an invalid barrier-cache capsule, or
            ``b`` changes a range row's bounds or does not match them.
        InputValidationError
            If ``b`` has the wrong length, or the cached convert used range
            rows or folding.
        """
        super().update_rhs(b)

    def clear_barrier_cache(self):
        """
        Release the barrier cache so the next solve runs in full.
        """
        super().clear_barrier_cache()

    @catch_cuopt_exception
    def update_quadratic_objective(self, Q_values, Q_indices, Q_offsets):
        """
        Update the quadratic objective matrix (Q) for a sequence re-solve.

        Writes Q onto this DataModel. If a barrier cache is present, also
        maps Q into the presolved space and marks it dirty (``A``, row
        senses, and bounds must stay unchanged).

        Q is given in CSR format, as for ``set_quadratic_objective_matrix``.
        Only values may change: Q + Q^T must keep the sparsity pattern it
        had on the first ``sequence_solve``. Models with quadratic
        constraints are not supported.

        Parameters
        ----------
        Q_values : np.array dtype - float64
            Values of the CSR representation of the quadratic objective
            matrix.
        Q_indices : np.array dtype - int32
            Indices of the CSR representation of the quadratic objective
            matrix.
        Q_offsets : np.array dtype - int32
            Offsets of the CSR representation of the quadratic objective
            matrix. (size: n_variables + 1)

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``Q_indices`` and ``Q_values`` differ in length, or this
            DataModel holds an invalid barrier-cache capsule.
        InputValidationError
            If Q has the wrong size, a different sparsity pattern, or a
            negative entry on a diagonal Q, or if the model has quadratic
            constraints.
        """
        super().update_quadratic_objective(Q_values, Q_indices, Q_offsets)

    @catch_cuopt_exception
    def set_objective_scaling_factor(self, objective_scaling_factor):
        """
        Set the scaling factor of the objective function
        (scaling_factor * objective_value).

        Parameters
        ----------
        objective_scaling_factor : float64
            The scaling factor to apply.

        Notes
        -----
        Setting before calling the solver is optional.
        """
        super().set_objective_scaling_factor(objective_scaling_factor)

    @catch_cuopt_exception
    def set_objective_offset(self, objective_offset):
        """
        Set the offset of the objective function
        (objective_offset + objective_value).

        Parameters
        ----------
        objective_offset : float64
            The constant objective_offset to add.

        Notes
        -----
        Setting before calling the solver is optional.
        """
        super().set_objective_offset(objective_offset)

    @catch_cuopt_exception
    def set_quadratic_objective_matrix(self, Q_values, Q_indices, Q_offsets):
        """
        Set the quadratic objective matrix (Q) in CSR format.
        For more information about CSR checkout:
        https://docs.nvidia.com/cuda/cusparse/index.html#compressed-sparse-row-csr #noqa

        Parameters
        ----------
        Q_values : np.array dtype - float64
            Values of the CSR representation of the quadratic objective
            matrix as a device floating point array.
        Q_indices : np.array dtype - int32
            Indices of the CSR representation of the quadratic objective
            matrix as a device integer array.
        Q_offsets : np.array dtype - int32
            Offsets of the CSR representation of the quadratic objective
            matrix as a device integer array. (size: n_variables + 1)

        Notes
        -----
        Setting before calling the solver is required for quadratic problems.
        The input Q matrix is internally symmetrized as Q + Q^T. For convex
        quadratic programming, Q + Q^T should be positive semi-definite.
        """
        super().set_quadratic_objective_matrix(Q_values, Q_indices, Q_offsets)

    def get_quadratic_constraints(self):
        """
        Return quadratic constraints appended to this model.

        Each entry is a dict with keys including ``constraint_row_index``,
        ``constraint_row_name``, ``constraint_row_type``, COO arrays, and ``rhs_value``.
        """
        return self.quadratic_constraints

    @catch_cuopt_exception
    def clear_quadratic_constraints(self):
        """
        Remove all quadratic constraints from the model.
        """
        super().clear_quadratic_constraints()

    @catch_cuopt_exception
    def add_quadratic_constraint(
        self,
        constraint_row_name="",
        linear_values=None,
        linear_indices=None,
        rhs_value=0.0,
        vals=None,
        rows=None,
        cols=None,
        sense="L",
    ):
        """
        Add a quadratic constraint.

        Each constraint has a linear part (optional) and a quadratic part in COO
        format. Call multiple times to add several quadratic constraints.

        Parameters
        ----------
        constraint_row_name : str, optional
            Optional row name.
        linear_values, linear_indices : array-like, optional
            Sparse linear coefficients on the same variable index space.
        rhs_value : float, optional
            Right-hand side of the constraint.
        vals, rows, cols : array-like
            COO triplets for the quadratic matrix Q in
            ``linear^T x + x^T Q x {sense} rhs_value``.
        sense : str, optional
            Constraint sense: ``'L'`` (default, ``<=``) or ``'G'`` (``>=``).
            ``'G'`` constraints are converted to ``'L'`` internally.
            Equality (``'E'``) is not supported.

        Notes
        -----
        When any quadratic constraint is present, cuOpt selects the barrier
        solver and converts quadratic constraints to second-order cones.
        """
        if hasattr(sense, "value"):
            sense = sense.value
        if sense == "E":
            raise ValueError("Equality constraints are not supported.")
        if sense not in ("L", "G"):
            raise ValueError(
                f"Invalid sense {sense!r}; use 'L' or 'G' like set_row_types "
                "(equality 'E' is not supported)."
            )
        super().add_quadratic_constraint(
            constraint_row_name,
            linear_values,
            linear_indices,
            rhs_value,
            vals,
            rows,
            cols,
            constraint_row_type=sense,
        )

    @catch_cuopt_exception
    def set_variable_lower_bounds(self, variable_lower_bounds):
        """
        Set the variables (x) lower bounds.

        Parameters
        ----------
        variable_lower_bounds : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is optional, default value for all is
        0.

        """
        super().set_variable_lower_bounds(variable_lower_bounds)

    @catch_cuopt_exception
    def set_variable_upper_bounds(self, variable_upper_bounds):
        """
        Set the variables (x) upper bounds.

        Parameters
        ----------
        variable_upper_bounds : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is optional, default value for all is
        +infinity.

        """
        super().set_variable_upper_bounds(variable_upper_bounds)

    @catch_cuopt_exception
    def set_constraint_lower_bounds(self, constraint_lower_bounds):
        """
        Set the constraints lower bounds.

        Parameters
        ----------
        constraint_lower_bounds : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is optional if you set the row type,
        else it's mandatory along with the upper bounds.

        Prefer ``set_constraint_rows_from_bounds``, which sets both bounds
        together and clears any right-hand side and row types.

        """
        super().set_constraint_lower_bounds(constraint_lower_bounds)

    @catch_cuopt_exception
    def set_constraint_upper_bounds(self, constraint_upper_bounds):
        """
        Set the constraints upper bounds.

        Parameters
        ----------
        constraint_upper_bounds : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is optional if you set the row type,
        else it's mandatory along with the lower bounds.

        Prefer ``set_constraint_rows_from_bounds``, which sets both bounds
        together and clears any right-hand side and row types.

        """
        super().set_constraint_upper_bounds(constraint_upper_bounds)

    @catch_cuopt_exception
    def set_variable_types(self, variable_types):
        """
        Set the variable types.

        Parameters
        ----------
        variables_types : np.array dtype - unicode string (<U1)
            Host character array.
        """
        super().set_variable_types(variable_types)

    @catch_cuopt_exception
    def set_row_types(self, row_types):
        """
        Set the type of each row (constraint). Possible values are:
        'E' for equality ( = ): lower & upper constrains bound equal to b
        'L' for less-than ( <= ): lower constrains bound equal to -infinity,
        upper constrains bound equal to b
        'G' for greater-than ( >= ): lower constrains bound equal to b,
        upper constrains bound equal to +infinity

        Parameters
        ----------
        row_types : np.array dtype - unicode string (<U1)
            Host character array.

        Notes
        -----
        Setting before calling the solver is optional if you set the constraint
        lower and upper bounds, else it's mandatory. If both are set,
        priority goes to set_constraint_lower/upper_bounds.

        .. deprecated:: 26.12
            Use :meth:`set_constraint_rows_from_rhs`, which sets the
            right-hand side and row types together and clears any
            lower/upper bounds. This setter still works and does not warn.

        Examples
        --------
        >>> row_types = np.array(['L', 'L'])
        >>> data_model.set_row_types(row_types)
        """
        super().set_row_types(row_types)

    def set_constraint_rows_from_bounds(
        self, constraint_lower_bounds, constraint_upper_bounds
    ):
        """
        Describe every constraint row by its lower and upper bounds.

        Both arrays are set together and any right-hand side and row types
        already stored are cleared, so the rows have a single representation.
        Prefer this over calling ``set_constraint_lower_bounds`` and
        ``set_constraint_upper_bounds`` separately.

        Parameters
        ----------
        constraint_lower_bounds : np.array dtype - float64
            Lower bound of each row (``-np.inf`` for none).
        constraint_upper_bounds : np.array dtype - float64
            Upper bound of each row (``np.inf`` for none).

        Raises
        ------
        InputValidationError
            If the two arrays do not have the same length.

        Examples
        --------
        >>> lower = np.array([-np.inf, 1.0])
        >>> upper = np.array([5.4, 1.0])
        >>> data_model.set_constraint_rows_from_bounds(lower, upper)
        """
        n_lower = len(constraint_lower_bounds)
        n_upper = len(constraint_upper_bounds)
        if n_lower != n_upper:
            raise InputValidationError(
                "constraint lower and upper bounds must have the same "
                f"length, got {n_lower} and {n_upper}"
            )
        # Convert first so invalid input raises before the model changes.
        constraint_lower_bounds = np.asarray(
            constraint_lower_bounds, dtype=np.float64
        )
        constraint_upper_bounds = np.asarray(
            constraint_upper_bounds, dtype=np.float64
        )
        self.set_constraint_lower_bounds(constraint_lower_bounds)
        self.set_constraint_upper_bounds(constraint_upper_bounds)
        self.set_constraint_bounds(np.array([], dtype=np.float64))
        self.set_row_types(np.array([], dtype="U1"))

    def set_constraint_rows_from_rhs(self, rhs, row_types):
        """
        Describe every constraint row by its right-hand side and row type.

        Both arrays are set together and any constraint lower and upper
        bounds already stored are cleared, so the rows have a single
        representation. Prefer this over calling ``set_constraint_bounds`` and
        ``set_row_types`` separately.

        Parameters
        ----------
        rhs : np.array dtype - float64
            Right-hand side (b) of each row.
        row_types : np.array dtype - unicode string (<U1) or str
            'L', 'G' or 'E' for each row, see ``set_row_types``.

        Raises
        ------
        InputValidationError
            If the two arrays do not have the same length.

        Examples
        --------
        >>> rhs = np.array([5.4, 4.9])
        >>> data_model.set_constraint_rows_from_rhs(rhs, np.array(['L', 'G']))
        """
        n_rhs = len(rhs)
        n_types = len(row_types)
        if n_rhs != n_types:
            raise InputValidationError(
                "constraint rhs and row types must have the same length, "
                f"got {n_rhs} and {n_types}"
            )
        # Convert first so invalid input raises before the model changes.
        rhs = np.asarray(rhs, dtype=np.float64)
        for row_type in row_types:
            ord(row_type)
        self.set_constraint_bounds(rhs)
        self.set_row_types(row_types)
        self.set_constraint_lower_bounds(np.array([], dtype=np.float64))
        self.set_constraint_upper_bounds(np.array([], dtype=np.float64))

    @catch_cuopt_exception
    def set_variable_names(self, variables_names):
        """
        Set the variables names.

        Parameters
        ----------
        variables_names : np.array dtype - unicode string
            Host string array.

        Notes
        -----
        Setting before calling the solver is optional. Value is only used for
        file generation of the solution.
        """
        super().set_variable_names(variables_names)

    @catch_cuopt_exception
    def set_row_names(self, row_names):
        """
        Set the row names.

        Parameters
        ----------
        row_names : np.array dtype - unicode string
            Host string array.

        Notes
        -----
        Setting before calling the solver is optional. Value is only used for
        file generation of the solution.
        """
        super().set_row_names(row_names)

    @catch_cuopt_exception
    def set_objective_name(self, objective_name):
        """
        Set the objective name as string.
        """
        super().set_objective_name(objective_name)

    @catch_cuopt_exception
    def set_problem_name(self, problem_name):
        """
        Set the problem name as string.
        """
        super().set_problem_name(problem_name)

    @catch_cuopt_exception
    def set_initial_primal_solution(self, initial_primal_solution):
        """
        Set the initial primal solution.

        Parameters
        ----------
        initial_primal_solution : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is optional.

        """
        return super().set_initial_primal_solution(initial_primal_solution)

    @catch_cuopt_exception
    def set_initial_dual_solution(self, initial_dual_solution):
        """
        NOTE: Not supported for MILP.

        Set the initial dual solution.

        Parameters
        ----------
        initial_dual_solution : np.array dtype - float64
            Device floating point array.

        Notes
        -----
        Setting before calling the solver is optional.

        """
        return super().set_initial_dual_solution(initial_dual_solution)

    @catch_cuopt_exception
    def get_sense(self):
        """
        Get the sense of optimization as a bool.
        True means maximize the objective function, false means minimize.
        """
        return super().get_sense()

    @catch_cuopt_exception
    def get_constraint_matrix_values(self):
        """
        Get the values of the CSR representation of the constraint matrix as
        numpy.array with float64 type.

        """
        return super().get_constraint_matrix_values()

    @catch_cuopt_exception
    def get_constraint_matrix_indices(self):
        """
        Get the indices of the CSR representation of the constraint matrix as
        numpy.array with int type.

        """
        return super().get_constraint_matrix_indices()

    @catch_cuopt_exception
    def get_constraint_matrix_offsets(self):
        """
        Get the indices of the CSR representation of the constraint matrix as
        numpy.array with int type.

        """
        return super().get_constraint_matrix_offsets()

    @catch_cuopt_exception
    def get_constraint_bounds(self):
        """
        Get the constraint bounds (b / right-hand side) as numpy.array with
        float64 type.

        """
        return super().get_constraint_bounds()

    @catch_cuopt_exception
    def get_objective_coefficients(self):
        """
        Get the objective_coefficients (c) as numpy.array with float64 type.

        """
        return super().get_objective_coefficients()

    @catch_cuopt_exception
    def get_objective_scaling_factor(self):
        """
        Get the scaling factor of the objective function as a float64.
        """
        return super().get_objective_scaling_factor()

    @catch_cuopt_exception
    def get_objective_offset(self):
        """
        Get the offset of the objective function as a float64.
        """
        return super().get_objective_offset()

    @catch_cuopt_exception
    def get_quadratic_objective_values(self):
        """
        Get the values of the CSR representation of the quadratic
        objective matrix as a numpy.array with float64 type.
        """
        return super().get_quadratic_objective_values()

    @catch_cuopt_exception
    def get_quadratic_objective_indices(self):
        """
        Get the indices of the CSR representation of the quadratic
        objective matrix as a numpy.array with int32 type.
        """
        return super().get_quadratic_objective_indices()

    @catch_cuopt_exception
    def get_quadratic_objective_offsets(self):
        """
        Get the offsets of the CSR representation of the quadratic
        objective matrix as a numpy.array with int32 type.
        """
        return super().get_quadratic_objective_offsets()

    @catch_cuopt_exception
    def get_variable_lower_bounds(self):
        """
        Get the variables (x) lower bounds as numpy.array with float64 type.

        """
        return super().get_variable_lower_bounds()

    @catch_cuopt_exception
    def get_variable_upper_bounds(self):
        """
        Get the variables (x) upper bounds as numpy.array with float64 type.

        """
        return super().get_variable_upper_bounds()

    @catch_cuopt_exception
    def get_constraint_lower_bounds(self):
        """
        Get the constraints lower bounds as numpy.array with float64 type.

        """
        return super().get_constraint_lower_bounds()

    @catch_cuopt_exception
    def get_constraint_upper_bounds(self):
        """
        Get the constraints upper bounds as numpy.array with float64 type.

        """
        return super().get_constraint_upper_bounds()

    @catch_cuopt_exception
    def get_row_types(self):
        """
        Get the type of each row (constraint) as numpy.array with char8 type.

        """
        return super().get_row_types()

    @catch_cuopt_exception
    def get_ascii_row_types(self):
        """
        Get the type of each row (constraint) converted to a numpy.array with
        int8 type (ascii value).

        """
        return super().get_ascii_row_types()

    @catch_cuopt_exception
    def get_initial_primal_solution(self):
        """
        Get the initial primal solution as numpy.array with float64 type.

        """
        return super().get_initial_primal_solution()

    @catch_cuopt_exception
    def get_initial_dual_solution(self):
        """
        NOTE: Not supported for MILP.

        Get the initial dual solution as numpy.array with float64 type.

        """
        return super().get_initial_dual_solution()

    @catch_cuopt_exception
    def get_variable_types(self):
        """
        Get the variable types as numpy.array with char type.

        """
        return super().get_variable_types()

    @catch_cuopt_exception
    def get_variable_names(self):
        """
        Get the variable names as numpy.array with string type.

        """
        return super().get_variable_names()

    @catch_cuopt_exception
    def get_row_names(self):
        """
        Get the row names as numpy.array with string type.

        """
        return super().get_row_names()

    @catch_cuopt_exception
    def get_objective_name(self):
        """
        Get the objective name as string.
        """
        return super().get_objective_name()

    @catch_cuopt_exception
    def get_problem_name(self):
        """
        Get the problem name as string.
        """
        return super().get_problem_name()

    @catch_cuopt_exception
    def _write_mps(self, user_problem_file):
        return super().writeMPS(user_problem_file)

    @catch_cuopt_exception
    def _write_lp(self, user_problem_file):
        return super()._write_lp(user_problem_file)

    @catch_cuopt_exception
    def write(self, user_problem_file: str) -> None:
        """Write the problem to a file, dispatching on extension.

        Dispatches to the MPS/QPS or LP writer based on the filename suffix
        (case-insensitive), matching :func:`cuopt.linear_programming.io.Read`:

        - ``.mps``, ``.qps`` → MPS writer
        - ``.lp`` → LP writer

        Compressed output is not supported.

        Parameters
        ----------
        user_problem_file : str
            Path to an uncompressed MPS, QPS, or LP output file.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If the file extension is not one of the supported suffixes.
        Exception
            Propagates validation or I/O failures from the underlying writer.
        """
        lower = user_problem_file.lower()
        if lower.endswith(".lp"):
            self._write_lp(user_problem_file)
        elif lower.endswith((".mps", ".qps")):
            self._write_mps(user_problem_file)
        else:
            raise RuntimeError(
                "write: unrecognized output file extension. Supported "
                "(case-insensitive): .mps, .qps, .lp. Compressed output is "
                f"not supported. Given path: {user_problem_file}"
            )

    @catch_cuopt_exception
    def writeMPS(self, user_problem_file: str) -> None:
        warnings.warn(
            "DataModel.writeMPS is deprecated and will be removed in a future "
            "release. Use DataModel.write instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._write_mps(user_problem_file)
