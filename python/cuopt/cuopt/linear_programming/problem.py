# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import copy
import os
from enum import Enum
from itertools import chain

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

import cuopt.linear_programming.data_model as data_model
from cuopt.linear_programming import ParseMps, Read
import cuopt.linear_programming.solver as solver
import cuopt.linear_programming.solver_settings as solver_settings
from cuopt.linear_programming.solver.solver_wrapper import ErrorStatus
import warnings


class VType(str, Enum):
    """
    The type of a variable is continuous, integer, or semi-continuous.
    Variable Types can be directly used as a constant.
    CONTINUOUS is  VType.CONTINUOUS
    INTEGER is VType.INTEGER
    SEMI_CONTINUOUS is VType.SEMI_CONTINUOUS
    """

    CONTINUOUS = "C"
    INTEGER = "I"
    SEMI_CONTINUOUS = "S"


CONTINUOUS = VType.CONTINUOUS
INTEGER = VType.INTEGER
SEMI_CONTINUOUS = VType.SEMI_CONTINUOUS


def _to_vtype(value: VType | str | bytes) -> VType:
    """
    Coerces a variable type to a :py:class:`VType` member.
    Besides VType members, the single character codes are accepted as ``str``
    or ``bytes``.
    """
    if isinstance(value, VType):
        return value
    try:
        # UnicodeDecodeError and the enum lookup failure are both ValueError.
        return VType(value.decode() if isinstance(value, bytes) else value)
    except ValueError:
        valid = ", ".join(repr(t.value) for t in VType)
        raise ValueError(
            f"Invalid variable type {value!r}. Expected a VType member or "
            f"one of {valid}."
        ) from None


class CType(str, Enum):
    """
    The sense of a constraint is either LE, GE or EQ.
    Constraint Sense Types can be directly used as a constant.
    LE is CType.LE
    GE is CType.GE
    EQ is CType.EQ
    """

    LE = "L"
    GE = "G"
    EQ = "E"


LE = CType.LE
GE = CType.GE
EQ = CType.EQ


class sense(int, Enum):
    """
    The sense of a model is either MINIMIZE or MAXIMIZE.
    Model objective sense can be directly used as a constant.
    MINIMIZE is sense.MINIMIZE
    MAXIMIZE is sense.MAXIMIZE
    """

    MAXIMIZE = -1
    MINIMIZE = 1


MAXIMIZE = sense.MAXIMIZE
MINIMIZE = sense.MINIMIZE


_SOLUTION_STATUSES = frozenset({"Optimal", "PrimalFeasible", "FeasibleFound"})


def _raise_no_solution(problem):
    if problem is not None and problem.solved:
        raise RuntimeError(
            "No solution available: the last solve ended with status "
            f"{problem.Status.name}."
        )
    raise RuntimeError("No solution available: solve the problem first.")


class Variable:
    """
    cuOpt variable object initialized with details of the variable
    such as lower bound, upper bound, type and name.
    Variables are always associated with a problem and can be
    created using :py:meth:`Problem.addVariable`.

    Parameters
    ----------
    lb : float
        Lower bound of the variable. Defaults to  0.
    ub : float
        Upper bound of the variable. Defaults to infinity.
    vtype : enum
        CONTINUOUS or INTEGER. Defaults to CONTINUOUS.
    obj : float
        Coefficient of the Variable in the objective.
    name : str
        Name of the variable. Optional.

    Attributes
    ----------
    VariableName : str
        Name of the Variable.
    VariableType : VType
        CONTINUOUS, INTEGER, or SEMI_CONTINUOUS. Assigning a ``str`` or
        ``bytes`` character code converts it; anything else raises ValueError.
    LB : float
        Lower Bound of the Variable.
    UB : float
        Upper Bound of the Variable.
    Obj : float
        Coefficient of the variable in the Objective function.
    Value : float
        Value of the variable after solving.
    ReducedCost : float
        Reduced Cost after solving an LP problem.
    MIPStart : float
        Initial value (warm-start hint) for the variable. Defaults to NaN
        (unset). Only used for a MIP problem.
    """

    # Input attrs: direct writes mark the matching Problem._stale key.
    _INPUT_ATTRIBUTE = {
        "LB": "variable",
        "UB": "variable",
        "Obj": "linear_objective",
        "VariableType": "variable",
        "VariableName": "variable",
        "MIPStart": "variable",
    }
    _OUTPUT_ATTRIBUTES = frozenset({"Value", "ReducedCost"})

    def __init__(
        self,
        lb=0.0,
        ub=float("inf"),
        obj=0.0,
        vtype=CONTINUOUS,
        vname="",
    ):
        self.index = -1
        self.LB = lb
        self.UB = ub
        self.Obj = obj
        self.Value = float("nan")
        self.ReducedCost = float("nan")
        self.VariableType = vtype
        self.VariableName = vname
        self.MIPStart = float("nan")

    @property
    def VariableType(self) -> VType:
        """
        Type of the variable.
        """
        return self._variable_type

    @VariableType.setter
    def VariableType(self, value: VType | str | bytes) -> None:
        """
        Sets the type of the variable, coercing character codes to VType.
        """
        self._variable_type = _to_vtype(value)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        # Solution fields are written in hot loops; skip tracking lookups.
        if name in self._OUTPUT_ATTRIBUTES:
            return
        problem = self.__dict__.get("_problem")
        stale_key = self._INPUT_ATTRIBUTE.get(name)
        if problem is not None and stale_key is not None:
            if problem.solved:
                problem._reset_solved_values()
            problem._mark_stale(stale_key)

    def getIndex(self):
        """
        Get the index position of the variable in the problem.
        """
        return self.index

    def getValue(self):
        """
        Returns the Value of the variable computed in current solution.

        Raises
        ------
        RuntimeError
            If there is no solution: before a solve, or when the solve
            ended with a status other than Optimal, PrimalFeasible or
            FeasibleFound.
        """
        if np.isnan(self.Value):
            _raise_no_solution(self.__dict__.get("_problem"))
        return self.Value

    def getObjectiveCoefficient(self):
        """
        Returns the objective coefficient of the variable.
        """
        return self.Obj

    def setObjectiveCoefficient(self, val):
        """
        Sets the objective cofficient of the variable.
        """
        self.Obj = val

    def setLowerBound(self, val):
        """
        Sets the lower bound of the variable.
        """
        self.LB = val

    def getLowerBound(self):
        """
        Returns the lower bound of the variable.
        """
        return self.LB

    def setUpperBound(self, val):
        """
        Sets the upper bound of the variable.
        """
        self.UB = val

    def getUpperBound(self):
        """
        Returns the upper bound of the variable.
        """
        return self.UB

    def setVariableType(self, val: VType | str | bytes) -> None:
        """
        Sets the variable type of the variable, equivalent to assigning
        :py:attr:`VariableType`.
        Variable types can be CONTINUOUS, INTEGER, or SEMI_CONTINUOUS, or the
        equivalent character code as ``str`` or ``bytes``.
        Raises ValueError for any other value.
        """
        self.VariableType = val

    def getVariableType(self) -> VType:
        """
        Returns the type of the variable, equivalent to reading
        :py:attr:`VariableType`.
        """
        return self.VariableType

    def setVariableName(self, val):
        """
        Sets the name of the variable.
        """
        self.VariableName = val

    def getVariableName(self):
        """
        Returns the name of the variable.
        """
        return self.VariableName

    def setMIPStart(self, val):
        """
        Sets the MIP start (initial primal solution hint) value for the
        variable. Use ``float("nan")`` to unset.
        """
        self.MIPStart = float(val)

    def getMIPStart(self):
        """
        Returns the MIP start (initial primal solution hint) value of the
        variable. Defaults to NaN when unset.
        """
        return self.MIPStart

    def __neg__(self):
        return LinearExpression([self], [-1.0], 0.0)

    def __pos__(self):
        return self

    def __add__(self, other):
        match other:
            case int() | float():
                return LinearExpression([self], [1.0], float(other))
            case Variable():
                # Change?
                return LinearExpression([self, other], [1.0, 1.0], 0.0)
            case LinearExpression():
                return other + self
            case QuadraticExpression():
                return other + self
            case _:
                raise ValueError(
                    "Cannot add type %s to variable" % type(other).__name__
                )

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        match other:
            case int() | float():
                return LinearExpression([self], [1.0], -float(other))
            case Variable():
                return LinearExpression([self, other], [1.0, -1.0], 0.0)
            case LinearExpression():
                # self - other ->   other * -1.0 + self
                return other * -1.0 + self
            case QuadraticExpression():
                return other * -1.0 + self
            case _:
                raise ValueError(
                    "Cannot subtract type %s from variable"
                    % type(other).__name__
                )

    def __rsub__(self, other):
        # other - self  -> other + self * -1.0
        return other + self * -1.0

    def __mul__(self, other):
        match other:
            case int() | float():
                return LinearExpression([self], [float(other)], 0.0)
            case Variable():
                return QuadraticExpression(
                    qvars1=[self], qvars2=[other], qcoefficients=[1.0]
                )
            case LinearExpression():
                qvars1 = [self] * len(other.vars)
                qvars2 = other.vars
                qcoeffs = other.coefficients
                vars, coeffs = [], []
                if other.constant != 0.0:
                    vars = [self]
                    coeffs = [other.constant]
                return QuadraticExpression(
                    qvars1=qvars1,
                    qvars2=qvars2,
                    qcoefficients=qcoeffs,
                    vars=vars,
                    coefficients=coeffs,
                )
            case _:
                raise ValueError(
                    "Cannot multiply type %s with variable"
                    % type(other).__name__
                )

    def __rmul__(self, other):
        return self * other

    def __le__(self, other):
        match other:
            case int() | float():
                expr = LinearExpression([self], [1.0], 0.0)
                return Constraint(expr, LE, float(other))
            case Variable() | LinearExpression():
                # var1 <= var2   -> var1 - var2 <= 0
                expr = self - other
                return Constraint(expr, LE, 0.0)
            case QuadraticExpression():
                return Constraint(self - other, LE, 0.0)
            case _:
                raise ValueError("Unsupported operation")

    def __ge__(self, other):
        match other:
            case int() | float():
                expr = LinearExpression([self], [1.0], 0.0)
                return Constraint(expr, GE, float(other))
            case Variable() | LinearExpression():
                # var1 >= var2   ->  var1 - var2 >= 0
                expr = self - other
                return Constraint(expr, GE, 0.0)
            case QuadraticExpression():
                return Constraint(self - other, GE, 0.0)
            case _:
                raise ValueError("Unsupported operation")

    def __eq__(self, other):
        match other:
            case int() | float():
                expr = LinearExpression([self], [1.0], 0.0)
                return Constraint(expr, EQ, float(other))
            case Variable() | LinearExpression():
                # var1 == var2   -> var1 - var2 == 0
                expr = self - other
                return Constraint(expr, EQ, 0.0)
            case _:
                raise ValueError("Unsupported operation")


class QuadraticExpression:
    """
    QuadraticExpressions contain quadratic terms, linear terms, and a constant.
    Use them for quadratic objectives (``Problem.setObjective``) or quadratic
    constraints via ``<=`` or ``>=`` comparisons passed to
    :py:meth:`Problem.addConstraint` (equality is not supported).
    QuadraticExpressions can be added and subtracted with other
    QuadraticExpressions, LinearExpressions, and Variables, and can also
    be multiplied and divided by scalars.

    Parameters
    ----------
    qmatrix : List[List[float]] or 2D numpy array.
        Matrix containing quadratic coefficient matrix terms.
        Should be a square matrix with shape as (num_vars, num_vars).
    qvars : List[Variable]
        List of variables denoting the rows and cols in qmatrix. It is
        a mandatory field when providing qmatrix.
        qvars should be in the order of variables added to the problem
        and can be obtained using problem.getVariables(). The length
        of qvars should be equal to length of row/col in qmatrix.
    qvars1 : List[Variable]
        List of first variables for quadratic terms.
        This should be used if adding quadratic terms in triplet (i, j, x)
        format where i is the row variable, j is the column variable and
        x is the corresponding coefficient. qvars1 contains all i variables
        representing the row.
    qvars2 : List[Variable]
        List of second variables for quadratic terms.
        This should be used if adding quadratic terms in triplet (i, j, x)
        format where i is the row variable, j is the column variable and
        x is the corresponding coefficient. qvars2 contains all j variables
        representing the column.
    qcoefficients : List[float]
        List of coefficients for the quadratic terms.
        This should be used if adding quadratic terms in triplet (i, j, x)
        format where i is the row variable, j is the column variable and
        x is the corresponding coefficient. qcoefficients contains all x
        values representing coefficients for (i,j)
    vars : List[Variable]
        List of Variables for linear terms.
    coefficients : List[float]
        List of coefficients for linear terms.
    constant : float
        Constant of the quadratic expression.

    Examples
    --------
    >>> x = problem.addVariable()
    >>> y = problem.addVariable()
    >>> # Create objective x^2 + 2*x*y + 3*x + 4 using matrix
    >>> quad_matrix = QuadraticExpression(
    ...     qmatrix=[[1.0, 2.0], [0.0, 0.0]],
    ...     qvars=[x, y]
    ... )
    >>> quad_obj_using_matrix = quad_matrix + 3*x + 4
    >>> # Create objective x^2 + 2*x*y + 3*x + 4 using expression
    >>> quad_obj_using_expr = x*x + 2*x*y + 3*x + 4
    """

    def __init__(
        self,
        qmatrix=None,
        qvars=[],
        qvars1=[],
        qvars2=[],
        qcoefficients=[],
        vars=[],
        coefficients=[],
        constant=0.0,
    ):
        self.qmatrix = None
        self.qvars = qvars
        if qmatrix is not None:
            self.qmatrix = coo_matrix(qmatrix)
            mshape = self.qmatrix.shape
            if mshape[0] != mshape[1]:
                raise ValueError("qmatrix should be a square matrix")
            if len(qvars) != mshape[0]:
                raise ValueError(
                    "qvars length mismatch. Should match with qmatrix length. Please check docs for more details."
                )
        self.qvars1 = qvars1
        self.qvars2 = qvars2
        self.qcoefficients = qcoefficients
        self.vars = vars
        self.coefficients = coefficients
        self.constant = constant

    def getVariables(self):
        """
        Returns all the quadractic variables in the expression as list
        of tuples containing Variable 1 and Variable 2 for each term.
        """
        qvars1 = self.qvars1
        qvars2 = self.qvars2
        if self.qmatrix is not None:
            qvars1 = self.qvars1 + [self.qvars[i] for i in self.qmatrix.row]
            qvars2 = self.qvars2 + [self.qvars[i] for i in self.qmatrix.col]
        return list(zip(qvars1, qvars2))

    def getVariable1(self, i):
        """
        Gets first Variable at ith index in the quadratic term.
        """
        qvars1 = self.qvars1
        if self.qmatrix is not None:
            qvars1 = self.qvars1 + [self.qvars[r] for r in self.qmatrix.row]
        return qvars1[i]

    def getVariable2(self, i):
        """
        Gets second Variable at ith index in the quadratic term.
        """
        qvars2 = self.qvars2
        if self.qmatrix is not None:
            qvars2 = self.qvars2 + [self.qvars[c] for c in self.qmatrix.col]
        return qvars2[i]

    def getCoefficients(self):
        """
        Returns all the coefficients of the quadratic term.
        """
        qcoefficients = self.qcoefficients
        if self.qmatrix is not None:
            qcoefficients = self.qcoefficients + self.qmatrix.data.tolist()
        return qcoefficients

    def getCoefficient(self, i):
        """
        Gets the coefficient of the quadratic term at ith index.
        """
        qcoefficients = self.qcoefficients
        if self.qmatrix is not None:
            qcoefficients = self.qcoefficients + self.qmatrix.data.tolist()
        return qcoefficients[i]

    def getLinearExpression(self):
        """
        Returns the Linear Expression associated with the
        Quadratic Expression.
        """
        return LinearExpression(self.vars, self.coefficients, self.constant)

    def getValue(self):
        """
        Returns the value of the expression computed with the
        current solution.

        Raises
        ------
        RuntimeError
            If there is no solution (see :meth:`Variable.getValue`).
        """
        value = 0.0
        for i, var in enumerate(self.vars):
            value += var.getValue() * self.coefficients[i]
        for i, var1 in enumerate(self.qvars1):
            var2 = self.qvars2[i]
            value += var1.getValue() * var2.getValue() * self.qcoefficients[i]
        if self.qmatrix is not None:
            rows_idx = self.qmatrix.row
            cols_idx = self.qmatrix.col
            data = self.qmatrix.data
            for i, row_idx in enumerate(rows_idx):
                var1 = self.qvars[row_idx]
                var2 = self.qvars[cols_idx[i]]
                value += var1.getValue() * var2.getValue() * data[i]
        return value + self.constant

    def __len__(self):
        return len(self.vars) + len(self.qvars1) + len(self.qvars)

    def __iadd__(self, other):
        # Compute expr1 += expr2
        match other:
            case int() | float():
                # Update just the constant value
                self.constant += float(other)
                return self
            case Variable():
                # Append just a variable with coefficient 1.0
                self.vars.append(other)
                self.coefficients.append(1.0)
                return self
            case LinearExpression():
                # Append all linear variables, coefficients and constants
                self.vars.extend(other.vars)
                self.coefficients.extend(other.coefficients)
                self.constant += other.constant
                return self
            case QuadraticExpression():
                # Linear expression terms
                self.vars.extend(other.vars)
                self.coefficients.extend(other.coefficients)
                self.constant += other.constant
                # Quadratic expression terms
                self.qvars2.extend(other.qvars2)
                self.qvars1.extend(other.qvars1)
                self.qcoefficients.extend(other.qcoefficients)
                # Quadratic matrix terms
                if self.qmatrix is not None and other.qmatrix is not None:
                    self.qmatrix += other.qmatrix
                elif other.qmatrix is not None:
                    self.qmatrix = other.qmatrix
                    self.qvars = other.qvars
                return self
            case _:
                raise ValueError(
                    "Can't add type %s to Quadratic Expression"
                    % type(other).__name__
                )

    def __add__(self, other):
        # Compute expr3 = expr1 + expr2
        match other:
            case int() | float():
                # Update just the constant value
                return QuadraticExpression(
                    self.qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    self.qcoefficients,
                    self.vars,
                    self.coefficients,
                    self.constant + float(other),
                )
            case Variable():
                # Append just a variable with coefficient 1.0
                vars = self.vars + [other]
                coeffs = self.coefficients + [1.0]
                return QuadraticExpression(
                    self.qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    self.qcoefficients,
                    vars,
                    coeffs,
                    self.constant,
                )
            case LinearExpression():
                # Append all linear variables, coefficients and constants
                vars = self.vars + other.vars
                coeffs = self.coefficients + other.coefficients
                constant = self.constant + other.constant
                return QuadraticExpression(
                    self.qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    self.qcoefficients,
                    vars,
                    coeffs,
                    constant,
                )
            case QuadraticExpression():
                # Linear expression terms
                vars = self.vars + other.vars
                coeffs = self.coefficients + other.coefficients
                constant = self.constant + other.constant
                # Quadratic expression terms
                qvars1 = self.qvars1 + other.qvars1
                qvars2 = self.qvars2 + other.qvars2
                qcoeffs = self.qcoefficients + other.qcoefficients
                # Quadratic matrix terms
                qmatrix = self.qmatrix
                qvars = self.qvars
                if self.qmatrix is not None and other.qmatrix is not None:
                    qmatrix = self.qmatrix + other.qmatrix
                elif other.qmatrix is not None:
                    qmatrix = other.qmatrix
                    qvars = other.qvars
                return QuadraticExpression(
                    qmatrix,
                    qvars,
                    qvars1,
                    qvars2,
                    qcoeffs,
                    vars,
                    coeffs,
                    constant,
                )
            case _:
                raise ValueError(
                    "Can't add type %s to Quadratic Expression"
                    % type(other).__name__
                )

    def __radd__(self, other):
        return self + other

    def __isub__(self, other):
        # Compute expr1 -= expr2
        match other:
            case int() | float():
                # Update just the constant value
                self.constant -= float(other)
                return self
            case Variable():
                # Append just a variable with coefficient -1.0
                self.vars.append(other)
                self.coefficients.append(-1.0)
                return self
            case LinearExpression():
                # Append all linear variables, coefficients and constants
                self.vars.extend(other.vars)
                for coeff in other.coefficients:
                    self.coefficients.append(-coeff)
                self.constant -= other.constant
                return self
            case QuadraticExpression():
                # Linear expression terms
                self.vars.extend(other.vars)
                for coeff in other.coefficients:
                    self.coefficients.append(-coeff)
                self.constant -= other.constant
                # Quadratic expression terms
                self.qvars2.extend(other.qvars2)
                self.qvars1.extend(other.qvars1)
                for qcoeff in other.qcoefficients:
                    self.qcoefficients.append(-qcoeff)
                # Quadratic matrix terms
                if self.qmatrix is not None and other.qmatrix is not None:
                    self.qmatrix -= other.qmatrix
                elif other.qmatrix is not None:
                    self.qmatrix = -other.qmatrix
                    self.qvars = other.qvars
                return self
            case _:
                raise ValueError(
                    "Can't sub type %s from Quadratic Expression"
                    % type(other).__name__
                )

    def __sub__(self, other):
        # Compute expr3 = expr1 - expr2
        match other:
            case int() | float():
                # Update just the constant value
                return QuadraticExpression(
                    self.qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    self.qcoefficients,
                    self.vars,
                    self.coefficients,
                    self.constant - float(other),
                )
            case Variable():
                # Append just a variable with coefficient -1.0
                vars = self.vars + [other]
                coeffs = self.coefficients + [-1.0]
                return QuadraticExpression(
                    self.qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    self.qcoefficients,
                    vars,
                    coeffs,
                    self.constant,
                )
            case LinearExpression():
                # Append all linear variables, coefficients and constants
                vars = self.vars + other.vars
                coeffs = []
                for i in self.coefficients:
                    coeffs.append(i)
                for i in other.coefficients:
                    coeffs.append(-1.0 * i)
                constant = self.constant - other.constant
                return QuadraticExpression(
                    self.qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    self.qcoefficients,
                    vars,
                    coeffs,
                    constant,
                )
            case QuadraticExpression():
                # Linear expression terms
                vars = self.vars + other.vars
                coeffs = []
                for i in self.coefficients:
                    coeffs.append(i)
                for i in other.coefficients:
                    coeffs.append(-1.0 * i)
                constant = self.constant - other.constant
                # Quadratic expression terms
                qvars1 = self.qvars1 + other.qvars1
                qvars2 = self.qvars2 + other.qvars2
                qcoeffs = []
                for i in self.qcoefficients:
                    qcoeffs.append(i)
                for i in other.qcoefficients:
                    qcoeffs.append(-1.0 * i)
                # Quadratic matrix terms
                qmatrix = self.qmatrix
                qvars = self.qvars
                if self.qmatrix is not None and other.qmatrix is not None:
                    qmatrix = self.qmatrix - other.qmatrix
                elif other.qmatrix is not None:
                    qmatrix = -other.qmatrix
                    qvars = other.qvars
                return QuadraticExpression(
                    qmatrix,
                    qvars,
                    qvars1,
                    qvars2,
                    qcoeffs,
                    vars,
                    coeffs,
                    constant,
                )
            case _:
                raise ValueError(
                    "Can't sub type %s from Quadratic Expression"
                    % type(other).__name__
                )

    def __rsub__(self, other):
        # other - self  -> other + self * -1.0
        return other + self * -1.0

    def __neg__(self):
        return self * -1.0

    def __imul__(self, other):
        # Compute expr *= constant
        match other:
            case int() | float():
                self.coefficients = [
                    coeff * float(other) for coeff in self.coefficients
                ]
                self.constant = self.constant * float(other)
                self.qcoefficients = [
                    qcoeff * float(other) for qcoeff in self.qcoefficients
                ]
                if self.qmatrix is not None:
                    self.qmatrix *= float(other)
                return self
            case _:
                raise ValueError(
                    "Can't multiply type %s by QuadraticExpresson"
                    % type(other).__name__
                )

    def __mul__(self, other):
        # Compute expr2 = expr1 * constant
        match other:
            case int() | float():
                coeffs = [coeff * float(other) for coeff in self.coefficients]
                qcoeffs = [
                    qcoeff * float(other) for qcoeff in self.qcoefficients
                ]
                constant = self.constant * float(other)
                qmatrix = None
                if self.qmatrix is not None:
                    qmatrix = self.qmatrix * float(other)
                return QuadraticExpression(
                    qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    qcoeffs,
                    self.vars,
                    coeffs,
                    constant,
                )
            case _:
                raise ValueError(
                    "Can't multiply type %s by QuadraticExpresson"
                    % type(other).__name__
                )

    def __rmul__(self, other):
        return self * other

    def __itruediv__(self, other):
        # Compute expr /= constant
        match other:
            case int() | float():
                self.coefficients = [
                    qcoeff / float(other) for qcoeff in self.coefficients
                ]
                self.qcoefficients = [
                    coeff / float(other) for coeff in self.qcoefficients
                ]
                self.constant = self.constant / float(other)
                if self.qmatrix is not None:
                    self.qmatrix = self.qmatrix / float(other)
                return self
            case _:
                raise ValueError(
                    "Can't divide QuadraticExpression by type %s"
                    % type(other).__name__
                )

    def __truediv__(self, other):
        # Compute expr2 = expr1 / constant
        match other:
            case int() | float():
                coeffs = [coeff / float(other) for coeff in self.coefficients]
                qcoeffs = [
                    qcoeff / float(other) for qcoeff in self.qcoefficients
                ]
                constant = self.constant / float(other)
                qmatrix = None
                if self.qmatrix is not None:
                    qmatrix = self.qmatrix / float(other)
                return QuadraticExpression(
                    qmatrix,
                    self.qvars,
                    self.qvars1,
                    self.qvars2,
                    qcoeffs,
                    self.vars,
                    coeffs,
                    constant,
                )
            case _:
                raise ValueError(
                    "Can't divide LinearExpression by type %s"
                    % type(other).__name__
                )

    def __le__(self, other):
        match other:
            case int() | float():
                return Constraint(self, LE, float(other))
            case Variable() | LinearExpression() | QuadraticExpression():
                return Constraint(self - other, LE, 0.0)
            case _:
                raise ValueError(
                    "Can't compare QuadraticExpression with type %s"
                    % type(other).__name__
                )

    def __ge__(self, other):
        match other:
            case int() | float():
                return Constraint(self, GE, float(other))
            case Variable() | LinearExpression() | QuadraticExpression():
                return Constraint(self - other, GE, 0.0)
            case _:
                raise ValueError(
                    "Can't compare QuadraticExpression with type %s"
                    % type(other).__name__
                )

    def __eq__(self, other):
        raise ValueError("Equality constraints are not supported.")


def _quadratic_expression_to_qcmatrix(expr, rhs):
    """Build QCMATRIX COO data for a quadratic row ``expr`` sense ``rhs``.

    Used for both ``<=`` (``LE``) and ``>=`` (``GE``); row sense is stored on
    ``Constraint.Sense``, not in this helper. The constant term is moved to
    ``rhs_value``.

    Duplicate linear variable indices and duplicate Q (row, col) triplets are
    merged by summing coefficients, matching linear ``Constraint`` behavior.
    """
    rhs_value = float(rhs) - expr.constant

    linear_coeff = {}
    for var, coeff in zip(expr.vars, expr.coefficients):
        if coeff == 0.0:
            continue
        idx = var.index
        linear_coeff[idx] = linear_coeff.get(idx, 0.0) + coeff

    linear_indices = []
    linear_values = []
    for idx in sorted(linear_coeff):
        coeff = linear_coeff[idx]
        if coeff != 0.0:
            linear_indices.append(idx)
            linear_values.append(coeff)

    quad_coeff = {}
    for var1, var2, coeff in zip(expr.qvars1, expr.qvars2, expr.qcoefficients):
        if coeff == 0.0:
            continue
        key = (var1.index, var2.index)
        quad_coeff[key] = quad_coeff.get(key, 0.0) + coeff
    if expr.qmatrix is not None:
        q_coo = expr.qmatrix.tocoo()
        for row, col, value in zip(q_coo.row, q_coo.col, q_coo.data):
            if value == 0.0:
                continue
            key = (expr.qvars[row].index, expr.qvars[col].index)
            quad_coeff[key] = quad_coeff.get(key, 0.0) + value

    quadratic_row_indices = []
    quadratic_col_indices = []
    quadratic_values = []
    for (row, col), value in sorted(quad_coeff.items()):
        if value != 0.0:
            quadratic_row_indices.append(row)
            quadratic_col_indices.append(col)
            quadratic_values.append(value)

    return (
        linear_values,
        linear_indices,
        quadratic_values,
        quadratic_row_indices,
        quadratic_col_indices,
        rhs_value,
    )


class LinearExpression:
    """
    LinearExpressions contain a set of variables, the coefficients
    for the variables, and a constant.
    LinearExpressions can be used to create constraints and the
    objective in the Problem.
    LinearExpressions can be added and subtracted with other
    LinearExpressions and Variables and can also be multiplied and
    divided by scalars.
    LinearExpressions can be compared with scalars, Variables, and
    other LinearExpressions to create Constraints.

    Parameters
    ----------
    vars : List
        List of Variables in the linear expression.
    coefficients : List
        List of coefficients corresponding to the variables.
    constant : float
        Constant of the linear expression.
    """

    def __init__(self, vars, coefficients, constant):
        self.vars = vars
        self.coefficients = coefficients
        self.constant = constant

    def getVariables(self):
        """
        Returns all the variables in the linear expression.
        """
        return self.vars

    def getVariable(self, i):
        """
        Gets Variable at ith index in the linear expression.
        """
        return self.vars[i]

    def getCoefficients(self):
        """
        Returns all the coefficients in the linear expression.
        """
        return self.coefficients

    def getCoefficient(self, i):
        """
        Gets the coefficient of the variable at ith index of the
        linear expression.
        """
        return self.coefficients[i]

    def getConstant(self):
        """
        Returns the constant in the linear expression.
        """
        return self.constant

    def zipVarCoefficients(self):
        return zip(self.vars, self.coefficients)

    def getValue(self):
        """
        Returns the value of the expression computed with the
        current solution.

        Raises
        ------
        RuntimeError
            If there is no solution (see :meth:`Variable.getValue`).
        """
        value = 0.0
        for i, var in enumerate(self.vars):
            value += var.getValue() * self.coefficients[i]
        return value + self.constant

    def __len__(self):
        return len(self.vars)

    def __neg__(self) -> "LinearExpression":
        """
        Returns the negation of the linear expression (-self).

        Returns
        -------
        LinearExpression
            A new linear expression with inverted sign on all coefficients
            and the constant.
        """
        return LinearExpression(
            list(self.vars),
            [-coeff for coeff in self.coefficients],
            -self.constant,
        )

    def __pos__(self) -> "LinearExpression":
        """
        Returns a shallow copy of the linear expression (+self).

        Returns
        -------
        LinearExpression
            A new linear expression with the same variables, coefficients,
            and constant.
        """
        return LinearExpression(
            list(self.vars), list(self.coefficients), self.constant
        )

    def __iadd__(self, other):
        # Compute expr1 += expr2
        match other:
            case int() | float():
                # Update just the constant value
                self.constant += float(other)
                return self
            case Variable():
                # Append just a variable with coefficient 1.0
                self.vars.append(other)
                self.coefficients.append(1.0)
                return self
            case LinearExpression():
                # Append all variables, coefficients and constants
                self.vars.extend(other.vars)
                self.coefficients.extend(other.coefficients)
                self.constant += other.constant
                return self
            case QuadraticExpression():
                return other + self
            case _:
                raise ValueError(
                    "Can't add type %s to Linear Expression"
                    % type(other).__name__
                )

    def __add__(self, other):
        # Compute expr3 = expr1 + expr2
        match other:
            case int() | float():
                # Update just the constant value
                return LinearExpression(
                    self.vars, self.coefficients, self.constant + float(other)
                )
            case Variable():
                # Append just a variable with coefficient 1.0
                vars = self.vars + [other]
                coeffs = self.coefficients + [1.0]
                return LinearExpression(vars, coeffs, self.constant)
            case LinearExpression():
                # Append all variables, coefficients and constants
                vars = self.vars + other.vars
                coeffs = self.coefficients + other.coefficients
                constant = self.constant + other.constant
                return LinearExpression(vars, coeffs, constant)
            case QuadraticExpression():
                return other + self
            case _:
                raise ValueError(
                    "Can't add type %s to Linear Expression"
                    % type(other).__name__
                )

    def __radd__(self, other):
        return self + other

    def __isub__(self, other):
        # Compute expr1 -= expr2
        match other:
            case int() | float():
                # Update just the constant value
                self.constant -= float(other)
                return self
            case Variable():
                # Append just a variable with coefficient -1.0
                self.vars.append(other)
                self.coefficients.append(-1.0)
                return self
            case LinearExpression():
                # Append all variables, coefficients and constants
                self.vars.extend(other.vars)
                for coeff in other.coefficients:
                    self.coefficients.append(-coeff)
                self.constant -= other.constant
                return self
            case QuadraticExpression():
                return other * -1 + self
            case _:
                raise ValueError(
                    "Can't sub type %s from LinearExpression"
                    % type(other).__name__
                )

    def __sub__(self, other):
        # Compute expr3 = expr1 - expr2
        match other:
            case int() | float():
                # Update just the constant value
                return LinearExpression(
                    self.vars, self.coefficients, self.constant - float(other)
                )
            case Variable():
                # Append just a variable with coefficient -1.0
                vars = self.vars + [other]
                coeffs = self.coefficients + [-1.0]
                return LinearExpression(vars, coeffs, self.constant)
            case LinearExpression():
                # Append all variables, coefficients and constants
                vars = self.vars + other.vars
                coeffs = []
                for i in self.coefficients:
                    coeffs.append(i)
                for i in other.coefficients:
                    coeffs.append(-1.0 * i)
                constant = self.constant - other.constant
                return LinearExpression(vars, coeffs, constant)
            case QuadraticExpression():
                return other * -1 + self
            case _:
                raise ValueError(
                    "Can't sub type %s from LinearExpression"
                    % type(other).__name__
                )

    def __rsub__(self, other):
        # other - self  -> other + self * -1.0
        return self * -1.0 + other

    def __imul__(self, other):
        # Compute expr *= other
        match other:
            case int() | float():
                self.coefficients = [
                    coeff * float(other) for coeff in self.coefficients
                ]
                self.constant = self.constant * float(other)
                return self
            case Variable():
                return other * self
            case LinearExpression():
                qvars1, qvars2, qcoeffs = [], [], []
                for i in range(len(self.vars)):
                    for j in range(len(other.vars)):
                        qvars1.append(self.vars[i])
                        qvars2.append(other.vars[j])
                        qcoeffs.append(
                            self.coefficients[i] * other.coefficients[j]
                        )
                vars = self.vars + other.vars
                coeffs = [other.constant * i for i in self.coefficients] + [
                    self.constant * i for i in other.coefficients
                ]
                constant = self.constant * other.constant
                return QuadraticExpression(
                    qvars1=qvars1,
                    qvars2=qvars2,
                    qcoefficients=qcoeffs,
                    vars=vars,
                    coefficients=coeffs,
                    constant=constant,
                )
            case _:
                raise ValueError(
                    "Can't multiply type %s by LinearExpresson"
                    % type(other).__name__
                )

    def __mul__(self, other):
        # Compute expr2 = expr1 * constant
        match other:
            case int() | float():
                coeffs = [coeff * float(other) for coeff in self.coefficients]
                constant = self.constant * float(other)
                return LinearExpression(list(self.vars), coeffs, constant)
            case Variable():
                return other * self
            case LinearExpression():
                qvars1, qvars2, qcoeffs = [], [], []
                for i in range(len(self.vars)):
                    for j in range(len(other.vars)):
                        qvars1.append(self.vars[i])
                        qvars2.append(other.vars[j])
                        qcoeffs.append(
                            self.coefficients[i] * other.coefficients[j]
                        )
                vars = self.vars + other.vars
                coeffs = [other.constant * i for i in self.coefficients] + [
                    self.constant * i for i in other.coefficients
                ]
                constant = self.constant * other.constant
                return QuadraticExpression(
                    qvars1=qvars1,
                    qvars2=qvars2,
                    qcoefficients=qcoeffs,
                    vars=vars,
                    coefficients=coeffs,
                    constant=constant,
                )
            case _:
                raise ValueError(
                    "Can't multiply type %s by LinearExpresson"
                    % type(other).__name__
                )

    def __rmul__(self, other):
        return self * other

    def __itruediv__(self, other):
        # Compute expr /= constant
        match other:
            case int() | float():
                self.coefficients = [
                    coeff / float(other) for coeff in self.coefficients
                ]
                self.constant = self.constant / float(other)
                return self
            case _:
                raise ValueError(
                    "Can't divide LinearExpression by type %s"
                    % type(other).__name__
                )

    def __truediv__(self, other):
        # Compute expr2 = expr1 / constant
        match other:
            case int() | float():
                coeffs = [coeff / float(other) for coeff in self.coefficients]
                constant = self.constant / float(other)
                return LinearExpression(self.vars, coeffs, constant)
            case _:
                raise ValueError(
                    "Can't divide LinearExpression by type %s"
                    % type(other).__name__
                )

    def __le__(self, other):
        match other:
            case int() | float():
                return Constraint(self, LE, float(other))
            case Variable() | LinearExpression():
                # expr1 <= expr2   -> expr1 - expr2 <= 0
                expr = self - other
                return Constraint(expr, LE, 0.0)
            case QuadraticExpression():
                return Constraint(self - other, LE, 0.0)

    def __ge__(self, other):
        match other:
            case int() | float():
                return Constraint(self, GE, float(other))
            case Variable() | LinearExpression():
                # expr1 >= expr2   ->  expr1 - expr2 >= 0
                expr = self - other
                return Constraint(expr, GE, 0.0)
            case QuadraticExpression():
                return Constraint(self - other, GE, 0.0)

    def __eq__(self, other):
        match other:
            case int() | float():
                return Constraint(self, EQ, float(other))
            case Variable() | LinearExpression():
                # expr1 == expr2   -> expr1 - expr2 == 0
                expr = self - other
                return Constraint(expr, EQ, 0.0)


class Constraint:
    """
    cuOpt constraint object containing a linear or quadratic (QCMATRIX)
    expression, the sense of the constraint, and the right-hand side.
    Constraints are associated with a problem and can be created using
    :py:meth:`Problem.addConstraint`.

    Parameters
    ----------
    expr : LinearExpression or QuadraticExpression
        Expression corresponding to the constraint.
    sense : enum
        Sense of the constraint. Either LE for <=,
        GE for >= or EQ for == .
    rhs : float
        Constraint right-hand side value.
    name : str, Optional
        Name of the constraint. Optional.

    Attributes
    ----------
    ConstraintName : str
        Name of the constraint.
    Sense : LE, GE or EQ
        Row sense. LE for <=, GE for >= or EQ for == .
    RHS : float
        Constraint right-hand side value (linear rows).
    is_quadratic : bool
        True when the row is exported as a QCMATRIX quadratic constraint.
    Slack : float
        Classical LP slack/surplus for the current solution: ``rhs - lhs``
        for ``<=``, ``lhs - rhs`` for ``>=`` (non-negative if feasible). For
        ``==``, the residual ``rhs - lhs`` (near zero if feasible).
    DualValue : float
        Constraint dual value in the current solution.
    """

    _INPUT_ATTRIBUTE = {
        "RHS": "rhs",
        "Sense": "structure",
        "ConstraintName": "structure",
    }
    _OUTPUT_ATTRIBUTES = frozenset({"Slack", "DualValue"})

    def __init__(self, expr, sense, rhs, name=""):
        self.index = -1
        self.Sense = sense
        self.ConstraintName = name
        self.DualValue = float("nan")
        self.Slack = float("nan")

        if isinstance(expr, QuadraticExpression):
            self.is_quadratic = True
            (
                linear_values,
                linear_indices,
                quadratic_values,
                quadratic_row_indices,
                quadratic_col_indices,
                rhs_value,
            ) = _quadratic_expression_to_qcmatrix(expr, rhs)
            self.linear_values = np.array(linear_values, dtype=np.float64)
            self.linear_indices = np.array(linear_indices, dtype=np.int32)
            self.vals = np.array(quadratic_values, dtype=np.float64)
            self.rows = np.array(quadratic_row_indices, dtype=np.int32)
            self.cols = np.array(quadratic_col_indices, dtype=np.int32)
            self.rhs_value = rhs_value
            self.RHS = rhs_value
            self.vindex_coeff_dict = {}
            self.vars = expr.vars
            return

        self.is_quadratic = False
        self.vindex_coeff_dict = {}
        nz = len(expr)
        self.vars = expr.vars
        for i in range(nz):
            v_idx = expr.vars[i].index
            v_coeff = expr.coefficients[i]
            self.vindex_coeff_dict[v_idx] = (
                self.vindex_coeff_dict[v_idx] + v_coeff
                if v_idx in self.vindex_coeff_dict
                else v_coeff
            )
        self.RHS = rhs - expr.getConstant()

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        # Solution fields are written in hot loops; skip tracking lookups.
        if name in self._OUTPUT_ATTRIBUTES:
            return
        problem = self.__dict__.get("_problem")
        stale_key = self._INPUT_ATTRIBUTE.get(name)
        if problem is not None and stale_key is not None:
            if name == "RHS" and self.is_quadratic:
                object.__setattr__(self, "rhs_value", value)
                stale_key = "structure"
            if problem.solved:
                problem._reset_solved_values()
            problem._mark_stale(stale_key)

    def __len__(self):
        return len(self.vindex_coeff_dict)

    def getConstraintName(self):
        """
        Returns the name of the constraint.
        """
        return self.ConstraintName

    def getSense(self):
        """
        Returns the sense of the constraint.
        Constraint sense can be LE(<=), GE(>=) or EQ(==).
        """
        return self.Sense

    def getRHS(self):
        """
        Returns the right-hand side value of the constraint.
        """
        return self.RHS

    def getCoefficient(self, var):
        """
        Returns the coefficient of a variable in the constraint.
        """
        v_idx = var.index
        return self.vindex_coeff_dict[v_idx]


class Problem:
    """
    A Problem defines a Linear Program or Mixed Integer Program
    Variable can be be created by calling addVariable()
    Constraints can be added by calling addConstraint()
    The objective can be set by calling setObjective()
    The problem data is formed when calling solve().

    Parameters
    ----------
    model_name : str, optional
        Name of the model. Default is an empty string.

    Attributes
    ----------
    Name : str
        Name of the model.
    ObjSense : sense
        Objective sense (MINIMIZE or MAXIMIZE).
    ObjConstant : float
        Constant term in the objective.
    Status : int
        Status of the problem after solving.
    SolveTime : float
        Time taken to solve the problem.
    SolutionStats : object
        Solution statistics for LP or MIP problem.
    ObjValue : float
        Objective value of the problem.
    IsMIP : bool
        Indicates if the problem is a Mixed Integer Program.
    NumVariables : int
        Number of Variables in the problem.
    NumConstraints : int
        Number of constraints in the problem.
    NumNZs : int
        Number of non-zeros in the problem.

    Examples
    --------
    >>> problem = problem.Problem("MIP_model")
    >>> x = problem.addVariable(lb=-2.0, ub=8.0, vtype=INTEGER)
    >>> y = problem.addVariable(name="Var2")
    >>> problem.addConstraint(2*x - 3*y <= 10, name="Constr1")
    >>> expr = 3*x + y
    >>> problem.addConstraint(expr + x == 20, name="Constr2")
    >>> problem.setObjective(x + y, sense=MAXIMIZE)
    >>> problem.solve()
    """

    def __init__(self, model_name=""):
        self.Name = model_name
        self.vars = []
        self.constrs = []
        self.ObjSense = MINIMIZE
        self.ObjConstant = 0.0
        self.Status = -1
        self.warmstart_data = None

        self.model = None
        self.solved = False
        self.rhs = None
        self.row_sense = None
        self.constraint_csr_matrix = None
        self.objective_qmatrix = None
        self.lower_bound = None
        self.upper_bound = None
        self.var_type = None
        self._constraint_index_to_csr_row = None
        # Value/structure dirtiness for warm DataModel sync.
        # True = must refresh that category before the next solve.
        # objective also covers the sense, the constant, and Q.
        self._stale = {
            "structure": True,
            "variable": True,
            "objective": True,
            "linear_objective": True,
            "rhs": True,
            "A_values": True,
        }

    def _mark_stale(self, *keys):
        for key in keys:
            if key not in self._stale:
                raise KeyError(f"Unknown stale key: {key}")
            self._stale[key] = True

    def _clear_stale(self, *keys):
        if not keys:
            for key in self._stale:
                self._stale[key] = False
            return
        for key in keys:
            if key not in self._stale:
                raise KeyError(f"Unknown stale key: {key}")
            self._stale[key] = False

    class dict_to_object:
        def __init__(self, mdict):
            for key, value in mdict.items():
                setattr(self, key, value)

    def _from_data_model(self, dm):
        self.Name = dm.get_problem_name()
        obj_coeffs = dm.get_objective_coefficients()
        obj_constant = dm.get_objective_offset()
        num_vars = len(obj_coeffs)
        sense = dm.get_sense()
        if sense:
            sense = MAXIMIZE
        else:
            sense = MINIMIZE
        v_lb = dm.get_variable_lower_bounds()
        v_ub = dm.get_variable_upper_bounds()
        v_types = dm.get_variable_types()
        v_names = dm.get_variable_names().tolist()

        # Add all Variables and Objective Coefficients
        for i in range(num_vars):
            v_name = ""
            if v_names:
                v_name = v_names[i]
            self.addVariable(v_lb[i], v_ub[i], vtype=v_types[i], name=v_name)
        vars = self.getVariables()
        expr = LinearExpression(vars, obj_coeffs, obj_constant)
        self.setObjective(expr, sense)

        # Add all Constraints
        c_lb = dm.get_constraint_lower_bounds()
        c_ub = dm.get_constraint_upper_bounds()
        c_b = dm.get_constraint_bounds()
        c_names = dm.get_row_names()
        offsets = dm.get_constraint_matrix_offsets()
        indices = dm.get_constraint_matrix_indices()
        values = dm.get_constraint_matrix_values()

        num_constrs = len(offsets) - 1
        for i in range(num_constrs):
            start = offsets[i]
            end = offsets[i + 1]
            c_coeffs = values[start:end]
            c_indices = indices[start:end]
            c_vars = [vars[j] for j in c_indices]
            expr = LinearExpression(c_vars, c_coeffs, 0.0)
            if c_lb[i] == c_ub[i]:
                self.addConstraint(expr == c_b[i], name=c_names[i])
            elif c_lb[i] == c_b[i]:
                self.addConstraint(expr >= c_b[i], name=c_names[i])
            elif c_ub[i] == c_b[i]:
                self.addConstraint(expr <= c_b[i], name=c_names[i])
            else:
                raise Exception("Couldn't initialize constraints")

        # Quadratic (QCMATRIX) rows are kept out of the linear CSR by the
        # reader, each in its own bundle. Rebuild them as quadratic
        # Constraints so the Python problem is the whole model that was read.
        for qc in dm.get_quadratic_constraints():
            expr = QuadraticExpression(
                qvars1=[vars[i] for i in qc["rows"]],
                qvars2=[vars[j] for j in qc["cols"]],
                qcoefficients=qc["vals"],
                vars=[vars[j] for j in qc["linear_indices"]],
                coefficients=qc["linear_values"],
            )
            rhs = qc["rhs_value"]
            row = (
                expr <= rhs if qc["constraint_row_type"] == LE else expr >= rhs
            )
            self.addConstraint(row, name=qc["constraint_row_name"])

        # setObjective(linear) leaves objective_qmatrix as None. Copy Q from
        # the source DataModel so later _to_data_model / writeMPS / solve keep
        # the quadratic objective.
        Q_values = dm.get_quadratic_objective_values()
        Q_indices = dm.get_quadratic_objective_indices()
        Q_offsets = dm.get_quadratic_objective_offsets()
        if len(Q_values) > 0:
            self.objective_qmatrix = csr_matrix(
                (Q_values, Q_indices, Q_offsets),
                shape=(num_vars, num_vars),
            )
        else:
            self.objective_qmatrix = None

        # Adopt the source CSR and value arrays instead of leaving the caches
        # empty. Without them the first solve/writeMPS falls back to a full
        # rebuild from Python, which costs an O(nnz) pass and drops whatever
        # the reader set but Python does not model.
        self._rebuild_row_caches()
        self._rebuild_variable_caches()
        self.constraint_csr_matrix = {
            "row_pointers": np.array(offsets, dtype=np.int32),
            "column_indices": np.array(indices, dtype=np.int32),
            "values": np.array(values, dtype=np.float64),
        }

    def _rebuild_row_caches(self):
        """Refresh the per-row caches and return the linear constraints.

        Quadratic rows are excluded: they are not part of the linear CSR and
        carry their own RHS, so every cache here is indexed by CSR row.
        """
        linear_constrs = [
            constr for constr in self.constrs if not constr.is_quadratic
        ]
        m = len(linear_constrs)
        self._constraint_index_to_csr_row = {
            constr.index: row for row, constr in enumerate(linear_constrs)
        }
        self.rhs = np.fromiter(
            (constr.RHS for constr in linear_constrs),
            dtype=np.float64,
            count=m,
        )
        self.row_sense = np.asarray(
            [constr.Sense for constr in linear_constrs], dtype="S1"
        )
        self.row_names = [
            constr.ConstraintName or "R" + str(constr.index)
            for constr in linear_constrs
        ]
        return linear_constrs

    def _rebuild_variable_caches(self):
        """Refresh the per-variable caches from the Variable objects."""
        n = len(self.vars)
        self.objective = np.zeros(n)
        self.lower_bound, self.upper_bound = np.zeros(n), np.zeros(n)
        self.var_type = np.empty(n, dtype="S1")
        self.var_names = []
        self.mip_start = np.empty(n, dtype=np.float64)

        for j in range(n):
            self.objective[j] = self.vars[j].getObjectiveCoefficient()
            self.var_type[j] = self.vars[j].getVariableType()
            self.lower_bound[j] = self.vars[j].getLowerBound()
            self.upper_bound[j] = self.vars[j].getUpperBound()
            var_name = self.vars[j].VariableName
            if var_name == "":
                var_name = "C" + str(self.vars[j].index)
            self.var_names.append(var_name)
            self.mip_start[j] = self.vars[j].MIPStart

    def _to_data_model(self):
        dm = data_model.DataModel()

        # A full DataModel rebuild always regenerates CSR from the constraint
        # dictionaries. Warm value-only paths use _refresh_data_model_values().
        linear_constrs = self._rebuild_row_caches()
        m = len(linear_constrs)

        row_sizes = np.fromiter(
            (len(constr.vindex_coeff_dict) for constr in linear_constrs),
            dtype=np.int32,
            count=m,
        )
        row_pointers = np.empty(m + 1, dtype=np.int32)
        row_pointers[0] = 0
        np.cumsum(row_sizes, out=row_pointers[1:])
        nnz = int(row_pointers[-1])

        column_indices = np.fromiter(
            chain.from_iterable(
                constr.vindex_coeff_dict.keys() for constr in linear_constrs
            ),
            dtype=np.int32,
            count=nnz,
        )
        values = np.fromiter(
            chain.from_iterable(
                constr.vindex_coeff_dict.values() for constr in linear_constrs
            ),
            dtype=np.float64,
            count=nnz,
        )
        self.constraint_csr_matrix = {
            "row_pointers": row_pointers,
            "column_indices": column_indices,
            "values": values,
        }

        self._rebuild_variable_caches()

        # Initialize datamodel
        dm.set_csr_constraint_matrix(
            self.constraint_csr_matrix["values"],
            self.constraint_csr_matrix["column_indices"],
            self.constraint_csr_matrix["row_pointers"],
        )
        if self.ObjSense == -1:
            dm.set_maximize(True)
        dm.set_constraint_bounds(self.rhs)
        dm.set_row_types(self.row_sense)
        dm.set_objective_coefficients(self.objective)
        dm.set_objective_offset(self.ObjConstant)
        if self.objective_qmatrix is not None:
            dm.set_quadratic_objective_matrix(
                self.objective_qmatrix.data,
                self.objective_qmatrix.indices,
                self.objective_qmatrix.indptr,
            )
        dm.set_variable_lower_bounds(self.lower_bound)
        dm.set_variable_upper_bounds(self.upper_bound)
        dm.set_variable_types(self.var_type)
        dm.set_variable_names(self.var_names)
        dm.set_row_names(self.row_names)
        dm.set_problem_name(self.Name)

        for constr in self.constrs:
            if not constr.is_quadratic:
                continue
            row_name = constr.ConstraintName
            if row_name == "":
                row_name = "Q" + str(constr.index)
            dm.add_quadratic_constraint(
                constraint_row_name=row_name,
                linear_values=constr.linear_values,
                linear_indices=constr.linear_indices,
                rhs_value=constr.rhs_value,
                vals=constr.vals,
                rows=constr.rows,
                cols=constr.cols,
                sense=constr.Sense,
            )

        if self.mip_start.size > 0 and not np.all(np.isnan(self.mip_start)):
            dm.set_initial_primal_solution(self.mip_start)

        self.model = dm
        self._clear_stale()

    def _invalidate_problem_cache(self):
        """Drop DataModel/CSR caches and mark all categories stale.

        Used when variable/constraint topology changes. Does not clear
        objective_qmatrix (Q lifetime is independent of A structure).
        """
        self.model = None
        self.constraint_csr_matrix = None
        self._constraint_index_to_csr_row = None
        self._mark_stale(
            "structure", "variable", "objective", "rhs", "A_values"
        )

    def _refresh_data_model_values(self):
        """Patch existing DataModel when sparsity structure is unchanged."""
        n = len(self.vars)
        if (
            self.model is None
            or self.constraint_csr_matrix is None
            or self._stale["structure"]
        ):
            self._to_data_model()
            return

        # Nothing changed since last sync.
        if not any(self._stale.values()):
            return

        # Release before update_linear_objective/update_rhs crush into it.
        if (
            self._stale["variable"]
            or self._stale["objective"]
            or self._stale["A_values"]
        ):
            self.model.clear_barrier_cache()

        if self._stale["objective"] or self._stale["linear_objective"]:
            for j in range(n):
                self.objective[j] = self.vars[j].getObjectiveCoefficient()
            self.model.update_linear_objective(self.objective)
            self._stale["linear_objective"] = False

        if self._stale["objective"]:
            self.model.set_objective_offset(self.ObjConstant)
            self.model.set_maximize(self.ObjSense == -1)
            # Q is independent of A topology; replace or clear in place.
            # Empty arrays clear Python Q_*; set_data_model_view rebuilds the
            # C++ view each Solve, so a prior Q does not stick (QP -> LP).
            if self.objective_qmatrix is not None:
                self.model.set_quadratic_objective_matrix(
                    self.objective_qmatrix.data,
                    self.objective_qmatrix.indices,
                    self.objective_qmatrix.indptr,
                )
            else:
                self.model.set_quadratic_objective_matrix(
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int32),
                )
            self._stale["objective"] = False

        if self._stale["variable"]:
            # Rebuild non-objective variable arrays from Variable objects.
            self.var_names = []
            for j in range(n):
                var = self.vars[j]
                self.var_type[j] = var.getVariableType()
                self.lower_bound[j] = var.getLowerBound()
                self.upper_bound[j] = var.getUpperBound()
                var_name = var.VariableName
                if var_name == "":
                    var_name = "C" + str(var.index)
                self.var_names.append(var_name)
                self.mip_start[j] = var.MIPStart
            self.model.set_variable_lower_bounds(self.lower_bound)
            self.model.set_variable_upper_bounds(self.upper_bound)
            self.model.set_variable_types(self.var_type)
            self.model.set_variable_names(self.var_names)
            if self.mip_start.size > 0 and not np.all(
                np.isnan(self.mip_start)
            ):
                self.model.set_initial_primal_solution(self.mip_start)
            else:
                # Empty so the next Solve skips add_initial_mip_solution /
                # set_initial_pdlp_primal_solution (clears a prior warm start).
                self.model.set_initial_primal_solution(np.array([]))
            self._stale["variable"] = False

        if self._stale["rhs"]:
            # self.rhs is a float64 ndarray after _to_data_model().
            linear_row = 0
            for constr in self.constrs:
                if constr.is_quadratic:
                    continue
                self.rhs[linear_row] = constr.RHS
                linear_row += 1
            self.model.update_rhs(self.rhs)
            self._stale["rhs"] = False

        if self._stale["A_values"]:
            # Existing nonzero values changed but CSR topology is stable.
            # Reuse indices/offsets and synchronize the updated values once.
            self.model.set_csr_constraint_matrix(
                self.constraint_csr_matrix["values"],
                self.constraint_csr_matrix["column_indices"],
                self.constraint_csr_matrix["row_pointers"],
            )
            self._stale["A_values"] = False

    def update(self):
        """
        Update the problem. This is mandatory if attributes of
        existing Variables, Constraints or Objective has been
        modified.
        """
        self._reset_solved_values()
        # Direct attribute edits (e.g. x.Obj / c.RHS) are opaque; mark all
        # value categories stale. Drop CSR because direct coefficient edits
        # cannot be mapped back to cached A_values reliably.
        self.constraint_csr_matrix = None
        self._mark_stale("variable", "objective", "rhs", "A_values")

    def _reset_solved_values(
        self, *, invalidate_structure=False, invalidate_solution=True
    ):
        # Resets post-solve values and/or drops structure caches.
        if invalidate_solution:
            for var in self.vars:
                var.Value = float("nan")
                var.ReducedCost = float("nan")

            for constr in self.constrs:
                constr.Slack = float("nan")
                constr.DualValue = float("nan")

        self.warmstart_data = None
        self.solved = False

        if invalidate_structure:
            # Constraint topology only; the quadratic objective is unrelated
            # and must survive.
            self._invalidate_problem_cache()

    def addVariable(
        self, lb=0.0, ub=float("inf"), obj=0.0, vtype=CONTINUOUS, name=""
    ):
        """
        Adds a variable to the problem defined by lower bound,
        upper bound, type and name.

        Parameters
        ----------
        lb : float
            Lower bound of the variable. Defaults to  0.
        ub : float
            Upper bound of the variable. Defaults to infinity.
        vtype : enum :py:class:`VType`
            vtype.CONTINUOUS, vtype.INTEGER, or vtype.SEMI_CONTINUOUS.
            Defaults to CONTINUOUS.
        name : string
            Name of the variable. Optional.

        Returns
        -------
        variable : :py:class:`Variable`
            Variable object added to the problem.

        Examples
        --------
        >>> problem = problem.Problem("MIP_model")
        >>> x = problem.addVariable(lb=-2.0, ub=8.0, vtype=INTEGER,
                name="Var1")
        """
        if self.solved:
            self._reset_solved_values()
        self._invalidate_problem_cache()
        n = len(self.vars)
        var = Variable(lb, ub, obj, vtype, name)
        var.index = n
        var._problem = self
        self.vars.append(var)
        if self.objective_qmatrix is not None:
            # Q is sized by variable count; the new column/row is all zeros.
            self.objective_qmatrix.resize((n + 1, n + 1))
        return var

    def addConstraint(self, constr, name=""):
        """
        Adds a constraint to the problem defined by constraint object
        and name. A constraint is generated using LinearExpression or
        QuadraticExpression comparisons (``<=``, ``>=``, or ``==``).

        Parameters
        ----------
        constr : :py:class:`Constraint`
            Constructed using expression comparisons (see Examples).
        name : string
            Name of the constraint. Optional.

        Examples
        --------
        >>> problem = problem.Problem("MIP_model")
        >>> x = problem.addVariable(lb=-2.0, ub=8.0, vtype=INTEGER)
        >>> y = problem.addVariable(name="Var2")
        >>> problem.addConstraint(2*x - 3*y <= 10, name="Constr1")
        >>> expr = 3*x + y
        >>> problem.addConstraint(expr + x == 20, name="Constr2")
        >>> problem.addConstraint(-x*x + y*y <= 0, name="soc")
        """
        if self.solved:
            self._reset_solved_values()
        self._invalidate_problem_cache()
        n = len(self.constrs)
        match constr:
            case Constraint():
                constr.index = n
                constr.ConstraintName = name
                constr._problem = self
                self.constrs.append(constr)
            case _:
                raise ValueError("addConstraint requires a Constraint object")
        return constr

    def updateConstraint(self, constr, coeffs=None, rhs=None):
        """
        Updates a previously added constraint. Values that can be updated are
        constraint coefficients and RHS.

        Parameters
        ----------
        constr : :py:class:`Constraint`
            Constraint to be updated.
        coeffs : List[Tuple[:py:class:`Variable`, coefficient]]
            List of Tuples containing variable and corresponding coefficient.
            Optional.
        rhs : int|float
            New RHS value for the constraint.

        Examples
        --------
        >>> problem = problem.Problem("MIP_model")
        >>> x = problem.addVariable(lb=0.0, vtype=INTEGER)
        >>> y = problem.addVariable(lb=0.0, vtype=INTEGER)
        >>> c1 = problem.addConstraint(2 * x + y <= 7, name="c1")
        >>> c2 = problem.addConstraint(x + y <= 5, name="c2")
        >>> problem.updateConstraint(c1, coeffs=[(x, 1)], rhs=10)
        """
        if coeffs is None:
            coeffs = []
        if not isinstance(constr, Constraint):
            raise ValueError("Object to update must be a Constraint")
        if (
            constr.index < 0
            or constr.index >= len(self.constrs)
            or self.constrs[constr.index] is not constr
        ):
            raise ValueError("Constraint does not belong to this Problem")
        if constr.is_quadratic:
            raise ValueError(
                "updateConstraint applies to linear constraints only"
            )
        if isinstance(coeffs, dict):
            coeffs = list(coeffs.items())
        else:
            coeffs = list(coeffs)

        has_new_nonzero = False
        if coeffs:
            for var, coeff in coeffs:
                if var.index not in constr.vindex_coeff_dict:
                    has_new_nonzero = True
                constr.vindex_coeff_dict[var.index] = coeff

            if not has_new_nonzero:
                if (
                    self.constraint_csr_matrix is not None
                    and not self._stale["structure"]
                ):
                    row = self._constraint_index_to_csr_row[constr.index]
                    row_pointers = self.constraint_csr_matrix["row_pointers"]
                    column_indices = self.constraint_csr_matrix[
                        "column_indices"
                    ]
                    values = self.constraint_csr_matrix["values"]
                    start = int(row_pointers[row])
                    end = int(row_pointers[row + 1])

                    for var, coeff in coeffs:
                        position = start + int(
                            np.flatnonzero(
                                column_indices[start:end] == var.index
                            )[0]
                        )
                        values[position] = coeff

                    # Defer DataModel sync until solve() so multiple edits batch.
                    self._mark_stale("A_values")

        if rhs is not None:
            constr.RHS = rhs
            self._mark_stale("rhs")

        if has_new_nonzero:
            # Topology changed: always drop structure caches. Skip the O(n)
            # solution wipe when already dirty from a prior mutation.
            self._reset_solved_values(
                invalidate_structure=True,
                invalidate_solution=self.solved,
            )
        elif self.solved:
            self._reset_solved_values()

    def setObjective(self, expr, sense=MINIMIZE):
        """
        Set the Objective of the problem with an expression that needs to
        be MINIMIZED or MAXIMIZED.

        Parameters
        ----------
        expr : :py:class:`LinearExpression` or :py:class:`Variable` or Constant
            Objective expression that needs maximization or minimization.
        sense : enum :py:class:`sense`
            Sets whether the problem is a maximization or a minimization
            problem. Values passed can either be MINIMIZE or MAXIMIZE.
            Defaults to MINIMIZE.

        Examples
        --------
        >>> problem = problem.Problem("MIP_model")
        >>> x = problem.addVariable(lb=-2.0, ub=8.0, vtype=INTEGER)
        >>> y = problem.addVariable(name="Var2")
        >>> problem.addConstraint(2*x - 3*y <= 10, name="Constr1")
        >>> expr = 3*x + y
        >>> problem.addConstraint(expr + x == 20, name="Constr2")
        >>> problem.setObjective(x + y, sense=MAXIMIZE)
        """
        if self.solved:
            self._reset_solved_values()  # Reset all solved values
        self.ObjSense = sense
        self._mark_stale("objective")
        is_quadratic = False
        match expr:
            case int() | float():
                for var in self.vars:
                    var.setObjectiveCoefficient(0.0)
                self.ObjConstant = float(expr)
            case Variable():
                for var in self.vars:
                    var.setObjectiveCoefficient(0.0)
                    if var.getIndex() == expr.getIndex():
                        var.setObjectiveCoefficient(1.0)
            case LinearExpression():
                for var in self.vars:
                    var.setObjectiveCoefficient(0.0)
                for var, coeff in expr.zipVarCoefficients():
                    c_val = self.vars[var.getIndex()].getObjectiveCoefficient()
                    sum_coeff = coeff + c_val
                    self.vars[var.getIndex()].setObjectiveCoefficient(
                        sum_coeff
                    )
                self.ObjConstant = expr.getConstant()
            case QuadraticExpression():
                is_quadratic = True
                for var in self.vars:
                    var.setObjectiveCoefficient(0.0)
                for var, coeff in zip(expr.vars, expr.coefficients):
                    c_val = self.vars[var.getIndex()].getObjectiveCoefficient()
                    sum_coeff = coeff + c_val
                    self.vars[var.getIndex()].setObjectiveCoefficient(
                        sum_coeff
                    )
                self.ObjConstant = expr.constant
                qrows = [var.getIndex() for var in expr.qvars1]
                qcols = [var.getIndex() for var in expr.qvars2]
                self.objective_qmatrix = coo_matrix(
                    (
                        np.array(expr.qcoefficients),
                        (np.array(qrows), np.array(qcols)),
                    ),
                    shape=(self.NumVariables, self.NumVariables),
                )
                if expr.qmatrix is not None:
                    self.objective_qmatrix += expr.qmatrix
                self.objective_qmatrix = self.objective_qmatrix.tocsr()
            case _:
                raise ValueError(
                    "Objective must be a Variable, Expression or a constant"
                )
        if not is_quadratic:
            # QP -> LP: drop Python Q; warm refresh pushes empty Q and
            # set_data_model_view rebuilds the C++ view so old Q is gone.
            self.objective_qmatrix = None

    def updateObjective(self, coeffs=None, constant=None, sense=None):
        """
        Updates the objective of the problem. Values that can be updated are
        objective coefficients, constant and sense.

        Parameters
        ----------
        coeffs : List[Tuple[:py:class:`Variable`, coefficient]]
            List of Tuples containing variable and corresponding coefficient.
            Optional.
        constant : int|float
            New Objective constant for the problem. Optional.
        sense : enum :py:class:`sense`
            Sets the objective sense to either maximize or minimize. Optional.

        Examples
        --------
        >>> problem = problem.Problem("MIP_model")
        >>> x = problem.addVariable(lb=0.0, vtype=INTEGER)
        >>> y = problem.addVariable(lb=0.0, vtype=INTEGER)
        >>> problem.setObjective(4*x + y + 4, MAXIMIZE)
        >>> problem.updateObjective(coeffs=[(x1, 1.0), (x2, 3.0)], constant=5,
                sense=MINIMIZE)
        """
        if self.solved:
            self._reset_solved_values()
        if coeffs is None:
            coeffs = []
        if isinstance(coeffs, dict):
            coeffs = coeffs.items()
        # Each coefficient marks only linear_objective, through Variable.Obj.
        for var, coeff in coeffs:
            var.setObjectiveCoefficient(coeff)
        if constant is not None:
            self.ObjConstant = constant
        if sense is not None:
            self.ObjSense = sense
        if constant is not None or sense is not None:
            self._mark_stale("objective")

    def getIncumbentValues(self, solution, vars):
        """
        This is a utility function that can be used for extracting incumbent values
        of the given variables during a Solve using the incumbent callback.
        Please check docs for more details and examples of incumbent callbacks.

        Parameters
        ----------
        solution : List[float]
            Array-like structure containing incumbent values.
        vars : List[:py:class:`Variable`]
            List of variables to extract corresponding incumbent values.
        """
        values = []
        for var in vars:
            values.append(solution[var.index])
        return values

    def get_incumbent_values(self, solution, vars):
        warnings.warn(
            "This function is deprecated and will be removed."
            "Please use getIncumbentValues instead.",
            DeprecationWarning,
        )
        return self.getIncumbentValues(solution, vars)

    def getWarmstartData(self):
        """
        Note: Applicable to only LP.
        Allows to retrieve the warm start data from the PDLP solver
        once the problem is solved.
        This data can be used to warmstart the next PDLP solve by setting it
        in :py:meth:`cuopt.linear_programming.solver_settings.SolverSettings.set_pdlp_warm_start_data`  # noqa

        Examples
        --------
        >>> problem = problem.Problem.readMPS("LP.mps")
        >>> problem.solve()
        >>> warmstart_data = problem.getWarmstartData()
        >>> settings.set_pdlp_warm_start_data(warmstart_data)
        >>> updated_problem = problem.Problem.readMPS("updated_LP.mps")
        >>> updated_problem.solve(settings)
        """
        return self.warmstart_data

    def get_pdlp_warm_start_data(self):
        warnings.warn(
            "This function is deprecated and will be removed."
            "Please use getWarmstartData instead.",
            DeprecationWarning,
        )
        return self.getWarmstartData()

    def getObjective(self):
        """
        Get the Objective expression of the problem.
        """
        return self.Obj

    def getVariables(self):
        """
        Get a list of all the variables in the problem.
        """
        return self.vars

    def getVariable(self, identifier):
        """
        Get a Variable by its index or name.
        """
        for v in self.vars:
            if v.index == identifier or v.VariableName == identifier:
                return v

    def getConstraints(self):
        """
        Get a list of all the Constraints in a problem.
        """
        return self.constrs

    def getConstraint(self, identifier):
        """
        Get a Constraint by its index or name.
        """
        for c in self.constrs:
            if c.index == identifier or c.ConstraintName == identifier:
                return c

    @classmethod
    def read(cls, file_path, fixed_mps_format=False):
        """
        Initialize a problem from an MPS, QPS, or LP file.

        Dispatches on the file extension via the C++ ``read`` entry
        point (case-insensitive): ``.mps`` / ``.qps`` (and ``.gz`` / ``.bz2``
        variants) use the MPS/QPS reader; ``.lp`` (and compressed variants)
        use the LP reader.

        Parameters
        ----------
        file_path : str
            Path to an MPS, QPS, or LP file.
        fixed_mps_format : bool
            If the MPS/QPS reader should parse as fixed MPS format. Ignored
            for LP inputs. False by default.

        Returns
        -------
        Problem
            A problem populated from the file.

        Examples
        --------
        >>> problem = problem.Problem.read("model.mps")
        >>> lp_problem = problem.Problem.read("model.lp")
        """
        if not isinstance(file_path, str) or not file_path:
            raise ValueError("file_path must be a non-empty string")
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"No such file: {file_path}")

        problem = cls()
        data_model = Read(file_path, fixed_mps_format)
        problem._from_data_model(data_model)
        problem.model = data_model
        # Python objects match the attached file DataModel; avoid a no-op
        # structure rebuild that would rewrite the model from Python.
        problem._clear_stale()
        return problem

    @classmethod
    def readMPS(cls, mps_file):
        """
        Initialize a problem from an `MPS <https://en.wikipedia.org/wiki/MPS_(format)>`__ file.  # noqa

        Always invokes the MPS/QPS reader directly (via the
        ``call_parse_mps`` Cython bridge), bypassing extension-based
        dispatch. Compressed ``.mps.gz`` / ``.mps.bz2`` / ``.qps.gz`` /
        ``.qps.bz2`` inputs are still supported via the reader's path-
        based decompression.

        .. deprecated::
            Use :meth:`read` instead.

        Examples
        --------
        >>> problem = problem.Problem.readMPS("model.mps")
        """
        warnings.warn(
            "Problem.readMPS is deprecated and will be removed in a future "
            "release. Use Problem.read instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not isinstance(mps_file, str) or not mps_file:
            raise ValueError("mps_file must be a non-empty string")
        if not os.path.isfile(mps_file):
            raise FileNotFoundError(f"No such file: {mps_file}")

        problem = cls()
        data_model = ParseMps(mps_file)
        problem._from_data_model(data_model)
        problem.model = data_model
        # Python objects match the attached file DataModel; avoid a no-op
        # structure rebuild that would rewrite the model from Python.
        problem._clear_stale()
        return problem

    def writeMPS(self, mps_file: str) -> None:
        """
        Write the problem into an `MPS <https://en.wikipedia.org/wiki/MPS_(format)>`__ file.  # noqa

        .. deprecated::
            Use :meth:`write` instead.

        Parameters
        ----------
        mps_file : str
            Path to the MPS output file.

        Returns
        -------
        None

        Raises
        ------
        Exception
            Propagates validation or I/O failures from the underlying writer.

        Examples
        --------
        >>> problem.writeMPS("model.mps")
        """
        warnings.warn(
            "Problem.writeMPS is deprecated and will be removed in a future "
            "release. Use Problem.write instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self.model is None or self._stale["structure"]:
            self._to_data_model()
        elif any(self._stale.values()):
            self._refresh_data_model_values()
        self.model._write_mps(mps_file)

    def write(self, file_path: str) -> None:
        """
        Write the problem to an MPS, QPS, or LP file.

        Dispatches on the file extension in Python (case-insensitive):
        ``.mps`` / ``.qps`` use the MPS writer and ``.lp`` uses the LP writer.
        Compressed output is not supported.

        Parameters
        ----------
        file_path : str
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

        Examples
        --------
        >>> problem.write("model.mps")
        >>> problem.write("model.lp")
        """
        if self.model is None or self._stale["structure"]:
            self._to_data_model()
        elif any(self._stale.values()):
            self._refresh_data_model_values()
        self.model.write(file_path)

    @property
    def NumVariables(self):
        # Returns number of variables in the problem
        return len(self.vars)

    @property
    def NumConstraints(self):
        # Returns number of contraints in the problem.
        return len(self.constrs)

    def getQuadraticConstraints(self):
        """
        Returns all quadratic (QCMATRIX) constraints in the problem.
        """
        return [c for c in self.constrs if c.is_quadratic]

    @property
    def NumNZs(self):
        # Returns number of non-zeros in the problem.
        nnz = 0
        for constr in self.constrs:
            nnz += len(constr)
        return nnz

    @property
    def IsMIP(self):
        """
        Returns True if any variable is integer or semi-continuous.
        """
        for var in self.vars:
            if var.VariableType in (INTEGER, SEMI_CONTINUOUS):
                return True
        return False

    @property
    def Obj(self):
        # Returns objective expression of the problem.
        coeffs = []
        for var in self.vars:
            coeffs.append(var.getObjectiveCoefficient())
        if self.objective_qmatrix is None:
            return LinearExpression(self.vars, coeffs, self.ObjConstant)
        else:
            return QuadraticExpression(
                qmatrix=self.objective_qmatrix,
                qvars=self.vars,
                vars=self.vars,
                coefficients=coeffs,
                constant=self.ObjConstant,
            )

    @property
    def ObjValue(self):
        """
        Objective value of the current solution.

        Raises
        ------
        RuntimeError
            If there is no solution (see :meth:`Variable.getValue`).
        """
        if not self.solved or self.Status.name not in _SOLUTION_STATUSES:
            _raise_no_solution(self)
        return self.Obj.getValue()

    def getCSR(self):
        """
        Computes and returns the CSR representation of the
        constraint matrix.
        """
        if self._stale["structure"] or self.constraint_csr_matrix is None:
            # Rebuild typed CSR (and DataModel) so topology matches constraints.
            self._to_data_model()
        # Preserve the public list-valued API while keeping typed arrays
        # internally for DataModel and SciPy consumers.
        return self.dict_to_object(
            {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in self.constraint_csr_matrix.items()
            }
        )

    def getQCSR(self):
        """
        Computes and returns the CSR matrix representation of the
        quadratic objective.
        """
        if self.objective_qmatrix is None:
            return None
        qcsr_matrix = {
            "row_pointers": self.objective_qmatrix.indptr,
            "column_indices": self.objective_qmatrix.indices,
            "values": self.objective_qmatrix.data,
        }
        return self.dict_to_object(qcsr_matrix)

    def getQcsr(self):
        warnings.warn(
            "This function is deprecated and will be removed."
            "Please use getQCSR instead.",
            DeprecationWarning,
        )
        return self.getQCSR()

    def relax(self):
        """
        Relax a MIP problem into an LP problem and return the relaxed model.
        The relaxed model has all variable types set to CONTINUOUS.

        Examples
        --------
        >>> mip_problem = problem.Problem.readMPS("MIP.mps")
        >>> lp_problem = problem.relax()
        """
        # DataModel wraps a Cython C++ view that cannot be deep-copied.
        # Detach it for the copy; the original keeps its caches, and the
        # clone rebuilds on its first solve (needed anyway after type changes).
        model, self.model = self.model, None
        try:
            relaxed_problem = copy.deepcopy(self)
        finally:
            self.model = model

        # Leave the original problem's solution intact; only wipe the clone.
        relaxed_problem._reset_solved_values()
        for v in relaxed_problem.getVariables():
            v.VariableType = CONTINUOUS
        return relaxed_problem

    def populate_solution(self, solution):
        self.Status = solution.get_termination_status()
        self.SolveTime = solution.get_solve_time()
        self.warmstart_data = (
            solution.get_pdlp_warm_start_data()
            if solution.problem_category == 0
            else None
        )

        IsMIP = False
        if solution.problem_category == 0:
            self.SolutionStats = self.dict_to_object(solution.get_lp_stats())
        else:
            IsMIP = True
            self.SolutionStats = self.dict_to_object(solution.get_milp_stats())
        primal_sol = solution.get_primal_solution()
        reduced_cost = solution.get_reduced_cost() if not IsMIP else None
        if len(primal_sol) > 0:
            for var in self.vars:
                var.Value = primal_sol[var.index]
                if (
                    not IsMIP
                    and reduced_cost is not None
                    and len(reduced_cost) > 0
                ):
                    var.ReducedCost = reduced_cost[var.index]
        dual_sol = None
        if not IsMIP:
            dual_sol = solution.get_dual_solution()

        # Slack is computed when Solution is built (same path as primal/dual).
        slacks = solution.get_slack()

        linear_row = 0
        for constr in self.constrs:
            if constr.is_quadratic:
                continue
            if dual_sol is not None and len(dual_sol) > linear_row:
                constr.DualValue = dual_sol[linear_row]
            if slacks is not None:
                constr.Slack = slacks[linear_row]
            linear_row += 1
        self.solved = True

    def solve(self, settings=solver_settings.SolverSettings()):
        """
        Optimizes the LP or MIP problem with the added variables,
        constraints and objective.

        Examples
        --------
        >>> problem = problem.Problem("MIP_model")
        >>> x = problem.addVariable(lb=-2.0, ub=8.0, vtype=INTEGER)
        >>> y = problem.addVariable(name="Var2")
        >>> problem.addConstraint(2*x - 3*y <= 10, name="Constr1")
        >>> expr = 3*x + y
        >>> problem.addConstraint(expr + x == 20, name="Constr2")
        >>> problem.setObjective(x + y, sense=MAXIMIZE)
        >>> problem.solve()
        """
        # Before anything that can raise, so a failed attempt leaves no
        # result from the previous solve.
        self._reset_solved_values()
        self.Status = -1
        if (
            self.model is None
            or self.constraint_csr_matrix is None
            or self._stale["structure"]
        ):
            self._to_data_model()
        else:
            self._refresh_data_model_values()
        # Call Solver
        solution = solver.Solve(self.model, settings)
        if solution.get_error_status() != ErrorStatus.Success:
            warnings.warn(
                f"Solve failed: {solution.get_error_message()}",
                RuntimeWarning,
                stacklevel=2,
            )
        # Post Solve
        self.populate_solution(solution)
        return solution
