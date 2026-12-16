# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cuopt.linear_programming.solver_settings.solver_settings import (
    SolverMethod,
)
from cuopt.linear_programming.solver.solver_wrapper import (
    ErrorStatus,
    LPTerminationStatus,
    MILPTerminationStatus,
    ProblemCategory,
)


class PDLPWarmStartData:
    def __init__(
        self,
        current_primal_solution,
        current_dual_solution,
        initial_primal_average,
        initial_dual_average,
        current_ATY,
        sum_primal_solutions,
        sum_dual_solutions,
        last_restart_duality_gap_primal_solution,
        last_restart_duality_gap_dual_solution,
        initial_primal_weight,
        initial_step_size,
        total_pdlp_iterations,
        total_pdhg_iterations,
        last_candidate_kkt_score,
        last_restart_kkt_score,
        sum_solution_weight,
        iterations_since_last_restart,
    ):
        self.current_primal_solution = current_primal_solution
        self.current_dual_solution = current_dual_solution
        self.initial_primal_average = initial_primal_average
        self.initial_dual_average = initial_dual_average
        self.current_ATY = current_ATY
        self.sum_primal_solutions = sum_primal_solutions
        self.sum_dual_solutions = sum_dual_solutions
        self.last_restart_duality_gap_primal_solution = (
            last_restart_duality_gap_primal_solution
        )
        self.last_restart_duality_gap_dual_solution = (
            last_restart_duality_gap_dual_solution
        )
        self.initial_primal_weight = initial_primal_weight
        self.initial_step_size = initial_step_size
        self.total_pdlp_iterations = total_pdlp_iterations
        self.total_pdhg_iterations = total_pdhg_iterations
        self.last_candidate_kkt_score = last_candidate_kkt_score
        self.last_restart_kkt_score = last_restart_kkt_score
        self.sum_solution_weight = sum_solution_weight
        self.iterations_since_last_restart = iterations_since_last_restart


class Solution:
    """
    A container of LP solver output

    Solution values (primal and dual solutions, reduced costs, slacks,
    objectives and ``vars``) are NaN unless the termination status is
    Optimal, PrimalFeasible (LP) or FeasibleFound (MIP).

    Parameters
    ----------
    problem_category : int
        Whether it is a LP-0, MIP-1 or IP-2 solution
    vars : Dict[str, float64] or callable
        Dictionary mapping each variable (name) to its value, or a
        zero-argument function returning it, called on first access.
    primal_solution : numpy.array
        Primal solution of the LP problem
    dual_solution : numpy.array
        Note: Applicable to only LP
        Dual solution of the LP problem
    reduced_cost : numpy.array
        Note: Applicable to only LP
        The reduced cost.
        It contains the dual multipliers for the linear constraints.
    slack : numpy.array
        Slack/surplus per linear constraint in CSR row order:
        ``rhs - lhs`` for ``<=``, ``lhs - rhs`` for ``>=``. Equality rows
        store the residual ``rhs - lhs``. None when it was not computed.
    termination_status: Integer
        Termination status value.
    primal_residual: Float64
        L2 norm of the primal residual: measurement of the primal infeasibility
    dual_residual: Float64
        Note: Applicable to only LP
        L2 norm of the dual residual: measurement of the dual infeasibility
    primal_objective: Float64
        Value of the primal objective
    dual_objective: Float64
        Note: Applicable to only LP
        Value of the dual objective
    gap: Float64
        Difference between the primal and dual objective
    nb_iterations: Int
        Number of iterations the LP solver did before converging
    mip_gap: float64
        Note: Applicable to only MILP
        The relative difference between the best integer objective value
        found so far and the objective bound. A value of 0.01 means the
        solution is guaranteed to be within 1% of optimal.
    solution_bound: float64
        Note: Applicable to only MILP
        The best known bound on the optimal objective value.
        For minimization problems, this is a lower bound on the optimal value.
        For maximization problems, this is an upper bound.
    max_constraint_violation: float64
        Note: Applicable to only MILP
        The maximum amount by which any constraint is violated in
        the current solution. Should be close to zero for a feasible solution.
    max_int_violation: float64
        Note: Applicable to only MILP
        The maximum amount by which any integer variable deviates from being
        an integer. A value of 0 means all integer variables have
        integral values.
    max_variable_bound_violation: float64
        Note: Applicable to only MILP
        The maximum amount by which any variable violates its upper or
        lower bounds in the current solution. Should be zero for a
        feasible solution.
    presolve_time: float64
        Note: Applicable to only MILP
        Time used for pre-solve
    solve_time: Float64
        Solve time in seconds
    solved_by: enum
        Note: Applicable to only LP
        The method that solved the LP. This is populated by the solver using the
        values from SolverMethod.
    """

    def __init__(
        self,
        problem_category,
        vars,
        solve_time=0.0,
        primal_solution=None,
        dual_solution=None,
        reduced_cost=None,
        current_primal_solution=None,
        current_dual_solution=None,
        initial_primal_average=None,
        initial_dual_average=None,
        current_ATY=None,
        sum_primal_solutions=None,
        sum_dual_solutions=None,
        last_restart_duality_gap_primal_solution=None,
        last_restart_duality_gap_dual_solution=None,
        initial_primal_weight=0.0,
        initial_step_size=0.0,
        total_pdlp_iterations=0,
        total_pdhg_iterations=0,
        last_candidate_kkt_score=0.0,
        last_restart_kkt_score=0.0,
        sum_solution_weight=0.0,
        iterations_since_last_restart=0,
        termination_status=0,
        error_status=0,
        error_message="",
        primal_residual=0.0,
        dual_residual=0.0,
        primal_objective=0.0,
        dual_objective=0.0,
        gap=0.0,
        nb_iterations=0,
        solved_by=SolverMethod.Unset,
        mip_gap=0.0,
        solution_bound=0.0,
        presolve_time=0.0,
        max_constraint_violation=0.0,
        max_int_violation=0.0,
        max_variable_bound_violation=0.0,
        num_nodes=0,
        num_simplex_iterations=0,
        slack=None,
    ):
        self.problem_category = problem_category
        self.primal_solution = primal_solution
        self.dual_solution = dual_solution
        self.slack = slack
        if problem_category == ProblemCategory.LP:
            self.pdlp_warm_start_data = PDLPWarmStartData(
                current_primal_solution,
                current_dual_solution,
                initial_primal_average,
                initial_dual_average,
                current_ATY,
                sum_primal_solutions,
                sum_dual_solutions,
                last_restart_duality_gap_primal_solution,
                last_restart_duality_gap_dual_solution,
                initial_primal_weight,
                initial_step_size,
                total_pdlp_iterations,
                total_pdhg_iterations,
                last_candidate_kkt_score,
                last_restart_kkt_score,
                sum_solution_weight,
                iterations_since_last_restart,
            )
        else:
            self.pdlp_warm_start_data = None
        self._set_termination_status(termination_status)
        self.error_status = error_status
        self.error_message = error_message

        self.primal_objective = primal_objective
        self.dual_objective = dual_objective
        self.solve_time = solve_time
        self.solved_by = SolverMethod(solved_by)
        self.vars = vars
        self.lp_stats = {
            "primal_residual": primal_residual,
            "dual_residual": dual_residual,
            "gap": gap,
            "nb_iterations": nb_iterations,
        }
        self.reduced_cost = reduced_cost
        self.milp_stats = {
            "mip_gap": mip_gap,
            "solution_bound": solution_bound,
            "presolve_time": presolve_time,
            "max_constraint_violation": max_constraint_violation,
            "max_int_violation": max_int_violation,
            "max_variable_bound_violation": max_variable_bound_violation,
            "num_nodes": num_nodes,
            "num_simplex_iterations": num_simplex_iterations,
        }

    def __repr__(self) -> str:
        if self.error_status != ErrorStatus.Success:
            text = (
                f"Solution(status={self.termination_status.name}, "
                f"error={ErrorStatus(self.error_status).name})"
            )
            if self.error_message:
                text += f"\n{self.error_message}"
            return text
        return (
            f"Solution(status={self.termination_status.name}, "
            f"objective={self.primal_objective})"
        )

    __str__ = __repr__

    def _set_termination_status(self, ts):
        if self.problem_category == ProblemCategory.LP:
            self.termination_status = LPTerminationStatus(ts)
        elif self.problem_category in (
            ProblemCategory.MIP,
            ProblemCategory.IP,
        ):
            self.termination_status = MILPTerminationStatus(ts)
        else:
            raise ValueError(
                f"Unknown problem_category: {self.problem_category!r}. "
                "Expected one of ProblemCategory.LP, ProblemCategory.MIP, "
                "ProblemCategory.IP."
            )

    def raise_if_milp_solution(self, function_name):
        if self.problem_category in (ProblemCategory.MIP, ProblemCategory.IP):
            raise AttributeError(
                f"Attribute {function_name} is not supported for milp solution"
            )

    def raise_if_lp_solution(self, function_name):
        if self.problem_category == ProblemCategory.LP:
            raise AttributeError(
                f"Attribute {function_name} is not supported for lp solution"
            )

    def get_primal_solution(self):
        """
        Returns the primal solution as numpy.array with float64 type.
        """
        return self.primal_solution

    def get_dual_solution(self):
        """
        Note: Applicable to only LP
        Returns the dual solution as numpy.array with float64 type.
        """
        self.raise_if_milp_solution("get_dual_solution")
        return self.dual_solution

    def get_slack(self):
        """
        Returns the constraint slack/surplus as numpy.array with float64 type.

        For each linear constraint with ``lhs = A_i @ primal``:

        * ``<=``: ``rhs - lhs`` (slack; non-negative if feasible)
        * ``>=``: ``lhs - rhs`` (surplus; non-negative if feasible)
        * ``==``: ``rhs - lhs`` (residual; near zero if feasible)
        * ranged (two different finite bounds): distance to the nearer bound
          (non-negative if feasible)

        Quadratic constraints are not included. Returns None when the values
        could not be computed, for example when the solver returned no primal
        solution.
        """
        return self.slack

    def get_primal_objective(self):
        """
        Returns the primal objective as a float64.
        """
        return self.primal_objective

    def get_dual_objective(self):
        """
        Note: Applicable to only LP
        Returns the dual objective as a float64.
        """
        self.raise_if_milp_solution("get_dual_objective")
        return self.dual_objective

    def get_termination_status(self):
        """
        Returns the termination status as per TerminationReason.
        """
        return self.termination_status

    def get_termination_reason(self):
        """
        Returns the termination reason as per TerminationReason.
        """
        return self.termination_status.name

    def get_error_status(self):
        """
        Returns the error status as per ErrorStatus.
        """
        return self.error_status

    def get_error_message(self):
        """
        Returns the error message as per ErrorMessage.
        """
        return self.error_message

    def get_solve_time(self):
        """
        Returns the engine solve time in seconds as a float64.
        """
        return self.solve_time

    def get_solved_by(self):
        """
        Returns the method that solved the LP. See SolverMethod for all possible values.
        """
        return self.solved_by

    @property
    def vars(self):
        if callable(self._vars):
            self._vars = self._vars()
        return self._vars

    @vars.setter
    def vars(self, value):
        self._vars = value

    def get_vars(self):
        """
        Returns the dictionnary mapping each variable (name) to its value.
        """
        return self.vars

    def get_lp_stats(self):
        """
        Note: Applicable to only LP
        Returns the convergence statistics as a dictionary:

        "primal_residual": float64
          Measurement of the primal infeasibility.
          This quantity is being reduced until primal tolerance is met
          (see SolverSettings primal_tolerance).

        "dual_residual": float64,
          Measurement of the dual infeasibility.
          This quantity is being reduced until dual tolerance is met
          (see SolverSettings dual_tolerance).

        "gap": float64
          Difference between the primal and dual objective.
          This quantity is being reduced until gap tolerance is met
          (see SolverSettings gap_tolerance).

        - "nb_iterations": int
            Number of iterations the LP solver did before converging.
        """

        self.raise_if_milp_solution("get_lp_stats")

        return self.lp_stats

    def get_reduced_cost(self):
        """
        Note: Applicable to only LP
        Returns the reduced cost as numpy.array with float64 type.
        """
        self.raise_if_milp_solution("get_reduced_cost")
        return self.reduced_cost

    def get_pdlp_warm_start_data(self):
        """
        Note: Applicable to only LP

        Allows to retrieve the warm start data from the PDLP solver.

        See `SolverSettings.set_pdlp_warm_start_data` for more details.
        """
        self.raise_if_milp_solution("get_pdlp_warm_start_data")
        return self.pdlp_warm_start_data

    def get_milp_stats(self):
        """
        Note: Applicable to only MILP
        Returns the convergence statistics as a dictionary:

        mip_gap: float64
            The relative difference between the best integer objective value
            found so far and the objective bound. A value of 0.01 means the
            solution is guaranteed to be within 1% of optimal.

        presolve_time: float64
            Time took for pre-solve

        max_constraint_violation: float64
            The maximum amount by which any constraint is violated
            in the current solution.
            Should be close to zero for a feasible solution
            .
        max_int_violation: float64
            The maximum amount by which any integer variable deviates
            from being an integer. A value of 0 means all integer variables
            have integral values.

        max_variable_bound_violation: float64
            The maximum amount by which any variable violates
            its upper or lower bounds in the current solution.
            Should be zero for a feasible solution.

        solution_bound: float64
            The best known bound on the optimal objective value.
            For minimization problems, this is a lower bound on the optimal
            value.
            For maximization problems, this is an upper bound.

        num_nodes: int
            Number of nodes explored during the MIP solve

        num_simplex_iterations: int
            Number of simplex iterations performed during the MIP solve
        """

        self.raise_if_lp_solution("get_milp_stats")

        return self.milp_stats

    def get_problem_category(self):
        """
        Returns one of the problem category from ProblemCategory

        LP  - 0
        MIP - 1
        IP  - 2
        """

        return self.problem_category
