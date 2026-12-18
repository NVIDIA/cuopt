# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Barrier cache reuse (``sequence_solve``) for ``update_quadratic_objective``.

Every re-solve through the cache is compared against a fresh full solve of the
same model, and asserts the reuse path ran: a gate that rejected the model and
fell back to a full solve would return the same answer.
"""

import numpy as np
import pytest

from cuopt.linear_programming import (
    data_model,
    solver,
    solver_settings,
)

REUSE_LOG = "reusing cache"

# x0 + x1 + x2 >= 4 ; x0 - x1 <= 1, with nonzero lower bounds on x0 and x1.
# Presolve translates those, which moves Q l into the linear objective and
# l^T Q l / 2 into the objective constant, so both have to follow a Q update.
ROWS = dict(
    values=[1.0, 1.0, 1.0, 1.0, -1.0],
    indices=[0, 1, 2, 0, 1],
    offsets=[0, 3, 5],
    rhs=[4.0, 1.0],
    senses="GL",
    lower=[1.0, 0.5, 0.0],
    upper=[10.0, 10.0, 10.0],
    objective=[-1.0, -2.0, 0.5],
)

# Diagonal Q: the barrier solves the normal equations and keeps Q's diagonal.
DIAGONAL_Q = dict(
    first=([1.0, 2.0, 3.0], [0, 1, 2], [0, 1, 2, 3]),
    updates=[
        ([3.0, 0.5, 2.0], [0, 1, 2], [0, 1, 2, 3]),
        ([0.25, 4.0, 1.0], [0, 1, 2], [0, 1, 2, 3]),
    ],
)

# Coupled Q: the barrier factors the augmented system, whose off-diagonal Q
# values are only written when it is first built. The second update lists the
# same pattern with each row's entries in a different order.
COUPLED_Q = dict(
    first=([2.0, 1.0, 3.0, 0.5, 1.0], [0, 1, 1, 2, 2], [0, 2, 4, 5]),
    updates=[
        ([1.0, -0.5, 2.0, 1.0, 4.0], [0, 1, 1, 2, 2], [0, 2, 4, 5]),
        ([0.5, 3.0, 0.75, 1.5, 2.0], [1, 0, 2, 1, 2], [0, 2, 4, 5]),
    ],
)


def _sequence_settings():
    settings = solver_settings.SolverSettings()
    settings.set_parameter("sequence_solve", True)
    return settings


def _build(q, *, rows=ROWS, maximize=False, objective=None, rhs=None, qcs=()):
    """Build the model; with ``maximize``, negate it so the optimum is the same."""
    sign = -1.0 if maximize else 1.0
    q_values, q_indices, q_offsets = q
    model = data_model.DataModel()
    model.set_csr_constraint_matrix(
        np.asarray(rows["values"], dtype=np.float64),
        np.asarray(rows["indices"], dtype=np.int32),
        np.asarray(rows["offsets"], dtype=np.int32),
    )
    model.set_constraint_bounds(
        np.asarray(rows["rhs"] if rhs is None else rhs, dtype=np.float64)
    )
    model.set_row_types(rows["senses"])
    c = rows["objective"] if objective is None else objective
    model.set_objective_coefficients(sign * np.asarray(c, dtype=np.float64))
    model.set_quadratic_objective_matrix(
        sign * np.asarray(q_values, dtype=np.float64),
        np.asarray(q_indices, dtype=np.int32),
        np.asarray(q_offsets, dtype=np.int32),
    )
    model.set_variable_lower_bounds(
        np.asarray(rows["lower"], dtype=np.float64)
    )
    model.set_variable_upper_bounds(
        np.asarray(rows["upper"], dtype=np.float64)
    )
    model.set_maximize(maximize)
    for qc in qcs:
        model.add_quadratic_constraint(**qc)
    return model


def _update(model, q, *, maximize=False):
    sign = -1.0 if maximize else 1.0
    q_values, q_indices, q_offsets = q
    model.update_quadratic_objective(
        sign * np.asarray(q_values, dtype=np.float64),
        np.asarray(q_indices, dtype=np.int32),
        np.asarray(q_offsets, dtype=np.int32),
    )


def _solve(model, settings, capfd):
    """Solve and return the log this solve alone produced."""
    capfd.readouterr()
    solution = solver.Solve(model, settings)
    return solution, capfd.readouterr().out


def _oracle(q, **kwargs):
    """A fresh model with default settings, no cache in play."""
    return solver.Solve(_build(q, **kwargs), solver_settings.SolverSettings())


def _assert_matches_oracle(reused, oracle):
    assert reused.get_termination_reason() == "Optimal"
    assert oracle.get_termination_reason() == "Optimal"
    assert reused.get_primal_objective() == pytest.approx(
        oracle.get_primal_objective(), rel=1e-6, abs=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(reused.get_primal_solution()),
        np.asarray(oracle.get_primal_solution()),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("maximize", [False, True], ids=["min", "max"])
@pytest.mark.parametrize(
    "case", [DIAGONAL_Q, COUPLED_Q], ids=["diagonal", "coupled"]
)
def test_update_quadratic_objective_matches_full_solve(case, maximize, capfd):
    settings = _sequence_settings()
    model = _build(case["first"], maximize=maximize)
    first, log = _solve(model, settings, capfd)
    assert first.get_termination_reason() == "Optimal"
    assert REUSE_LOG not in log
    assert "Transforming" in log, "presolve did not translate lower bounds"

    objectives = {round(first.get_primal_objective(), 6)}
    for q in case["updates"]:
        _update(model, q, maximize=maximize)
        reused, log = _solve(model, settings, capfd)
        assert REUSE_LOG in log, "update_quadratic_objective fell back"
        oracle = _oracle(q, maximize=maximize)
        _assert_matches_oracle(reused, oracle)
        objectives.add(round(oracle.get_primal_objective(), 6))
    assert len(objectives) == 1 + len(case["updates"])


def test_update_quadratic_objective_then_linear_objective_and_rhs(capfd):
    """Later updates build on the linear objective shift a Q update moved."""
    settings = _sequence_settings()
    q = COUPLED_Q["updates"][0]
    model = _build(COUPLED_Q["first"])
    assert _solve(model, settings, capfd)[0].get_termination_reason() == (
        "Optimal"
    )

    _update(model, q)
    objective = [0.5, -3.0, 1.0]
    model.update_linear_objective(np.asarray(objective, dtype=np.float64))
    reused, log = _solve(model, settings, capfd)
    assert REUSE_LOG in log
    _assert_matches_oracle(reused, _oracle(q, objective=objective))

    rhs = [6.0, 0.5]
    model.update_rhs(np.asarray(rhs, dtype=np.float64))
    reused, log = _solve(model, settings, capfd)
    assert REUSE_LOG in log
    _assert_matches_oracle(reused, _oracle(q, objective=objective, rhs=rhs))


# x2 appears in no constraint and only on Q's diagonal; sequence_solve keeps
# empty columns so updates to q_22 can still reuse the cache.
EMPTY_COLUMN = dict(
    ROWS, values=[1.0, 1.0, 1.0, -1.0], indices=[0, 1, 0, 1], offsets=[0, 2, 4]
)


def test_update_quadratic_objective_with_empty_column(capfd):
    settings = _sequence_settings()
    model = _build(DIAGONAL_Q["first"], rows=EMPTY_COLUMN)
    first, log = _solve(model, settings, capfd)
    assert first.get_termination_reason() == "Optimal"
    assert "empty cols" not in log

    updated = ([3.0, 0.5, 1.0], [0, 1, 2], [0, 1, 2, 3])
    _update(model, updated)
    reused, log = _solve(model, settings, capfd)
    assert REUSE_LOG in log
    _assert_matches_oracle(reused, _oracle(updated, rows=EMPTY_COLUMN))


def test_update_quadratic_objective_with_negated_variable(capfd):
    """Coupled Q with a negated variable (-inf < x0 <= -1) and shifted bound."""
    rows = dict(
        ROWS,
        values=[-1.0, 1.0, 1.0, -1.0, -1.0],
        lower=[-np.inf, 0.5, 0.0],
        upper=[-1.0, 10.0, 10.0],
    )
    settings = _sequence_settings()
    model = _build(COUPLED_Q["first"], rows=rows)
    first, log = _solve(model, settings, capfd)
    assert first.get_termination_reason() == "Optimal"
    assert "variables with no lower bound" in log

    for q in COUPLED_Q["updates"]:
        _update(model, q)
        reused, log = _solve(model, settings, capfd)
        assert REUSE_LOG in log
        _assert_matches_oracle(reused, _oracle(q, rows=rows))


def _cached_model(q, capfd):
    settings = _sequence_settings()
    model = _build(q)
    assert _solve(model, settings, capfd)[0].get_termination_reason() == (
        "Optimal"
    )
    return model


def test_update_quadratic_objective_rejects_and_keeps_model(capfd):
    """Rejected updates raise and leave the DataModel's Q unchanged."""
    model = _cached_model(COUPLED_Q["first"], capfd)
    before = [
        np.array(model.get_quadratic_objective_values()),
        np.array(model.get_quadratic_objective_indices()),
        np.array(model.get_quadratic_objective_offsets()),
    ]
    invalid_cases = [
        (
            ([2.0, 1.0, 1.0, 3.0, 0.5, 1.0], [0, 1, 2, 1, 2, 2], [0, 3, 5, 6]),
            "sparsity pattern",
        ),
        (
            ([2.0, 1.0, 3.0, 1.0], [0, 1, 1, 2], [0, 2, 3, 4]),
            "sparsity pattern",
        ),
        (([2.0, 1.0, 3.0], [0, 1, 1], [0, 2, 3]), "column count"),
        (
            ([2.0, 1.0, 3.0, 0.5, 1.0], [0, 1, 1, 2, 2], [1, 2, 4, 5]),
            "Q_offsets",
        ),
        (
            ([2.0, 1.0, 3.0, 0.5, 1.0], [0, 1, 1, 2, 2], [0, 2, 4, 4]),
            "Q_offsets",
        ),
        (
            ([2.0, 1.0, 3.0, 0.5, 1.0], [0, 1, 1, 2, 2], [0, 3, 2, 5]),
            "non-decreasing",
        ),
        (
            ([2.0, 1.0, 3.0, 0.5, 1.0], [0, -1, 1, 2, 2], [0, 2, 4, 5]),
            "out-of-range",
        ),
        (
            ([2.0, 1.0, 3.0, 0.5, 1.0], [0, 1, 1, 3, 2], [0, 2, 4, 5]),
            "out-of-range",
        ),
    ]
    for q, message in invalid_cases:
        with pytest.raises(Exception, match=message):
            _update(model, q)
        after = [
            model.get_quadratic_objective_values(),
            model.get_quadratic_objective_indices(),
            model.get_quadratic_objective_offsets(),
        ]
        for old, new in zip(before, after):
            np.testing.assert_array_equal(old, np.asarray(new))


def test_update_quadratic_objective_rejects_negative_diagonal(capfd):
    model = _cached_model(DIAGONAL_Q["first"], capfd)
    with pytest.raises(Exception, match="positive semidefinite"):
        _update(model, ([1.0, -2.0, 3.0], [0, 1, 2], [0, 1, 2, 3]))


@pytest.mark.parametrize("maximize", [False, True], ids=["min", "max"])
def test_update_quadratic_objective_dense_socp(maximize, capfd):
    """Dense Lorentz cone with coupled Q, Ruiz scaling, and shifted lower."""
    # x0 is linear (x0 >= 1.5); (x1, x2, x3) form -x1^2 + x2^2 + x3^2 <= 0.
    rows = dict(
        values=[1.0, 1.0, 1.0, -1.0],
        indices=[0, 1, 2, 3],
        offsets=[0, 2, 4],
        rhs=[4.0, 1.0],
        senses="GL",
        lower=[1.5, 0.0, -np.inf, -np.inf],
        upper=[10.0, np.inf, np.inf, np.inf],
        objective=[-1.0, 0.5, -2.0, -1.5],
    )
    qcs = [
        dict(
            vals=np.array([-1.0, 1.0, 1.0], dtype=np.float64),
            rows=np.array([1, 2, 3], dtype=np.int32),
            cols=np.array([1, 2, 3], dtype=np.int32),
            rhs_value=0.0,
            sense="L",
        )
    ]
    # Couples linear x0 to cone x1 and cone (x2, x3); large diagonal spread
    # triggers Ruiz scaling across linear and cone columns.
    q_first = (
        [200.0, 0.5, 3.0, 2.0, 0.4, 1.0],
        [0, 1, 1, 2, 3, 3],
        [0, 2, 3, 5, 6],
    )
    q_updates = [
        (
            [150.0, -0.3, 2.0, 3.5, 0.6, 1.5],
            [0, 1, 1, 2, 3, 3],
            [0, 2, 3, 5, 6],
        ),
        (
            [300.0, 0.8, 1.5, 1.0, -0.2, 4.0],
            [0, 1, 1, 2, 3, 3],
            [0, 2, 3, 5, 6],
        ),
    ]
    settings = _sequence_settings()
    model = _build(q_first, rows=rows, qcs=qcs, maximize=maximize)
    assert _solve(model, settings, capfd)[0].get_termination_reason() == (
        "Optimal"
    )
    for q in q_updates:
        _update(model, q, maximize=maximize)
        reused, log = _solve(model, settings, capfd)
        assert REUSE_LOG in log
        _assert_matches_oracle(
            reused, _oracle(q, rows=rows, qcs=qcs, maximize=maximize)
        )


def test_update_quadratic_objective_general_qc_chained(capfd):
    """General quadratic constraint (SOC expansion) chained with c and b."""
    # x0^2 + x1^2 + 2*x0 <= 20 triggers SOC expansion (extra cone columns).
    qcs = [
        dict(
            vals=np.array([1.0, 1.0], dtype=np.float64),
            rows=np.array([0, 1], dtype=np.int32),
            cols=np.array([0, 1], dtype=np.int32),
            linear_values=np.array([2.0], dtype=np.float64),
            linear_indices=np.array([0], dtype=np.int32),
            rhs_value=20.0,
            sense="L",
        )
    ]
    settings = _sequence_settings()
    model = _build(COUPLED_Q["first"], qcs=qcs)
    assert _solve(model, settings, capfd)[0].get_termination_reason() == (
        "Optimal"
    )

    q = COUPLED_Q["updates"][0]
    _update(model, q)
    reused, log = _solve(model, settings, capfd)
    assert REUSE_LOG in log
    _assert_matches_oracle(reused, _oracle(q, qcs=qcs))

    new_c = [-0.5, -3.0, 1.0]
    new_b = [3.5, 1.5]
    model.update_linear_objective(np.asarray(new_c, dtype=np.float64))
    model.update_rhs(np.asarray(new_b, dtype=np.float64))
    reused, log = _solve(model, settings, capfd)
    assert REUSE_LOG in log
    _assert_matches_oracle(
        reused, _oracle(q, qcs=qcs, objective=new_c, rhs=new_b)
    )


def test_update_quadratic_objective_sparse_socp(capfd):
    """Sparse cone (dim > 100) exercises sparse_hessian_Q and off-diag Q."""
    cone_dim = 105
    n = cone_dim + 1  # x0 linear (lower=1.0), x1..x105 Lorentz cone
    lower = np.full(n, -np.inf, dtype=np.float64)
    lower[0], lower[1] = 1.0, 0.0
    upper = np.full(n, np.inf, dtype=np.float64)
    upper[0] = 10.0
    c = np.zeros(n, dtype=np.float64)
    c[0], c[1] = -2.0, 1.0
    c[2:] = np.linspace(-0.5, 0.5, cone_dim - 1)
    rows = dict(
        values=[1.0, 1.0, 1.0, 1.0],
        indices=[0, 1, 2, 3],
        offsets=[0, 2, 4],
        rhs=[3.0, 4.0],
        senses="GL",
        lower=lower,
        upper=upper,
        objective=c,
    )
    qc_idx = np.arange(1, n, dtype=np.int32)
    qc_vals = np.ones(cone_dim, dtype=np.float64)
    qc_vals[0] = -1.0
    qcs = [
        dict(
            vals=qc_vals,
            rows=qc_idx,
            cols=qc_idx,
            rhs_value=0.0,
            sense="L",
        )
    ]

    def _make_q(diag_scale, lin_cone, in_cone):
        # Diagonal on every variable plus (0, 1) linear-cone and (2, 3) in-cone.
        vals, cols, offs = [], [], [0]
        for i in range(n):
            vals.append(diag_scale * (1.0 + 0.01 * i))
            cols.append(i)
            if i == 0:
                vals.append(lin_cone)
                cols.append(1)
            elif i == 2:
                vals.append(in_cone)
                cols.append(3)
            offs.append(len(vals))
        return (vals, cols, offs)

    settings = _sequence_settings()
    model = _build(_make_q(1.0, 0.4, 0.3), rows=rows, qcs=qcs)
    assert _solve(model, settings, capfd)[0].get_termination_reason() == (
        "Optimal"
    )
    for q in [_make_q(2.0, -0.2, 0.5), _make_q(0.5, 0.6, -0.25)]:
        _update(model, q)
        reused, log = _solve(model, settings, capfd)
        assert REUSE_LOG in log
        _assert_matches_oracle(reused, _oracle(q, rows=rows, qcs=qcs))
