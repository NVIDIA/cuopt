/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuopt.mathematicaloptimization;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Map;
import org.junit.jupiter.api.Test;

final class ProblemModelingTest {
  @Test
  void generatedSolverEnumsMatchCuOptConstants() {
    assertEquals(CuOptConstants.CUOPT_METHOD_PDLP, SolverMethod.PDLP.nativeValue());
    assertEquals(
        CuOptConstants.CUOPT_METHOD_PRIMAL_SIMPLEX, SolverMethod.PRIMAL_SIMPLEX.nativeValue());
    assertEquals(
        CuOptConstants.CUOPT_PDLP_SOLVER_MODE_STABLE1,
        PDLPSolverMode.STABLE1.nativeValue());
    assertEquals(
        CuOptConstants.CUOPT_TERMINATION_STATUS_OPTIMAL,
        TerminationStatus.OPTIMAL.nativeValue());
  }

  @Test
  void buildsLinearProblemAndCSR() {
    Problem problem = new Problem("Simple MIP");
    Variable x = problem.addVariable(0, Double.POSITIVE_INFINITY, 0, VariableType.INTEGER, "x");
    Variable y = problem.addVariable(10, 50, 0, VariableType.INTEGER, "y");

    assertEquals(0, x.getIndex());
    assertEquals(1, y.getIndex());
    assertTrue(problem.isMIP());

    problem.addConstraint(LinearExpression.of(x, 2).plus(y, 4).ge(230), "c1");
    problem.addConstraint(LinearExpression.of(x, 3).plus(y, 2).constant(10).le(200), "c2");
    problem.setObjective(LinearExpression.of(x, 5).plus(y, 3).constant(50), ObjectiveSense.MAXIMIZE);

    LinearExpression objective = problem.getObjective();
    assertEquals(50.0, objective.getConstant());

    CSRMatrix csr = problem.getConstraintMatrix();
    assertArrayEquals(new int[] {0, 2, 4}, csr.getRowOffsets());
    assertArrayEquals(new int[] {0, 1, 0, 1}, csr.getColumnIndices());
    assertArrayEquals(new double[] {2.0, 4.0, 3.0, 2.0}, csr.getValues());

    assertEquals(2, problem.getNumVariables());
    assertEquals(2, problem.getNumConstraints());
    assertEquals(230, problem.getConstraint(0).getRHS());
    assertEquals(190, problem.getConstraint(1).getRHS());
  }

  @Test
  void duplicateLinearTermsAreMergedForSlack() {
    Problem problem = new Problem();
    Variable x = problem.addVariable();
    Constraint constraint = problem.addConstraint(LinearExpression.of(x, 5).plus(x, 7).le(18));

    x.setValue(1.0);

    assertEquals(12.0, constraint.getCoefficient(x));
    assertEquals(6.0, constraint.computeSlack());
    assertFalse(problem.isMIP());
  }

  @Test
  void csrMatrixRejectsMalformedInputs() {
    assertThrows(IllegalArgumentException.class, () -> new CSRMatrix(null, new int[0], new int[] {0}));
    assertThrows(IllegalArgumentException.class, () -> new CSRMatrix(new double[0], null, new int[] {0}));
    assertThrows(IllegalArgumentException.class, () -> new CSRMatrix(new double[0], new int[0], null));
    assertThrows(IllegalArgumentException.class, () -> new CSRMatrix(new double[0], new int[0], new int[0]));
    assertThrows(
        IllegalArgumentException.class,
        () -> new CSRMatrix(new double[0], new int[0], new int[] {1}));
    assertThrows(
        IllegalArgumentException.class,
        () -> new CSRMatrix(new double[] {1.0}, new int[] {0}, new int[] {0, 2}));
    assertThrows(
        IllegalArgumentException.class,
        () -> new CSRMatrix(new double[] {1.0}, new int[] {0}, new int[] {0, 1, 0}));
    assertThrows(
        IllegalArgumentException.class,
        () -> new CSRMatrix(new double[] {1.0}, new int[0], new int[] {0, 1}));
  }

  @Test
  void expressionDivisionRejectsZero() {
    Problem problem = new Problem();
    Variable x = problem.addVariable();

    assertThrows(IllegalArgumentException.class, () -> LinearExpression.of(x).dividedBy(0.0));
    assertThrows(
        IllegalArgumentException.class,
        () -> QuadraticExpression.of(x, x, 1.0).dividedBy(-0.0));
  }

  @Test
  void structuralChangesClearSolvedValues() {
    Problem problem = new Problem();
    Variable x = problem.addVariable();
    Constraint constraint = problem.addConstraint(LinearExpression.of(x).le(1.0));

    problem.solved = true;
    x.setValue(1.0);
    constraint.setSlack(0.0);
    problem.addVariable();
    assertTrue(Double.isNaN(x.getValue()));
    assertTrue(Double.isNaN(constraint.getSlack()));

    problem.solved = true;
    x.setValue(1.0);
    constraint.setSlack(0.0);
    problem.addConstraint(LinearExpression.of(x).ge(0.0));
    assertTrue(Double.isNaN(x.getValue()));
    assertTrue(Double.isNaN(constraint.getSlack()));
  }

  @Test
  void rejectsLinearConstraintOverAForeignVariable() {
    Problem owner = new Problem("owner");
    owner.addVariable(0, 10, 1, VariableType.CONTINUOUS, "mine");

    Problem other = new Problem("other");
    Variable foreign = other.addVariable(0, 10, 1, VariableType.CONTINUOUS, "theirs");

    // foreign.getIndex() is 0, the same index 'mine' holds, so without the check the term would
    // be applied to 'mine' and the wrong model would solve without an error.
    assertEquals(0, foreign.getIndex());
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> owner.addConstraint(LinearExpression.of(foreign, 2.0).le(5.0)));
    assertTrue(error.getMessage().contains("theirs"));
    assertEquals(0, owner.getConstraints().size());
  }

  @Test
  void rejectsQuadraticConstraintOverAForeignVariable() {
    Problem owner = new Problem("owner");
    Variable mine = owner.addVariable(0, 10, 1, VariableType.CONTINUOUS, "mine");

    Problem other = new Problem("other");
    Variable foreign = other.addVariable(0, 10, 1, VariableType.CONTINUOUS, "theirs");

    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> owner.addConstraint(QuadraticExpression.of(mine, foreign, 1.0).le(5.0)));
    assertTrue(error.getMessage().contains("theirs"));
    assertEquals(0, owner.getConstraints().size());
  }

  @Test
  void fromIncumbentReordersByVariableIndex() {
    Problem problem = new Problem("reorder");
    Variable x = problem.addVariable(0, 10, 1, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 10, 1, VariableType.CONTINUOUS, "y");
    Variable z = problem.addVariable(0, 10, 1, VariableType.CONTINUOUS, "z");

    // An incumbent is always in variable-index order: x=1, y=2, z=3.
    double[] incumbent = {1.0, 2.0, 3.0};

    assertArrayEquals(new double[] {3.0, 2.0, 1.0}, Problem.fromIncumbent(incumbent, z, y, x));
    assertArrayEquals(new double[] {2.0}, Problem.fromIncumbent(incumbent, y));
    assertArrayEquals(new double[] {}, Problem.fromIncumbent(incumbent));
  }

  @Test
  void fromIncumbentRejectsAnIndexOutsideTheArray() {
    Problem problem = new Problem("short");
    Variable a = problem.addVariable(0, 1, 1, VariableType.CONTINUOUS, "a");
    Variable b = problem.addVariable(0, 1, 1, VariableType.CONTINUOUS, "b");

    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> Problem.fromIncumbent(new double[] {1.0}, b));
    assertTrue(error.getMessage().contains("'b'"));
  }

  @Test
  void writeRejectsANonMPSExtension() {
    Problem problem = new Problem("write");
    problem.addVariable(0, 1, 1, VariableType.CONTINUOUS, "x");

    IllegalArgumentException error =
        assertThrows(IllegalArgumentException.class, () -> problem.write("/tmp/model.lp"));
    assertTrue(error.getMessage().contains(".mps"));
  }

  @Test
  void mutableExpressionBuildersAccumulateInPlace() {
    Problem problem = new Problem("mutable");
    Variable x = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "y");

    LinearExpression expr = new LinearExpression();
    expr.addTerm(x, 2).addTerms(new Variable[] {x, y}, new double[] {1, 3}).addConstant(5);

    assertEquals(3.0, expr.getCoefficient(x));
    assertEquals(3.0, expr.getCoefficient(y));
    assertEquals(5.0, expr.getConstant());
    assertThrows(
        IllegalArgumentException.class,
        () -> expr.addTerms(new Variable[] {x}, new double[] {1, 2}));
  }

  @Test
  void immutableOperationsDoNotModifyOperands() {
    Problem problem = new Problem("immutable");
    Variable x = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "x");
    LinearExpression a = LinearExpression.of(x, 1);
    LinearExpression b = a.plus(x, 2).constant(1);
    assertEquals(1.0, a.getCoefficient(x));
    assertEquals(0.0, a.getConstant());
    assertEquals(3.0, b.getCoefficient(x));
  }

  @Test
  void bulkBuildersCreateIndexedVariablesAndConstraints() {
    Problem problem = new Problem("bulk");
    Variable[] v =
        problem.addVariables(
            3, null, new double[] {1, 2, 3}, new double[] {5, 6, 7}, null, new String[] {"a", "b", "c"});
    assertEquals(3, problem.getNumVariables());
    assertEquals(2, v[2].getIndex());
    assertEquals(0.0, v[0].getLowerBound());
    assertEquals(3.0, v[2].getUpperBound());
    assertEquals(6.0, v[1].getObjectiveCoefficient());
    assertEquals("c", v[2].getVariableName());

    Constraint[] c =
        problem.addConstraints(
            new LinearExpression[] {
              new LinearExpression().addTerm(v[0], 1).addTerm(v[2], 2),
              new LinearExpression().addTerm(v[1], 3)
            },
            new ConstraintSense[] {ConstraintSense.LE, ConstraintSense.GE},
            new double[] {4, 5},
            new String[] {"r0", "r1"});
    assertEquals(2, problem.getNumConstraints());
    assertEquals(1, c[1].getIndex());
    assertEquals("r1", c[1].getConstraintName());
    assertEquals(ConstraintSense.GE, c[1].getSense());
    assertEquals(5.0, c[1].getRHS());
    assertArrayEquals(new int[] {0, 2, 3}, problem.getConstraintMatrix().getRowOffsets());
    assertArrayEquals(new int[] {0, 2, 1}, problem.getConstraintMatrix().getColumnIndices());
  }

  @Test
  void bulkConstraintsMoveExpressionConstantsToTheRightHandSide() {
    Problem problem = new Problem("constants");
    Variable x = problem.addVariable(0, 10, 0, VariableType.CONTINUOUS, "x");
    Constraint[] c =
        problem.addConstraints(
            new LinearExpression[] {LinearExpression.of(x).constant(3)},
            new ConstraintSense[] {ConstraintSense.LE},
            new double[] {10},
            null);
    assertEquals(7.0, c[0].getRHS());
    assertEquals("", c[0].getConstraintName());
  }

  @Test
  void bulkBuildersRejectInconsistentArrays() {
    Problem problem = new Problem("bad");
    assertThrows(
        IllegalArgumentException.class,
        () -> problem.addVariables(2, new double[] {0}, null, null, null, null));
    assertThrows(
        IllegalArgumentException.class, () -> problem.addVariables(-1, null, null, null, null, null));
    Variable x = problem.addVariables(1, null, null, null, null, null)[0];
    LinearExpression[] one = {LinearExpression.of(x)};
    ConstraintSense[] senses = {ConstraintSense.LE};
    assertThrows(
        IllegalArgumentException.class,
        () -> problem.addConstraints(one, senses, new double[] {1, 2}, null));
    assertThrows(
        IllegalArgumentException.class,
        () -> problem.addConstraints(one, new ConstraintSense[0], new double[] {1}, null));
    assertThrows(
        IllegalArgumentException.class,
        () -> problem.addConstraints(one, senses, new double[] {1}, new String[] {"a", "b"}));
    assertThrows(
        IllegalArgumentException.class,
        () -> problem.addConstraints(new LinearExpression[] {null}, senses, new double[] {1}, null));
    assertEquals(0, problem.getNumConstraints());
  }

  @Test
  void bulkAndPerCallRoutesShareOneIndexSpace() {
    Problem problem = new Problem("mixed");
    Variable first = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "first");
    Variable[] bulk = problem.addVariables(2, null, null, null, null, null);
    Variable last = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "last");
    assertEquals(0, first.getIndex());
    assertEquals(1, bulk[0].getIndex());
    assertEquals(2, bulk[1].getIndex());
    assertEquals(3, last.getIndex());

    // A bulk constraint can use variables created by either route, and later per-call
    // constraints continue the same row numbering.
    problem.addConstraints(
        new LinearExpression[] {
          new LinearExpression().addTerms(new Variable[] {first, bulk[1], last}, new double[] {1, 1, 1})
        },
        new ConstraintSense[] {ConstraintSense.LE},
        new double[] {2},
        null);
    Constraint later = problem.addConstraint(LinearExpression.of(bulk[1]).ge(0.5), "later");
    assertEquals(1, later.getIndex());
    assertEquals(2, problem.getNumConstraints());
  }

  @Test
  void aRejectedBulkCallLeavesTheProblemUnchanged() {
    Problem problem = new Problem("atomic");
    Variable mine = problem.addVariables(1, null, null, null, null, null)[0];
    Problem other = new Problem("other");
    Variable foreign = other.addVariable(0, 1, 0, VariableType.CONTINUOUS, "foreign");

    // The first row is valid and the second uses a variable from another problem.
    assertThrows(
        IllegalArgumentException.class,
        () ->
            problem.addConstraints(
                new LinearExpression[] {LinearExpression.of(mine), LinearExpression.of(foreign)},
                new ConstraintSense[] {ConstraintSense.LE, ConstraintSense.LE},
                new double[] {1, 1},
                null));
    assertEquals(0, problem.getNumConstraints());
    assertThrows(
        IllegalArgumentException.class,
        () -> problem.addVariables(2, new double[] {0}, null, null, null, null));
    assertEquals(1, problem.getNumVariables());
  }

  @Test
  void repeatedVariablesInABulkRowAreSummed() {
    Problem problem = new Problem("dup");
    Variable x = problem.addVariables(1, null, null, null, null, null)[0];
    Constraint[] rows =
        problem.addConstraints(
            new LinearExpression[] {
              new LinearExpression().addTerms(new Variable[] {x, x}, new double[] {1, 2})
            },
            new ConstraintSense[] {ConstraintSense.LE},
            new double[] {4},
            null);
    assertEquals(3.0, rows[0].getLinearExpression().getCoefficient(x));
    assertEquals(1, problem.getNumNonZeros());
  }

  @Test
  void changingAnExpressionAfterBuildingAConstraintIsReportedNotIgnored() {
    Problem problem = new Problem("alias-constraint");
    Variable x = problem.addVariable(0, 10, 0, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 10, 0, VariableType.CONTINUOUS, "y");
    LinearExpression row = LinearExpression.of(x);
    Constraint constraint = problem.addConstraint(row.le(4), "c");
    assertEquals(1, problem.getNumNonZeros());
    assertEquals(1, problem.getConstraintMatrix().getValues().length);

    row.addTerm(y, 1.0);
    IllegalStateException error =
        assertThrows(IllegalStateException.class, () -> problem.getConstraintMatrix());
    assertTrue(error.getMessage().contains("'c'"));
    assertThrows(IllegalStateException.class, () -> problem.getNumNonZeros());
    assertThrows(IllegalStateException.class, () -> problem.solve());
    // A change to the constant is reported as well.
    LinearExpression other = LinearExpression.of(x);
    problem.addConstraint(other.le(1), "d");
    other.addConstant(2.0);
    assertThrows(IllegalStateException.class, () -> problem.getConstraintMatrix());
    // The accessor returns an independent copy.
    constraint.getLinearExpression().addTerm(y, 5.0);
    assertEquals(1.0, constraint.getCoefficient(x));
  }

  @Test
  void anExpressionChangedBeforeTheConstraintIsCreatedIsUsedAsChanged() {
    Problem problem = new Problem("before");
    Variable x = problem.addVariable(0, 10, 0, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 10, 0, VariableType.CONTINUOUS, "y");
    LinearExpression row = LinearExpression.of(x).addTerm(y, 2.0);
    Constraint constraint = problem.addConstraint(row.le(4));
    assertEquals(2.0, constraint.getCoefficient(y));
    assertEquals(2, problem.getNumNonZeros());
    // Building a new expression from the old one does not touch the constraint.
    LinearExpression next = row.plus(x, 1.0);
    problem.addConstraint(next.le(9));
    assertEquals(4, problem.getNumNonZeros());
  }

  @Test
  void aQuadraticConstraintLinearPartIsNotAffectedByLaterEdits() {
    Problem problem = new Problem("quad-alias");
    Variable x = problem.addVariable(0, 10, 0, VariableType.CONTINUOUS, "x");
    QuadraticExpression q = QuadraticExpression.of(x, x, 1.0).plus(x, 2.0);
    problem.addConstraint(q.le(9));
    assertEquals(1, problem.getConstraintMatrix().getRowOffsets().length);
  }

  @Test
  void changingAnExpressionAfterSettingTheObjectiveDoesNotChangeTheObjective() {
    Problem problem = new Problem("alias-objective");
    Variable x = problem.addVariable(0, 5, 0, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 5, 0, VariableType.CONTINUOUS, "y");
    LinearExpression objective = LinearExpression.of(x).constant(3);
    problem.setObjective(objective, ObjectiveSense.MAXIMIZE);
    objective.addTerm(y, 1.0).addConstant(100);

    assertEquals(0.0, y.getObjectiveCoefficient());
    assertEquals(3.0, problem.getObjectiveConstant());
    assertEquals(1.0, problem.getObjective().getCoefficient(x));
    assertEquals(0.0, problem.getObjective().getCoefficient(y));
  }

  @Test
  void variableObjectiveCoefficientsStayTheSingleSourceOfTheObjective() {
    Problem problem = new Problem("single-source");
    Variable x = problem.addVariable(0, 4, 1.0, VariableType.CONTINUOUS, "x");
    problem.setObjective(LinearExpression.of(x), ObjectiveSense.MINIMIZE);
    Variable[] late = problem.addVariables(1, null, null, new double[] {-1.0}, null, null);
    assertEquals(-1.0, problem.getObjective().getCoefficient(late[0]));
    x.setObjectiveCoefficient(2.5);
    assertEquals(2.5, problem.getObjective().getCoefficient(x));
  }

  @Test
  void aConstraintAddedToAnotherProblemDoesNotCarryItsOldSolvedValues() {
    Constraint carried = LinearExpression.ofConstant(0.0).le(1.0);
    carried.setSlack(0.5);
    carried.setDualValue(2.0);
    Problem problem = new Problem("fresh");
    problem.addConstraint(carried, "c");
    assertTrue(Double.isNaN(carried.getSlack()));
    assertTrue(Double.isNaN(carried.getDualValue()));
  }

  @Test
  void aLargeExpressionKeepsOrderAndMergesRepeatedVariables() {
    Problem problem = new Problem("large");
    int n = 1000;
    Variable[] v = problem.addVariables(n, null, null, null, null, null);
    LinearExpression e = new LinearExpression();
    for (int i = 0; i < n; i++) {
      e.addTerm(v[i], i + 1.0);
    }
    // Repeats after the index has been built are merged into the original position.
    e.addTerm(v[0], 10.0).addTerm(v[n - 1], -1.0).addTerm(v[500], 0.5);
    assertEquals(n, e.getVariables().size());
    assertEquals(11.0, e.getCoefficient(v[0]), 0.0);
    assertEquals(n - 1.0, e.getCoefficient(v[n - 1]), 0.0);
    assertEquals(501.5, e.getCoefficient(v[500]), 0.0);
    assertEquals(0.0, e.getCoefficient(new Problem("other").addVariable(0, 1, 0, VariableType.CONTINUOUS, "z")), 0.0);
    assertEquals(0.0, e.getCoefficient((Variable) null), 0.0);
    for (int i = 0; i < n; i++) {
      assertTrue(e.getVariable(i) == v[i]);
    }
    assertEquals(11.0, e.getCoefficient(0), 0.0);
    assertThrows(IndexOutOfBoundsException.class, () -> e.getVariable(n));
    assertThrows(IndexOutOfBoundsException.class, () -> e.getCoefficient(-1));
  }

  @Test
  void expressionOperationsKeepTheirResultsAfterTheIndexIsBuilt() {
    Problem problem = new Problem("ops");
    Variable[] v = problem.addVariables(20, null, null, null, null, null);
    LinearExpression a = new LinearExpression();
    for (int i = 0; i < 20; i++) {
      a.addTerm(v[i], 1.0);
    }
    LinearExpression doubled = a.times(2.0);
    LinearExpression sum = a.plus(doubled).plus(v[3], 1.0).plus(5.0);
    assertEquals(1.0, a.getCoefficient(v[3]), 0.0);
    assertEquals(2.0, doubled.getCoefficient(v[3]), 0.0);
    assertEquals(4.0, sum.getCoefficient(v[3]), 0.0);
    assertEquals(3.0, sum.getCoefficient(v[7]), 0.0);
    assertEquals(5.0, sum.getConstant(), 0.0);
    // Edits to a copy do not reach the original, and the copy still merges correctly.
    LinearExpression copy = a.copy();
    copy.addTerm(v[0], 4.0);
    assertEquals(5.0, copy.getCoefficient(v[0]), 0.0);
    assertEquals(1.0, a.getCoefficient(v[0]), 0.0);
    assertEquals(20, copy.getVariables().size());
  }

  @Test
  void termsReadFromAnExpressionAreASnapshot() {
    Problem problem = new Problem("snapshot");
    Variable x = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "y");
    LinearExpression e = new LinearExpression().addTerm(y, 2.0).addTerm(x, 3.0);
    Map<Variable, Double> terms = e.getTerms();
    e.addTerm(x, 1.0);
    assertEquals(3.0, terms.get(x), 0.0);
    assertEquals(4.0, e.getTerms().get(x), 0.0);
    // Insertion order is kept.
    assertTrue(e.getVariables().get(0) == y);
    assertThrows(UnsupportedOperationException.class, () -> terms.put(x, 1.0));
    assertThrows(UnsupportedOperationException.class, () -> e.getVariables().add(x));
  }

  @Test
  void theConstraintMatrixSkipsQuadraticRowsAndCountsOnlyLinearTerms() {
    Problem problem = new Problem("matrix");
    Variable x = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "x");
    Variable y = problem.addVariable(0, 1, 0, VariableType.CONTINUOUS, "y");
    problem.addConstraint(LinearExpression.of(x, 1.0).plus(y, 2.0).le(4.0));
    problem.addConstraint(QuadraticExpression.of(x, y, 1.0).plus(x, 5.0).le(3.0));
    problem.addConstraint(LinearExpression.of(y, 3.0).ge(1.0));
    CSRMatrix matrix = problem.getConstraintMatrix();
    assertArrayEquals(new int[] {0, 2, 3}, matrix.getRowOffsets());
    assertArrayEquals(new int[] {0, 1, 1}, matrix.getColumnIndices());
    assertArrayEquals(new double[] {1.0, 2.0, 3.0}, matrix.getValues(), 0.0);
    assertEquals(3, problem.getNumNonZeros());
    assertEquals(3, problem.getNumConstraints());
    // The matrix is independent of the problem: changing the returned copy changes nothing.
    matrix.getValues()[0] = 99.0;
    assertEquals(1.0, problem.getConstraintMatrix().getValues()[0], 0.0);
  }

  @Test
  void theObjectiveSenseCanBeSetWithoutTouchingTheCoefficients() {
    Problem problem = new Problem("sense");
    Variable x = problem.addVariable(0, 1, 2.0, VariableType.CONTINUOUS, "x");
    assertEquals(ObjectiveSense.MINIMIZE, problem.getObjectiveSense());
    problem.setObjectiveSense(ObjectiveSense.MAXIMIZE);
    assertEquals(ObjectiveSense.MAXIMIZE, problem.getObjectiveSense());
    assertEquals(2.0, x.getObjectiveCoefficient(), 0.0);
    assertThrows(NullPointerException.class, () -> problem.setObjectiveSense(null));
  }
}
