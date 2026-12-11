/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuopt.mathematicaloptimization;


public final class Constraint {
  private int index = -1;
  private final LinearExpression linearExpression;
  private final int expressionVersion;
  private final QuadraticExpression quadraticExpression;
  private final ConstraintSense sense;
  private double rhs;
  private String name = "";
  private double slack = Double.NaN;
  private double dualValue = Double.NaN;

  Constraint(LinearExpression expression, ConstraintSense sense, double rhs) {
    // Held by reference, not copied: a copy per row costs memory. A change made to the expression
    // after this point is detected by requireExpressionUnchanged and reported at solve time.
    this.linearExpression = expression;
    this.expressionVersion = expression.version();
    this.quadraticExpression = null;
    this.sense = sense;
    this.rhs = rhs - expression.getConstant();
  }

  Constraint(QuadraticExpression expression, ConstraintSense sense, double rhs) {
    this.linearExpression = expression.getLinearExpression().copy();
    this.expressionVersion = this.linearExpression.version();
    this.quadraticExpression = expression;
    this.sense = sense;
    this.rhs = rhs - expression.getLinearExpression().getConstant();
  }

  public String getConstraintName() {
    return name;
  }

  public int getIndex() {
    return index;
  }

  void setIndex(int index) {
    this.index = index;
  }

  Constraint setConstraintName(String name) {
    this.name = name == null ? "" : name;
    return this;
  }

  public ConstraintSense getSense() {
    return sense;
  }

  public double getRHS() {
    return rhs;
  }

  Constraint updateRHS(double rhs) {
    this.rhs = rhs;
    return this;
  }

  public double getCoefficient(Variable variable) {
    return linearExpression.getCoefficient(variable);
  }

  /**
   * The linear part of this constraint, as an independent copy. Changing the copy does not change
   * the constraint.
   */
  public LinearExpression getLinearExpression() {
    return linearExpression.copy();
  }

  /**
   * @throws IllegalStateException if the expression this constraint was created from has been
   *     changed since
   */
  void requireExpressionUnchanged() {
    if (linearExpression.version() != expressionVersion) {
      throw new IllegalStateException(
          "The expression of constraint "
              + (name.isEmpty() ? "#" + index : "'" + name + "'")
              + " was changed after the constraint was created from it. Change an expression before"
              + " creating the constraint, or build a new expression for each constraint.");
    }
  }

  LinearExpression linearExpressionView() {
    return linearExpression;
  }

  public boolean isQuadratic() {
    return quadraticExpression != null && !quadraticExpression.getQuadraticTerms().isEmpty();
  }

  public QuadraticExpression getQuadraticExpression() {
    return quadraticExpression;
  }

  double computeSlack() {
    double lhs = 0.0;
    for (int i = 0; i < linearExpression.termCount(); i++) {
      lhs += linearExpression.coefficientAt(i) * linearExpression.variableAt(i).getValue();
    }
    if (isQuadratic()) {
      for (QuadraticExpression.QuadraticTerm term : quadraticExpression.getQuadraticTerms()) {
        lhs +=
            term.getCoefficient()
                * term.getFirst().getValue()
                * term.getSecond().getValue();
      }
    }
    // RHS minus the evaluated LHS, for every row sense, so the sign convention does not flip
    // between LE and GE rows.
    return rhs - lhs;
  }

  public double getSlack() {
    return slack;
  }

  void setSlack(double slack) {
    this.slack = slack;
  }

  public double getDualValue() {
    return dualValue;
  }

  void setDualValue(double dualValue) {
    this.dualValue = dualValue;
  }

  void resetSolvedValues() {
    slack = Double.NaN;
    dualValue = Double.NaN;
  }
}
