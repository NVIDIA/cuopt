/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuopt.mathematicaloptimization;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

public final class LinearExpression {
  /** Up to this many terms a variable is found by scanning; beyond it a hash index is kept. */
  private static final int SCAN_LIMIT = 8;

  private static final Variable[] NO_VARIABLES = new Variable[0];
  private static final double[] NO_COEFFICIENTS = new double[0];

  // Terms in insertion order, stored as parallel arrays. A variable appears at most once.
  private Variable[] variables;
  private double[] coefficients;
  private int size;
  // Open-addressing index (position + 1, 0 = empty); null while the expression is small.
  private int[] table;
  private double constant;
  // Counts in-place changes, so a constraint can tell that its expression changed after it was
  // added instead of silently solving the old terms.
  private int version;

  public LinearExpression() {
    this(NO_VARIABLES, NO_COEFFICIENTS, 0, 0.0);
  }

  private LinearExpression(Variable[] variables, double[] coefficients, int size, double constant) {
    this.variables = variables;
    this.coefficients = coefficients;
    this.size = size;
    this.constant = constant;
    if (size > SCAN_LIMIT) {
      rebuildTable(size);
    }
  }

  public static LinearExpression of(Variable variable) {
    return of(variable, 1.0);
  }

  public static LinearExpression of(Variable variable, double coefficient) {
    return new LinearExpression().plus(variable, coefficient);
  }

  public static LinearExpression ofConstant(double constant) {
    return new LinearExpression(NO_VARIABLES, NO_COEFFICIENTS, 0, constant);
  }

  /** An independent copy: later in-place changes to either one do not affect the other. */
  LinearExpression copy() {
    return new LinearExpression(
        Arrays.copyOf(variables, size), Arrays.copyOf(coefficients, size), size, constant);
  }

  /** Adds {@code coefficient * variable} to this expression in place and returns it. */
  public LinearExpression addTerm(Variable variable, double coefficient) {
    append(variable, coefficient);
    return this;
  }

  /** Adds {@code coefficients[i] * variables[i]} for all i to this expression in place. */
  public LinearExpression addTerms(Variable[] variables, double[] coefficients) {
    if (variables.length != coefficients.length) {
      throw new IllegalArgumentException("variables and coefficients must have the same length");
    }
    for (int i = 0; i < variables.length; i++) {
      append(variables[i], coefficients[i]);
    }
    return this;
  }

  /** Adds {@code value} to the constant of this expression in place. */
  public LinearExpression addConstant(double value) {
    version++;
    constant += value;
    return this;
  }

  private void append(Variable variable, double coefficient) {
    Objects.requireNonNull(variable, "variable");
    version++;
    int position = find(variable);
    if (position >= 0) {
      coefficients[position] += coefficient;
      return;
    }
    if (size == variables.length) {
      int capacity = Math.max(2, size + (size >> 1));
      variables = Arrays.copyOf(variables, capacity);
      coefficients = Arrays.copyOf(coefficients, capacity);
    }
    variables[size] = variable;
    coefficients[size] = coefficient;
    size++;
    if (table != null) {
      if (size * 2 > table.length) {
        rebuildTable(size);
      } else {
        insert(size - 1);
      }
    } else if (size > SCAN_LIMIT) {
      rebuildTable(size);
    }
  }

  private int find(Variable variable) {
    if (table == null) {
      for (int i = 0; i < size; i++) {
        if (variables[i] == variable) {
          return i;
        }
      }
      return -1;
    }
    int mask = table.length - 1;
    int slot = hash(variable) & mask;
    while (table[slot] != 0) {
      int position = table[slot] - 1;
      if (variables[position] == variable) {
        return position;
      }
      slot = (slot + 1) & mask;
    }
    return -1;
  }

  private void insert(int position) {
    int mask = table.length - 1;
    int slot = hash(variables[position]) & mask;
    while (table[slot] != 0) {
      slot = (slot + 1) & mask;
    }
    table[slot] = position + 1;
  }

  private void rebuildTable(int terms) {
    int length = 16;
    while (length < terms * 4) {
      length <<= 1;
    }
    table = new int[length];
    for (int i = 0; i < size; i++) {
      insert(i);
    }
  }

  private static int hash(Variable variable) {
    int h = variable.getIndex() * 0x9E3779B9;
    return h ^ (h >>> 16);
  }

  int version() {
    return version;
  }

  int termCount() {
    return size;
  }

  Variable variableAt(int position) {
    return variables[position];
  }

  double coefficientAt(int position) {
    return coefficients[position];
  }

  public LinearExpression plus(Variable variable) {
    return plus(variable, 1.0);
  }

  public LinearExpression plus(Variable variable, double coefficient) {
    LinearExpression result = copy();
    result.append(variable, coefficient);
    return result;
  }

  public LinearExpression plus(LinearExpression other) {
    LinearExpression result = copy();
    for (int i = 0; i < other.size; i++) {
      result.append(other.variables[i], other.coefficients[i]);
    }
    result.constant = constant + other.constant;
    return result;
  }

  public QuadraticExpression plus(QuadraticExpression other) {
    return other.plus(this);
  }

  public LinearExpression constant(double additionalConstant) {
    LinearExpression result = copy();
    result.constant = constant + additionalConstant;
    return result;
  }

  public LinearExpression plus(double value) {
    return constant(value);
  }

  public LinearExpression minus(double value) {
    return constant(-value);
  }

  public LinearExpression minus(Variable variable) {
    return plus(variable, -1.0);
  }

  public LinearExpression minus(Variable variable, double coefficient) {
    return plus(variable, -coefficient);
  }

  public LinearExpression minus(LinearExpression other) {
    return plus(other.times(-1.0));
  }

  public QuadraticExpression minus(QuadraticExpression other) {
    return other.times(-1.0).plus(this);
  }

  public LinearExpression times(double scalar) {
    double[] scaled = new double[size];
    for (int i = 0; i < size; i++) {
      scaled[i] = coefficients[i] * scalar;
    }
    return new LinearExpression(Arrays.copyOf(variables, size), scaled, size, constant * scalar);
  }

  public LinearExpression dividedBy(double scalar) {
    if (scalar == 0.0) {
      throw new IllegalArgumentException("Cannot divide a linear expression by zero");
    }
    return times(1.0 / scalar);
  }

  public Map<Variable, Double> getVariablesAndCoefficients() {
    return getTerms();
  }

  public Constraint le(double rhs) {
    return new Constraint(this, ConstraintSense.LE, rhs);
  }

  public Constraint le(Variable variable) {
    return minus(variable).le(0.0);
  }

  public Constraint le(LinearExpression expression) {
    return minus(expression).le(0.0);
  }

  public Constraint le(QuadraticExpression expression) {
    return expression.times(-1.0).plus(this).le(0.0);
  }

  public Constraint ge(double rhs) {
    return new Constraint(this, ConstraintSense.GE, rhs);
  }

  public Constraint ge(Variable variable) {
    return minus(variable).ge(0.0);
  }

  public Constraint ge(LinearExpression expression) {
    return minus(expression).ge(0.0);
  }

  public Constraint ge(QuadraticExpression expression) {
    return expression.times(-1.0).plus(this).ge(0.0);
  }

  public Constraint eq(double rhs) {
    return new Constraint(this, ConstraintSense.EQ, rhs);
  }

  public Constraint eq(Variable variable) {
    return minus(variable).eq(0.0);
  }

  public Constraint eq(LinearExpression expression) {
    return minus(expression).eq(0.0);
  }

  /** A snapshot of the terms in insertion order; later changes to this expression do not show. */
  public Map<Variable, Double> getTerms() {
    LinkedHashMap<Variable, Double> snapshot = new LinkedHashMap<>(size * 2 + 2);
    for (int i = 0; i < size; i++) {
      snapshot.put(variables[i], coefficients[i]);
    }
    return Collections.unmodifiableMap(snapshot);
  }

  public List<Variable> getVariables() {
    return Collections.unmodifiableList(Arrays.asList(Arrays.copyOf(variables, size)));
  }

  public Variable getVariable(int index) {
    return variables[Objects.checkIndex(index, size)];
  }

  public List<Double> getCoefficients() {
    List<Double> result = new ArrayList<>(size);
    for (int i = 0; i < size; i++) {
      result.add(coefficients[i]);
    }
    return Collections.unmodifiableList(result);
  }

  public double getCoefficient(int index) {
    return coefficients[Objects.checkIndex(index, size)];
  }

  public double getCoefficient(Variable variable) {
    if (variable == null) {
      return 0.0;
    }
    int position = find(variable);
    return position < 0 ? 0.0 : coefficients[position];
  }

  public double getConstant() {
    return constant;
  }

  public double getValue() {
    double value = constant;
    for (int i = 0; i < size; i++) {
      value += coefficients[i] * variables[i].getValue();
    }
    return value;
  }
}
