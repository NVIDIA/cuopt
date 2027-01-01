/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuopt.mathematicaloptimization;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

public final class Problem implements AutoCloseable {
  // Package-private so tests can mark a problem as solved without running a solve.
  boolean solved;

  private final String name;
  private final List<Variable> variables = new ArrayList<>();
  private final List<Constraint> constraints = new ArrayList<>();
  private double objectiveConstant = 0.0;
  private QuadraticExpression quadraticObjective = null;
  private ObjectiveSense objectiveSense = ObjectiveSense.MINIMIZE;
  // Kept as constraints are added so the matrix conversion needs no counting or filtering pass.
  private int linearNonzeros = 0;
  private int quadraticConstraintCount = 0;
  private TerminationStatus status = TerminationStatus.NO_TERMINATION;
  private double objectiveValue = Double.NaN;
  private double solveTime = Double.NaN;

  public Problem() {
    this("");
  }

  public Problem(String name) {
    this.name = name == null ? "" : name;
  }

  public String getName() {
    return name;
  }

  public Variable addVariable() {
    return addVariable(0.0, Double.POSITIVE_INFINITY, 0.0, VariableType.CONTINUOUS, "");
  }

  public Variable addVariable(
      double lowerBound,
      double upperBound,
      double objectiveCoefficient,
      VariableType variableType,
      String name) {
    Variable variable =
        new Variable(
            variables.size(), lowerBound, upperBound, objectiveCoefficient, variableType, name);
    variables.add(variable);
    resetSolvedValues();
    return variable;
  }

  /**
   * Adds one variable per array entry and returns them in index order. The number of variables is
   * the length of the arrays, so every array that is given must have the same length.
   *
   * @param lowerBounds per-variable lower bounds, or {@code null} for 0
   * @param upperBounds per-variable upper bounds, or {@code null} for +infinity
   * @param objectiveCoefficients per-variable objective coefficients, or {@code null} for 0
   * @param types per-variable types, or {@code null} for continuous
   * @param names per-variable names, or {@code null} for empty names
   * @throws IllegalArgumentException if the arrays differ in length, or if every array is {@code
   *     null} so that the number of variables cannot be determined
   */
  public Variable[] addVariables(
      double[] lowerBounds,
      double[] upperBounds,
      double[] objectiveCoefficients,
      VariableType[] types,
      String[] names) {
    int n = -1;
    n = arrayLength("lowerBounds", lowerBounds == null ? -1 : lowerBounds.length, n);
    n = arrayLength("upperBounds", upperBounds == null ? -1 : upperBounds.length, n);
    n =
        arrayLength(
            "objectiveCoefficients",
            objectiveCoefficients == null ? -1 : objectiveCoefficients.length,
            n);
    n = arrayLength("types", types == null ? -1 : types.length, n);
    n = arrayLength("names", names == null ? -1 : names.length, n);
    if (n < 0) {
      throw new IllegalArgumentException(
          "At least one array is needed to give the number of variables");
    }
    Variable[] result = new Variable[n];
    for (int i = 0; i < n; i++) {
      result[i] =
          addVariable(
              lowerBounds == null ? 0.0 : lowerBounds[i],
              upperBounds == null ? Double.POSITIVE_INFINITY : upperBounds[i],
              objectiveCoefficients == null ? 0.0 : objectiveCoefficients[i],
              types == null ? VariableType.CONTINUOUS : types[i],
              names == null ? "" : names[i]);
    }
    return result;
  }

  /** Returns {@code length} if {@code known} is unset (-1), else checks they agree. */
  private static int arrayLength(String name, int length, int known) {
    if (length < 0) {
      return known;
    }
    if (known >= 0 && length != known) {
      throw new IllegalArgumentException(
          name + " has length " + length + " but the other arrays have length " + known);
    }
    return length;
  }

  /**
   * Adds one linear constraint per expression and returns them in the same order. Constraint
   * {@code i} is {@code expressions[i] senses[i] rhs[i]}, and a constant in the expression moves
   * to the right-hand side, as for {@link #addConstraint(Constraint)}. Each constraint keeps its
   * own copy of its expression, so the expression objects can be reused afterwards.
   *
   * <p>The call is all or nothing: if any array length is wrong, an expression is {@code null}, or
   * an expression uses a variable that does not belong to this problem, nothing is added.
   *
   * @param expressions the left-hand side of each constraint
   * @param senses the sense of each constraint
   * @param rhs the right-hand side of each constraint
   * @param names per-constraint names, or {@code null} for empty names
   * @throws IllegalArgumentException if an array length differs from {@code expressions.length},
   *     an expression is {@code null}, or an expression uses a foreign variable
   */
  public Constraint[] addConstraints(
      LinearExpression[] expressions, ConstraintSense[] senses, double[] rhs, String[] names) {
    int rows = expressions.length;
    requireLength("senses", senses.length, rows);
    requireLength("rhs", rhs.length, rows);
    requireLength("names", names == null ? rows : names.length, rows);
    Constraint[] result = new Constraint[rows];
    for (int row = 0; row < rows; row++) {
      if (expressions[row] == null) {
        throw new IllegalArgumentException("expressions[" + row + "] is null");
      }
      result[row] = new Constraint(expressions[row], senses[row], rhs[row]);
      requireOwnedVariables(result[row]);
    }
    // Everything was validated above and the constraints are new, so only the append remains.
    for (int row = 0; row < rows; row++) {
      appendConstraint(result[row], names == null ? "" : names[row]);
    }
    return result;
  }

  private static void requireLength(String name, int actual, int expected) {
    if (actual != expected) {
      throw new IllegalArgumentException(
          name + " has length " + actual + " but " + expected + " was expected");
    }
  }

  public Constraint addConstraint(Constraint constraint) {
    return addConstraint(constraint, "");
  }

  public Constraint addConstraint(Constraint constraint, String name) {
    int existing = constraint.getIndex();
    if (existing >= 0 && existing < constraints.size() && constraints.get(existing) == constraint) {
      throw new IllegalArgumentException("Constraint has already been added to this problem");
    }
    requireOwnedVariables(constraint);
    return appendConstraint(constraint, name);
  }

  private Constraint appendConstraint(Constraint constraint, String name) {
    constraint.setConstraintName(name);
    // The problem-level reset below is skipped when nothing was solved, so clear any values the
    // constraint carries from a previous problem.
    constraint.resetSolvedValues();
    constraint.setIndex(constraints.size());
    constraints.add(constraint);
    if (constraint.isQuadratic()) {
      quadraticConstraintCount++;
    } else {
      linearNonzeros += constraint.linearExpressionView().termCount();
    }
    resetSolvedValues();
    return constraint;
  }

  public Problem setObjective(LinearExpression expression, ObjectiveSense sense) {
    requireOwnedObjectiveVariables(expression, null);
    this.objectiveConstant = expression.getConstant();
    this.quadraticObjective = null;
    this.objectiveSense = sense;
    syncVariableObjectiveCoefficients(expression);
    resetSolvedValues();
    return this;
  }

  /**
   * Sets whether the objective is minimized or maximized, leaving its coefficients unchanged. Use
   * this instead of {@link #setObjective(LinearExpression, ObjectiveSense)} when the objective was
   * given as the variables were added.
   */
  public Problem setObjectiveSense(ObjectiveSense sense) {
    this.objectiveSense = Objects.requireNonNull(sense, "sense");
    resetSolvedValues();
    return this;
  }

  public Problem setObjective(Variable variable, ObjectiveSense sense) {
    return setObjective(LinearExpression.of(variable), sense);
  }

  public Problem setObjective(double constant, ObjectiveSense sense) {
    return setObjective(LinearExpression.ofConstant(constant), sense);
  }

  public Problem setObjective(QuadraticExpression expression, ObjectiveSense sense) {
    requireOwnedObjectiveVariables(expression.getLinearExpression(), expression);
    this.objectiveConstant = expression.getLinearExpression().getConstant();
    this.quadraticObjective = expression;
    this.objectiveSense = sense;
    syncVariableObjectiveCoefficients(expression.getLinearExpression());
    resetSolvedValues();
    return this;
  }

  public List<Variable> getVariables() {
    return List.copyOf(variables);
  }

  /**
   * Reads the values of {@code variables} out of an array laid out in variable-index order, such
   * as the incumbent a MIP callback receives, and returns them in the order asked for.
   *
   * <pre>{@code
   * double[] picked = Problem.fromIncumbent(incumbent, z, y, x);
   * }</pre>
   *
   * @throws IllegalArgumentException if a variable's index falls outside {@code indexOrdered}
   */
  public static double[] fromIncumbent(double[] indexOrdered, Variable... variables) {
    double[] values = new double[variables.length];
    for (int i = 0; i < variables.length; i++) {
      int index = variables[i].getIndex();
      if (index < 0 || index >= indexOrdered.length) {
        throw new IllegalArgumentException(
            "Variable '"
                + variables[i].getVariableName()
                + "' has index "
                + index
                + ", outside an array of length "
                + indexOrdered.length);
      }
      values[i] = indexOrdered[index];
    }
    return values;
  }

  public Variable getVariable(int index) {
    return variables.get(index);
  }

  public Variable getVariable(String variableName) {
    for (Variable variable : variables) {
      if (variable.getVariableName().equals(variableName)) {
        return variable;
      }
    }
    return null;
  }

  public List<Constraint> getConstraints() {
    return List.copyOf(constraints);
  }

  public Constraint getConstraint(int index) {
    return constraints.get(index);
  }

  public Constraint getConstraint(String constraintName) {
    for (Constraint constraint : constraints) {
      if (constraint.getConstraintName().equals(constraintName)) {
        return constraint;
      }
    }
    return null;
  }

  public int getNumVariables() {
    return variables.size();
  }

  public int getNumConstraints() {
    return constraints.size();
  }

  public boolean isMIP() {
    return variables.stream().anyMatch(v -> v.getVariableType() != VariableType.CONTINUOUS);
  }

  public TerminationStatus getStatus() {
    return status;
  }

  public double getObjectiveValue() {
    return objectiveValue;
  }

  public double getSolveTime() {
    return solveTime;
  }

  /** The linear constraint matrix in CSR form. Quadratic constraints are not included. */
  public CSRMatrix getConstraintMatrix() {
    return buildLinearConstraintMatrix().matrix;
  }

  private NativeProblem toNativeProblem() {
    MatrixBuild matrixBuild = buildLinearConstraintMatrix();
    double[] objectiveCoefficients = objectiveCoefficients();
    double[] lowerBounds = new double[variables.size()];
    double[] upperBounds = new double[variables.size()];
    byte[] variableTypes = new byte[variables.size()];
    for (Variable variable : variables) {
      int index = variable.getIndex();
      lowerBounds[index] = variable.getLowerBound();
      upperBounds[index] = variable.getUpperBound();
      variableTypes[index] = variable.getVariableType().nativeValue();
    }

    NativeProblem nativeProblem =
        NativeProblem.createProblem(
            matrixBuild.linearConstraints.size(),
            variables.size(),
            objectiveSense,
            objectiveConstant,
            objectiveCoefficients,
            matrixBuild.matrix,
            matrixBuild.constraintSense,
            matrixBuild.rhs,
            lowerBounds,
            upperBounds,
            variableTypes);

    if (quadraticObjective != null && !quadraticObjective.getQuadraticTerms().isEmpty()) {
      nativeProblem.setQuadraticObjective(quadraticObjective);
    }
    for (Constraint constraint : constraints) {
      if (constraint.isQuadratic()) {
        nativeProblem.addQuadraticConstraint(constraint);
      }
    }
    // Names are only passed on when at least one is set: handing over a million empty strings
    // costs far more than the rest of the conversion and tells the solver nothing.
    String[] variableNames = new String[variables.size()];
    boolean anyVariableName = false;
    for (Variable variable : variables) {
      String variableName = variable.getVariableName();
      variableNames[variable.getIndex()] = variableName;
      anyVariableName |= !variableName.isEmpty();
    }
    String[] rowNames = new String[matrixBuild.linearConstraints.size()];
    boolean anyRowName = false;
    for (int i = 0; i < rowNames.length; i++) {
      String rowName = matrixBuild.linearConstraints.get(i).getConstraintName();
      rowNames[i] = rowName;
      anyRowName |= !rowName.isEmpty();
    }
    if (anyVariableName) {
      nativeProblem.setVariableNames(variableNames);
    }
    if (anyRowName) {
      nativeProblem.setRowNames(rowNames);
    }
    nativeProblem.setProblemName(name);
    return nativeProblem;
  }

  public Solution solve() {
    return solve(null);
  }

  public Solution solve(SolverSettings settings) {
    SolverSettings actualSettings = settings == null ? new SolverSettings() : settings;
    boolean closeSettings = settings == null;
    addMIPStarts(actualSettings);
    try (NativeProblem nativeProblem = toNativeProblem()) {
      Solution solution = nativeProblem.solve(actualSettings);
      try {
        populateSolution(solution);
      } catch (RuntimeException | Error e) {
        solution.close();
        throw e;
      }
      return solution;
    } finally {
      if (closeSettings) {
        actualSettings.close();
      }
    }
  }

  /**
   * Writes the problem to {@code path} in MPS format, which is the only format the engine can
   * write. {@code path} must end in {@code .mps} or {@code .qps}.
   *
   * @throws IllegalArgumentException if {@code path} has any other extension
   */
  public void write(String path) {
    String lower = path.toLowerCase(Locale.ROOT);
    if (!lower.endsWith(".mps") && !lower.endsWith(".qps")) {
      throw new IllegalArgumentException(
          "Problem.write only writes MPS; expected a .mps or .qps path but got '" + path + "'");
    }
    try (NativeProblem nativeProblem = toNativeProblem()) {
      nativeProblem.write(path);
    }
  }

  /** Reads a problem from {@code path}. The parser is chosen from the file extension. */
  public static Problem read(String path) {
    return read(path, false);
  }

  public static Problem read(String path, boolean fixedMPSFormat) {
    try (NativeProblem nativeProblem = NativeProblem.read(path, fixedMPSFormat)) {
      return fromNativeProblem(nativeProblem);
    }
  }

  private static Problem fromNativeProblem(NativeProblem nativeProblem) {
    Problem problem = new Problem(nativeProblem.getProblemName());
    double[] lowerBounds = nativeProblem.getVariableLowerBounds();
    double[] upperBounds = nativeProblem.getVariableUpperBounds();
    byte[] variableTypes = nativeProblem.getVariableTypes();
    double[] objectiveCoefficients = nativeProblem.getObjectiveCoefficients();
    String[] variableNames = nativeProblem.getVariableNames();
    for (int i = 0; i < nativeProblem.getNumVariables(); i++) {
      problem.addVariable(
          lowerBounds[i],
          upperBounds[i],
          objectiveCoefficients[i],
          VariableType.fromNative(variableTypes[i]),
          variableNames.length > i && !variableNames[i].isEmpty() ? variableNames[i] : "x" + i);
    }

    CSRMatrix matrix = nativeProblem.getConstraintMatrix();
    int[] rowOffsets = matrix.getRowOffsets();
    int[] columnIndices = matrix.getColumnIndices();
    double[] values = matrix.getValues();
    byte[] senses = nativeProblem.getConstraintSense();
    double[] rhs = nativeProblem.getConstraintRHS();
    double[] constraintLowerBounds = nativeProblem.getConstraintLowerBounds();
    double[] constraintUpperBounds = nativeProblem.getConstraintUpperBounds();
    String[] rowNames = nativeProblem.getRowNames();
    for (int row = 0; row < nativeProblem.getNumConstraints(); row++) {
      LinearExpression expression = new LinearExpression();
      for (int p = rowOffsets[row]; p < rowOffsets[row + 1]; p++) {
        expression = expression.plus(problem.getVariable(columnIndices[p]), values[p]);
      }
      Constraint constraint =
          constraintFromNativeBounds(
              expression,
              senses.length > row ? ConstraintSense.fromNative(senses[row]) : null,
              rhs[row],
              constraintLowerBounds,
              constraintUpperBounds,
              row);
      problem.addConstraint(
          constraint,
          rowNames.length > row && !rowNames[row].isEmpty() ? rowNames[row] : "c" + row);
    }

    int[] qOffsets = nativeProblem.getQuadraticObjectiveOffsets();
    int[] qIndices = nativeProblem.getQuadraticObjectiveIndices();
    double[] qValues = nativeProblem.getQuadraticObjectiveValues();
    if (qValues.length == 0) {
      LinearExpression objective = LinearExpression.ofConstant(nativeProblem.getObjectiveOffset());
      for (int i = 0; i < objectiveCoefficients.length; i++) {
        if (objectiveCoefficients[i] != 0.0) {
          objective = objective.plus(problem.getVariable(i), objectiveCoefficients[i]);
        }
      }
      problem.setObjective(objective, nativeProblem.getObjectiveSense());
    } else {
      QuadraticExpression objective =
          new QuadraticExpression().constant(nativeProblem.getObjectiveOffset());
      for (int i = 0; i < objectiveCoefficients.length; i++) {
        if (objectiveCoefficients[i] != 0.0) {
          objective = objective.plus(problem.getVariable(i), objectiveCoefficients[i]);
        }
      }
      for (int row = 0; row + 1 < qOffsets.length; row++) {
        for (int p = qOffsets[row]; p < qOffsets[row + 1]; p++) {
          objective =
              objective.plus(
                  problem.getVariable(row), problem.getVariable(qIndices[p]), qValues[p]);
        }
      }
      problem.setObjective(objective, nativeProblem.getObjectiveSense());
    }

    for (QuadraticConstraint quadraticConstraint : nativeProblem.getQuadraticConstraints()) {
      QuadraticExpression expression = new QuadraticExpression();
      double[] linearValues = quadraticConstraint.getLinearValues();
      int[] linearIndices = quadraticConstraint.getLinearIndices();
      for (int i = 0; i < linearValues.length; i++) {
        expression = expression.plus(problem.getVariable(linearIndices[i]), linearValues[i]);
      }
      int[] rows = quadraticConstraint.getRows();
      int[] columns = quadraticConstraint.getColumns();
      double[] quadraticValues = quadraticConstraint.getValues();
      for (int i = 0; i < quadraticValues.length; i++) {
        expression =
            expression.plus(
                problem.getVariable(rows[i]), problem.getVariable(columns[i]), quadraticValues[i]);
      }
      Constraint constraint =
          quadraticConstraint.getSense() == ConstraintSense.LE
              ? expression.le(quadraticConstraint.getRHS())
              : expression.ge(quadraticConstraint.getRHS());
      problem.addConstraint(constraint, quadraticConstraint.getRowName());
    }
    return problem;
  }



  @Override
  public void close() {
    // Problem is a Java-side model; native handles are scoped to solve/read/write calls.
  }

  void resetSolvedValues() {
    if (!solved) {
      return;
    }
    solved = false;
    variables.forEach(Variable::resetSolvedValues);
    constraints.forEach(Constraint::resetSolvedValues);
    status = TerminationStatus.NO_TERMINATION;
    objectiveValue = Double.NaN;
    solveTime = Double.NaN;
  }

  /**
   * The linear part of the objective. The quadratic part, when there is one, is available as a
   * matrix from {@link #getQuadraticObjectiveMatrix()}.
   */
  public LinearExpression getObjective() {
    return objectiveFromVariableCoefficients(objectiveConstant);
  }

  public ObjectiveSense getObjectiveSense() {
    return objectiveSense;
  }

  public double getObjectiveConstant() {
    return objectiveConstant;
  }

  public int getNumNonZeros() {
    return linearNonzeros;
  }

  public List<Constraint> getQuadraticConstraints() {
    List<Constraint> result = new ArrayList<>();
    for (Constraint constraint : constraints) {
      if (constraint.isQuadratic()) {
        result.add(constraint);
      }
    }
    return List.copyOf(result);
  }

  /** The quadratic objective matrix Q in CSR form, or null when the objective is linear. */
  public CSRMatrix getQuadraticObjectiveMatrix() {
    if (quadraticObjective == null) {
      return null;
    }
    int n = variables.size();
    int[] offsets = new int[n + 1];
    Map<Integer, Map<Integer, Double>> byRow = new TreeMap<>();
    for (int i = 0; i < n; i++) {
      byRow.put(i, new TreeMap<>());
    }
    for (QuadraticExpression.QuadraticTerm term : quadraticObjective.getQuadraticTerms()) {
      byRow
          .get(term.getFirst().getIndex())
          .merge(term.getSecond().getIndex(), term.getCoefficient(), Double::sum);
    }
    int nnz = 0;
    for (int row = 0; row < n; row++) {
      offsets[row] = nnz;
      nnz += byRow.get(row).size();
    }
    offsets[n] = nnz;
    int[] columns = new int[nnz];
    double[] coefficients = new double[nnz];
    int position = 0;
    for (int row = 0; row < n; row++) {
      for (Map.Entry<Integer, Double> entry : byRow.get(row).entrySet()) {
        columns[position] = entry.getKey();
        coefficients[position++] = entry.getValue();
      }
    }
    return new CSRMatrix(coefficients, columns, offsets);
  }

  private void populateSolution(Solution solution) {
    resetSolvedValues();
    solved = true;
    status = solution.getTerminationStatus();
    solveTime = solution.getSolveTime();

    double[] primal = solution.getPrimalSolution();
    if (primal.length > 0) {
      for (int i = 0; i < variables.size(); i++) {
        variables.get(i).setValue(primal[i]);
      }
    }
    if (!solution.isMIP()) {
      double[] reducedCosts = solution.getReducedCost();
      if (reducedCosts.length > 0) {
        for (int i = 0; i < variables.size(); i++) {
          variables.get(i).setReducedCost(reducedCosts[i]);
        }
      }
      double[] dual = solution.getDualSolution();
      int linearRow = 0;
      for (Constraint constraint : constraints) {
        if (!constraint.isQuadratic()) {
          if (dual.length > linearRow) {
            constraint.setDualValue(dual[linearRow]);
          }
          linearRow++;
        }
      }
    }
    for (Constraint constraint : constraints) {
      constraint.setSlack(constraint.computeSlack());
    }
    objectiveValue = solution.getPrimalObjective();
  }

  private void addMIPStarts(SolverSettings settings) {
    if (!isMIP()) {
      return;
    }
    double[] starts = new double[variables.size()];
    boolean any = false;
    for (Variable variable : variables) {
      starts[variable.getIndex()] = variable.getMIPStart();
      any |= !Double.isNaN(variable.getMIPStart());
    }
    if (any) {
      settings.addMIPStart(starts);
    }
  }

  private double[] objectiveCoefficients() {
    double[] coefficients = new double[variables.size()];
    for (Variable variable : variables) {
      coefficients[variable.getIndex()] = variable.getObjectiveCoefficient();
    }
    return coefficients;
  }

  /**
   * A variable carries only its index, and the matrix is built from those indices, so a variable
   * from another problem would be read as whichever variable holds that index here and would
   * silently solve a different model.
   */
  private void requireOwnedVariables(Constraint constraint) {
    LinearExpression linear = constraint.linearExpressionView();
    for (int i = 0; i < linear.termCount(); i++) {
      requireOwnedVariable(linear.variableAt(i));
    }
    if (constraint.isQuadratic()) {
      for (QuadraticExpression.QuadraticTerm term :
          constraint.getQuadraticExpression().getQuadraticTerms()) {
        requireOwnedVariable(term.getFirst());
        requireOwnedVariable(term.getSecond());
      }
    }
  }

  private void requireOwnedVariable(Variable variable) {
    int index = variable.getIndex();
    if (index < 0 || index >= variables.size() || variables.get(index) != variable) {
      throw new IllegalArgumentException(
          "Constraint variable '"
              + variable.getVariableName()
              + "' does not belong to this problem");
    }
  }

  private void requireOwnedObjectiveVariables(
      LinearExpression linear, QuadraticExpression quadratic) {
    for (int i = 0; i < linear.termCount(); i++) {
      requireOwnedObjectiveVariable(linear.variableAt(i));
    }
    if (quadratic != null) {
      for (QuadraticExpression.QuadraticTerm term : quadratic.getQuadraticTerms()) {
        requireOwnedObjectiveVariable(term.getFirst());
        requireOwnedObjectiveVariable(term.getSecond());
      }
    }
  }

  private void requireOwnedObjectiveVariable(Variable variable) {
    int index = variable.getIndex();
    if (index < 0 || index >= variables.size() || variables.get(index) != variable) {
      throw new IllegalArgumentException("Objective variable does not belong to this problem");
    }
  }

  private void syncVariableObjectiveCoefficients(LinearExpression expression) {
    for (Variable variable : variables) {
      variable.setObjectiveCoefficient(0.0);
    }
    for (int i = 0; i < expression.termCount(); i++) {
      expression.variableAt(i).setObjectiveCoefficient(expression.coefficientAt(i));
    }
  }

  private LinearExpression objectiveFromVariableCoefficients(double constant) {
    LinearExpression expression = LinearExpression.ofConstant(constant);
    for (Variable variable : variables) {
      if (variable.getObjectiveCoefficient() != 0.0) {
        expression.addTerm(variable, variable.getObjectiveCoefficient());
      }
    }
    return expression;
  }

  private static Constraint constraintFromNativeBounds(
      LinearExpression expression,
      ConstraintSense sense,
      double rhs,
      double[] constraintLowerBounds,
      double[] constraintUpperBounds,
      int row) {
    if (constraintLowerBounds.length > row && constraintUpperBounds.length > row) {
      double lowerBound = constraintLowerBounds[row];
      double upperBound = constraintUpperBounds[row];
      boolean hasLowerBound = !Double.isInfinite(lowerBound);
      boolean hasUpperBound = !Double.isInfinite(upperBound);
      if (hasLowerBound && hasUpperBound) {
        if (Double.compare(lowerBound, upperBound) == 0) {
          return expression.eq(lowerBound);
        }
        throw new IllegalArgumentException(
            "Ranged constraints are not supported by Problem.read: row "
                + row
                + " has lower bound "
                + lowerBound
                + " and upper bound "
                + upperBound);
      }
      if (hasLowerBound) {
        return expression.ge(lowerBound);
      }
      if (hasUpperBound) {
        return expression.le(upperBound);
      }
    }

    if (sense == null) {
      throw new IllegalStateException(
          "Native constraint row " + row + " does not provide bounds or a constraint sense");
    }
    switch (sense) {
      case LE:
        return expression.le(rhs);
      case GE:
        return expression.ge(rhs);
      case EQ:
        return expression.eq(rhs);
      default:
        throw new IllegalStateException("Unsupported sense " + sense);
    }
  }

  private MatrixBuild buildLinearConstraintMatrix() {
    List<Constraint> linearConstraints = constraints;
    if (quadraticConstraintCount > 0) {
      linearConstraints = new ArrayList<>(constraints.size() - quadraticConstraintCount);
      for (Constraint constraint : constraints) {
        if (!constraint.isQuadratic()) {
          linearConstraints.add(constraint);
        }
      }
    }

    int rows = linearConstraints.size();
    int[] rowOffsets = new int[rows + 1];
    int[] columnIndices = new int[linearNonzeros];
    double[] values = new double[linearNonzeros];
    byte[] senses = new byte[rows];
    double[] rhs = new double[rows];

    int position = 0;
    for (int row = 0; row < rows; row++) {
      Constraint constraint = linearConstraints.get(row);
      rowOffsets[row] = position;
      LinearExpression linear = constraint.linearExpressionView();
      int terms = linear.termCount();
      for (int i = 0; i < terms; i++) {
        columnIndices[position] = linear.variableAt(i).getIndex();
        values[position] = linear.coefficientAt(i);
        position++;
      }
      senses[row] = constraint.getSense().nativeValue();
      rhs[row] = constraint.getRHS();
    }
    rowOffsets[rows] = position;
    return new MatrixBuild(
        CSRMatrix.adopt(values, columnIndices, rowOffsets), linearConstraints, senses, rhs);
  }

  private static final class MatrixBuild {
    private final CSRMatrix matrix;
    private final List<Constraint> linearConstraints;
    private final byte[] constraintSense;
    private final double[] rhs;

    private MatrixBuild(
        CSRMatrix matrix, List<Constraint> linearConstraints, byte[] constraintSense, double[] rhs) {
      this.matrix = matrix;
      this.linearConstraints = linearConstraints;
      this.constraintSense = constraintSense;
      this.rhs = rhs;
    }
  }
}
