/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import com.nvidia.cuopt.mathematicaloptimization.*;

/**
 * Solves a model, changes objective coefficients, and solves again. A variable's objective
 * coefficient is the single source of the objective, so changes made after setObjective, and
 * variables added later, take effect on the next solve.
 */
public class ResolveWithNewCosts {
  public static void main(String[] args) throws Exception {
    try (Problem problem = new Problem("resolve")) {
      Variable[] product =
          problem.addVariables(
              3, null, new double[] {40, 40, 40}, null, null, new String[] {"a", "b", "c"});
      problem.addConstraint(
          new LinearExpression().addTerms(product, new double[] {2, 3, 4}).le(120), "hours");
      problem.setObjective(
          new LinearExpression().addTerms(product, new double[] {3, 5, 6}),
          ObjectiveSense.MAXIMIZE);

      try (Solution first = problem.solve()) {
        System.out.println("First solve:  objective = " + first.getPrimalObjective());
        print(product);
      }

      // Product a becomes more profitable.
      product[0].setObjectiveCoefficient(9.0);
      try (Solution second = problem.solve()) {
        System.out.println("After raising a's profit: objective = " + second.getPrimalObjective());
        print(product);
      }

      // A new product, added after setObjective, with its own profit. It counts in the next solve.
      Variable d = problem.addVariable(0.0, 25.0, 8.0, VariableType.CONTINUOUS, "d");
      try (Solution third = problem.solve()) {
        System.out.println("After adding d: objective = " + third.getPrimalObjective());
        print(product);
        System.out.println("  d = " + d.getValue());
      }
    }
  }

  private static void print(Variable[] variables) {
    for (Variable v : variables) {
      System.out.println("  " + v.getVariableName() + " = " + v.getValue());
    }
  }
}
