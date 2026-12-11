/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import com.nvidia.cuopt.mathematicaloptimization.*;

/**
 * Builds a large model with in-place expressions. A budget constraint and the objective each
 * touch every asset, so they are filled term by term with addTerm instead of chaining plus, which
 * would copy the whole expression on every call.
 */
public class InPlaceExpressions {
  public static void main(String[] args) throws Exception {
    int assets = 20000;
    java.util.Random random = new java.util.Random(7);

    try (Problem problem = new Problem("allocation")) {
      Variable[] weight = new Variable[assets];
      LinearExpression expectedReturn = new LinearExpression();
      LinearExpression budget = new LinearExpression();
      long start = System.nanoTime();
      for (int i = 0; i < assets; i++) {
        // Each asset can hold at most 0.1% of the budget.
        weight[i] =
            problem.addVariable(0.0, 0.001, 0.0, VariableType.CONTINUOUS, "w" + i);
        expectedReturn.addTerm(weight[i], 0.01 + 0.05 * random.nextDouble());
        budget.addTerm(weight[i], 1.0);
      }

      problem.addConstraint(budget.le(1.0), "budget");
      problem.setObjective(expectedReturn, ObjectiveSense.MAXIMIZE);

      // The objective is copied onto the variables, so editing it afterwards changes nothing.
      // A constraint's expression must not be edited once the constraint is created.
      expectedReturn.addConstant(1000.0);

      double buildMillis = (System.nanoTime() - start) / 1e6;
      System.out.printf("Built %d variables in %.0f ms%n", assets, buildMillis);

      try (Solution solution = problem.solve()) {
        System.out.println("Status: " + solution.getTerminationStatus());
        System.out.printf("Expected return = %.6f%n", solution.getPrimalObjective());
        System.out.println("Constant in objective = " + problem.getObjectiveConstant());
      }
    }
  }
}
