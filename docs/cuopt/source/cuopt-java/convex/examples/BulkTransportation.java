/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import com.nvidia.cuopt.mathematicaloptimization.*;

/**
 * A transportation problem built from arrays. Two warehouses ship to three stores. The data is
 * already in array form, so the variables and the constraints are created in bulk.
 */
public class BulkTransportation {
  public static void main(String[] args) throws Exception {
    double[] supply = {40, 60};
    double[] demand = {30, 35, 25};
    // cost[w][s]: shipping cost per unit from warehouse w to store s.
    double[][] cost = {{4, 6, 9}, {5, 3, 7}};
    int warehouses = supply.length;
    int stores = demand.length;
    int n = warehouses * stores; // one variable per (warehouse, store) pair: index w * stores + s

    try (Problem problem = new Problem("transportation")) {
      // Variables: shipped quantity, at least 0, with names.
      String[] names = new String[n];
      double[] costs = new double[n];
      for (int w = 0; w < warehouses; w++) {
        for (int s = 0; s < stores; s++) {
          names[w * stores + s] = "ship_" + w + "_" + s;
          costs[w * stores + s] = cost[w][s];
        }
      }
      Variable[] ship = problem.addVariables(n, null, null, costs, null, names);

      // One expression per constraint: a row per warehouse (<= supply), one per store (>= demand).
      int rows = warehouses + stores;
      LinearExpression[] lhs = new LinearExpression[rows];
      ConstraintSense[] senses = new ConstraintSense[rows];
      double[] rhs = new double[rows];
      for (int w = 0; w < warehouses; w++) {
        lhs[w] = new LinearExpression();
        for (int s = 0; s < stores; s++) {
          lhs[w].addTerm(ship[w * stores + s], 1.0);
        }
        senses[w] = ConstraintSense.LE;
        rhs[w] = supply[w];
      }
      for (int s = 0; s < stores; s++) {
        int row = warehouses + s;
        lhs[row] = new LinearExpression();
        for (int w = 0; w < warehouses; w++) {
          lhs[row].addTerm(ship[w * stores + s], 1.0);
        }
        senses[row] = ConstraintSense.GE;
        rhs[row] = demand[s];
      }
      problem.addConstraints(lhs, senses, rhs, null);

      // Minimize total shipping cost.
      problem.setObjective(
          new LinearExpression().addTerms(ship, costs), ObjectiveSense.MINIMIZE);

      try (Solution solution = problem.solve()) {
        System.out.println("Status: " + solution.getTerminationStatus());
        System.out.println("Total cost = " + solution.getPrimalObjective());
        // Values come back in the order of the variables passed in.
        double[] quantity = solution.getPrimalSolution(ship);
        for (int i = 0; i < n; i++) {
          if (quantity[i] > 1e-6) {
            System.out.println(names[i] + " = " + quantity[i]);
          }
        }
      }
    }
  }
}
