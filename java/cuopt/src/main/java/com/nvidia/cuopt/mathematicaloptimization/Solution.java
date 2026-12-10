/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuopt.mathematicaloptimization;

import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

public final class Solution implements AutoCloseable {
  private static final Cleaner CLEANER = Cleaner.create();
  private final NativeHandle nativeHandle;
  private final Cleaner.Cleanable cleanable;
  private final int numVariables;
  private final int numConstraints;
  private final boolean mip;
  private final String[] variableNames;

  Solution(long handle, int numVariables, int numConstraints) {
    this(handle, numVariables, numConstraints, false, new String[0]);
  }

  Solution(
      long handle,
      int numVariables,
      int numConstraints,
      boolean mip,
      String[] variableNames) {
    this.nativeHandle = new NativeHandle(handle);
    this.cleanable = CLEANER.register(this, nativeHandle);
    this.numVariables = numVariables;
    this.numConstraints = numConstraints;
    // Taken from the problem this solution was produced for, so the native layer is not
    // asked a second time.
    this.mip = mip;
    this.variableNames = variableNames == null ? new String[0] : Arrays.copyOf(variableNames, variableNames.length);
  }

  long handle() {
    nativeHandle.requireOpen();
    return nativeHandle.handle;
  }

  public boolean isMIP() {
    return mip;
  }

  /**
   * Primal values in variable-index order. Empty when the problem was found infeasible, since
   * there is then no solution to report.
   */
  public double[] getPrimalSolution() {
    try {
      if (getTerminationStatus() == TerminationStatus.INFEASIBLE) {
        return new double[0];
      }
      return NativeCuOpt.getPrimalSolution(handle(), numVariables);
    } finally {
      Reference.reachabilityFence(this);
    }
  }

  /** Dual values per constraint row (LP only). */
  public double[] getDualSolution() {
    requireLP("getDualSolution");
    try {
      return NativeCuOpt.getDualSolution(handle(), NativeCuOpt.getDualSolutionSize(handle()));
    } finally {
      Reference.reachabilityFence(this);
    }
  }

  /** Reduced costs per variable (LP only). */
  public double[] getReducedCost() {
    requireLP("getReducedCost");
    try {
      return NativeCuOpt.getReducedCosts(handle(), numVariables);
    } finally {
      Reference.reachabilityFence(this);
    }
  }

  /**
   * Primal values of the given variables, in the order given. Empty when the problem was found
   * infeasible. The variables must come from the problem that produced this solution.
   *
   * @throws IllegalArgumentException if an entry is null or its index is outside this solution
   */
  public double[] getPrimalSolution(Variable[] variables) {
    return select(getPrimalSolution(), indices(variables, numVariables, "variable"));
  }

  /**
   * Reduced costs of the given variables, in the order given (LP only). The variables must come
   * from the problem that produced this solution.
   *
   * @throws IllegalArgumentException if an entry is null or its index is outside this solution
   */
  public double[] getReducedCost(Variable[] variables) {
    int[] index = indices(variables, numVariables, "variable");
    return select(getReducedCost(), index);
  }

  /**
   * Dual values of the given constraints, in the order given (LP only). The constraints must come
   * from the problem that produced this solution.
   *
   * @throws IllegalArgumentException if an entry is null or its index is outside this solution
   */
  public double[] getDualSolution(Constraint[] constraints) {
    int[] index = indices(constraints, numConstraints, "constraint");
    return select(getDualSolution(), index);
  }

  private static int[] indices(Object[] items, int limit, String kind) {
    int[] result = new int[items.length];
    for (int i = 0; i < items.length; i++) {
      if (items[i] == null) {
        throw new IllegalArgumentException(kind + " at position " + i + " is null");
      }
      int index =
          items[i] instanceof Variable
              ? ((Variable) items[i]).getIndex()
              : ((Constraint) items[i]).getIndex();
      if (index < 0 || index >= limit) {
        throw new IllegalArgumentException(
            kind + " at position " + i + " does not belong to this solution's problem");
      }
      result[i] = index;
    }
    return result;
  }

  private static double[] select(double[] all, int[] index) {
    if (all.length == 0) {
      return all;
    }
    double[] result = new double[index.length];
    for (int i = 0; i < index.length; i++) {
      result[i] = all[index[i]];
    }
    return result;
  }

  /**
   * Package-private: Problem copies this onto itself after a solve, and Problem.getSolveTime is
   * the public way to read it.
   */
  double getSolveTime() {
    return NativeCuOpt.getSolveTime(handle());
  }

  public double getPrimalObjective() {
    return NativeCuOpt.getObjectiveValue(handle());
  }

  public double getDualObjective() {
    requireLP("getDualObjective");
    return NativeCuOpt.getDualObjectiveValue(handle());
  }

  public TerminationStatus getTerminationStatus() {
    return TerminationStatus.fromNative(NativeCuOpt.getTerminationStatus(handle()));
  }

  public int getErrorStatus() {
    return NativeCuOpt.getErrorStatus(handle());
  }

  public String getErrorMessage() {
    return NativeCuOpt.getErrorString(handle());
  }

  public double getMIPGap() {
    requireMIP("getMIPGap");
    return NativeCuOpt.getMIPGap(handle());
  }

  public double getSolutionBound() {
    requireMIP("getSolutionBound");
    return NativeCuOpt.getSolutionBound(handle());
  }

  @Override
  public void close() {
    cleanable.clean();
  }

  /**
   * Read a scalar integer solution attribute, selected by a
   * {@code CuOptConstants.CUOPT_SOLUTION_ATTR_*} value.
   *
   * <p>Which attributes a solution carries depends on the class of problem that produced it. A
   * selector that does not apply, or that does not have an integer value, raises
   * {@link CuOptException}.
   */
  public int getIntAttribute(int attribute) {
    return NativeCuOpt.getSolutionIntAttribute(handle(), attribute);
  }

  /**
   * Read a scalar floating-point solution attribute, selected by a
   * {@code CuOptConstants.CUOPT_SOLUTION_ATTR_*} value.
   *
   * <p>Which attributes a solution carries depends on the class of problem that produced it. A
   * selector that does not apply, or that does not have a floating-point value, raises
   * {@link CuOptException}.
   */
  public double getFloatAttribute(int attribute) {
    return NativeCuOpt.getSolutionFloatAttribute(handle(), attribute);
  }

  private void requireLP(String method) {
    if (mip) {
      throw new IllegalStateException(method + " is not available for MIP solutions");
    }
  }

  private void requireMIP(String method) {
    if (!mip) {
      throw new IllegalStateException(method + " is not available for LP solutions");
    }
  }

  private static final class NativeHandle implements Runnable {
    private long handle;

    NativeHandle(long handle) {
      this.handle = handle;
    }

    void requireOpen() {
      if (handle == 0) {
        throw new IllegalStateException("Solution is closed");
      }
    }

    @Override
    public void run() {
      if (handle != 0) {
        NativeCuOpt.destroySolution(handle);
        handle = 0;
      }
    }
  }
}
