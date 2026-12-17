===================================
Convex Optimization API Reference
===================================

The Java LP/QP/QCQP/SOCP bindings are in the package
``com.nvidia.cuopt.mathematicaloptimization``. The public API is documented below by
role. Expressions and comparisons are formed through fluent methods. MIP is
documented separately in :doc:`../mip/index`.

High-Level Problem
------------------

``Problem`` is the recommended entry point for problems built in Java.

.. list-table:: ``Problem``
   :header-rows: 1
   :widths: 28 72

   * - API
     - Description
   * - ``new Problem()`` / ``new Problem(String name)``
     - Create an empty problem, optionally with a name.
   * - ``addVariable(...)``
     - Add a variable with lower/upper bounds, objective coefficient, variable type, and name.
   * - ``addVariables(double[], double[], double[], VariableType[], String[])``
     - Add many variables at once from arrays. See :ref:`java-bulk-building`.
   * - ``addConstraint(Constraint, String name)``
     - Add a linear or quadratic constraint.
   * - ``addConstraints(LinearExpression[], ConstraintSense[], double[], String[])``
     - Add many linear constraints at once. See :ref:`java-bulk-building`.
   * - ``setObjective(LinearExpression, ObjectiveSense)``
     - Set a linear objective.
   * - ``setObjective(QuadraticExpression, ObjectiveSense)``
     - Set a quadratic objective with optional linear and constant terms.
   * - ``setObjectiveSense(ObjectiveSense)``
     - Set minimize or maximize without changing the coefficients, for example when the
       objective was given as the variables were added.
   * - ``solve()`` / ``solve(SolverSettings)``
     - Solve the problem and return a ``Solution``.
   * - ``getConstraintMatrix()`` / ``getQuadraticObjectiveMatrix()``
     - Inspect the linear constraint matrix, or the quadratic objective matrix Q, in CSR form.
   * - ``fromIncumbent(double[], Variable...)``
     - Static. Read the given variables out of an array in variable-index order, returning
       their values in the order asked for.
   * - ``read(String)`` / ``write(String)``
     - Load a problem, choosing the parser from the file extension, or write one as MPS.
       A fixed-format MPS overload of ``read`` accepts a boolean flag.

``Problem`` also exposes ``getVariables``, ``getVariable``, ``getConstraints``,
``getConstraint``, ``getNumVariables``, ``getNumConstraints``,
``getNumNonZeros``, ``isMIP``, ``getStatus``, ``getObjective``,
``getObjectiveValue``, and ``getSolveTime``. ``getObjective`` returns the linear
part of the objective; the quadratic part, when there is one, is available as a
matrix from ``getQuadraticObjectiveMatrix``.

``CSRMatrix`` takes ``values``, ``columnIndices``, and ``rowOffsets`` in the
same order used by cuOpt CSR arrays. The arrays are available through
``getValues``, ``getColumnIndices``, and ``getRowOffsets``.

Variables, Expressions, and Constraints
----------------------------------------

``Variable`` stores the problem index, bounds, objective coefficient, type,
name, solved value, reduced cost, and optional MIP start. Its mutable methods
return the variable so calls can be chained:

.. code-block:: java

   Variable x = problem.addVariable(
       0.0, Double.POSITIVE_INFINITY, 1.0,
       VariableType.CONTINUOUS, "x");
   x.setUpperBound(100.0).setObjectiveCoefficient(2.0);

``LinearExpression`` supports ``of``, ``ofConstant``, ``plus``, ``minus``,
``times``, ``dividedBy``, ``constant``, and the comparison methods ``le``,
``ge``, and ``eq``. Comparisons return a ``Constraint``. These operations
return a new expression and leave the original unchanged. To build an
expression with many terms, use the in-place methods described in
:ref:`java-bulk-building`.

``QuadraticExpression`` supports quadratic terms through
``QuadraticExpression.of(first, second, coefficient)`` and the same fluent
arithmetic pattern. It can also contain linear and constant terms. Its
``le`` and ``ge`` methods return quadratic constraints. It does not expose an
``eq`` method because equality quadratic constraints are not supported.

The enums used in problem construction are:

* ``ObjectiveSense.MINIMIZE`` and ``ObjectiveSense.MAXIMIZE``;
* ``ConstraintSense.LE``, ``ConstraintSense.GE``, and ``ConstraintSense.EQ``;
* ``VariableType.CONTINUOUS``, ``VariableType.INTEGER``, and
  ``VariableType.SEMI_CONTINUOUS``.

``Constraint`` provides ``getSense``, ``getRHS``, ``getCoefficient``,
``getLinearExpression``, ``getQuadraticExpression``, ``isQuadratic``,
``getSlack``, and ``getDualValue``.

.. _java-bulk-building:

Building Large Models
---------------------

``plus`` and ``minus`` copy the whole expression on every call, so summing many
terms with them takes time proportional to the square of the number of terms. For
large models, use the in-place methods on ``LinearExpression`` and the bulk
methods on ``Problem``. A constraint takes its own copy of its expression when it
is created, so the same ``LinearExpression`` object can be reused to build the
next constraint without affecting the ones already created.

``LinearExpression``
~~~~~~~~~~~~~~~~~~~~

The in-place methods change the expression they are called on, unlike ``plus``
and ``minus``, and return it so calls can be chained.

``addTerm``
^^^^^^^^^^^

.. code-block:: java

   LinearExpression addTerm(Variable variable, double coefficient)

Adds ``coefficient * variable`` to the expression and returns the expression.
If the variable is already in the expression, the coefficients are summed.

Example:

.. code-block:: java

   LinearExpression e = new LinearExpression();
   e.addTerm(x, 2.0).addTerm(y, 3.0).addTerm(x, 1.0);   // 3x + 3y

``addTerms``
^^^^^^^^^^^^

.. code-block:: java

   LinearExpression addTerms(Variable[] variables, double[] coefficients)

Adds ``coefficients[i] * variables[i]`` for every ``i`` and returns the
expression. Throws ``IllegalArgumentException`` if the two arrays have different
lengths.

Example:

.. code-block:: java

   LinearExpression e = new LinearExpression()
       .addTerms(new Variable[] {x, y, z}, new double[] {1.0, 2.0, 3.0});   // x + 2y + 3z

``addConstant``
^^^^^^^^^^^^^^^

.. code-block:: java

   LinearExpression addConstant(double value)

Adds ``value`` to the constant term of the expression and returns the
expression. In a constraint, the constant moves to the right-hand side.

Example:

.. code-block:: java

   LinearExpression e = LinearExpression.of(x).addConstant(5.0);   // x + 5
   problem.addConstraint(e.le(100.0), "cap");                      // x <= 95

``Problem``
~~~~~~~~~~~

``addVariables``
^^^^^^^^^^^^^^^^

.. code-block:: java

   Variable[] addVariables(
       double[] lowerBounds,
       double[] upperBounds,
       double[] objectiveCoefficients,
       VariableType[] types,
       String[] names)

Creates one variable per array entry and returns them in index order. The
number of variables is the length of the arrays. The first new variable gets the
next free index, so ``addVariables`` and ``addVariable`` can be mixed and share
one index space.

Any array can be ``null`` to use the default, but at least one must be given:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Argument
     - Default when ``null``
   * - ``lowerBounds``
     - ``0.0``
   * - ``upperBounds``
     - ``+infinity``
   * - ``objectiveCoefficients``
     - ``0.0``
   * - ``types``
     - ``VariableType.CONTINUOUS``
   * - ``names``
     - empty names

Names are only passed to the solver when at least one is non-empty, so a model
with no names costs nothing for them.

Throws ``IllegalArgumentException`` if the arrays given do not all have the same
length, or if every array is ``null`` so that the number of variables cannot be
determined. The problem is not changed in that case.

Example:

.. code-block:: java

   Variable[] x = problem.addVariables(
       null,                              // lower bounds: default 0
       new double[] {10, 10, 10},         // upper bounds
       new double[] {1, 2, 3},            // objective coefficients
       null,                              // types: default CONTINUOUS
       new String[] {"a", "b", "c"});

``addConstraints``
^^^^^^^^^^^^^^^^^^

.. code-block:: java

   Constraint[] addConstraints(
       LinearExpression[] expressions,
       ConstraintSense[] senses,
       double[] rhs,
       String[] names)

Creates one linear constraint per expression and returns them in the same
order. Constraint ``i`` is ``expressions[i] senses[i] rhs[i]``. A constant term
in an expression moves to the right-hand side, as it does for a single
``addConstraint``. ``names`` can be ``null`` for empty names. Each constraint
takes its own copy of its expression, so the expression objects can be reused
afterwards.

The call is all or nothing. It throws ``IllegalArgumentException`` and adds no
constraints if:

* ``senses``, ``rhs``, or a non-null ``names`` does not have the same length as
  ``expressions``;
* an expression is ``null``; or
* an expression uses a variable that does not belong to this problem.

Example:

.. code-block:: java

   Variable[] x = problem.addVariables(null, null, new double[3], null, null);
   problem.addConstraints(
       new LinearExpression[] {
         new LinearExpression().addTerm(x[0], 1.0).addTerm(x[1], 2.0),   // x0 + 2*x1 <= 10
         new LinearExpression().addTerm(x[2], 3.0)                       // 3*x2 >= 1
       },
       new ConstraintSense[] {ConstraintSense.LE, ConstraintSense.GE},
       new double[] {10.0, 1.0},
       null);

``setObjectiveSense``
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: java

   Problem setObjectiveSense(ObjectiveSense sense)

Sets whether the objective is minimized or maximized and leaves the coefficients
unchanged. Use it when the objective coefficients were given as the variables
were added (``addVariable`` or ``addVariables``), which always minimizes until
the sense is set. ``setObjective`` also sets the sense, but it replaces all
coefficients. Returns the problem so calls can be chained, and throws
``NullPointerException`` for a null sense.

Example:

.. code-block:: java

   Variable[] x = problem.addVariables(null, null, new double[] {1, 2}, null, null);
   problem.setObjectiveSense(ObjectiveSense.MAXIMIZE);   // maximize x0 + 2*x1

``Solution``
~~~~~~~~~~~~

These getters return results as arrays. The same values are also available on
the ``Variable`` and ``Constraint`` objects after a solve.

``getPrimalSolution``
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: java

   double[] getPrimalSolution(Variable[] variables)

Returns the value of each given variable, in the order given, so you do not need
to know the order in which variables were created. Returns an empty array when
the problem is infeasible. Throws ``IllegalArgumentException`` if an
entry is null or its index is outside the solved problem. A variable carries no
link to its problem, so a variable from another problem whose index is in range
cannot be detected.

Example:

.. code-block:: java

   try (Solution solution = problem.solve()) {
     double[] ab = solution.getPrimalSolution(new Variable[] {b, a});   // ab[0] is b, ab[1] is a
   }

``getDualSolution``
^^^^^^^^^^^^^^^^^^^

.. code-block:: java

   double[] getDualSolution(Constraint[] constraints)

Returns the dual value of each given constraint, in the order given. For LP
solutions only; throws ``IllegalStateException`` for a MIP
solution and ``IllegalArgumentException`` for a null entry or an index outside
the solved problem.

Example:

.. code-block:: java

   double[] mine = solution.getDualSolution(new Constraint[] {capacity, demand});

``getReducedCost``
^^^^^^^^^^^^^^^^^^

.. code-block:: java

   double[] getReducedCost(Variable[] variables)

Returns the reduced cost of each given variable, in the order given. For LP
solutions only; throws ``IllegalStateException`` for a MIP
solution and ``IllegalArgumentException`` for a null entry or an index outside
the solved problem.

Example:

.. code-block:: java

   double[] forTheseVars = solution.getReducedCost(new Variable[] {b, a});

Objective coefficients
~~~~~~~~~~~~~~~~~~~~~~

A variable's objective coefficient is the single source of the linear
objective. ``setObjective`` copies the coefficients of the expression onto the
variables and stores its constant. Changing a coefficient with
``Variable.setObjectiveCoefficient``, or adding a variable with a coefficient,
after ``setObjective`` takes effect on the next solve. ``getObjective`` returns
a new expression built from the current coefficients.

Solver Settings
---------------

``SolverSettings`` owns native solver configuration and implements
``AutoCloseable``. Settings can be set with the overloaded
``setSetting`` methods for ``String``, ``int``, ``double``, and ``boolean``
values. Use ``getSetting`` or ``getSettingAsString`` for the native string
representation. The ``getSetting(name, type)`` overload provides a typed
``Boolean``, ``Integer``, ``Double``, or ``String`` result, for example
``getSetting(CuOptConstants.CUOPT_TIME_LIMIT, Double.class)``.

The settings API also includes the static setting accessors and ``setOptimalityTolerance``.

Setting names are the ``CuOptConstants.CUOPT_*`` constants. Defaults and ranges are in
:doc:`Convex Optimization Settings <../../convex-settings>` and
:doc:`MIP Settings <../../mip-settings>`.

``SolverMethod`` includes ``PDLP``, ``DUAL_SIMPLEX``, ``BARRIER``,
``CONCURRENT``, ``PRIMAL_SIMPLEX`` and ``UNSET``. ``UNSET`` is also what an
unrecognized native method value maps to. ``PDLPSolverMode`` exposes the supported PDLP solver modes.

Solutions and Statistics
------------------------

``Solution`` implements ``AutoCloseable`` and exposes:

* ``getPrimalObjective`` and ``getDualObjective``;
* ``getTerminationStatus``;
* ``getErrorStatus`` and ``getErrorMessage``.

Solution values are populated on the ``Problem`` after each solve and read from
the model with ``Variable.getValue`` and ``Variable.getReducedCost`` for
variables, and ``Constraint.getDualValue`` and ``Constraint.getSlack`` for
constraints. They can also be read as arrays from the ``Solution`` with
``getPrimalSolution``, ``getDualSolution``, and ``getReducedCost``, described in
:ref:`java-bulk-building`.

Solver statistics are read as scalar solution attributes through
``getIntAttribute`` and ``getFloatAttribute``, selected by a
``CuOptConstants.CUOPT_SOLUTION_ATTR_*`` value, so a statistic added later
becomes a new constant rather than a new method.

.. code-block:: java

   double gap = solution.getFloatAttribute(
       CuOptConstants.CUOPT_SOLUTION_ATTR_LP_GAP);
   int iterations = solution.getIntAttribute(
       CuOptConstants.CUOPT_SOLUTION_ATTR_LP_NUM_ITERATIONS);

This depends on the class of problem that produced the solution. A selector
that does not apply, or that does not have the requested value type, raises
``CuOptException``.

Reading and Writing Problems
----------------------------

``Problem.read`` loads a problem, choosing the parser from the file extension:
``.mps``, ``.qps`` and ``.lp`` are recognised, along with their ``.gz``,
``.bz2`` and ``.lz4`` variants. A Boolean overload forces fixed-format MPS.

``Problem.write`` writes MPS, which is the only format the engine can write, so
the path must end in ``.mps`` or ``.qps``.

Errors
------

Native failures are reported as ``CuOptException`` with a cuOpt status code
available through ``getStatusCode``. Reading a field that does not apply to
the class of problem that produced the solution raises
``IllegalStateException``.
