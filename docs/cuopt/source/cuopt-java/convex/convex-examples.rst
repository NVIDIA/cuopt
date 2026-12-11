============================
Convex Optimization Examples
============================

These examples show the Java modeling patterns for LP and QP problems. They
assume the Java module has been compiled as described in
:doc:`../quick-start` and that the application can load ``libcuopt_jni``.

Simple Linear Programming
--------------------------

The high-level API uses fluent expressions and explicit comparison methods.

:download:`SimpleLp.java <examples/SimpleLp.java>`

.. literalinclude:: examples/SimpleLp.java
   :language: java
   :linenos:

Example Response:

.. code-block:: text

   Status: OPTIMAL
   x = 0.0
   y = 10.0
   Objective = 10.0

``Problem.solve`` populates the ``Variable`` and ``Constraint`` objects after
the solve. The solution object remains available for detailed native results
and statistics.

Simple Quadratic Programming
-----------------------------

Quadratic objectives combine quadratic, linear, and constant terms:

:download:`SimpleQp.java <examples/SimpleQp.java>`

.. literalinclude:: examples/SimpleQp.java
   :language: java
   :linenos:

Example Response:

.. code-block:: text

   x = 0.5
   y = 0.5
   Objective = -0.5

For QP solutions, ``getDualObjective`` is available when the solver returns it,
and variable and constraint values are read from the model through
``Variable.getValue``, ``Variable.getReducedCost``, and
``Constraint.getDualValue``.

Building Models from Arrays
---------------------------

When the data is already in array form, create the variables and constraints
in bulk instead of one object at a time. ``addVariables`` takes optional
per-variable arrays (``null`` means the default), and ``addConstraints`` takes
one ``LinearExpression`` per constraint together with its sense and right-hand
side. Results can be read back as arrays from the ``Solution``. See
:ref:`java-bulk-building` for the full description of each method.

:download:`BulkTransportation.java <examples/BulkTransportation.java>`

.. literalinclude:: examples/BulkTransportation.java
   :language: java
   :linenos:

Example Response:

.. code-block:: text

   Status: OPTIMAL
   Total cost = 400.0
   ship_0_0 = 30.0
   ship_1_1 = 35.0
   ship_1_2 = 25.0

``getPrimalSolution`` takes the variables you want and returns their values in that order.
``getDualSolution`` and ``getReducedCost`` are available for LP solutions and
throw ``IllegalStateException`` for MIP solutions.

Building Large Expressions in Place
-----------------------------------

``plus`` and ``minus`` return a new expression, so chaining them over many
terms copies the expression each time. For an expression with many terms, fill
it with ``addTerm``, ``addTerms``, and ``addConstant``, which update the
expression in place:

:download:`InPlaceExpressions.java <examples/InPlaceExpressions.java>`

.. literalinclude:: examples/InPlaceExpressions.java
   :language: java
   :linenos:

Example Response (build time varies by machine):

.. code-block:: text

   Built 20000 variables in 48 ms
   Status: OPTIMAL
   Expected return = 0.058749
   Constant in objective = 0.0

An objective is copied onto the variables when it is set, so changing the
expression afterwards does not change the problem. A constraint refers to the
expression it was created from instead of copying it, so changing that
expression after creating the constraint is an error: the next solve (or
``getConstraintMatrix``) throws ``IllegalStateException`` naming the constraint.
Finish an expression before calling ``le``, ``ge`` or ``eq``, and build a new
expression for each constraint.

Re-solving After Changing the Objective
---------------------------------------

A variable's objective coefficient is the single source of the linear
objective. Changing it after ``setObjective``, or adding a variable with a
coefficient after ``setObjective``, takes effect on the next solve:

:download:`ResolveWithNewCosts.java <examples/ResolveWithNewCosts.java>`

.. literalinclude:: examples/ResolveWithNewCosts.java
   :language: java
   :linenos:

Example Response:

.. code-block:: text

   First solve:  objective = 200.0
     a = 0.0
     b = 40.0
     c = 0.0
   After raising a's profit: objective = 426.66666666666663
     a = 40.0
     b = 13.333333333333334
     c = 0.0
   After adding d: objective = 626.6666666666666
     a = 40.0
     b = 13.333333333333334
     c = 0.0
     d = 25.0

Quadratic Constraints
---------------------

Quadratic constraints can be added directly to a ``Problem``. As of this
writing, ``cuOptCreateProblem`` requires at least one linear constraint row,
so a purely quadratically-constrained model needs a (possibly non-binding)
linear constraint too:

:download:`QuadraticConstraint.java <examples/QuadraticConstraint.java>`

.. literalinclude:: examples/QuadraticConstraint.java
   :language: java
   :linenos:

Only ``LE`` and ``GE`` quadratic constraints are supported;
``QuadraticExpression`` does not expose an ``eq`` method.

Reading and Writing MPS/QPS
---------------------------

``Problem`` exposes both extension-dispatch and direct MPS entry points:

:download:`MpsRoundtrip.java <examples/MpsRoundtrip.java>` and
:download:`sample.mps <examples/sample.mps>`

.. literalinclude:: examples/MpsRoundtrip.java
   :language: java
   :linenos:

Example Response:

.. code-block:: text

   Variables: 2

Fixed-format parsing is also available:

.. code-block:: java

   try (Problem fixed = Problem.read("fixed-format.mps", true)) {
     // Use fixed-format parsing explicitly.
   }

Parsing failures are reported as ``CuOptException`` with the cuOpt status code
available from ``getStatusCode``.
