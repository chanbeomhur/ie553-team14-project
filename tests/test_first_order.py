"""Numerical checks for first-order methods and CPU-time measurement."""

import unittest
from itertools import count
from time import perf_counter

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from benchmark_metrics import measure_targets
from optimization.algorithm1 import Algorithm1Config, Algorithm1Solver
from optimization.first_order import (
    FirstOrderConfig,
    FISTASolver,
    ProximalGradientSolver,
)
from optimization.objective import (
    CompositeProblem,
    L1Penalty,
    LogisticLoss,
    WeightedGramCurvature,
)
from optimization.results import IterationRecord, SolverResult
from optimization.subproblem import L1CoordinateGradientDescent, QuadraticSubproblem


class FirstOrderTests(unittest.TestCase):
    def setUp(self):
        self.features = csr_matrix([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])

        loss = LogisticLoss(self.features, np.array([1.0, 1.0, -1.0, -1.0]))

        self.problem = CompositeProblem(loss, L1Penalty(0.05))

    def test_solvers_reach_known_logistic_solution(self):
        optimum = np.full(2, np.log(9))

        for solver_type in (ProximalGradientSolver, FISTASolver):
            with self.subTest(solver=solver_type.__name__):
                solution = solver_type(FirstOrderConfig()).solve(
                    self.problem, [0.0, 0.0]
                )

                self.assertEqual(solution.status, "converged")

                self.assertTrue(
                    any(record.backtracks for record in solution.records[1:])
                )

                self.assertLessEqual(self.problem.residual(solution.solution), 1e-8)

                assert_allclose(solution.solution, optimum, atol=3e-7)

    def test_expired_deadline_prevents_outer_updates(self):
        solver = FISTASolver(FirstOrderConfig())

        newton = Algorithm1Solver(
            L1CoordinateGradientDescent(self.features), Algorithm1Config()
        )

        for method in (solver, newton):
            result = method.solve(self.problem, [0.0, 0.0], deadline=perf_counter() - 1)

            self.assertEqual(result.status, "time_limit")
            self.assertEqual(len(result.records), 1)
            assert_allclose(result.solution, [0.0, 0.0])

    def test_pgm_without_iteration_cap_still_obeys_deadline(self):
        capped = ProximalGradientSolver(
            FirstOrderConfig(initial_lipschitz=1.0, max_iterations=1)
        )

        unlimited = ProximalGradientSolver(
            FirstOrderConfig(initial_lipschitz=1.0, max_iterations=None)
        )

        self.assertEqual(capped.solve(self.problem, [0.0, 0.0]).status, "outer_limit")

        ticks = count()

        timed = unlimited.solve(
            self.problem, [0.0, 0.0], start_time=0, deadline=10, clock=ticks.__next__
        )

        self.assertEqual(timed.status, "time_limit")
        self.assertGreater(timed.records[-1].iteration, 1)

        self.assertEqual(unlimited.solve(self.problem, [0.0, 0.0]).status, "converged")

    def test_expired_inner_deadline_does_not_count_an_inner_iteration(self):
        model = QuadraticSubproblem(
            np.zeros(2),
            np.array([-1.0, -1.0]),
            WeightedGramCurvature(self.features, np.ones(4)),
            0.1,
            L1Penalty(0.1),
        )

        result = L1CoordinateGradientDescent(self.features).solve(
            model, 1e-9, 10, deadline=perf_counter() - 1
        )

        self.assertEqual(result.status, "time_limit")
        self.assertEqual(result.inner_iterations, 0)

    def test_clock_is_shared_with_the_second_order_subproblem(self):
        ticks = count()

        solver = Algorithm1Solver(
            L1CoordinateGradientDescent(self.features), Algorithm1Config()
        )

        result = solver.solve(
            self.problem, [0.0, 0.0], start_time=0, deadline=3, clock=ticks.__next__
        )

        self.assertEqual(result.status, "time_limit")

        self.assertEqual(result.failed_iteration["inner_iterations"], 0)

        self.assertEqual(result.failed_iteration["inner_elapsed_s"], 2)


class BenchmarkMetricTests(unittest.TestCase):
    def test_first_residual_tolerance_attainment_within_cpu_limit(self):
        records = [
            IterationRecord(0, 1.0, 0.1, 0.01),
            IterationRecord(1, 0.7, 1e-4, 5.0, inner_iterations=3),
            IterationRecord(2, 0.6, 1e-8, 100.1, inner_iterations=8),
        ]

        result = SolverResult(np.zeros(2), records, "converged", 100.12, None)

        observations = measure_targets(result, ("1e-3", "1e-4", "1e-8"), 100.0)

        self.assertEqual(observations["1e-3"], observations["1e-4"])

        self.assertEqual(observations["1e-4"]["cpu_time_s"], 5.0)

        self.assertEqual(observations["1e-4"]["inner_iterations"], 3)

        self.assertEqual(observations["1e-8"]["status"], "time_limit")

        self.assertIsNone(observations["1e-8"]["cpu_time_s"])


if __name__ == "__main__":
    unittest.main()
