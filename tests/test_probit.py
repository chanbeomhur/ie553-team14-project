"""Verify probit derivatives, tail stability, and solver compatibility."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from optimization.first_order import (
    FirstOrderConfig,
    FISTASolver,
    ProximalGradientSolver,
)
from optimization.objective import CompositeProblem, L1Penalty, LogisticLoss, ProbitLoss
from optimization.subproblem import L1CoordinateGradientDescent
from paper_tables import SOLVERS


class ProbitLossTests(unittest.TestCase):
    def test_derivatives_match_finite_differences_and_sparse_curvature(self):
        features = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
        labels = np.array([1.0, -1.0, 1.0])
        dense = ProbitLoss(features, labels)
        sparse = ProbitLoss(csr_matrix(features), labels)
        x, direction = np.array([0.1, -0.5]), np.array([0.75, 0.25])
        step = 1e-5

        self.assertAlmostEqual(dense.value(np.zeros(2)), np.log(2.0))
        assert_allclose(dense.value(x), -np.log(ndtr(labels * (features @ x))).mean())
        finite_grad = np.array(
            [
                (dense.value(x + step * axis) - dense.value(x - step * axis))
                / (2 * step)
                for axis in np.eye(2)
            ]
        )
        finite_hvp = (
            dense.grad(x + step * direction) - dense.grad(x - step * direction)
        ) / (2 * step)
        assert_allclose(dense.grad(x), finite_grad, atol=1e-9)
        assert_allclose(dense.hess_vec(x, direction), finite_hvp, atol=1e-9)
        assert_allclose(sparse.grad(x), dense.grad(x))
        assert_allclose(sparse.hess_vec(x, direction), dense.hess_vec(x, direction))

    def test_extreme_margins_have_finite_gradient_and_nonnegative_curvature(self):
        loss = ProbitLoss(np.eye(5, dtype=int), np.ones(5, dtype=int))
        x = np.array([-1_000_000, -128, -64, 0, 128])
        self.assertTrue(np.isfinite(loss.value(x)))
        self.assertTrue(np.all(np.isfinite(loss.grad(x))))
        weights = loss.curvature_at(x).weights * len(x)
        self.assertTrue(np.all((weights >= 0) & (weights <= 1)))
        self.assertAlmostEqual(weights[0], 1.0, places=10)
        self.assertAlmostEqual(weights[3], 2 / np.pi)
        finite_tail = (loss.grad(x + 1e-3) - loss.grad(x - 1e-3)) / 2e-3
        assert_allclose(finite_tail, weights / len(x), atol=3e-8)

    def test_zero_gradient_scale_matches_relative_regularization_diagnostic(self):
        features = np.eye(2)
        labels = np.array([1.0, -1.0])
        initial = np.zeros(2)
        assert_allclose(
            ProbitLoss(features, labels).grad(initial),
            2.0 * np.sqrt(2.0 / np.pi) * LogisticLoss(features, labels).grad(initial),
        )


class ProbitSolverTests(unittest.TestCase):
    def test_all_comparison_settings_solve_the_same_probit_objective(self):
        features = csr_matrix([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        loss = ProbitLoss(features, np.array([1.0, 1.0, -1.0, -1.0]))
        problem = CompositeProblem(loss, L1Penalty(0.05))
        root = brentq(
            lambda z: np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) / ndtr(z) - 0.1, 0, 5
        )
        expected = np.full(2, root)
        solvers = [
            ProximalGradientSolver(FirstOrderConfig()),
            FISTASolver(FirstOrderConfig()),
        ]
        for solver_type, config_type, options in SOLVERS.values():
            solver_config = config_type(tolerance=1e-8, **options)
            solvers.append(
                solver_type(L1CoordinateGradientDescent(features), solver_config)
            )
        for solver in solvers:
            with self.subTest(solver=type(solver).__name__, config=solver.config):
                result = solver.solve(problem, np.zeros(2))
                self.assertEqual(result.status, "converged")
                self.assertLessEqual(problem.residual(result.solution), 1e-8)
                assert_allclose(result.solution, expected, atol=3e-7)


if __name__ == "__main__":
    unittest.main()
