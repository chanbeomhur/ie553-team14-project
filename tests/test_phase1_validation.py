"""Numerical and control-flow checks for the Phase 1 implementation."""

import bz2
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from optimization.algorithm1 import Algorithm1Config, Algorithm1Solver
from optimization.data import LibSVMDatasetLoader
from optimization.objective import (
    CompositeProblem,
    L1Penalty,
    LogisticLoss,
    WeightedGramCurvature,
)
from optimization.subproblem import L1CoordinateGradientDescent, QuadraticSubproblem


class DatasetTests(unittest.TestCase):
    def test_plain_and_bz2_files_match(self):
        content = b"+1 1:3 3:4\n-1 2:0\n"
        with TemporaryDirectory() as directory:
            plain = Path(directory) / "sample"
            compressed = plain.with_suffix(".bz2")
            plain.write_bytes(content)
            compressed.write_bytes(bz2.compress(content))
            for path in (plain, compressed):
                dataset = LibSVMDatasetLoader().load(path)
                assert_allclose(
                    dataset.features.toarray(), [[0.6, 0.0, 0.8], [0.0, 0.0, 0.0]]
                )
                assert_allclose(dataset.labels, [1, -1])
                self.assertEqual(dataset.sha256, hashlib.sha256(content).hexdigest())
                self.assertEqual(dataset.raw_nonzeros, 2)
                self.assertEqual(dataset.zero_rows, 1)

    def test_invalid_label_is_reported(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample"
            path.write_text("0 1:1\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "sample:1: invalid LIBSVM row"):
                LibSVMDatasetLoader().load(path)


class ObjectiveTests(unittest.TestCase):
    def test_logistic_derivatives_and_sparse_parity(self):
        features = np.array([[1.0, 2.0], [-0.3, 0.7], [0.0, 1.0]])
        labels = np.array([1.0, -1.0, 1.0])
        x = np.array([0.4, -0.8])
        direction = np.array([-0.5, 0.25])
        step = 1e-5
        dense = LogisticLoss(features, labels)
        sparse = LogisticLoss(csr_matrix(features), labels)
        problem = CompositeProblem(sparse, L1Penalty(0.1))

        self.assertAlmostEqual(problem.value(np.zeros(2)), np.log(2))
        np.testing.assert_allclose(dense.value(x), sparse.value(x))
        assert_allclose(dense.grad(x), sparse.grad(x))
        assert_allclose(dense.hess_vec(x, direction), sparse.hess_vec(x, direction))
        finite_gradient = [
            (dense.value(x + step * axis) - dense.value(x - step * axis)) / (2 * step)
            for axis in np.eye(2)
        ]
        finite_hess_vec = (
            dense.grad(x + step * direction) - dense.grad(x - step * direction)
        ) / (2 * step)
        assert_allclose(dense.grad(x), finite_gradient, atol=1e-10)
        assert_allclose(dense.hess_vec(x, direction), finite_hess_vec, atol=1e-10)
        self.assertTrue(np.isfinite(dense.value(np.array([1e4, -1e4]))))

    def test_soft_threshold_and_unit_step_residual(self):
        penalty = L1Penalty(0.5)
        assert_allclose(
            penalty.prox(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), 2.0), [-1, 0, 0, 0, 1]
        )
        loss = LogisticLoss(np.array([[1.0], [-1.0]]), np.array([1.0, -1.0]))
        problem = CompositeProblem(loss, L1Penalty(0.2))
        self.assertAlmostEqual(problem.residual(np.array([0.0])), 0.3)


class SolverTests(unittest.TestCase):
    def test_diagonal_model_matches_closed_form(self):
        features = csr_matrix(np.eye(2))
        curvature = WeightedGramCurvature(features, np.array([1.5, 2.5]))
        model = QuadraticSubproblem(
            np.zeros(2), np.array([-3.0, 4.0]), curvature, 0.5, L1Penalty(1)
        )
        inner = L1CoordinateGradientDescent(features).solve(model, 1e-14, 2)
        self.assertEqual(inner.status, "accepted")
        self.assertEqual(inner.inner_iterations, 1)
        assert_allclose(inner.candidate, [1.0, -1.0])
        self.assertLess(inner.model_change, 0)

    def test_reduced_backtracking_and_residual_unit_step(self):
        features = csr_matrix([[1.0], [1.0]])
        loss = LogisticLoss(features, np.array([1.0, -1.0]))
        problem = CompositeProblem(loss, L1Penalty(1e-4))
        solver = Algorithm1Solver(
            L1CoordinateGradientDescent(features), Algorithm1Config()
        )
        result = solver.solve(problem, [5.0])
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.records[1].acceptance, "backtracking_reduced")
        self.assertIn("residual_unit", [record.acceptance for record in result.records])
        for record in result.records[1:]:
            self.assertLessEqual(record.inner_residual, record.inner_residual_bound)
            self.assertLessEqual(record.model_change, 0)
        self.assertLessEqual(problem.residual(result.solution), solver.config.tolerance)

    def test_unsatisfied_inner_limit_preserves_outer_iterate(self):
        features = csr_matrix([[1.0, 1.0], [0.0, -1.0]])
        loss = LogisticLoss(features, np.array([1.0, -1.0]))
        problem = CompositeProblem(loss, L1Penalty(0.01))
        config = Algorithm1Config(nu=0.0, max_inner_iterations=1)
        result = Algorithm1Solver(L1CoordinateGradientDescent(features), config).solve(
            problem, [0.0, 0.0]
        )
        self.assertEqual(result.status, "inner_limit")
        self.assertEqual(len(result.records), 1)
        self.assertEqual(result.failed_iteration["inner_iterations"], 1)
        assert_allclose(result.solution, [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
