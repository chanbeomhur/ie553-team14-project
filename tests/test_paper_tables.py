"""Regression check for compiled coordinate gradient descent."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from optimization.coordinate_cycles import coordinate_gradient_cycle
from optimization.objective import L1Penalty, WeightedGramCurvature
from optimization.subproblem import L1CoordinateGradientDescent, QuadraticSubproblem


class KernelTests(unittest.TestCase):
    def test_compiled_coordinate_cycles_match_python_execution(self):
        features = csr_matrix([[1.0, 0.0, 1.0], [3.0, 0.0, -1.0], [2.0, 1.0, 0.0]])

        model = QuadraticSubproblem(
            np.array([0.1, 0.0, -0.2]),
            np.array([0.2, -2.0, 0.5]),
            WeightedGramCurvature(features, np.array([0.2, 0.3, 0.1])),
            shift=0.05,
            penalty=L1Penalty(0.1),
        )

        reference = L1CoordinateGradientDescent(
            features, coordinate_cycle_kernel=(coordinate_gradient_cycle.py_func)
        ).solve(model, 1e-8, 100)

        compiled = L1CoordinateGradientDescent(
            features, coordinate_cycle_kernel=coordinate_gradient_cycle
        ).solve(model, 1e-8, 100)

        self.assertEqual(compiled.status, reference.status)

        self.assertEqual(compiled.inner_iterations, reference.inner_iterations)

        assert_allclose(compiled.candidate, reference.candidate, atol=1e-13)

        assert_allclose(compiled.residual, reference.residual, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
