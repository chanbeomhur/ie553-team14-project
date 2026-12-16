"""Regression checks for the comparison solvers and their shared inner loop."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from optimization.algorithm1 import Algorithm1Config, Algorithm1Solver
from optimization.irpn import IRPNConfig, IRPNSolver
from optimization.objective import (
    CompositeProblem,
    L1Penalty,
    LogisticLoss,
    WeightedGramCurvature,
)
from optimization.pnopt import PNOPTConfig, PNOPTSolver
from optimization.subproblem import L1CoordinateGradientDescent, QuadraticSubproblem


class CurvatureTests(unittest.TestCase):
    def test_rejects_a_different_feature_matrix_with_the_same_shape(self):
        features = csr_matrix([[1.0]])
        model = QuadraticSubproblem(
            np.zeros(1),
            np.array([-1.0]),
            WeightedGramCurvature(features, np.ones(1)),
            0.1,
            L1Penalty(0.1),
        )
        with self.assertRaisesRegex(ValueError, "same feature matrix"):
            L1CoordinateGradientDescent(csr_matrix([[2.0]])).solve(model, 1e-6, 2)

    def test_exact_newton_model_allows_an_unused_feature(self):
        features = csr_matrix([[1.0, 0.0]])
        model = QuadraticSubproblem(
            np.array([0.0, 2.0]),
            np.array([-1.0, 0.0]),
            WeightedGramCurvature(features, np.ones(1)),
            0.0,
            L1Penalty(0.1),
        )
        result = L1CoordinateGradientDescent(features).solve(model, 1e-12, 2)
        self.assertEqual(result.status, "accepted")
        assert_allclose(result.candidate, [0.9, 0.0])

    def test_shared_inner_solver_honors_the_selected_residual_norm(self):
        # With the chosen bound, a single coordinate descent cycle meets the L-infinity
        # criterion but not the L2 criterion.
        features = csr_matrix([[2.0, 1.4, 0.5], [1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])
        curvature = WeightedGramCurvature(features, np.ones(3))
        model = QuadraticSubproblem(
            np.zeros(3), np.array([-1.0, -1.0, -1.0]), curvature, 0.0, L1Penalty(0.1)
        )
        solver = L1CoordinateGradientDescent(features)
        first = solver.solve(model, 0.0, 1)
        inf_norm, _ = model.diagnostics(first.candidate, np.inf)
        l2_norm, _ = model.diagnostics(first.candidate)
        self.assertGreater(l2_norm, inf_norm)
        bound = 0.5 * (inf_norm + l2_norm)
        result = solver.solve(
            model, bound, 1, residual_norm=np.inf, model_decrease_factor=None
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(solver.solve(model, bound, 1).status, "inner_limit")


class ComparisonTests(unittest.TestCase):
    def test_irpn_and_pnopt_reduce_a_full_newton_step(self):
        features = csr_matrix([[1.0], [1.0]])
        problem = CompositeProblem(
            LogisticLoss(features, np.array([1.0, -1.0])), L1Penalty(1e-4)
        )
        for solver_type, config in (
            (IRPNSolver, IRPNConfig()),
            (PNOPTSolver, PNOPTConfig()),
        ):
            with self.subTest(solver=solver_type.__name__):
                solver = solver_type(L1CoordinateGradientDescent(features), config)
                result = solver.solve(problem, [5.0])
                first = result.records[1]
                self.assertEqual(result.status, "converged")
                self.assertEqual(first.acceptance, "backtracking_reduced")
                self.assertGreater(first.backtracks, 0)
                if isinstance(solver, IRPNSolver):
                    self.assertEqual(first.step, config.beta**first.backtracks)
                else:
                    self.assertNotEqual(first.step, 0.5**first.backtracks)

    def test_solvers_agree_on_the_common_logistic_objective(self):
        features = csr_matrix([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        loss = LogisticLoss(features, np.array([1.0, 1.0, -1.0, -1.0]))
        problem = CompositeProblem(loss, L1Penalty(0.05))
        optimum = np.full(2, np.log(9))
        solvers = (
            Algorithm1Solver(L1CoordinateGradientDescent(features), Algorithm1Config()),
            IRPNSolver(L1CoordinateGradientDescent(features), IRPNConfig(rho=0.0)),
            IRPNSolver(L1CoordinateGradientDescent(features), IRPNConfig(rho=0.5)),
            PNOPTSolver(L1CoordinateGradientDescent(features), PNOPTConfig()),
        )
        for solver in solvers:
            with self.subTest(solver=type(solver).__name__, config=solver.config):
                result = solver.solve(problem, np.zeros(2))
                self.assertEqual(result.status, "converged")
                self.assertLessEqual(
                    problem.residual(result.solution), solver.config.tolerance
                )
                assert_allclose(
                    result.records[-1].objective, problem.value(optimum), atol=1e-10
                )
                if isinstance(solver, IRPNSolver):
                    for row in result.records[1:]:
                        self.assertLessEqual(
                            row.model_change,
                            solver.config.zeta * row.linear_model_change,
                        )
                if isinstance(solver, PNOPTSolver):
                    for row in result.records[1:]:
                        self.assertLessEqual(
                            row.inner_residual, row.inner_residual_bound
                        )


if __name__ == "__main__":
    unittest.main()
