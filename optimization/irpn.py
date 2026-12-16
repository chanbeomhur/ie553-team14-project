"""IRPN with the logistic benchmark parameters in Mordukhovich et al. §6."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .results import IterationRecord, SolverResult
from .subproblem import QuadraticSubproblem


@dataclass(frozen=True)
class IRPNConfig:
    rho: float = 0.5
    tolerance: float = 1e-6
    theta: float = 0.25
    beta: float = 0.25
    zeta: float = 0.4
    eta: float = 0.5
    regularization: float = 1e-6
    max_inner_iterations: int = 10_000
    max_outer_iterations: int = 10_000
    max_backtracking_trials: int = 60

    def __post_init__(self):
        if not 0 <= self.rho <= 1:
            raise ValueError("IRPN rho must be in [0, 1]")
        if (
            not 0 < self.theta < self.zeta < 0.5
            or not 0 < self.beta < 1
            or not 0 < self.eta < 1
        ):
            raise ValueError("Invalid IRPN decrease or contraction parameters")
        if not 0 < self.tolerance < np.inf or not 0 < self.regularization < np.inf:
            raise ValueError(
                "IRPN tolerance and regularization must be positive and finite"
            )
        for limit in (
            self.max_inner_iterations,
            self.max_outer_iterations,
            self.max_backtracking_trials,
        ):
            if type(limit) is not int or limit < 1:
                raise ValueError("IRPN iteration limits must be positive integers")


class IRPNSolver:
    def __init__(self, inner_solver, config):
        self.inner_solver = inner_solver
        self.config = config

    def solve(
        self, problem, initial, *, start_time=None, deadline=None, clock=perf_counter
    ):
        config = self.config
        start_time = clock() if start_time is None else start_time
        x = np.array(initial, dtype=np.float64, copy=True)
        objective = problem.value(x)
        gradient = problem.loss.grad(x)
        residual = problem.residual(x, gradient)
        records = [IterationRecord(0, objective, residual, clock() - start_time)]
        status, failure = "outer_limit", None

        for iteration in range(1, config.max_outer_iterations + 1):
            if residual <= config.tolerance:
                break
            if deadline is not None and clock() >= deadline:
                status = "time_limit"
                break

            shift = config.regularization * residual**config.rho
            bound = config.eta * min(residual, residual ** (1 + config.rho))
            model = QuadraticSubproblem(
                x, gradient, problem.loss.curvature_at(x), shift, problem.penalty
            )
            inner = self.inner_solver.solve(
                model,
                bound,
                config.max_inner_iterations,
                model_decrease_factor=config.zeta,
                deadline=deadline,
                clock=clock,
            )
            details = {
                "inner_iterations": inner.inner_iterations,
                "inner_elapsed_s": inner.elapsed_s,
                "inner_residual": inner.residual,
                "inner_residual_bound": bound,
                "model_change": inner.model_change,
                "linear_model_change": model.linear_change(inner.candidate),
                "alpha": shift,
            }
            if inner.status != "accepted":
                status, failure = inner.status, {"iteration": iteration, **details}
                break

            direction = inner.candidate - x
            for backtracks in range(config.max_backtracking_trials):
                step = config.beta**backtracks
                candidate = inner.candidate if not backtracks else x + step * direction
                candidate_objective = problem.value(candidate)
                # IRPN Eq. (7) compares against the linear model at the trial point.
                if (
                    candidate_objective
                    <= objective + config.theta * model.linear_change(candidate)
                ):
                    break
            else:
                status, failure = (
                    "line_search_failed",
                    {"iteration": iteration, **details},
                )
                break

            x, objective = candidate, candidate_objective
            gradient = problem.loss.grad(x)
            residual = problem.residual(x, gradient)
            records.append(
                IterationRecord(
                    iteration,
                    objective,
                    residual,
                    clock() - start_time,
                    step=step,
                    backtracks=backtracks,
                    **details,
                    acceptance="backtracking_reduced"
                    if backtracks
                    else "backtracking_unit",
                )
            )

        if residual <= config.tolerance:
            status = "converged"
        return SolverResult(x, records, status, clock() - start_time, failure)
