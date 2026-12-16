"""Algorithm 1 with the inexactness and step rules in Eqs. (14) and (15)."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .results import IterationRecord, SolverResult
from .subproblem import QuadraticSubproblem


@dataclass(frozen=True)
class Algorithm1Config:
    tolerance: float = 1e-6
    rho: float = 0.1
    nu: float = 0.9
    theta: float = 0.1
    sigma: float = 0.5
    gamma: float = 0.5
    alpha_cap: float = 1e-4
    alpha_scale: float = 1e-8
    objective_cap_factor: float = 2.0
    max_inner_iterations: int = 10_000
    max_outer_iterations: int = 1_000
    max_backtracking_trials: int = 60

    def __post_init__(self):
        if not (0 < self.rho <= 1 and 0 <= self.nu < 1):
            raise ValueError("rho must be in (0, 1] and nu in [0, 1)")
        for name in ("theta", "sigma", "gamma"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be in (0, 1)")
        for name in ("tolerance", "alpha_cap", "alpha_scale"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.objective_cap_factor) or self.objective_cap_factor <= 1:
            raise ValueError("objective_cap_factor must be finite and greater than one")
        for name in (
            "max_inner_iterations",
            "max_outer_iterations",
            "max_backtracking_trials",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")


class Algorithm1Solver:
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
        objective_cap = config.objective_cap_factor * objective
        # Step 4 compares scalar norms, so initialize its threshold with Eq. (8).
        residual_threshold = residual
        records = [IterationRecord(0, objective, residual, clock() - start_time)]
        status = "outer_limit"
        failed_iteration = None

        for iteration in range(1, config.max_outer_iterations + 1):
            if residual <= config.tolerance:
                break
            if deadline is not None and clock() >= deadline:
                status = "time_limit"
                break

            alpha = min(config.alpha_cap, config.alpha_scale * residual**config.rho)
            # Section 6 sets the inexactness exponent equal to rho.
            residual_bound = config.nu * min(1.0, residual**config.rho) * residual
            model = QuadraticSubproblem(
                x, gradient, problem.loss.curvature_at(x), alpha, problem.penalty
            )
            inner = self.inner_solver.solve(
                model,
                residual_bound,
                config.max_inner_iterations,
                deadline=deadline,
                clock=clock,
            )
            iteration_details = {
                "inner_iterations": inner.inner_iterations,
                "inner_elapsed_s": inner.elapsed_s,
                "inner_residual": inner.residual,
                "inner_residual_bound": residual_bound,
                "model_change": inner.model_change,
                "alpha": alpha,
            }

            if inner.status != "accepted":
                status = inner.status
                failed_iteration = {"iteration": iteration, **iteration_details}
                break

            candidate = inner.candidate
            candidate_objective = problem.value(candidate)
            candidate_gradient = problem.loss.grad(candidate)
            candidate_residual = problem.residual(candidate, candidate_gradient)
            step = 1.0
            backtracks = 0

            if (
                iteration > 1
                and candidate_residual <= config.sigma * residual_threshold
                and candidate_objective <= objective_cap
            ):
                acceptance = "residual_unit"
                residual_threshold = candidate_residual
            else:
                direction = candidate - x
                decrease = config.theta * alpha * float(direction @ direction)
                for backtracks in range(config.max_backtracking_trials):
                    step = config.gamma**backtracks
                    if backtracks:
                        candidate = x + step * direction
                        candidate_objective = problem.value(candidate)
                    if candidate_objective <= objective - step * decrease:
                        break
                else:
                    status = "line_search_failed"
                    failed_iteration = {
                        "iteration": iteration,
                        "backtracking_trials": config.max_backtracking_trials,
                        **iteration_details,
                    }
                    break

                acceptance = (
                    "backtracking_reduced" if backtracks else "backtracking_unit"
                )
                if backtracks:
                    candidate_gradient = problem.loss.grad(candidate)
                    candidate_residual = problem.residual(candidate, candidate_gradient)

            x, objective = candidate, candidate_objective
            gradient, residual = candidate_gradient, candidate_residual
            records.append(
                IterationRecord(
                    iteration,
                    objective,
                    residual,
                    clock() - start_time,
                    step=step,
                    acceptance=acceptance,
                    backtracks=backtracks,
                    **iteration_details,
                )
            )

        if residual <= config.tolerance:
            status = "converged"
        return SolverResult(x, records, status, clock() - start_time, failed_iteration)
