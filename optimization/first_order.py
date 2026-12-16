"""Proximal gradient and Beck–Teboulle FISTA with backtracking."""

from dataclasses import dataclass
from itertools import count
from math import isfinite, sqrt
from time import perf_counter

import numpy as np

from .results import IterationRecord, SolverResult


@dataclass(frozen=True)
class FirstOrderConfig:
    tolerance: float = 1e-8
    initial_lipschitz: float = 1e-4
    growth: float = 2.0
    max_iterations: int | None = 1_000_000
    max_backtracking_trials: int = 60

    def __post_init__(self):
        for name in ("tolerance", "initial_lipschitz", "growth"):
            value = getattr(self, name)
            if not isfinite(value) or value <= (1 if name == "growth" else 0):
                raise ValueError(f"Invalid {name}")
        if self.max_iterations is not None and (
            type(self.max_iterations) is not int or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer or None")
        if (
            type(self.max_backtracking_trials) is not int
            or self.max_backtracking_trials < 1
        ):
            raise ValueError("max_backtracking_trials must be a positive integer")


class ProximalGradientSolver:
    def __init__(self, config):
        self.config = config

    def _extrapolate(self, current, previous, momentum):
        return current, momentum

    def solve(
        self, problem, initial, *, start_time=None, deadline=None, clock=perf_counter
    ):
        config = self.config
        start = clock() if start_time is None else start_time
        x = np.array(initial, dtype=np.float64, copy=True)
        y, momentum = x, 1.0
        lipschitz = config.initial_lipschitz
        gradient = problem.loss.grad(x)
        smooth_value = problem.loss.value(x)
        residual = problem.residual(x, gradient)
        objective = smooth_value + problem.penalty.value(x)
        records = [IterationRecord(0, objective, residual, clock() - start)]
        status = "outer_limit"

        iterations = (
            count(1)
            if config.max_iterations is None
            else range(1, config.max_iterations + 1)
        )
        for iteration in iterations:
            if residual <= config.tolerance:
                break
            if deadline is not None and clock() >= deadline:
                status = "time_limit"
                break

            if y is x:
                search_value, search_gradient = smooth_value, gradient
            else:
                search_value, search_gradient = (
                    problem.loss.value(y),
                    problem.loss.grad(y),
                )

            for backtracks in range(config.max_backtracking_trials):
                if deadline is not None and clock() >= deadline:
                    status = "time_limit"
                    break
                step = 1.0 / lipschitz
                candidate = problem.penalty.prox(y - step * search_gradient, step)
                displacement = candidate - y
                candidate_value = problem.loss.value(candidate)
                quadratic_bound = (
                    search_value
                    + search_gradient @ displacement
                    + 0.5 * lipschitz * (displacement @ displacement)
                )
                # Allow only rounding-scale slack when the model and loss coincide.
                roundoff = 8 * np.finfo(float).eps * max(1, abs(search_value))
                if candidate_value <= quadratic_bound + roundoff:
                    break
                lipschitz *= config.growth
            else:
                status = "line_search_failed"

            if status != "outer_limit":
                break

            previous, x = x, candidate
            smooth_value = candidate_value
            gradient = problem.loss.grad(x)
            residual = problem.residual(x, gradient)
            objective = smooth_value + problem.penalty.value(x)
            y, momentum = self._extrapolate(x, previous, momentum)
            records.append(
                IterationRecord(
                    iteration,
                    objective,
                    residual,
                    clock() - start,
                    step=step,
                    backtracks=backtracks,
                    acceptance="proximal_step",
                )
            )

        if residual <= config.tolerance:
            status = "converged"
        return SolverResult(x, records, status, clock() - start, None)


class FISTASolver(ProximalGradientSolver):
    def _extrapolate(self, current, previous, momentum):
        next_momentum = (1.0 + sqrt(1.0 + 4.0 * momentum**2)) / 2.0
        factor = (momentum - 1.0) / next_momentum
        return current + factor * (current - previous), next_momentum
