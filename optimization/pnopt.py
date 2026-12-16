"""PNOPT's exact Newton variant with a coordinate descent subproblem."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .objective import proximal_gradient_mapping
from .results import IterationRecord, SolverResult
from .subproblem import QuadraticSubproblem


@dataclass(frozen=True)
class PNOPTConfig:
    tolerance: float = 1e-6
    descent_parameter: float = 1e-4
    forcing_cap: float = 0.1
    min_step: float = 1e-9
    max_inner_iterations: int = 10_000
    max_outer_iterations: int = 500
    max_backtracking_trials: int = 60

    def __post_init__(self):
        if not 0 < self.tolerance < np.inf:
            raise ValueError("PNOPT tolerance must be positive and finite")

        if not 0 < self.descent_parameter < 0.5 or not 0 < self.forcing_cap < 1:
            raise ValueError("Invalid PNOPT descent or forcing parameter")

        if not 0 < self.min_step < 1:
            raise ValueError("PNOPT minimum step must be in (0, 1)")

        for limit in (
            self.max_inner_iterations,
            self.max_outer_iterations,
            self.max_backtracking_trials,
        ):
            if type(limit) is not int or limit < 1:
                raise ValueError("PNOPT iteration limits must be positive integers")


class PNOPTSolver:
    def __init__(self, inner_solver, config):
        self.inner_solver = inner_solver
        self.config = config

    def _line_search(self, problem, model, inner_candidate, objective):
        """Use PNOPT's Armijo test and safeguarded quadratic interpolation."""
        config = self.config

        direction = inner_candidate - model.base
        smooth_slope = float(model.gradient @ direction)
        predicted_change = model.linear_change(inner_candidate)

        if predicted_change >= 0:
            return None

        step = 1.0

        for backtracks in range(config.max_backtracking_trials):
            trial = inner_candidate if not backtracks else model.base + step * direction

            trial_objective = problem.value(trial)

            if trial_objective < (
                objective + config.descent_parameter * step * predicted_change
            ):
                return (trial, trial_objective, step, backtracks)

            if step <= config.min_step:
                break

            denominator = 2.0 * (trial_objective - objective - step * smooth_slope)

            interpolated = (
                -smooth_slope * step**2 / denominator
                if (np.isfinite(denominator) and abs(denominator) > 2e-9)
                else 0.0
            )

            step = interpolated if 0.01 <= interpolated <= 0.99 * step else 0.5 * step

        return None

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

        forcing_term = config.forcing_cap
        status, failure = "outer_limit", None

        for iteration in range(1, config.max_outer_iterations + 1):
            if residual <= config.tolerance:
                break

            if deadline is not None and clock() >= deadline:
                status = "time_limit"
                break

            mapping = proximal_gradient_mapping(x, gradient, problem.penalty)

            outer_inf_norm = float(np.linalg.norm(mapping, ord=np.inf))

            bound = max(0.1 * config.tolerance, forcing_term * outer_inf_norm)

            model = QuadraticSubproblem(
                x, gradient, problem.loss.curvature_at(x), 0.0, problem.penalty
            )

            inner = self.inner_solver.solve(
                model,
                bound,
                config.max_inner_iterations,
                residual_norm=np.inf,
                model_decrease_factor=None,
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
                "forcing_term": forcing_term,
            }

            if inner.status != "accepted":
                status, failure = (inner.status, {"iteration": iteration, **details})
                break

            step_result = self._line_search(problem, model, inner.candidate, objective)

            if step_result is None:
                status, failure = (
                    "line_search_failed",
                    {"iteration": iteration, **details},
                )
                break

            # Update the forcing term using the
            # current outer and inner residual norms.
            forcing_term = min(
                config.forcing_cap,
                abs(outer_inf_norm - inner.residual) / outer_inf_norm,
            )

            x, objective, step, backtracks = step_result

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
                    acceptance=(
                        "backtracking_reduced" if backtracks else "backtracking_unit"
                    ),
                )
            )

        if residual <= config.tolerance:
            status = "converged"

        return SolverResult(x, records, status, clock() - start_time, failure)
