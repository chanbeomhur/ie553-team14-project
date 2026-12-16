"""Quadratic models and inexact coordinate gradient descent."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import csc_matrix

from .coordinate_cycles import coordinate_gradient_cycle
from .objective import (
    L1Penalty,
    Penalty,
    WeightedGramCurvature,
    proximal_gradient_mapping,
)


@dataclass(frozen=True)
class QuadraticSubproblem:
    base: np.ndarray
    gradient: np.ndarray
    curvature: WeightedGramCurvature
    shift: float
    penalty: Penalty

    def linear_change(self, candidate):
        return float(
            self.gradient @ (candidate - self.base)
            + self.penalty.value(candidate)
            - self.penalty.value(self.base)
        )

    def diagnostics(self, candidate, residual_norm=2):
        """Return the subproblem residual and model change."""
        direction = candidate - self.base

        curvature_direction = self.curvature.matvec(direction) + self.shift * direction
        model_gradient = self.gradient + curvature_direction

        mapping = proximal_gradient_mapping(candidate, model_gradient, self.penalty)
        residual = float(np.linalg.norm(mapping, ord=residual_norm))

        model_change = float(
            self.gradient @ direction
            + 0.5 * (direction @ curvature_direction)
            + self.penalty.value(candidate)
            - self.penalty.value(self.base)
        )

        return residual, model_change


@dataclass(frozen=True)
class InnerResult:
    candidate: np.ndarray
    inner_iterations: int
    residual: float | None
    model_change: float | None
    status: str
    elapsed_s: float


class L1CoordinateGradientDescent:
    def __init__(self, features, *, coordinate_cycle_kernel=None):
        self.features = features

        self.coordinate_cycle_kernel = (
            coordinate_gradient_cycle
            if coordinate_cycle_kernel is None
            else coordinate_cycle_kernel
        )

        self.columns = csc_matrix(features, copy=True)
        self.columns.sum_duplicates()
        self.squared_columns = self.columns.power(2)

    def solve(
        self,
        model,
        residual_bound,
        max_inner_iterations,
        *,
        residual_norm=2,
        model_decrease_factor=0.0,
        deadline=None,
        clock=perf_counter,
    ):
        """Apply coordinate gradient descent until the inner criterion holds.

        Algorithm 1 requires a nonpositive quadratic model change.
        IRPN additionally uses the first-order model change.
        PNOPT requires only the subproblem residual criterion.
        """
        if not isinstance(model.penalty, L1Penalty):
            raise TypeError("L1CoordinateGradientDescent requires L1Penalty")

        if max_inner_iterations < 1:
            raise ValueError("max_inner_iterations must be positive")

        start_time = clock()
        candidate = model.base.copy()
        curvature = model.curvature

        if curvature.features is not self.features:
            raise ValueError(
                "Coordinate descent and its model must share the same feature matrix"
            )

        weights = curvature.weights
        diagonal = self.squared_columns.T @ weights + model.shift

        if np.any(diagonal < 0) or not np.all(np.isfinite(diagonal)):
            raise ValueError(
                "Coordinate descent requires nonnegative finite curvature diagonals"
            )

        weighted_displacement = np.zeros_like(weights)

        rows = self.columns.indices
        entries = self.columns.data
        pointers = self.columns.indptr
        weighted_entries = weights[rows] * entries
        penalty_weight = model.penalty.weight

        residual, model_change = None, None

        for inner_iteration in range(1, max_inner_iterations + 1):
            if deadline is not None and clock() >= deadline:
                return InnerResult(
                    candidate,
                    inner_iteration - 1,
                    residual,
                    model_change,
                    "time_limit",
                    clock() - start_time,
                )

            self.coordinate_cycle_kernel(
                candidate,
                model.base,
                model.gradient,
                diagonal,
                model.shift,
                penalty_weight,
                pointers,
                rows,
                entries,
                weighted_entries,
                weighted_displacement,
            )

            residual, model_change = model.diagnostics(candidate, residual_norm)

            if not residual <= residual_bound:
                continue

            if model_decrease_factor is not None:
                decrease_bound = (
                    model_decrease_factor * model.linear_change(candidate)
                    if model_decrease_factor
                    else 0.0
                )

                if not model_change <= decrease_bound:
                    continue

            return InnerResult(
                candidate,
                inner_iteration,
                residual,
                model_change,
                "accepted",
                clock() - start_time,
            )

        return InnerResult(
            candidate,
            max_inner_iterations,
            residual,
            model_change,
            "inner_limit",
            clock() - start_time,
        )
