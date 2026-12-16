"""Common solver outputs for experiment logging."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IterationRecord:
    iteration: int
    objective: float
    residual: float
    elapsed_s: float
    inner_iterations: int = 0
    inner_elapsed_s: float = 0.0
    inner_residual: float | None = None
    inner_residual_bound: float | None = None
    linear_model_change: float | None = None
    forcing_term: float | None = None
    model_change: float | None = None
    alpha: float | None = None
    step: float | None = None
    acceptance: str = "initial"
    backtracks: int = 0


@dataclass(frozen=True)
class SolverResult:
    solution: np.ndarray
    records: list[IterationRecord]
    status: str
    elapsed_s: float
    failed_iteration: dict | None
