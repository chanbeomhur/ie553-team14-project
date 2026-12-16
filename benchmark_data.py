"""Load and validate benchmark data."""

from pathlib import Path

import numpy as np

from optimization.data import LibSVMDatasetLoader
from optimization.objective import CompositeProblem, L1Penalty, LogisticLoss

HERE = Path(__file__).resolve().parent


def load_problem(spec, data_dir, penalty_weight):
    path = data_dir / spec["filename"]
    if not path.is_file():
        path = path.with_name(path.name + ".bz2")
    dataset = LibSVMDatasetLoader().load(path)
    shape = dataset.features.shape
    if shape != tuple(spec["shape"]) or dataset.raw_nonzeros != spec["nonzeros"]:
        raise ValueError(
            f"{path}: unexpected shape {shape} or nnz {dataset.raw_nonzeros}"
        )

    problem = CompositeProblem(
        LogisticLoss(dataset.features, dataset.labels), L1Penalty(penalty_weight)
    )
    initial = np.zeros(shape[1], dtype=np.float64)
    if not np.isclose(problem.value(initial), np.log(2.0), atol=1e-15, rtol=0):
        raise ValueError("Expected F(0) = log(2)")

    return dataset, problem, initial
