"""Compiled coordinate descent cycles for the full benchmark."""

from numba import njit


@njit
def coordinate_gradient_cycle(
    candidate,
    base,
    gradient,
    diagonal,
    shift,
    penalty_weight,
    pointers,
    rows,
    entries,
    weighted_entries,
    weighted_displacement,
):
    """Apply one coordinate descent cycle in column order and maintain the weighted displacement."""
    for column in range(candidate.size):
        start, end = pointers[column], pointers[column + 1]
        curvature_gradient = 0.0
        for index in range(start, end):
            curvature_gradient += entries[index] * weighted_displacement[rows[index]]

        current = candidate[column]
        model_gradient = (
            gradient[column] + curvature_gradient + shift * (current - base[column])
        )
        if diagonal[column] == 0.0:
            if abs(model_gradient) > penalty_weight:
                raise ValueError("Unbounded coordinate with zero curvature")
            updated = 0.0
        else:
            center = diagonal[column] * current - model_gradient
            thresholded = max(center - penalty_weight, 0.0) + min(
                center + penalty_weight, 0.0
            )
            updated = thresholded / diagonal[column]

        if updated != current:
            candidate[column] = updated
            difference = updated - current
            for index in range(start, end):
                weighted_displacement[rows[index]] += (
                    weighted_entries[index] * difference
                )


def warm_up():
    """Compile the shared kernel with the index and coefficient types used by the datasets."""
    import numpy as np

    zeros = np.zeros(1)
    ones = np.ones(1)
    pointers = np.array([0, 1], dtype=np.int32)
    rows = np.zeros(1, dtype=np.int32)
    coordinate_gradient_cycle(
        zeros.copy(),
        zeros,
        zeros,
        ones,
        0.0,
        0.1,
        pointers,
        rows,
        ones,
        ones,
        zeros.copy(),
    )
