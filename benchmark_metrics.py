"""First-order method settings and CPU time measurement of residual tolerances."""

from optimization.first_order import FISTASolver, ProximalGradientSolver

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
FIRST_ORDER = {"pgm": ProximalGradientSolver, "fista": FISTASolver}


def measure_targets(result, residual_tolerances, cpu_time_limit):
    """Use the first verified iterate within the CPU time limit for each residual tolerance."""
    valid_records = [
        record for record in result.records if record.elapsed_s <= cpu_time_limit
    ]
    missed_status = (
        "time_limit" if result.elapsed_s >= cpu_time_limit else result.status
    )
    if missed_status == "converged":
        missed_status = "time_limit"
    stopping_points = {}
    inner_iterations = 0
    pending = iter((key, float(key)) for key in residual_tolerances)
    tolerance = next(pending, None)
    for record in valid_records:
        inner_iterations += record.inner_iterations
        while tolerance is not None and record.residual <= tolerance[1]:
            stopping_points[tolerance[0]] = {
                "status": "converged",
                "cpu_time_s": record.elapsed_s,
                "outer_iterations": record.iteration,
                "inner_iterations": inner_iterations,
                "final_residual": record.residual,
            }
            tolerance = next(pending, None)

    last = valid_records[-1] if valid_records else None
    for key in residual_tolerances:
        if key not in stopping_points:
            stopping_points[key] = {
                "status": missed_status,
                "cpu_time_s": None,
                "outer_iterations": last.iteration if last else None,
                "inner_iterations": inner_iterations if last else None,
                "final_residual": last.residual if last else None,
            }
    return stopping_points
