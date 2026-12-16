"""Compare proximal methods under a common process CPU time limit."""

import argparse
import json
import os
import platform
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np
import scipy

from benchmark_data import HERE, load_problem
from benchmark_metrics import FIRST_ORDER, THREAD_VARIABLES, measure_targets
from optimization.first_order import FirstOrderConfig
from optimization.objective import CompositeProblem, L1Penalty, ProbitLoss
from optimization.subproblem import L1CoordinateGradientDescent
from paper_tables import DATASETS, SOLVERS

OUTPUT = HERE / "results" / "my_rerun"
LOSSES = ("logit", "probit")
REGULARIZATION_PARAMETERS = ("1e-4", "1e-6")
RESIDUAL_TOLERANCES = tuple(f"1e-{exponent}" for exponent in range(3, 9))
METHODS = (*FIRST_ORDER, *SOLVERS)
REPETITIONS = (1, 2, 3)


@dataclass(frozen=True)
class Job:
    loss: str
    dataset: str
    penalty: str
    method: str
    tolerance: str
    repetition: int

    def path(self, root):
        label = "__".join(
            (
                self.dataset,
                self.penalty,
                self.method,
                self.tolerance,
                f"rep{self.repetition}",
            )
        )
        return root / self.loss / "runs" / f"{label}.json"

    @property
    def residual_tolerances(self):
        return RESIDUAL_TOLERANCES if self.method in FIRST_ORDER else (self.tolerance,)


def benchmark_jobs():
    return [
        Job(loss, dataset, regularization_parameter, method, tol, repetition)
        for loss in LOSSES
        for dataset in DATASETS
        for regularization_parameter in REGULARIZATION_PARAMETERS
        for method in METHODS
        for tol in (
            RESIDUAL_TOLERANCES if method in SOLVERS else RESIDUAL_TOLERANCES[-1:]
        )
        for repetition in REPETITIONS
    ]


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def initialize_worker(prepared, output, cpu_time_limit):
    from optimization.coordinate_cycles import coordinate_gradient_cycle, warm_up

    global PROBLEMS, RUN_OUTPUT, CPU_TIME_LIMIT, COORDINATE_KERNEL
    warm_up()
    PROBLEMS, RUN_OUTPUT, CPU_TIME_LIMIT = prepared, output, cpu_time_limit
    COORDINATE_KERNEL = coordinate_gradient_cycle


def run_job(job):
    loss, initial, checksum = PROBLEMS[job.loss, job.dataset]
    tolerance = float(job.tolerance)
    start = process_time()
    problem = CompositeProblem(loss, L1Penalty(float(job.penalty)))
    if job.method in SOLVERS:
        solver_class, config_class, options = SOLVERS[job.method]
        inner = L1CoordinateGradientDescent(
            loss.features, coordinate_cycle_kernel=COORDINATE_KERNEL
        )
        solver = solver_class(inner, config_class(tolerance=tolerance, **options))
    else:
        # No iteration cap: each run ends at the smallest residual tolerance or the CPU time limit.
        config = FirstOrderConfig(tolerance=tolerance, max_iterations=None)
        solver = FIRST_ORDER[job.method](config)

    result = solver.solve(
        problem,
        initial,
        start_time=start,
        deadline=start + CPU_TIME_LIMIT,
        clock=process_time,
    )
    observations = measure_targets(result, job.residual_tolerances, CPU_TIME_LIMIT)
    write_json(
        job.path(RUN_OUTPUT),
        {
            "job": asdict(job),
            "sha256_uncompressed": checksum,
            "solver_config": asdict(solver.config),
            "cpu_seconds_consumed": result.elapsed_s,
            "exit_status": result.status,
            "failed_iteration": result.failed_iteration,
            "targets": observations,
        },
    )


def prepare_data(data_dir):
    prepared = {}
    for dataset, (filename, shape, nonzeros) in DATASETS.items():
        spec = {"filename": filename, "shape": shape, "nonzeros": nonzeros}
        data, base, initial = load_problem(spec, data_dir, 1e-4)
        probit = ProbitLoss(data.features, data.labels)
        prepared["logit", dataset] = base.loss, initial, data.sha256
        prepared["probit", dataset] = probit, initial, data.sha256
    return prepared


def run(args):
    import llvmlite
    import numba

    problems = prepare_data(args.data_dir)
    checksums = {dataset: problems["logit", dataset][2] for dataset in DATASETS}
    settings = {
        "cpu_cutoff_s": args.cpu_seconds,
        "workers": args.workers,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "thread_settings": {key: os.environ[key] for key in THREAD_VARIABLES},
        "data_sha256_uncompressed": checksums,
        "targets": RESIDUAL_TOLERANCES,
        "repetitions": REPETITIONS,
        "timer": "process_time",
        "first_order_protocol": "Run to the smallest residual tolerance; record the first attainment of each.",
        "second_order_protocol": "Independent run for each residual tolerance.",
        "first_order_max_iterations": None,
        "methods": METHODS,
    }
    for loss in LOSSES:
        (args.output_dir / loss / "runs").mkdir(parents=True, exist_ok=True)
    settings_path = args.output_dir / "settings.json"
    if settings_path.exists():
        if not args.resume:
            raise ValueError(
                f"{args.output_dir} already has benchmark settings. Use --resume or a new output directory."
            )
        if json.loads(settings_path.read_text(encoding="utf-8")) != json.loads(
            json.dumps(settings)
        ):
            raise ValueError(
                "Resume requires the same benchmark settings and environment"
            )
    else:
        write_json(settings_path, settings)

    jobs = benchmark_jobs()
    pending = [job for job in jobs if not job.path(args.output_dir).is_file()]
    print(
        f"Completed {len(jobs) - len(pending)}/{len(jobs)} before this run; {args.workers} workers",
        flush=True,
    )
    random.Random(20261127).shuffle(pending)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("fork"),
        initializer=initialize_worker,
        initargs=(problems, args.output_dir, args.cpu_seconds),
    ) as pool:
        futures = [pool.submit(run_job, job) for job in pending]
        for index, future in enumerate(
            as_completed(futures), start=len(jobs) - len(pending) + 1
        ):
            future.result()
            if index % 24 == 0 or index == len(jobs):
                print(f"Completed {index}/{len(jobs)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "datasets")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--cpu-seconds", type=float, default=100.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(os.environ.get(key) != "1" for key in THREAD_VARIABLES):
        parser.error(f"Set {', '.join(THREAD_VARIABLES)} to 1 before starting Python")
    if not isfinite(args.cpu_seconds) or args.cpu_seconds <= 0 or args.workers < 1:
        parser.error("The CPU time limit and worker count must be positive")
    run(args)


if __name__ == "__main__":
    main()
