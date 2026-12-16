"""Reconstruct the final report statistics from validated CPU time observations."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

from run_cpu_time_comparison import (
    DATASETS,
    LOSSES,
    METHODS,
    REGULARIZATION_PARAMETERS,
    REPETITIONS,
    RESIDUAL_TOLERANCES,
    SOLVERS,
    benchmark_jobs,
)

# Saved results in results/cpu_time_comparison_3600 contain restarted PGM runs in this folder.
# They came from an earlier run that capped the outer iterations of the first-order methods.
PGM_RERUN_DIR = "pgm_cpu_only"
RCV1 = "rcv1_train.binary"
FIGURE_DATASETS = ("colon-cancer", RCV1)
TABLE_COLUMNS = tuple(product(LOSSES, ("1e-6", "1e-8")))
CONDITION_FIELDS = ("loss", "dataset", "lambda", "tau", *METHODS)
REDUCTION_FIELDS = (
    "loss",
    "dataset",
    "lambda",
    "tau",
    "fastest",
    "fastest_cpu_time_s",
    "next_fastest",
    "next_fastest_cpu_time_s",
    "reduction_percent",
)


def collect_results(root):
    """Read the observations of every condition and method under the CPU time limit.

    A PGM run that ended at the outer iteration limit keeps each observation that attained its
    residual tolerance; every other observation is taken from the restarted run.
    """
    settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    cpu_time_limit = settings["cpu_cutoff_s"]
    pgm_root = root / PGM_RERUN_DIR
    pgm_manifest = pgm_root / "completed.json"
    pgm_reruns = None
    if pgm_manifest.is_file():
        pgm_reruns = json.loads(pgm_manifest.read_text(encoding="utf-8"))["reruns"]
        pgm_settings = json.loads(
            (pgm_root / "settings.json").read_text(encoding="utf-8")
        )
        if (
            pgm_settings["reruns"] != pgm_reruns
            or pgm_settings["cpu_cutoff_s"] != cpu_time_limit
            or pgm_settings["max_iterations"] is not None
        ):
            raise ValueError("PGM rerun settings do not match the comparison")
    observations = defaultdict(list)
    pgm_rerun_count = 0
    for job in benchmark_jobs():
        path = job.path(root)
        report = json.loads(path.read_text(encoding="utf-8"))
        expected = (
            job.loss,
            job.dataset,
            job.penalty,
            job.method,
            job.tolerance,
            job.repetition,
        )
        logged = report["job"]
        actual = tuple(
            logged[key]
            for key in (
                "loss",
                "dataset",
                "penalty",
                "method",
                "tolerance",
                "repetition",
            )
        )
        if actual != expected or set(report["targets"]) != set(job.residual_tolerances):
            raise ValueError(f"Unexpected job or residual tolerance records in {path}")
        if (
            report["sha256_uncompressed"]
            != settings["data_sha256_uncompressed"][job.dataset]
        ):
            raise ValueError(f"Unexpected dataset checksum in {path}")
        results = report["targets"]
        if (
            pgm_reruns is not None
            and job.method == "pgm"
            and report["exit_status"] == "outer_limit"
        ):
            path = job.path(pgm_root)
            replay = json.loads(path.read_text(encoding="utf-8"))
            expected_config = report["solver_config"] | {"max_iterations": None}
            if (
                replay["job"] != logged
                or replay["sha256_uncompressed"] != report["sha256_uncompressed"]
                or replay["solver_config"] != expected_config
                or set(replay["targets"]) != set(results)
                or replay["exit_status"] == "outer_limit"
            ):
                raise ValueError(f"Unexpected PGM rerun records in {path}")
            results = {
                tolerance: observed
                if observed["status"] == "converged"
                else replay["targets"][tolerance]
                for tolerance, observed in results.items()
            }
            pgm_rerun_count += 1
        for tolerance, result in results.items():
            elapsed = result["cpu_time_s"]
            if result["status"] == "converged":
                if not (
                    elapsed is not None
                    and 0 < elapsed <= cpu_time_limit
                    and 0 <= result["final_residual"] <= float(tolerance)
                ):
                    raise ValueError(f"Invalid residual tolerance attainment in {path}")
            elif elapsed is not None:
                raise ValueError(
                    f"Unattained residual tolerance with an elapsed CPU time in {path}"
                )
            observations[
                job.loss, job.dataset, job.penalty, tolerance, job.method
            ].append(result)
    if pgm_reruns is not None and pgm_rerun_count != pgm_reruns:
        raise ValueError("PGM rerun count does not match the comparison logs")
    if pgm_rerun_count:
        settings["pgm_reruns"] = pgm_rerun_count
    return settings, observations


def condition_statistics(results):
    statuses = Counter(result["status"] for result in results)
    times = [
        result["cpu_time_s"] for result in results if result["status"] == "converged"
    ]
    repetitions = len(REPETITIONS)
    if len(results) != repetitions:
        raise ValueError("Incomplete repetition set")
    average = mean(times) if len(times) == repetitions else None
    return {
        "repetitions": repetitions,
        "hits": len(times),
        "mean_cpu_time_s": average,
        "cv": stdev(times) / average if average is not None else None,
        "statuses": dict(sorted(statuses.items())),
    }


def condition_cell(statistics):
    average = statistics["mean_cpu_time_s"]
    if average is not None:
        return f"{average:.4f}"
    failures = ",".join(
        status for status in statistics["statuses"] if status != "converged"
    )
    return f"hits={statistics['hits']}/{statistics['repetitions']} {failures}"


def table_cell(statistics):
    average = statistics["mean_cpu_time_s"]
    if average is not None:
        return f"{average:.2f}"
    failures = set(statistics["statuses"]) - {"converged"}
    labels = {"time_limit": "T", "inner_limit": "I"}
    if len(failures) == 1 and next(iter(failures)) in labels:
        label = labels[next(iter(failures))]
        return label + (str(statistics["hits"]) if statistics["hits"] else "")
    return condition_cell(statistics)


def paired_cpu_time_ratio(statistics, conditions, numerator, denominator):
    """Mean of ratios of condition means on common complete conditions."""
    ratios = []
    for condition in conditions:
        a = statistics[(*condition, numerator)]["mean_cpu_time_s"]
        b = statistics[(*condition, denominator)]["mean_cpu_time_s"]
        if a is not None and b is not None:
            ratios.append(a / b)
    return {
        "common_conditions": len(ratios),
        "mean_cpu_time_ratio": mean(ratios) if ratios else None,
        "numerator_faster": sum(ratio < 1 for ratio in ratios),
        "denominator_faster": sum(ratio > 1 for ratio in ratios),
        "ties": sum(ratio == 1 for ratio in ratios),
    }


def fastest_configurations(statistics, conditions):
    counts = dict.fromkeys(SOLVERS, 0)
    for condition in conditions:
        complete = {
            method: statistics[(*condition, method)]["mean_cpu_time_s"]
            for method in SOLVERS
        }
        complete = {
            method: time for method, time in complete.items() if time is not None
        }
        if complete:
            best = min(complete.values())
            for method, time in complete.items():
                counts[method] += time == best
    return counts


def next_fastest_reductions(statistics, conditions):
    """Fastest and next fastest second-order configurations with the percentage CPU time reduction."""
    rows = []
    for condition in conditions:
        ranked = sorted(
            (statistics[(*condition, method)]["mean_cpu_time_s"], method)
            for method in SOLVERS
            if statistics[(*condition, method)]["mean_cpu_time_s"] is not None
        )
        if len(ranked) < 2:
            continue
        (fastest_time, fastest), (next_time, next_fastest) = ranked[:2]
        loss, dataset, regularization_parameter, tolerance = condition
        rows.append(
            {
                "loss": loss,
                "dataset": dataset,
                "lambda": regularization_parameter,
                "tau": tolerance,
                "fastest": fastest,
                "fastest_cpu_time_s": f"{fastest_time:.4f}",
                "next_fastest": next_fastest,
                "next_fastest_cpu_time_s": f"{next_time:.4f}",
                "reduction_percent": f"{100 * (1 - fastest_time / next_time):.2f}",
            }
        )
    return rows


def write_tsv(stream, fields, rows):
    writer = csv.DictWriter(
        stream, fieldnames=fields, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)


def save_tsv(destination, filename, fields, rows):
    with (destination / filename).open("w", encoding="utf-8", newline="") as stream:
        write_tsv(stream, fields, rows)


def print_tsv(title, fields, rows):
    print(f"\n{title}")
    write_tsv(sys.stdout, fields, rows)


def write_report(observations, destination, *, settings):
    destination.mkdir(parents=True, exist_ok=True)
    conditions = tuple(
        product(LOSSES, DATASETS, REGULARIZATION_PARAMETERS, RESIDUAL_TOLERANCES)
    )
    statistics = {
        (*condition, method): condition_statistics(observations[(*condition, method)])
        for condition in conditions
        for method in METHODS
    }
    dataset_statistics = []
    for dataset, (_, (n, p), nonzeros) in DATASETS.items():
        dataset_statistics.append(
            {
                "dataset": dataset,
                "n": n,
                "p": p,
                "nonzeros": nonzeros,
                "density_percent": 100 * nonzeros / (n * p),
            }
        )
    groups = {
        "dense": tuple(
            row["dataset"]
            for row in dataset_statistics
            if row["density_percent"] == 100
        ),
        "sparse": tuple(
            row["dataset"] for row in dataset_statistics if row["density_percent"] < 100
        ),
    }
    rows = []
    condition_rows = []
    for condition in conditions:
        loss, dataset, regularization_parameter, tolerance = condition
        row = {
            "loss": loss,
            "dataset": dataset,
            "lambda": regularization_parameter,
            "tau": tolerance,
        }
        for method in METHODS:
            values = statistics[(*condition, method)]
            condition_rows.append(
                dict(row)
                | {"method": method}
                | values
                | {"statuses": json.dumps(values["statuses"], sort_keys=True)}
            )
        rows.append(
            row
            | {
                method: condition_cell(statistics[(*condition, method)])
                for method in METHODS
            }
        )
    save_tsv(destination, "conditions.tsv", CONDITION_FIELDS, rows)
    save_tsv(
        destination,
        "condition_statistics.tsv",
        tuple(condition_rows[0]),
        condition_rows,
    )
    # Figure 1: mean CPU time, or the incomplete-repetition status, at each tolerance.
    figure_rows = [
        row
        for row in rows
        if row["loss"] == "logit"
        and row["dataset"] in FIGURE_DATASETS
        and row["lambda"] == "1e-6"
    ]
    save_tsv(destination, "figure1.tsv", CONDITION_FIELDS, figure_rows)
    # Table I: mean CPU time on RCV1 at the two residual tolerances.
    table_rows = []
    for method in METHODS:
        row = {"configuration": method}
        for loss, tolerance in TABLE_COLUMNS:
            row[f"{loss}_tau_{tolerance}"] = table_cell(
                statistics[loss, RCV1, "1e-6", tolerance, method]
            )
        table_rows.append(row)
    table_fields = tuple(table_rows[0])
    save_tsv(destination, "table1.tsv", table_fields, table_rows)

    ratios = []
    comparisons = (
        ("fista", "algorithm1-rho0.1"),
        ("pgm", "fista"),
        ("algorithm1-rho0.5", "algorithm1-rho0.1"),
        ("algorithm1-rho1", "algorithm1-rho0.1"),
    )
    for numerator, denominator in comparisons:
        for loss, (group, datasets), tolerance in product(
            LOSSES, groups.items(), RESIDUAL_TOLERANCES
        ):
            selected = [
                (loss, dataset, regularization_parameter, tolerance)
                for dataset in datasets
                for regularization_parameter in REGULARIZATION_PARAMETERS
            ]
            ratios.append(
                {
                    "numerator": numerator,
                    "denominator": denominator,
                    "loss": loss,
                    "dataset_group": group,
                    "tau": tolerance,
                }
                | paired_cpu_time_ratio(statistics, selected, numerator, denominator)
            )
    fastest = []
    for loss, (group, datasets) in product(LOSSES, groups.items()):
        selected = [
            (loss, dataset, regularization_parameter, tolerance)
            for dataset in datasets
            for regularization_parameter in REGULARIZATION_PARAMETERS
            for tolerance in RESIDUAL_TOLERANCES
        ]
        fastest.append(
            {"loss": loss, "dataset_group": group, "conditions": len(selected)}
            | fastest_configurations(statistics, selected)
        )
    rcv1_first_order = []
    for loss, regularization_parameter, method in product(
        LOSSES, REGULARIZATION_PARAMETERS, ("pgm", "fista")
    ):
        values = statistics[loss, RCV1, regularization_parameter, "1e-8", method]
        rcv1_first_order.append(
            {
                "loss": loss,
                "lambda": regularization_parameter,
                "tau": "1e-8",
                "method": method,
            }
            | {
                "mean_cpu_time_s": values["mean_cpu_time_s"],
                "hits": values["hits"],
                "statuses": values["statuses"],
            }
        )
    status_counts = Counter()
    status_counts_by_method = {method: Counter() for method in METHODS}
    for condition in conditions:
        for method in METHODS:
            statuses = statistics[(*condition, method)]["statuses"]
            status_counts.update(statuses)
            status_counts_by_method[method].update(statuses)
    variations = [
        values["cv"] for values in statistics.values() if values["cv"] is not None
    ]
    facts = {
        "datasets": dataset_statistics,
        "design": {
            "losses": LOSSES,
            "penalties": REGULARIZATION_PARAMETERS,
            "targets": RESIDUAL_TOLERANCES,
            "repetitions": REPETITIONS,
            "cpu_cutoff_s": settings["cpu_cutoff_s"],
            "workers": settings["workers"],
            "thread_settings": settings["thread_settings"],
            "pgm_reruns": settings.get("pgm_reruns", 0),
        },
        "paired_cpu_time_ratios": ratios,
        "rcv1_first_order_at_smallest_tolerance": rcv1_first_order,
        "fastest_second_order_configurations": fastest,
        "target_status_counts": dict(status_counts),
        "target_status_counts_by_method": {
            method: dict(counts) for method, counts in status_counts_by_method.items()
        },
        "conditions": len(statistics),
        "complete_conditions": len(variations),
        "median_cv": median(variations) if variations else None,
    }
    (destination / "facts.json").write_text(
        json.dumps(facts, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print_tsv(
        "Experimental design: datasets",
        tuple(dataset_statistics[0]),
        dataset_statistics,
    )
    print(json.dumps(facts["design"], indent=2))
    print_tsv("Figure 1: mean CPU times (s)", CONDITION_FIELDS, figure_rows)
    first_order_ratios = [row for row in ratios if row["numerator"] in ("fista", "pgm")]
    print_tsv(
        "First- and second-order methods: paired CPU-time ratios",
        tuple(ratios[0]),
        first_order_ratios,
    )
    print("\nRCV1: first-order methods at the smallest residual tolerance")
    print(json.dumps(rcv1_first_order, indent=2))
    print_tsv("Second-order configurations: fastest counts", tuple(fastest[0]), fastest)
    print_tsv("Table I: mean CPU times (s)", table_fields, table_rows)
    second_order_ratios = [
        row for row in ratios if row["numerator"].startswith("algorithm1")
    ]
    print_tsv(
        "Second-order configurations: paired CPU-time ratios",
        tuple(ratios[0]),
        second_order_ratios,
    )
    reductions = next_fastest_reductions(
        statistics,
        [
            (loss, dataset, "1e-6", tolerance)
            for loss in LOSSES
            for dataset in groups["dense"]
            for tolerance in ("1e-5", "1e-6", "1e-7")
        ],
    )
    pnopt_cases = [
        row
        for row in next_fastest_reductions(
            statistics,
            [("logit", dataset, "1e-6", "1e-8") for dataset in groups["dense"]],
        )
        if row["fastest"] == "pnopt"
    ]
    percentages = [float(row["reduction_percent"]) for row in reductions]
    print_tsv(
        "Dense datasets: second-order CPU time reductions", REDUCTION_FIELDS, reductions
    )
    if percentages:
        print(
            f"\n{len(percentages)} comparisons; percentage reduction from "
            f"{min(percentages):.2f} to {max(percentages):.2f}"
        )
    else:
        print("\nNo comparison has two complete second-order configurations")
    print_tsv(
        "Dense datasets: logistic loss at residual tolerance 1e-8",
        REDUCTION_FIELDS,
        pnopt_cases,
    )
    print("\nTermination counts by residual tolerance")
    print(
        json.dumps(
            {"total": status_counts, "by_method": status_counts_by_method}, indent=2
        )
    )
    print("\nDiscussion: coefficient of variation")
    print(
        json.dumps(
            {
                key: facts[key]
                for key in ("conditions", "complete_conditions", "median_cv")
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings, observations = collect_results(args.input)
    write_report(observations, args.output, settings=settings)


if __name__ == "__main__":
    main()
