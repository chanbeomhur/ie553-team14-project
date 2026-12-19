# Comparison of first- and second-order proximal methods

IE553 Optimization for AI — Team 14

This repository contains the numerical experiments and saved
observations supporting the Team 14 report. The experiments compare
PGM, FISTA, PNOPT, IRPN, and Algorithm 1 for L1-regularized
logistic and probit regression.

The second-order experimental design follows Section 6 of
Mordukhovich et al. (2023), *Mathematical Programming*, 198,
899–936.

https://doi.org/10.1007/s10107-022-01797-5

## Repository contents

| Path | Description |
|---|---|
| `optimization/` | Objective functions, proximal methods, and quadratic subproblem solvers |
| `run_cpu_time_comparison.py` | Numerical experiments under a common CPU time limit |
| `report_tables.py` | Reconstruction of the numerical data for Figure 1, Tables I–IV, and the Results summaries |
| `benchmark_data.py` | Dataset loading and validation |
| `benchmark_metrics.py` | First-order configurations and CPU time measurement of residual tolerance attainment |
| `paper_tables.py` | Dataset specifications and second-order configurations |
| `requirements.txt` | Benchmark software versions |
| `tests/` | Numerical regression tests |
| `results/cpu_time_comparison_3600/` | Saved experiment observations and settings |
| `results/report/` | Reconstructed numerical results |

## Software environment

The saved main benchmark used the following environment:

- Python 3.11.3
- NumPy 1.24.3
- SciPy 1.15.3
- Numba 0.57.0
- llvmlite 0.40.0
- Linux 6.8.0-149-generic, x86_64, glibc 2.35

The main benchmark used 32 concurrent worker processes.
The historical PGM reruns used 33 worker processes.
Each worker used one numerical-library thread.

The CPU model, the number of physical cores, and the total memory
of the machine were not recorded in the saved experiment settings.

Install the dependencies using Python 3.11:

```bash
python -m pip install -r requirements.txt
```

Before running the benchmark, set:

```bash
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

Run all subsequent commands from the repository root.

The benchmark runner uses Linux multiprocessing with
the `fork` start method.

## Reconstruct the report from the saved observations

The saved observations permit numerical reproduction without
downloading the datasets or rerunning the optimization algorithms.

```bash
python report_tables.py \
    --input results/cpu_time_comparison_3600 \
    --output results/report
```

The script validates experimental conditions, dataset checksums,
residual tolerances, repetition counts, and historical PGM reruns.

The script produces the following five files.

| File | Contents |
|---|---|
| `conditions.tsv` | Mean CPU times and termination statuses for every experimental condition in Tables I–IV |
| `condition_statistics.tsv` | Full-precision condition means, coefficients of variation, and repetition counts |
| `figure1.tsv` | Numerical results for Figure 1 |
| `table1.tsv` | Selected RCV1 timings retained from the earlier report layout |
| `facts.json` | Experimental design, CPU time ratios, fastest-configuration counts, termination counts, and coefficients of variation |

The script also prints, without writing them to the files above, the
18 dense-dataset comparisons supporting the percentage reductions in
CPU time relative to the next-fastest second-order configuration
(regularization parameter 1e-6, residual tolerances 1e-5, 1e-6, and
1e-7, both losses) with their minimum and maximum, and the three
logistic-regression comparisons at the smallest residual tolerance
in which PNOPT is fastest.

### Correspondence with the report

All numerical entries below are reconstructed by `report_tables.py`.

| Report result | Reproduction output |
|---|---|
| Experimental design: dataset sizes and densities | `facts.json`: `datasets` |
| Experimental design: losses, regularization parameters, residual tolerances, repetitions, CPU time limit, and worker count | `facts.json`: `design` |
| Figure 1(a): colon-cancer | `figure1.tsv`, rows for `colon-cancer` |
| Figure 1(b): RCV1 | `figure1.tsv`, rows for `rcv1_train.binary` |
| Table I: colon-cancer | `conditions.tsv`, rows for `colon-cancer` |
| Table II: leukemia | `conditions.tsv`, rows for `leukemia` |
| Table III: Duke breast-cancer | `conditions.tsv`, rows for `duke` |
| Table IV: RCV1 | `conditions.tsv`, rows for `rcv1_train.binary` |
| FISTA compared with Algorithm 1 | `facts.json`: `paired_cpu_time_ratios` |
| PGM compared with FISTA | `facts.json`: `paired_cpu_time_ratios` |
| First-order results on RCV1 at the smallest residual tolerance | `facts.json`: `rcv1_first_order_at_smallest_tolerance` |
| Fastest second-order configurations | `facts.json`: `fastest_second_order_configurations` |
| Reductions relative to the next-fastest second-order configuration on the dense datasets | Standard output headed `Dense datasets: second-order CPU time reductions`, followed by the minimum and maximum |
| PNOPT comparisons on the dense datasets under logistic loss at the smallest residual tolerance | Standard output headed `Dense datasets: logistic loss at residual tolerance 1e-8` |
| Comparisons between Algorithm 1 configurations | `facts.json`: `paired_cpu_time_ratios` |
| Successful repetitions and iteration-limit or CPU time-limit observations | `facts.json`: `target_status_counts` and `target_status_counts_by_method` |
| Discussion: median coefficient of variation | `facts.json`: `median_cv` |

Tables I–IV use all rows for the corresponding dataset, covering both loss
functions, both regularization parameters, and all six residual tolerances.
The bold entry in each row is the smallest full-precision mean CPU time among
configurations with three successful repetitions, as recorded in
`condition_statistics.tsv`. The file `table1.tsv` retains the earlier RCV1
subset at `lambda = 1e-6` and `tau` equal to `1e-6` or `1e-8`.

The serialized field names in `facts.json` retain the names
used in the saved report results.

`figure1.tsv` holds every value plotted in Figure 1. The figure shows
mean CPU time in seconds on a logarithmic scale against the residual
tolerance, with one curve per configuration and one panel per dataset.
An entry beginning with `hits=` marks a condition in which fewer than
three repetitions satisfied the stopping criterion; the figure draws it
as an open marker. This repository does not include the plotting script.

## Rerun the numerical experiments

### Datasets

Download the four datasets from the LIBSVM data repository:

https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html

```bash
mkdir -p datasets

curl -fL \
    https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/colon-cancer.bz2 \
    -o datasets/colon-cancer.bz2

curl -fL \
    https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/leu.bz2 \
    -o datasets/leu.bz2

curl -fL \
    https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/duke.bz2 \
    -o datasets/duke.bz2

curl -fL \
    https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/rcv1_train.binary.bz2 \
    -o datasets/rcv1_train.binary.bz2
```

The dataset loader accepts the compressed files.

The following SHA-256 checksums refer to the uncompressed
dataset contents:

| Dataset file | SHA-256 |
|---|---|
| `colon-cancer` | `647eb57da9d5df273c8728a19033d80cf09bca70f4d35d1a2de5a281036bf35b` |
| `leu` | `95d1d089712937c6661d3beb218bcb02be5b0f7c17c13cbdbb19787b1fce87f8` |
| `duke` | `bf4e619c4b6b4b934164dfd860f323dddd777e75ada05f162b5c4d537e76b7b2` |
| `rcv1_train.binary` | `602a02985f2d6b00832603f56c4f41a6b73c04a14197da885f1b2177c2da590d` |

For example:

```bash
bzip2 -dc datasets/colon-cancer.bz2 | sha256sum
```

The corresponding dataset checksums are also recorded in
`results/cpu_time_comparison_3600/settings.json`.

### Experimental design

- Loss functions: logistic and probit.
- Regularization parameters: 1e-4 and 1e-6.
- Residual tolerances: 1e-3 through 1e-8.
- Initial point: zero vector.
- First-order methods: PGM and FISTA.
- Second-order methods: PNOPT, IRPN with rho = 0 and 0.5,
  and Algorithm 1 with rho = 0.1, 0.5, and 1.
- Three repetitions per configuration.
- CPU time limit: 3,600 process CPU seconds per run.

Each PGM or FISTA run records the first attainment of all
six residual tolerances. Each second-order configuration
is run independently at each residual tolerance.

There are 1,824 benchmark runs and 2,304 residual tolerance
observations.

The order of execution is randomized with the fixed
scheduling seed 20261127. The optimization configurations
reported in the paper are deterministic.

Dataset preprocessing and coordinate gradient descent
compilation occur before the timed optimization runs.

### Execute the benchmark

```bash
python run_cpu_time_comparison.py \
    --data-dir datasets \
    --output-dir results/my_rerun \
    --cpu-seconds 3600 \
    --workers 32
```

This writes new experiment observations without modifying
the saved observations supporting the report.

The default output directory is `results/my_rerun`, which is
excluded from version control. The default CPU time limit is
100 seconds and the default number of workers is 1; the command
above sets the values used for the saved observations.

An interrupted benchmark can be continued by running the
same command with `--resume`. The saved settings and software
environment must match.

Reconstruct the numerical results of the new benchmark:

```bash
python report_tables.py \
    --input results/my_rerun \
    --output results/my_rerun/report
```

CPU time measurements depend on the hardware and execution
environment. A new benchmark is not expected to reproduce
the historical CPU times byte-identically.

## Historical PGM reruns

The original benchmark imposed an outer iteration limit
on first-order methods.

Thirty-three PGM runs reached that limit and were restarted
without the outer iteration limit, retaining the original
3,600-second CPU time limit.

These additional observations are preserved in
`results/cpu_time_comparison_3600/pgm_cpu_only/`.

For each residual tolerance, the report retains the original
CPU time when the original run satisfied the stopping
criterion. Otherwise, it uses the corresponding observation
from the restarted run.

The current runner executes PGM and FISTA without an outer
iteration limit, so it does not require this historical
restart procedure.

The file `results/cpu_time_comparison_3600/reproduction/completed.json`
records zero reruns of second-order runs. No script reads it.

## Statistical summaries

A condition-level mean CPU time is reported only when all
three repetitions satisfy the residual tolerance within
the CPU time limit.

The coefficient of variation is the sample standard
deviation of the three CPU times divided by their mean.

Ratios between configurations are averaged over conditions
where both configurations have three successful repetitions.

The fastest second-order configuration is determined among
configurations with three successful repetitions.

The percentage reduction relative to the next-fastest
configuration is 100 times one minus the ratio of their
condition-level mean CPU times.

Unsuccessful observations are reported by termination
status and number of successful repetitions. They are not
replaced with the CPU time limit.

## Numerical regression tests

```bash
python -m unittest discover -s tests
```

To check the saved report outputs without modifying them:

```bash
out=$(mktemp -d)

python report_tables.py \
    --input results/cpu_time_comparison_3600 \
    --output "$out"

diff -r results/report "$out"
```

A successful reconstruction produces no differences.

## References

Mordukhovich, B. S., Yuan, X., Zeng, S., and Zhang, J. (2023).
A globally convergent proximal Newton-type method in nonsmooth
convex optimization. *Mathematical Programming*, 198, 899–936.

https://doi.org/10.1007/s10107-022-01797-5
