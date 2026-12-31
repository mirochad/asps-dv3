# DV3: exact and approximate Data Shapley

DV3 compares exact Shapley for 12 training points with TMC and balanced
stratified convergence. The n=12 multi-dataset/noise suite is also implemented.
TMC is also run at n=500 and n=2,000 on all three datasets and noise rates.
The main direct comparison uses n=12. A separate scaling experiment
covers n=6, 8, 10 and 12 with all methods and an untruncated control.

## Run

```bash
cd asps-dv3
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python exact_shapley.py --seed 0 --output results/exact_seed0
```

## Hardware, software and reproducibility

The recorded benchmark environment was a Microsoft Windows 11 Pro host
(version 10.0.26300, build 26300) running Ubuntu 22.04.4 LTS under WSL2
(kernel 6.18.58.1-microsoft-standard-WSL2). The Windows host CPU was an Intel Core i7-14700KF
with 20 physical cores and 28 logical processors. Inside WSL, `lscpu` reported
28 CPUs arranged as 14 cores with 2 threads per core. AVX2 was present in the
WSL CPU flags. WSL reported about 31 GiB of available RAM. The host disk was a
Samsung 990 PRO 4 TB NVMe SSD. WSL exposes the disk as a virtual device, so
the SSD identification comes from the Windows host.

The benchmark virtual environment used Python 3.12.16. Direct dependency
versions were NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.9.1, SciPy 1.17.1,
Matplotlib 3.11.2, pyDVL 0.10.0 and pytest 9.2.0. The installed environment
matched `requirements.lock.txt`, which pins the transitive dependencies too.
No GPU is used. Docker is not required for this setup.

The repository is <https://github.com/mirochad/asps-dv3.git>. Original pilot
outputs under `results/tmc/`, `results/comparison/` and `results/cost/` were
produced from commit `cd9424511e4d1eacfb351790163322ff0fe451f7`. The full DV3
dataset suite and large TMC sweep were produced from commit
`cadf531526016410c7b66fa325edc702fa3d5b9f`. The original repeated noisy n=12 measurements are described in commit
`cea65cf5472e05e37c30c5cbd19ea05c81c9cad0`. Use `git rev-parse HEAD`
on the submitted revision to identify the updated scripts.

From the repository root in WSL2, the complete setup and experiment commands
are:

```bash
python3.12 -m venv .venv312
.venv312/bin/python -m pip install -r requirements.lock.txt
.venv312/bin/python -m pytest -q
.venv312/bin/python exact_shapley.py --seed 0 --output results/exact_seed0
.venv312/bin/python benchmark_tmc.py --output results/tmc
.venv312/bin/python benchmark_all.py --output results/comparison
.venv312/bin/python benchmark_cost.py --output results/cost
export DV3_DATA_ROOT="$HOME/.cache/asps-dv3"
.venv312/bin/python dataset_suite.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv312/bin/python benchmark_scaling.py
.venv312/bin/python benchmark_dataset_suite.py --output results/dataset_suite
.venv312/bin/python plot_dataset_convergence.py --input results/dataset_suite --output results/dataset_suite/value_f1_convergence.png
.venv312/bin/python plot_point_removal.py --suite n12 --input results/dataset_suite --output results/dataset_suite/point_removal.png
.venv312/bin/python benchmark_dataset_cost.py --output results/dataset_cost
.venv312/bin/python benchmark_dataset_cost.py --output results/dataset_cost_noisy --noise-rates 0.05 0.10 0.20 --repetitions 5
.venv312/bin/python benchmark_large_tmc.py --output results/large_tmc_final_corrected --jobs 4 --resume
.venv312/bin/python plot_point_removal.py --suite large --input results/large_tmc_final_corrected --output results/large_tmc_final_corrected/point_removal.png
```

Before running `dataset_suite.py` or either dataset cost command, set the
persistent cache root with `export DV3_DATA_ROOT="$HOME/.cache/asps-dv3"`.

The exact run uses data/split seed 0. TMC and stratified convergence use fixed
data/model seed 0 and estimator seeds 0, 1 and 2. TMC checkpoints are 10, 25,
50, 100 and 200 permutations, with tolerance 0.01 and patience 3. Stratified
checkpoints are 1, 2, 4, 8 and 16 balanced rounds. The cost runner uses the
same budgets, one discarded warmup and five measured repetitions per
estimator seed and budget.

For timing terminology, a cold-start run would include process startup,
imports, data loading and game setup after clearing the OS file cache; cold
start is not measured. A warm run here starts a fresh child process after the
configuration's discarded warmup, but the OS file cache and CPU caches may
remain warm. The measured timer starts after imports and fixed-game setup and
covers valuation and aggregation. No OS cache flush is performed. Therefore
these are isolated valuation timings, not end-to-end cold-start timings or
cold-disk measurements. The first fresh child process per configuration is
discarded as warmup. Peak RSS includes imports and the process runtime baseline.
The n=12 repeated cost runner executes child measurements sequentially with one
active benchmark process. There is no client/server service, so closed-loop and
open-loop request modes do not apply. The large TMC sweep uses four independent
worker processes; its timings are reported per worker with up to four simultaneous workers.

## Three-dataset and label-noise suite

The n=12 exact/TMC/stratified suite uses `2dplanes` (OpenML data id 727),
`electricity` (OpenML data id 44080) and `imdb-embeddings`. The first two use
numeric OpenML features. IMDb is represented by a 128-dimensional TF-IDF plus
TruncatedSVD embedding. The vectorizer and SVD are fitted on the official IMDb
training split with seed 0. IMDb's official test split is divided evenly into
clean validation and test sets. The other datasets use stratified 60/20/20
train/validation/test splits with seed 0.

OpenML categorical columns are excluded; non-finite rows are removed before
splitting. The local IMDb representation uses `TfidfVectorizer` with 8,000
maximum features, `min_df=3`, `max_df=0.95`, English stop words and sublinear
term frequency, followed by 128-component `TruncatedSVD` (`n_iter=5`, seed 0).
The saved `.npz` contains the resulting float32 embeddings. This is a locally
generated, cached CPU text embedding rather than an embedding downloaded from
OpenDataVal.

Run the suite from WSL2 with a persistent local data cache:

```bash
export DV3_DATA_ROOT="$HOME/.cache/asps-dv3"
.venv312/bin/python dataset_suite.py
.venv312/bin/python benchmark_dataset_suite.py --output results/dataset_suite
.venv312/bin/python benchmark_dataset_cost.py --output results/dataset_cost --noise-rates 0 --repetitions 5
.venv312/bin/python benchmark_dataset_cost.py --output results/dataset_cost_noisy --noise-rates 0.05 0.10 0.20 --repetitions 5
```

The suite runs exact Shapley, TMC and stratified pyDVL at n=12 for clean data
and target noise rates 5%, 10% and 20%. Noise is injected into training labels
only. Since rates are discrete at n=12, the implementation flips
`floor(rate * n + 0.5)` labels and records the realized rate. Thus 5% and 10% each
flip one of 12 labels (8.33%), while 20% flips two (16.67%). The 0% case is a
clean-data control. For n=12, both one-flip targets use the same point (index 10).
Plots use realized rates and display this case once, using the 5% timing series.
The CSVs preserve both target labels. The suite writes convergence, value, stability and
point-removal CSV files and a quality/cost plot. The separate cost runner
measures clean data across all three datasets, with one discarded warmup and
five measured fresh-child runs per configuration. Large n=500 and n=2,000
sampling runs are not part of this n=12 suite.

For the noisy n=12 configurations, the separate repeated cost run uses the
same five-repetition protocol at target noise rates 5%, 10% and 20%. It records
five fresh-process timings for each estimator seed and budget (15 observations
per sampled-method summary, five for exact), with one discarded warmup per
configuration. `results/dataset_cost_noisy/quality_cost_noisy.png` plots noisy-
label F1 against median isolated valuation time, with timing and seed standard
deviation error bars.
For reporting repeated n=12 timings, use `cost_summary.csv`; the wall-time
columns in `dataset_suite/convergence.csv` are per-seed convergence-run timings,
not the five-repetition cost summaries. In `quality_cost_noisy.png`, horizontal
error bars show the sample SD of timing observations (five repetitions per
seed, 15 observations for sampled methods), and vertical error bars show the
sample SD of F1 across the three estimator seeds. The p95 and p99 values are
descriptive tail estimates from 15 observations for sampled methods and five
for exact Shapley.

For an explicit values/F1 convergence figure on one dataset, run:

```bash
.venv312/bin/python plot_dataset_convergence.py --input results/dataset_suite \
  --output results/dataset_suite/value_f1_convergence.png \
  --dataset 2dplanes --noise-rate 0.20
```

The figure compares TMC and stratified point-value trajectories with exact
Shapley values. It shows mean F1 with error bars of plus/minus one standard
deviation across the three estimator seeds. It uses seed 0 for point-value
trajectories and plots all 12 points, colored by whether their labels were
injected as noise.

Generate the required test-accuracy point-removal plots from the saved CSVs:

```bash
.venv312/bin/python plot_point_removal.py --suite n12 \
  --input results/dataset_suite --output results/dataset_suite/point_removal.png
.venv312/bin/python plot_point_removal.py --suite large \
  --input results/large_tmc_final_corrected \
  --output results/large_tmc_final_corrected/point_removal.png
```

At n=12 color shows realized noise. At larger sizes realized and target rates agree.
At 100% removal no model can be fitted. CSVs retain the conventional zero for
compatibility and plots stop at 75%. Solid lines remove high-value points
first and dashed lines remove low-value points first. Shaded bands show ±1
standard deviation across estimator seeds; exact Shapley has one deterministic
run and therefore no band.

## Quality at a common error threshold

The cost runner writes `quality_cost.csv` with precision, recall, F1, RMSE and
mean pairwise Spearman for sampled methods. Exact is deterministic, so it
has no seed pairs. In `matched_quality.csv` each method gets the same RMSE
ceilings (0.005, 0.01 and 0.02). The selected checkpoint has the lowest
observed median time among those meeting the ceiling on mean RMSE. Missing
targets are marked `reached=False`. This descriptive comparison uses the
observed grid without interpolation or a separate tuning set. To regenerate
these files from matching cost and quality runs, use:

```bash
.venv312/bin/python benchmark_dataset_cost.py --plot-only --output results/dataset_cost
.venv312/bin/python benchmark_dataset_cost.py --plot-only --output results/dataset_cost_noisy
```

## Small-n scaling and truncation control

```bash
export DV3_DATA_ROOT="$HOME/.cache/asps-dv3"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv312/bin/python benchmark_scaling.py
```

On clean 2dplanes, use split seed 0 at n=6, 8, 10 and 12. Each size uses a
stratified draw from the same training pool. Exact evaluates all subsets.
TMC and ordinary permutation MC share 50 permutations per seed with respective
tolerances 0.01 and 0. Stratified uses two balanced rounds. One warmup with
seed 999999 is discarded per size and method. Five observations use estimator
seeds 0–4, or five repetitions of the deterministic exact game. Each observation
runs in a fresh sequential Linux fork with one BLAS thread. Timers exclude
setup and IPC. RSS includes inherited memory, so compare memory within this
experiment. The warm/cold cache policy matches the main suite. The outputs in
`results/scaling/` include values, pairwise stability, raw and summarized costs,
configuration and `scaling.png`. RMSE and rank correlations use the exact game
at the same size.

## TMC scaling at n=500 and n=2,000

`benchmark_large_tmc.py` runs the sampling-based TMC estimator at both training
sizes for `2dplanes`, `electricity` and `imdb-embeddings`, with exact 5%, 10%
and 20% symmetric label-noise counts. Each configuration uses five estimator
seeds and cumulative checkpoints of 10, 25, 50, 100 and 200 permutations.
It discards one full-budget fresh-process warmup per dataset/noise/size, then
uses the five estimator-seed runs as repeated timing observations. Processes
are fresh; the OS file cache may be warm and is not flushed. The runner reports
F1 for noisy-label detection, Spearman stability across seeds, point-removal
accuracy, utility evaluation counts, wall time and process peak RSS. At these
sizes the requested noise counts are exact (25/50/100 for n=500 and
100/200/400 for n=2,000).

The completed full sweep is in `results/large_tmc_final_corrected/`. It used
18 discarded full-budget warmups, then five estimator seeds per dataset/noise/
size, with four independent worker processes at a time. The OS page cache may
be warm and was not flushed. Report large-sweep timing as a four-process batch
run; these times describe concurrent benchmark processes rather than isolated
single-process latency. A client/server request mode does not apply here.

Run or resume it from WSL2 after setting `DV3_DATA_ROOT` as above:

```bash
.venv312/bin/python benchmark_large_tmc.py \
  --output results/large_tmc_final_corrected --jobs 4 --resume
```

To rebuild summaries without starting any valuation workers, use
`--aggregate-only` in place of `--resume`. The command checks warmups and
measured configurations and requires the original worker count. Use a new
output directory for a different protocol. Read values with
`pd.read_csv(path, float_precision="round_trip")`. Low-first ranking breaks
ties by ascending training index. High-first reverses this order. Spearman
uses average ranks for tied values. Historical workers used unstable sorting,
so aggregation rebuilds detection metrics from the original point values and
refits the inexpensive removal models for those workers using the local dataset
cache. Use the root-level summaries for analysis. Worker CSVs retain their
original measurements.

Each dataset/noise/size/seed result is saved separately so the full sweep can
resume after interruption. To resume explicitly, add `--resume`; use
`--no-resume` to replace existing per-seed runs. The runner uses four worker
processes by default; adjust this with `--jobs`. Aggregated outputs include
`convergence.csv`, `values.csv`, `stability.csv`, `point_removal.csv`,
`quality_final.csv`, `cost_quality_summary.csv` and `quality_cost.png`.
The aggregation has 450 convergence rows, 562,500 point-value rows, 900
pairwise seed-correlation rows, 900 point-removal rows and 90 final quality/cost
summary rows. `quality_cost.png` plots F1 convergence and quality versus time.
`point_removal.png` is generated separately with `plot_point_removal.py`.

At 200 permutations, the mean noisy-label F1 across five seeds ranges from
0.262 to 0.657 over the 18 dataset/size/noise configurations. Mean pairwise
Spearman correlation across seeds averages 0.410 (range 0.179 to 0.646). At 50%
point removal, mean test accuracy is 0.565 when removing high-value points
first and 0.791 when removing low-value points first. Median TMC time at the
200-permutation checkpoint ranges from 50.6 seconds to 2,870.6 seconds. These
are per-worker valuation times with up to four concurrent processes, and TMC uses truncation tolerance 0.01 with
patience 3; utility-fit counts therefore remain below the untruncated maximum
in many configurations. Read p95/p99 from `cost_quality_summary.csv` as
descriptive tail estimates based on five seed-level observations.

The starter dataset is scikit-learn's built-in Breast Cancer dataset (no download).
Splits are stratified: 60% candidate training pool, 20% validation, 20% test;
12 stratified points are selected from the training pool. Saved indices make
the split reproducible. Scaling is fitted once on these 12 input vectors and
held fixed across coalitions, defining a fixed-representation valuation game.
The test set is used only for a final accuracy measurement.

Utility is validation accuracy. All 4,096 coalition utilities are recorded.
The empty coalition has utility zero; a one-class coalition uses a constant
classifier. Other coalitions train logistic regression with fixed settings.
These conventions are part of the game and must stay identical across future
estimators. Coalition evaluations and actual model fits are counted separately.
Across all datasets the utility model is `LogisticRegression(solver="liblinear",
C=1.0, penalty="l2", max_iter=2000, random_state=split_seed)` with the other
scikit-learn defaults unchanged. A `StandardScaler` is fitted once on each
selected training set and reused for all coalitions; validation and test
features use that same transform. The empty coalition has utility zero, and a
one-class coalition is scored with a constant prediction without fitting a
logistic model.

Each run writes point values, coalition utilities, split indices and metrics
under the chosen output directory. Valuation wall time includes data loading,
preprocessing, coalition evaluation and exact aggregation, excluding the final
test model and file writing. Peak RSS is the Linux process high-water mark,
including imports, rather than incremental method-only memory.

## TMC-Shapley convergence

With the virtual environment activated (Python 3.12 on Linux/WSL):

```bash
python benchmark_tmc.py
```

This recomputes exact Shapley and runs 10, 25, 50, 100 and 200 permutations
with estimator seeds 0, 1, 2. The data split, representation and logistic model
seed stay fixed (`--split-seed 0`) across every method and estimator seed.
Both exact and TMC use `LogisticGame` from `valuation_game.py`.

Every permutation adds points in random order and averages their marginal
validation-accuracy contributions. By default the remaining marginals are set
to zero once three consecutive prefix utilities are within absolute accuracy
0.01 of the full-training utility. This is a configurable heuristic and can
introduce bias; accuracy is not monotone in coalition size. Use
`--tolerance 0` to disable truncation and run ordinary permutation Monte Carlo
as a control. The empty/full reference evaluations are included in cost counts.
No coalition cache or exact-utility lookup is used by TMC: its costs represent
actual retraining. Checkpoints are cumulative within one run, not independent
restarts. Wall time excludes checkpoint reporting and data preparation; exact
time includes data preparation and aggregation as documented above.

Outputs in `results/tmc/`:

- `exact/`: freshly computed exact reference and saved split indices.
- `config.json`: data and estimator seeds, budgets and truncation parameters.
- `convergence.csv`: RMSE, Spearman against exact, time, utility calls, actual
  fits, truncation count and process peak RSS at each checkpoint/seed.
- `values.csv`: every point's estimate and exact value at each checkpoint.
- `stability.csv`: pairwise Spearman between estimator seeds at each budget.
- `convergence.png`: error/rank versus budget and error versus wall time.
- `value_convergence.png`: estimated values versus budget for estimator seed 0.

Peak RSS in this combined runner is the process lifetime high-water mark,
including the exact reference and prior runs, not isolated per-method memory.
It must not be used as a fair method-memory comparison until subprocess-based
measurement is added. No noisy-label F1 is reported yet: these are clean-data
convergence experiments. Sampling error need not decrease at every checkpoint.

For an untruncated control with the same budgets:

```bash
python benchmark_tmc.py --tolerance 0 --output results/mc_control
```

## Compare all three methods

```bash
python benchmark_all.py
```

This recomputes exact Shapley and TMC, then runs a coalition-size-stratified
estimator using **pyDVL 0.10's `StratifiedSampler`** with `ConstantSampleSize`.
The aggregation is implemented explicitly in `stratified_shapley.py`; it is
not pyDVL's convenience `StratifiedShapleyValuation` class. Unlike that class's
random size/index selection, our balanced round samples one uniform subset
for every point and every size `k=0,...,n-1`. Averaging marginal contributions
within each size, then assigning weight `1/n` to each size, estimates Shapley.
There is no truncation or cache in the stratified method.

One round uses `n*n` marginal samples and `2*n*n` utility evaluations (288
evaluations at n=12). Default round checkpoints are 1, 2, 4, 8, 16; these are
**not equivalent to permutation counts**. Compare the methods by actual utility
evaluations, model fits or time. Empty and one-class evaluations do not train a
model. Three estimator seeds share the exact same data/model seed and splits.

Outputs are under `results/comparison/`:

- `tmc/`: exact reference, TMC checkpoints and their original plots.
- `convergence.csv`, `values.csv`, `stability.csv`: both approximate methods,
  including explicit method names and budget units.
- `stratum_counts.csv`: coverage for every point/size at every checkpoint.
- `config.json`: experiment parameters.
- `quality_cost.png`: mean quality versus actual effort across the three seeds.
- `seed_convergence.png`: individual-seed error and pairwise rank stability.
- `stratified_values.png`: stratified point-value convergence for seed 0.

The process peak-memory limitation documented above still applies. Exact time
includes data preparation while estimator timings exclude it; large cost claims
require a later unified timing/memory protocol. These are small clean-data pilot
results, not the complete final benchmark. Unbiased stratified sampling does not
force the efficiency identity to hold at a finite budget.

Optional controls:

```bash
python benchmark_all.py --tolerance 0 --output results/comparison_untruncated
python benchmark_all.py --rounds 1 2 4 8 16 32 --output results/comparison_more_rounds
```

## Local files and Git

Do not commit virtual environments (`.venv/`, `.venv312/`), generated `results/`,
or accidentally pasted terminal commands saved as files. Recreate dependencies
from `requirements.lock.txt`. On WSL you can activate your existing `.venv312`
instead of creating the `.venv` shown in the setup example.

## Repeated, isolated cost measurements

`benchmark_cost.py` provides a separate cost protocol for exact, TMC and
stratified valuation. It starts a fresh child process for each method, budget,
and estimator seed; discards one warmup; then records five timed repetitions by
default. Timing covers valuation only, beginning after imports and fixed-game
setup. Thus exact and sampled-method times use the same timing boundary. The
fresh-process RSS includes imports and runtime baseline, but excludes memory
from other methods or previous runs. This is a process peak, not incremental
method-only memory.

```bash
python benchmark_cost.py --output results/cost

```

`cost_raw.csv` contains each observation. `cost_summary.csv` reports median,
sample standard deviation, and p50/p95/p99 wall time at each budget; summaries
pool the three estimator seeds and five repetitions. `cost_config.json` records
the split, budgets, seeds, warmup policy and measurement boundaries. Since
percentiles come from a small sample, p95 and p99 should be read as descriptive
values; collect more repetitions if tail latency is a central claim. Use the
convergence files for valuation quality and the cost files for comparable
resource measurements. When `results/comparison/convergence.csv` exists, the
runner also writes `quality_cost_isolated.png`, combining its RMSE values with
the isolated median times. Recreate only that plot after changing inputs with:

```bash
python benchmark_cost.py --plot-only --output results/cost
```
