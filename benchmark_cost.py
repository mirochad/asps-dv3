"""Repeated, process-isolated cost measurements for the DV3 estimators.

Each timed observation runs in a fresh child process so peak RSS is specific to
one method/budget. One warmup is discarded, followed by five measured runs.
Only valuation work is timed; process startup, imports and LogisticGame setup are
excluded. The utility itself counts coalition calls and fitted models.
"""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exact_shapley import shapley_from_utilities
from stratified_shapley import stratified_shapley
from tmc_shapley import tmc_shapley
from valuation_game import LogisticGame


def _peak_rss_mib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    return value / (1024 * 1024 if sys.platform == "darwin" else 1024)


def _measure(method, budget, split_seed, estimator_seed, tolerance):
    game = LogisticGame(split_seed)
    started = time.perf_counter()
    if method == "Exact":
        utilities = np.array([game(mask) for mask in range(1 << game.n)])
        shapley_from_utilities(utilities, game.n)
    elif method == "TMC":
        list(tmc_shapley(game, game.n, [budget], estimator_seed,
                         tolerance=tolerance, patience=3))
    elif method == "Stratified":
        list(stratified_shapley(game, game.n, [budget], estimator_seed))
    else:
        raise ValueError(f"Unknown method: {method}")
    elapsed = time.perf_counter() - started
    return dict(wall_seconds=elapsed, utility_evaluations=game.calls,
                model_fits=game.fits, peak_process_rss_mib=_peak_rss_mib())


def _worker(args):
    print(json.dumps(_measure(args.method, args.budget, args.split_seed,
                              args.estimator_seed, args.tolerance)))


def _child_measure(script, method, budget, split_seed, estimator_seed, tolerance):
    command = [sys.executable, str(script), "--worker", "--method", method,
               "--budget", str(budget), "--split-seed", str(split_seed),
               "--estimator-seed", str(estimator_seed), "--tolerance", str(tolerance)]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def benchmark_cost(output="results/cost", split_seed=0,
                   permutations=(10, 25, 50, 100, 200),
                   rounds=(1, 2, 4, 8, 16), estimator_seeds=(0, 1, 2),
                   repetitions=5, tolerance=0.01):
    if repetitions < 5:
        raise ValueError("At least five measured repetitions are required")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    # Exact is deterministic for the fixed split and has no estimator seed.
    configs = [("Exact", 0, 0)]
    configs += [("TMC", budget, seed) for budget in permutations for seed in estimator_seeds]
    configs += [("Stratified", budget, seed) for budget in rounds for seed in estimator_seeds]

    raw = []
    for method, budget, seed in configs:
        # Warmup uses the same deterministic configuration and is not retained.
        _child_measure(script, method, budget, split_seed, seed, tolerance)
        for repetition in range(1, repetitions + 1):
            result = _child_measure(script, method, budget, split_seed, seed, tolerance)
            raw.append(dict(method=method, budget=budget, estimator_seed=seed,
                            repetition=repetition, **result))
        print(f"Measured {method} budget={budget} seed={seed}", flush=True)

    raw_frame = pd.DataFrame(raw)
    raw_frame.to_csv(destination / "cost_raw.csv", index=False)
    summaries = []
    for (method, budget), group in raw_frame.groupby(["method", "budget"], sort=False):
        # Summarize all seed/repetition observations at a fixed work budget.
        row = dict(method=method, budget=int(budget), observations=len(group),
                   utility_evaluations=int(group.utility_evaluations.median()),
                   model_fits=int(group.model_fits.median()))
        for column in ("wall_seconds", "peak_process_rss_mib"):
            values = group[column].to_numpy()
            row[f"{column}_median"] = float(np.median(values))
            row[f"{column}_std"] = float(np.std(values, ddof=1))
            if column == "wall_seconds":
                row["wall_seconds_p50"] = float(np.percentile(values, 50))
                row["wall_seconds_p95"] = float(np.percentile(values, 95))
                row["wall_seconds_p99"] = float(np.percentile(values, 99))
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(destination / "cost_summary.csv", index=False)
    config = dict(split_seed=split_seed, estimator_seeds=list(estimator_seeds),
                  permutations=list(permutations), rounds=list(rounds),
                  repetitions=repetitions, discarded_warmups=1, tolerance=tolerance,
                  timing_scope="valuation only; excludes child startup/imports/game setup",
                  memory_scope="per-child process peak RSS; includes imports and runtime baseline",
                  summary_scope="median and sample SD across estimator seeds and repetitions")
    (destination / "cost_config.json").write_text(json.dumps(config, indent=2))
    return summary


def plot_quality_cost(output="results/cost", quality="results/comparison/convergence.csv"):
    """Plot existing convergence quality against isolated median valuation time."""
    destination = Path(output)
    costs = pd.read_csv(destination / "cost_summary.csv")
    convergence = pd.read_csv(quality)
    fig, ax = plt.subplots(figsize=(7, 5))
    for method in ("TMC", "Stratified"):
        quality_rows = convergence[convergence.method == method].groupby("budget", as_index=False).rmse.mean()
        cost_rows = costs[costs.method == method]
        joined = quality_rows.merge(cost_rows, on="budget", validate="one_to_one").sort_values("budget")
        ax.plot(joined.wall_seconds_median, joined.rmse, "o-", label=method)
    exact_time = float(costs.loc[costs.method == "Exact", "wall_seconds_median"].iloc[0])
    ax.scatter([exact_time], [0], marker="*", s=140, color="black", label="Exact")
    ax.set(xlabel="Median valuation time (seconds; isolated runs)", ylabel="Mean RMSE vs exact Shapley",
           title="Valuation quality versus measured cost")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination / "quality_cost_isolated.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=["Exact", "TMC", "Stratified"])
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--estimator-seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--output", default="results/cost")
    parser.add_argument("--permutations", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--estimator-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--plot-only", action="store_true", help="Create the quality-cost plot from existing CSV files")
    args = parser.parse_args()
    if args.worker:
        _worker(args)
    elif args.plot_only:
        plot_quality_cost(args.output)
    else:
        summary = benchmark_cost(args.output, args.split_seed, args.permutations,
                                 args.rounds, args.estimator_seeds,
                                 args.repetitions, args.tolerance)
        quality = Path(args.output).parent / "comparison/convergence.csv"
        if quality.exists():
            plot_quality_cost(args.output, quality)
        print(summary.to_string(index=False))
