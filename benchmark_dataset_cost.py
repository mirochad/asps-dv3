"""Repeated isolated timing for the three-dataset n=12 DV3 suite."""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset_suite import build_game_data
from exact_shapley import shapley_from_utilities
from stratified_shapley import stratified_shapley
from tmc_shapley import tmc_shapley


DATASETS = ("2dplanes", "electricity", "imdb-embeddings")
ESTIMATOR_SEEDS = (0, 1, 2)
PERMUTATIONS = (10, 25, 50, 100, 200)
STRATIFIED_ROUNDS = (1, 2, 4, 8, 16)


def _measure(method, dataset, noise_rate, split_seed, estimator_seed, budget,
             tolerance):
    game, _, metadata = build_game_data(dataset, 12, noise_rate, split_seed,
                                         noise_seed=0)
    started = time.perf_counter()
    if method == "Exact":
        utilities = np.asarray([game(mask) for mask in range(1 << game.n)])
        shapley_from_utilities(utilities, game.n)
    elif method == "TMC":
        list(tmc_shapley(game, game.n, [budget], estimator_seed,
                         tolerance=tolerance, patience=3))
    elif method == "Stratified":
        list(stratified_shapley(game, game.n, [budget], estimator_seed))
    else:
        raise ValueError(f"Unknown method {method}")
    elapsed = time.perf_counter() - started
    return dict(wall_seconds=elapsed, utility_evaluations=game.calls,
                model_fits=game.fits,
                realized_noise_rate=metadata["realized_noise_rate"],
                peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def _worker(args):
    print(json.dumps(_measure(args.method, args.dataset, args.noise_rate,
        args.split_seed, args.estimator_seed, args.budget, args.tolerance)))


def _child_measure(script, method, dataset, noise_rate, split_seed,
                   estimator_seed, budget, tolerance):
    command = [sys.executable, str(script), "--worker", "--method", method,
        "--dataset", dataset, "--noise-rate", str(noise_rate),
        "--split-seed", str(split_seed), "--estimator-seed", str(estimator_seed),
        "--budget", str(budget), "--tolerance", str(tolerance)]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def benchmark_dataset_cost(output="results/dataset_cost", split_seed=0,
                           noise_rates=(0.0,), repetitions=5, tolerance=0.01):
    if repetitions < 5:
        raise ValueError("At least five measured repetitions are required")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    configs = []
    for dataset in DATASETS:
        for rate in noise_rates:
            configs.append(("Exact", dataset, rate, split_seed, 4096))
            configs.extend(("TMC", dataset, rate, seed, budget)
                for budget in PERMUTATIONS for seed in ESTIMATOR_SEEDS)
            configs.extend(("Stratified", dataset, rate, seed, budget)
                for budget in STRATIFIED_ROUNDS for seed in ESTIMATOR_SEEDS)

    observations = []
    for method, dataset, rate, seed, budget in configs:
        _child_measure(script, method, dataset, rate, split_seed, seed, budget, tolerance)
        for repetition in range(1, repetitions + 1):
            result = _child_measure(script, method, dataset, rate, split_seed,
                                    seed, budget, tolerance)
            observations.append(dict(method=method, dataset=dataset,
                target_noise_rate=rate, estimator_seed=seed, budget=budget,
                budget_unit=("coalitions" if method == "Exact" else
                    "permutations" if method == "TMC" else "balanced_rounds"),
                repetition=repetition, **result))
        print(f"Measured {dataset} {method} noise={rate:.0%} budget={budget} seed={seed}",
              flush=True)

    raw = pd.DataFrame(observations)
    raw.to_csv(root / "cost_raw.csv", index=False)
    summaries = []
    keys = ["dataset", "target_noise_rate", "method", "budget", "budget_unit"]
    for key, group in raw.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row["observations"] = len(group)
        row["utility_evaluations"] = int(group.utility_evaluations.median())
        row["model_fits"] = int(group.model_fits.median())
        for column in ("wall_seconds", "peak_process_rss_mib"):
            values = group[column].to_numpy()
            row[f"{column}_median"] = float(np.median(values))
            row[f"{column}_std"] = float(np.std(values, ddof=1))
            if column == "wall_seconds":
                row["wall_seconds_p50"] = float(np.percentile(values, 50))
                row["wall_seconds_p95"] = float(np.percentile(values, 95))
                row["wall_seconds_p99"] = float(np.percentile(values, 99))
        summaries.append(row)
    costs = pd.DataFrame(summaries)
    costs.to_csv(root / "cost_summary.csv", index=False)
    (root / "cost_config.json").write_text(json.dumps({
        "datasets": DATASETS, "noise_rates": list(noise_rates),
        "n_train": 12, "split_seed": split_seed,
        "estimator_seeds": ESTIMATOR_SEEDS, "repetitions": repetitions,
        "discarded_warmups": 1, "tmc_permutations": PERMUTATIONS,
        "stratified_rounds": STRATIFIED_ROUNDS, "tmc_tolerance": tolerance,
        "tmc_patience": 3,
        "timing_scope": "valuation and exact aggregation; excludes imports, dataset loading, and game setup",
        "memory_scope": "fresh child process peak RSS including imports and runtime baseline",
    }, indent=2))

    plot_quality_cost(output)
    return costs


def plot_quality_cost(output="results/dataset_cost"):
    root = Path(output)
    costs = pd.read_csv(root / "cost_summary.csv")
    quality_path = root.parent / "dataset_suite" / "convergence.csv"
    quality = pd.read_csv(quality_path)
    keys = ["dataset", "target_noise_rate", "method", "budget", "budget_unit"]
    quality = quality.groupby(keys, as_index=False).agg(
        rmse=("rmse", "mean"), f1=("f1", "mean"),
        f1_std=("f1", "std"))
    joined = quality.merge(costs, on=keys, validate="one_to_one")
    joined.to_csv(root / "quality_cost.csv", index=False)
    clean = joined[joined.target_noise_rate == 0]
    if not clean.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for (dataset, method), group in clean[clean.method != "Exact"].groupby(
                ["dataset", "method"]):
            ax.plot(group.wall_seconds_median, group.rmse, "o-",
                    label=f"{dataset} {method}")
        ax.set(xlabel="Median valuation time (seconds, isolated runs)",
               ylabel="RMSE versus exact Shapley", title="Clean data, n=12")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / "quality_cost.png", dpi=160)
        plt.close(fig)

    noisy = joined[(joined.target_noise_rate > 0) & (joined.method != "Exact")]
    if not noisy.empty:
        datasets = list(noisy.dataset.drop_duplicates())
        fig, axes = plt.subplots(len(datasets), 1, figsize=(9, 12),
                                 sharey=True, squeeze=False)
        axes = axes[:, 0]
        colors = {0.05: "tab:blue", 0.10: "tab:orange", 0.20: "tab:green"}
        markers = {"TMC": "o", "Stratified": "s"}
        for ax, dataset in zip(axes, datasets):
            data = noisy[noisy.dataset == dataset]
            for (method, rate), group in data.groupby(
                    ["method", "target_noise_rate"]):
                group = group.sort_values("budget")
                f1 = group.f1.to_numpy()
                f1_std = group.f1_std.fillna(0).to_numpy()
                yerr = np.vstack([np.minimum(f1_std, f1), f1_std])
                ax.errorbar(group.wall_seconds_median, f1,
                            xerr=group.wall_seconds_std, yerr=yerr,
                            marker=markers[method], color=colors.get(rate),
                            capsize=2, label=f"{method} {rate:.0%}")
            ax.set_title(dataset)
            ax.set_ylabel("Noisy-label F1")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, ncol=3)
        axes[-1].set_xlabel("Median valuation time (seconds, isolated runs)")
        fig.suptitle("Noisy-label quality versus cost, n=12")
        fig.tight_layout()
        fig.savefig(root / "quality_cost_noisy.png", dpi=160)
        if clean.empty:
            fig.savefig(root / "quality_cost.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=["Exact", "TMC", "Stratified"])
    parser.add_argument("--dataset", choices=DATASETS, default="2dplanes")
    parser.add_argument("--noise-rate", type=float, default=0.0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--estimator-seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--output", default="results/dataset_cost")
    parser.add_argument("--noise-rates", type=float, nargs="+", default=[0.0])
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        _worker(args)
    elif args.plot_only:
        plot_quality_cost(args.output)
    else:
        summary = benchmark_dataset_cost(args.output, args.split_seed,
            args.noise_rates, args.repetitions, args.tolerance)
        print(summary.to_string(index=False))
