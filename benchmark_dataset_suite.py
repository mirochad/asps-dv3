"""Run exact/TMC/pyDVL-stratified DV3 on three datasets and label-noise rates."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from valuation_metrics import noise_scores, removal_scores
from dataset_suite import build_game_data
from exact_shapley import shapley_from_utilities
from stratified_shapley import stratified_shapley
from tmc_shapley import tmc_shapley


DATASETS = ("2dplanes", "electricity", "imdb-embeddings")
NOISE_RATES = (0.0, 0.05, 0.10, 0.20)
PERMUTATIONS = (10, 25, 50, 100, 200)
STRATIFIED_ROUNDS = (1, 2, 4, 8, 16)
ESTIMATOR_SEEDS = (0, 1, 2)


def _save_removal_rows(game, values, dataset, target_rate, actual_rate, method, seed):
    return [dict(dataset=dataset, target_noise_rate=target_rate,
                 realized_noise_rate=actual_rate, method=method, seed=seed, **row)
            for row in removal_scores(game, values)]


def benchmark_dataset_suite(output="results/dataset_suite", split_seed=0,
                            tolerance=0.01):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    convergence, values_out, stability, removal = [], [], [], []

    for dataset in DATASETS:
        for target_rate in NOISE_RATES:
            exact_game, clean_labels, metadata = build_game_data(
                dataset, 12, target_rate, split_seed, noise_seed=0
            )
            noisy_indices = metadata["noisy_indices"]
            utilities = np.asarray([exact_game(mask) for mask in range(1 << 12)])
            exact = shapley_from_utilities(utilities, 12)
            np.testing.assert_allclose(exact.sum(), utilities[-1] - utilities[0], atol=1e-12, rtol=0)
            exact_metrics = noise_scores(exact, noisy_indices)
            convergence.append(dict(dataset=dataset, n_train=12,
                target_noise_rate=target_rate, realized_noise_rate=metadata["realized_noise_rate"],
                method="Exact", seed=split_seed, budget=4096, budget_unit="coalitions",
                utility_evaluations=int(exact_game.calls), model_fits=int(exact_game.fits),
                wall_seconds=np.nan, rmse=0.0, spearman=1.0, **exact_metrics))
            values_out.extend(dict(dataset=dataset, target_noise_rate=target_rate,
                realized_noise_rate=metadata["realized_noise_rate"], method="Exact",
                seed=split_seed, budget=4096, point=i, value=float(value),
                exact=float(exact[i]), noisy=bool(i in noisy_indices))
                for i, value in enumerate(exact))
            removal.extend(_save_removal_rows(exact_game, exact, dataset, target_rate,
                metadata["realized_noise_rate"], "Exact", split_seed))

            estimates_by_method = {"TMC": {}, "Stratified": {}}
            for estimator_seed in ESTIMATOR_SEEDS:
                tmc_game, _, tmc_meta = build_game_data(
                    dataset, 12, target_rate, split_seed, noise_seed=0
                )
                for snapshot in tmc_shapley(tmc_game, 12, PERMUTATIONS,
                        estimator_seed, tolerance=tolerance, patience=3):
                    estimate = snapshot["values"]
                    budget = int(snapshot["permutations"])
                    metrics = noise_scores(estimate, noisy_indices)
                    convergence.append(dict(dataset=dataset, n_train=12,
                        target_noise_rate=target_rate,
                        realized_noise_rate=tmc_meta["realized_noise_rate"],
                        method="TMC", seed=estimator_seed, budget=budget,
                        budget_unit="permutations", utility_evaluations=tmc_game.calls,
                        model_fits=tmc_game.fits, wall_seconds=snapshot["wall_seconds"],
                        rmse=float(np.sqrt(np.mean((estimate - exact) ** 2))),
                        spearman=float(spearmanr(estimate, exact).statistic), **metrics))
                    values_out.extend(dict(dataset=dataset, target_noise_rate=target_rate,
                        realized_noise_rate=tmc_meta["realized_noise_rate"], method="TMC",
                        seed=estimator_seed, budget=budget, point=i, value=float(value),
                        exact=float(exact[i]), noisy=bool(i in noisy_indices))
                        for i, value in enumerate(estimate))
                    estimates_by_method["TMC"][estimator_seed, budget] = estimate.copy()
                    if budget == PERMUTATIONS[-1]:
                        removal.extend(_save_removal_rows(tmc_game, estimate, dataset,
                            target_rate, tmc_meta["realized_noise_rate"], "TMC",
                            estimator_seed))

                strat_game, _, strat_meta = build_game_data(
                    dataset, 12, target_rate, split_seed, noise_seed=0
                )
                for snapshot in stratified_shapley(strat_game, 12,
                        STRATIFIED_ROUNDS, estimator_seed):
                    estimate = snapshot["values"]
                    budget = int(snapshot["rounds"])
                    metrics = noise_scores(estimate, noisy_indices)
                    convergence.append(dict(dataset=dataset, n_train=12,
                        target_noise_rate=target_rate,
                        realized_noise_rate=strat_meta["realized_noise_rate"],
                        method="Stratified", seed=estimator_seed, budget=budget,
                        budget_unit="balanced_rounds", utility_evaluations=strat_game.calls,
                        model_fits=strat_game.fits, wall_seconds=snapshot["wall_seconds"],
                        rmse=float(np.sqrt(np.mean((estimate - exact) ** 2))),
                        spearman=float(spearmanr(estimate, exact).statistic), **metrics))
                    values_out.extend(dict(dataset=dataset, target_noise_rate=target_rate,
                        realized_noise_rate=strat_meta["realized_noise_rate"],
                        method="Stratified", seed=estimator_seed, budget=budget,
                        point=i, value=float(value), exact=float(exact[i]),
                        noisy=bool(i in noisy_indices)) for i, value in enumerate(estimate))
                    estimates_by_method["Stratified"][estimator_seed, budget] = estimate.copy()
                    if budget == STRATIFIED_ROUNDS[-1]:
                        removal.extend(_save_removal_rows(strat_game, estimate, dataset,
                            target_rate, strat_meta["realized_noise_rate"],
                            "Stratified", estimator_seed))

            for method, snapshots in estimates_by_method.items():
                budgets = PERMUTATIONS if method == "TMC" else STRATIFIED_ROUNDS
                for budget in budgets:
                    for seed_a, seed_b in itertools.combinations(ESTIMATOR_SEEDS, 2):
                        stability.append(dict(dataset=dataset,
                            target_noise_rate=target_rate, method=method, budget=budget,
                            budget_unit="permutations" if method == "TMC" else "balanced_rounds",
                            seed_a=seed_a, seed_b=seed_b,
                            spearman=float(spearmanr(snapshots[seed_a, budget],
                                                     snapshots[seed_b, budget]).statistic)))
            print(f"Finished {dataset} at target noise {target_rate:.0%}", flush=True)

    pd.DataFrame(convergence).to_csv(root / "convergence.csv", index=False)
    pd.DataFrame(values_out).to_csv(root / "values.csv", index=False)
    pd.DataFrame(stability).to_csv(root / "stability.csv", index=False)
    pd.DataFrame(removal).to_csv(root / "point_removal.csv", index=False)
    (root / "config.json").write_text(json.dumps({
        "datasets": DATASETS, "noise_rates": NOISE_RATES,
        "n_train": 12, "split_seed": split_seed,
        "noise_seed": 0, "estimator_seeds": ESTIMATOR_SEEDS,
        "tmc_permutations": PERMUTATIONS,
        "stratified_rounds": STRATIFIED_ROUNDS,
        "tmc_tolerance": tolerance, "tmc_patience": 3,
        "noise_count_rule": "floor(rate * n + 0.5)", "ties": "ascending training index",
    }, indent=2))

    frame = pd.DataFrame(convergence)
    plot_convergence_cost(root, frame)
    return frame


def plot_convergence_cost(root, frame):
    columns = frame.dataset.nunique()
    fig, grid = plt.subplots(1, columns, figsize=(14 * columns / 3, 4.5), squeeze=False)
    axes = grid[0]
    for ax, (dataset, data) in zip(axes, frame.groupby("dataset")):
        approx = data[data.method != "Exact"]
        for (method, rate), group in approx.groupby(["method", "realized_noise_rate"]):
            # Two target rates can represent the same corrupted game.
            group = group.drop_duplicates(["budget", "seed"])
            stats = group.groupby("budget").agg(calls=("utility_evaluations", "median"),
                                                mean=("rmse", "mean"), sd=("rmse", "std"))
            ax.errorbar(stats.calls, stats["mean"], yerr=stats.sd, capsize=2,
                        marker="o" if method == "TMC" else "s", label=f"{method} {rate:.2%}")
        ax.set(title=dataset, xlabel="Median utility evaluations", xscale="log",
               ylabel="RMSE vs exact")
        ax.grid(alpha=.25)
    axes[-1].legend(fontsize=8)
    fig.suptitle("n=12 · realized noise · mean RMSE ±1 sample SD across estimator seeds")
    fig.tight_layout()
    fig.savefig(root / "quality_cost.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/dataset_suite")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()
    benchmark_dataset_suite(args.output, args.split_seed, args.tolerance)
