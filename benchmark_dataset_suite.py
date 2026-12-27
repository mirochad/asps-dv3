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

from dataset_suite import build_game_data
from exact_shapley import shapley_from_utilities
from stratified_shapley import stratified_shapley
from tmc_shapley import tmc_shapley


DATASETS = ("2dplanes", "electricity", "imdb-embeddings")
NOISE_RATES = (0.0, 0.05, 0.10, 0.20)
PERMUTATIONS = (10, 25, 50, 100, 200)
STRATIFIED_ROUNDS = (1, 2, 4, 8, 16)
ESTIMATOR_SEEDS = (0, 1, 2)


def _noise_scores(values, noisy_indices):
    k = len(noisy_indices)
    if k == 0:
        return dict(noisy_count=0, precision=np.nan, recall=np.nan, f1=np.nan)
    predicted = set(np.argsort(values)[:k].tolist())
    truth = set(noisy_indices)
    true_positive = len(predicted & truth)
    precision = true_positive / k
    recall = true_positive / k
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(noisy_count=k, precision=precision, recall=recall, f1=f1)


def _save_removal_rows(game, values, dataset, target_rate, actual_rate, method, seed):
    rows = []
    fractions = (0.0, 0.25, 0.5, 0.75, 1.0)
    for order_name, order in (("high_value_first", np.argsort(values)[::-1]),
                              ("low_value_first", np.argsort(values))):
        for fraction in fractions:
            count = int(round(fraction * game.n))
            keep = np.asarray(order[count:], dtype=np.int64)
            accuracy = game.test_accuracy(keep)
            rows.append(dict(dataset=dataset, target_noise_rate=target_rate,
                             realized_noise_rate=actual_rate, method=method,
                             seed=seed, removal_order=order_name,
                             fraction_removed=fraction, points_removed=count,
                             test_accuracy=accuracy))
    return rows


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
            exact_metrics = _noise_scores(exact, noisy_indices)
            convergence.append(dict(dataset=dataset, n_train=12,
                target_noise_rate=target_rate, realized_noise_rate=metadata["realized_noise_rate"],
                method="Exact", budget=4096, budget_unit="coalitions",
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
                    metrics = _noise_scores(estimate, noisy_indices)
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
                    metrics = _noise_scores(estimate, noisy_indices)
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
        "noise_count_rule": "round(rate * n); realized rate saved per run",
    }, indent=2))

    frame = pd.DataFrame(convergence)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    approximate = frame[frame.method != "Exact"]
    for (dataset, method, rate), group in approximate.groupby(
            ["dataset", "method", "target_noise_rate"]):
        axes[0].plot(group.utility_evaluations, group.rmse, marker="o",
            label=f"{dataset} {method} {rate:.0%}")
    axes[0].set(xlabel="Cumulative utility evaluations", ylabel="RMSE vs exact",
                title="n=12 convergence")
    axes[0].grid(alpha=0.3)
    f1_frame = approximate.dropna(subset=["f1"])
    for method, group in f1_frame.groupby("method"):
        axes[1].scatter(group.wall_seconds, group.f1, alpha=0.65, label=method)
    axes[1].set(xlabel="Valuation wall time (seconds)", ylabel="Noisy-label F1",
                title="Noisy-label quality versus time")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(root / "quality_cost.png", dpi=160)
    plt.close(fig)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/dataset_suite")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()
    benchmark_dataset_suite(args.output, args.split_seed, args.tolerance)
