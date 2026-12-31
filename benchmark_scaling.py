"""Small-n cost scaling with fixed budgets and a paired truncation control (Linux)."""
import argparse
import itertools
import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dataset_suite import build_game_data
from exact_shapley import shapley_from_utilities
from stratified_shapley import stratified_shapley
from tmc_shapley import tmc_shapley


def measure(game, method, seed):
    n = game.n
    start = time.perf_counter()
    if method == "Exact":
        budget = 1 << n
        utilities = np.array([game(i) for i in range(budget)])
        values = shapley_from_utilities(utilities, n)
    elif method == "Stratified":
        budget = 2
        values = next(stratified_shapley(game, n, [budget], seed))["values"]
    else:
        budget = 50
        tolerance = 0.01 if method == "TMC" else 0
        values = next(tmc_shapley(game, n, [budget], seed, tolerance))["values"]
    elapsed = time.perf_counter() - start
    return dict(n=n, method=method, seed=seed, budget=budget, wall_seconds=elapsed,
                utility_evaluations=game.calls, model_fits=game.fits,
                peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                values=values)


def isolated(game, method, seed):
    # A new one-task pool for every observation. Startup and IPC are outside the timer.
    with mp.get_context("fork").Pool(1) as pool:
        return pool.apply(measure, (game, method, seed))


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    games = [build_game_data("2dplanes", n, 0, 0) for n in (6, 8, 10, 12)]
    rows, points, stability = [], [], []
    for game, _, _ in games:
        for method in ("Exact", "TMC", "MC", "Stratified"):
            isolated(game, method, 999999)
            estimates = {}
            for rep in range(5):
                row = isolated(game, method, 0 if method == "Exact" else rep)
                values = row.pop("values")
                if method == "Exact":
                    reference = values
                if rep == 0 or method != "Exact":
                    estimates[row["seed"]] = values
                    points.extend(dict(n=game.n, method=method, seed=row["seed"],
                                       point=i, value=v, exact=reference[i])
                                  for i, v in enumerate(values))
                else:
                    np.testing.assert_array_equal(values, estimates[0])
                rows.append(dict(**row, repetition=rep + 1,
                                 rmse=np.mean((values - reference)**2)**0.5,
                                 spearman_exact=spearmanr(values, reference).statistic))
            for i, j in itertools.combinations(estimates, 2):
                stability.append(dict(n=game.n, method=method, seed_a=i, seed_b=j,
                    spearman=spearmanr(estimates[i], estimates[j]).statistic))
            print(game.n, method, flush=True)
    pd.DataFrame(points).to_csv(root / "values.csv", index=False)
    pd.DataFrame(stability).to_csv(root / "stability.csv", index=False)
    raw = pd.DataFrame(rows)
    raw.to_csv(root / "cost_raw.csv", index=False)
    summary = raw.groupby(["n", "method", "budget"], as_index=False).agg(
        observations=("wall_seconds", "size"), wall_seconds_median=("wall_seconds", "median"),
        wall_seconds_std=("wall_seconds", "std"), wall_seconds_p50=("wall_seconds", "median"),
        wall_seconds_p95=("wall_seconds", lambda x: x.quantile(.95)),
        wall_seconds_p99=("wall_seconds", lambda x: x.quantile(.99)),
        utility_evaluations=("utility_evaluations", "median"), model_fits=("model_fits", "median"),
        peak_process_rss_mib=("peak_process_rss_mib", "median"),
        peak_process_rss_mib_std=("peak_process_rss_mib", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        spearman_exact_mean=("spearman_exact", "mean"))
    summary.to_csv(root / "cost_summary.csv", index=False)
    (root / "config.json").write_text(json.dumps(dict(
        games=[g[2] for g in games], seeds=list(range(5)), exact_seed=0,
        warmup_seed=999999, discarded_warmups=1, repetitions=5,
        tmc_tolerance=.01, mc_tolerance=0, patience=3, permutations=50, rounds=2,
        timing="valuation only, sequential fresh Linux fork per observation",
        memory="child process peak RSS including inherited baseline"), indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for method, g in summary.groupby("method"):
        for ax, col, label in zip(axes.flat,
                ("wall_seconds_median", "utility_evaluations", "model_fits", "peak_process_rss_mib"),
                ("Wall time (s)", "Utility evaluations", "Model fits", "Peak RSS (MiB)")):
            err = {"wall_seconds_median": "wall_seconds_std",
                   "peak_process_rss_mib": "peak_process_rss_mib_std"}.get(col)
            ax.errorbar(g.n, g[col], yerr=g[err] if err else None, marker="o", label=method)
            ax.set(xlabel="Training size", ylabel=label, xticks=[6, 8, 10, 12])
            ax.grid(alpha=.25)
    axes[0, 0].legend()
    fig.suptitle("Clean 2dplanes · medians over five runs · time and RSS bars show one SD")
    fig.tight_layout()
    fig.savefig(root / "scaling.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/scaling"))
    run(parser.parse_args().output)
