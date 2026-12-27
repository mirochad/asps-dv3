"""TMC scaling at n=500/2,000 with known label noise on three datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
import resource
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dataset_suite import build_game_data
from tmc_shapley import tmc_shapley


DATASETS = ("2dplanes", "electricity", "imdb-embeddings")
NOISE_RATES = (0.05, 0.10, 0.20)
TRAIN_SIZES = (500, 2000)
ESTIMATOR_SEEDS = (0, 1, 2, 3, 4)
PERMUTATIONS = (10, 25, 50, 100, 200)


def _noise_scores(values, noisy_indices):
    k = len(noisy_indices)
    predicted = set(np.argsort(values)[:k].tolist())
    truth = set(noisy_indices)
    true_positive = len(predicted & truth)
    precision = true_positive / k if k else np.nan
    recall = true_positive / k if k else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if k and precision + recall else (0.0 if k else np.nan))
    return int(k), float(precision), float(recall), float(f1)


def _run_worker(dataset, n_train, noise_rate, split_seed, estimator_seed,
                checkpoints, tolerance, run_dir):
    game, clean_labels, metadata = build_game_data(
        dataset, n_train, noise_rate, split_seed, noise_seed=0
    )
    noisy_indices = metadata["noisy_indices"]
    rows, values_out = [], []
    removal_rows = []
    for snapshot in tmc_shapley(game, game.n, checkpoints, estimator_seed,
                                tolerance=tolerance, patience=3):
        estimate = snapshot["values"]
        budget = int(snapshot["permutations"])
        count, precision, recall, f1 = _noise_scores(estimate, noisy_indices)
        rows.append(dict(dataset=dataset, n_train=n_train,
            target_noise_rate=noise_rate, realized_noise_rate=metadata["realized_noise_rate"],
            seed=estimator_seed, permutations=budget,
            utility_evaluations=game.calls, model_fits=game.fits,
            wall_seconds=snapshot["wall_seconds"],
            truncated_permutations=snapshot["truncated_permutations"],
            noisy_count=count, precision=precision, recall=recall, f1=f1,
            peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        values_out.extend(dict(dataset=dataset, n_train=n_train,
            target_noise_rate=noise_rate,
            realized_noise_rate=metadata["realized_noise_rate"],
            seed=estimator_seed, permutations=budget, point=i,
            value=float(value), noisy=bool(i in noisy_indices))
            for i, value in enumerate(estimate))
        if budget == max(checkpoints):
            for order_name, order in (("high_value_first", np.argsort(estimate)[::-1]),
                                      ("low_value_first", np.argsort(estimate))):
                for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                    count_removed = int(round(fraction * game.n))
                    keep = np.asarray(order[count_removed:], dtype=np.int64)
                    removal_rows.append(dict(dataset=dataset, n_train=n_train,
                        target_noise_rate=noise_rate,
                        realized_noise_rate=metadata["realized_noise_rate"],
                        seed=estimator_seed, permutations=budget,
                        removal_order=order_name, fraction_removed=fraction,
                        points_removed=count_removed,
                        test_accuracy=game.test_accuracy(keep)))

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(run_path / "convergence.csv", index=False)
    pd.DataFrame(values_out).to_csv(run_path / "values.csv", index=False)
    pd.DataFrame(removal_rows).to_csv(run_path / "point_removal.csv", index=False)
    config = {**metadata, "estimator_seed": estimator_seed,
              "permutations": list(checkpoints), "tolerance": tolerance,
              "patience": 3}
    (run_path / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps({"dataset": dataset, "n_train": n_train,
        "target_noise_rate": noise_rate, "seed": estimator_seed,
        "last_wall_seconds": rows[-1]["wall_seconds"],
        "utility_evaluations": rows[-1]["utility_evaluations"],
        "model_fits": rows[-1]["model_fits"]}))


def _worker_command(script, run_dir, dataset, n_train, noise_rate, split_seed,
                    seed, checkpoints, tolerance):
    command = [sys.executable, str(script), "--worker", "--run-dir", str(run_dir),
        "--dataset", dataset, "--n-train", str(n_train),
        "--noise-rate", str(noise_rate), "--split-seed", str(split_seed),
        "--estimator-seed", str(seed), "--tolerance", str(tolerance),
        "--checkpoints", *[str(x) for x in checkpoints]]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _run_dir(root, dataset, n_train, rate, seed):
    return root / "runs" / dataset / f"noise_{rate:.2f}" / f"n_{n_train}" / f"seed_{seed}"


def benchmark_large_tmc(output="results/large_tmc", split_seed=0,
                        datasets=DATASETS, noise_rates=NOISE_RATES,
                        train_sizes=TRAIN_SIZES, estimator_seeds=ESTIMATOR_SEEDS,
                        checkpoints=PERMUTATIONS, tolerance=0.01, resume=True,
                        jobs=4):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    warmup_tasks, measurement_tasks = [], []
    for dataset in datasets:
        for rate in noise_rates:
            for n_train in train_sizes:
                # Discard one full, fresh-process run for this data/size setup
                # before collecting the five measured estimator seeds.
                warmup_dir = (root / "warmups" / dataset /
                              f"noise_{rate:.2f}" / f"n_{n_train}")
                warmup_config = warmup_dir / "config.json"
                warmup_done = (warmup_config.exists() and
                               (warmup_dir / "warmup_discarded.json").exists())
                if not (resume and warmup_done):
                    warmup_tasks.append((warmup_dir, dataset, n_train, rate, 999999))
                for seed in estimator_seeds:
                    run_dir = _run_dir(root, dataset, n_train, rate, seed)
                    config_path = run_dir / "config.json"
                    complete = config_path.exists() and all((run_dir / name).exists()
                        for name in ("convergence.csv", "values.csv", "point_removal.csv"))
                    if complete:
                        old_config = json.loads(config_path.read_text(encoding="utf-8"))
                        complete = (old_config.get("permutations") == list(checkpoints)
                                    and old_config.get("tolerance") == tolerance
                                    and old_config.get("split_seed") == split_seed)
                    if resume and warmup_done and complete:
                        print(f"Resume skipped {dataset} n={n_train} noise={rate:.0%} seed={seed}",
                              flush=True)
                        continue
                    measurement_tasks.append((run_dir, dataset, n_train, rate, seed))

    def run_task(task):
        run_dir, dataset, n_train, rate, seed = task
        summary = _worker_command(script, run_dir, dataset, n_train, rate,
            split_seed, seed, checkpoints, tolerance)
        return run_dir, summary

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_task, task) for task in warmup_tasks]
        for future in as_completed(futures):
            run_dir, summary = future.result()
            (run_dir / "warmup_discarded.json").write_text(
                json.dumps({"discarded": True,
                    "reason": "one fresh-process full-budget warmup before measured seeds"},
                    indent=2))
            print(f"Discarded warmup {summary['dataset']} n={summary['n_train']} "
                  f"noise={summary['target_noise_rate']:.0%}", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_task, task) for task in measurement_tasks]
        for future in as_completed(futures):
            _, summary = future.result()
            print(f"Finished {summary['dataset']} n={summary['n_train']} "
                  f"noise={summary['target_noise_rate']:.0%} seed={summary['seed']} "
                  f"in {summary['last_wall_seconds']:.1f}s", flush=True)

    convergence_parts, value_parts, removal_parts = [], [], []
    for dataset in datasets:
        for rate in noise_rates:
            for n_train in train_sizes:
                for seed in estimator_seeds:
                    run_dir = _run_dir(root, dataset, n_train, rate, seed)
                    convergence_parts.append(pd.read_csv(run_dir / "convergence.csv"))
                    value_parts.append(pd.read_csv(run_dir / "values.csv"))
                    removal_parts.append(pd.read_csv(run_dir / "point_removal.csv"))
    convergence = pd.concat(convergence_parts, ignore_index=True)
    values = pd.concat(value_parts, ignore_index=True)
    removal = pd.concat(removal_parts, ignore_index=True)
    convergence.to_csv(root / "convergence.csv", index=False)
    values.to_csv(root / "values.csv", index=False)
    removal.to_csv(root / "point_removal.csv", index=False)

    stability = []
    for (dataset, n_train, rate, budget), group in values.groupby(
            ["dataset", "n_train", "target_noise_rate", "permutations"]):
        by_seed = {int(seed): part.sort_values("point").value.to_numpy()
                   for seed, part in group.groupby("seed")}
        for seed_a, seed_b in itertools.combinations(estimator_seeds, 2):
            stability.append(dict(dataset=dataset, n_train=n_train,
                target_noise_rate=rate, permutations=budget, seed_a=seed_a,
                seed_b=seed_b,
                spearman=float(spearmanr(by_seed[seed_a], by_seed[seed_b]).statistic)))
    pd.DataFrame(stability).to_csv(root / "stability.csv", index=False)

    final = values[values.permutations == max(checkpoints)]
    quality_rows = []
    for keys, group in final.groupby(["dataset", "n_train", "target_noise_rate", "seed"]):
        dataset, n_train, rate, seed = keys
        _, _, metadata = build_game_data(dataset, int(n_train), float(rate),
                                          split_seed, noise_seed=0)
        noisy = set(metadata["noisy_indices"])
        by_point = group.sort_values("point")
        estimate = by_point.value.to_numpy()
        tp = len(set(np.argsort(estimate)[:len(noisy)]) & noisy)
        precision = tp / len(noisy) if noisy else np.nan
        recall = precision
        f1 = (2 * precision * recall / (precision + recall)
              if noisy and precision + recall else (0.0 if noisy else np.nan))
        quality_rows.append(dict(dataset=dataset, n_train=n_train,
            target_noise_rate=rate, realized_noise_rate=metadata["realized_noise_rate"],
            seed=seed, noisy_count=len(noisy), precision=precision,
            recall=recall, f1=f1))
    quality = pd.DataFrame(quality_rows)
    quality.to_csv(root / "quality_final.csv", index=False)
    summary = convergence.groupby(["dataset", "n_train", "target_noise_rate",
                                   "permutations"], as_index=False).agg(
        observations=("seed", "nunique"), utility_evaluations_median=("utility_evaluations", "median"),
        model_fits_median=("model_fits", "median"), wall_seconds_median=("wall_seconds", "median"),
        wall_seconds_std=("wall_seconds", "std"),
        wall_seconds_p50=("wall_seconds", lambda x: float(np.percentile(x, 50))),
        wall_seconds_p95=("wall_seconds", lambda x: float(np.percentile(x, 95))),
        wall_seconds_p99=("wall_seconds", lambda x: float(np.percentile(x, 99))),
        peak_process_rss_mib_median=("peak_process_rss_mib", "median"),
        peak_process_rss_mib_std=("peak_process_rss_mib", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"))
    summary.to_csv(root / "cost_quality_summary.csv", index=False)
    (root / "config.json").write_text(json.dumps({
        "datasets": list(datasets), "noise_rates": list(noise_rates),
        "training_sizes": list(train_sizes), "split_seed": split_seed,
        "noise_seed": 0, "estimator_seeds": list(estimator_seeds),
        "permutation_checkpoints": list(checkpoints), "tmc_tolerance": tolerance,
        "tmc_patience": 3, "noise_count_rule": "round(rate * n); actual count/rate saved",
        "parallel_worker_processes": jobs,
        "discarded_warmups": 1,
        "warmup_scope": "one fresh-process full-budget run per dataset/noise/size; excluded from summaries",
        "system_state": "OS file cache may be warm; no cache flush performed",
        "timing_scope": "TMC valuation only; dataset loading and game setup excluded",
        "measurement_runs_per_cost_checkpoint": len(estimator_seeds),
        "memory_scope": "isolated child-process peak RSS including imports and runtime baseline",
    }, indent=2))
    _plot_large(root, convergence)
    return convergence, quality


def _plot_large(root, convergence):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"2dplanes": "tab:blue", "electricity": "tab:orange",
              "imdb-embeddings": "tab:green"}
    for (dataset, n_train, rate), group in convergence.groupby(
            ["dataset", "n_train", "target_noise_rate"]):
        summary = group.groupby("permutations", as_index=False).f1.mean()
        axes[0].plot(summary.permutations, summary.f1, "o",
            color=colors.get(dataset), linestyle="-" if n_train == 500 else "--",
            label=f"{dataset} n={n_train} noise={rate:.0%}")
        cost = group.groupby("permutations", as_index=False).wall_seconds.median()
        axes[1].plot(cost.wall_seconds, summary.f1, "o",
            color=colors.get(dataset), linestyle="-" if n_train == 500 else "--",
            label=f"{dataset} n={n_train} noise={rate:.0%}")
    axes[0].set(xlabel="TMC permutations", ylabel="Noisy-label F1",
                title="TMC noise-detection convergence")
    axes[1].set(xlabel="Median valuation wall time (seconds)",
                ylabel="Noisy-label F1", title="TMC quality versus cost")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(root / "quality_cost.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--dataset", choices=DATASETS, default="2dplanes")
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--noise-rate", type=float, default=0.05)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--estimator-seed", type=int, default=0)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=list(PERMUTATIONS))
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--output", default="results/large_tmc")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--noise-rates", type=float, nargs="+", default=list(NOISE_RATES))
    parser.add_argument("--train-sizes", type=int, nargs="+", default=list(TRAIN_SIZES))
    parser.add_argument("--estimator-seeds", type=int, nargs="+", default=list(ESTIMATOR_SEEDS))
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", action="store_true", default=True)
    resume_group.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.worker:
        _run_worker(args.dataset, args.n_train, args.noise_rate,
                    args.split_seed, args.estimator_seed, args.checkpoints,
                    args.tolerance, args.run_dir)
    else:
        benchmark_large_tmc(args.output, args.split_seed, args.datasets,
            args.noise_rates, args.train_sizes, args.estimator_seeds,
            args.checkpoints, args.tolerance, args.resume, args.jobs)
