"""Plot point-value and noisy-label F1 convergence from the n=12 suite."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_convergence(input_dir="results/dataset_suite", output=None,
                    dataset="2dplanes", noise_rate=0.20):
    root = Path(input_dir)
    values = pd.read_csv(root / "values.csv", float_precision="round_trip")
    convergence = pd.read_csv(root / "convergence.csv")
    if output is None:
        output = root / "value_f1_convergence.png"
    else:
        output = Path(output)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    method_settings = (
        ("TMC", "permutations", "TMC-Shapley"),
        ("Stratified", "balanced_rounds", "Stratified pyDVL"),
    )
    for column, (method, budget_unit, title) in enumerate(method_settings):
        selected = values[(values.dataset == dataset)
                          & (values.target_noise_rate == noise_rate)
                          & (values.method == method)
                          & (values.seed.astype(str) == "0")].copy()
        if selected.empty:
            raise ValueError(f"No seed-0 values for {dataset}, {method}, noise={noise_rate}")
        selected["budget"] = pd.to_numeric(selected["budget"])
        point_meta = selected.sort_values("budget").groupby("point", as_index=False).tail(1)
        noisy_points = point_meta[point_meta.noisy.astype(bool)].point.astype(int).tolist()
        clean_points = point_meta[~point_meta.noisy.astype(bool)].point.astype(int).tolist()
        realized = selected.realized_noise_rate.iloc[0]
        shown_points = sorted(noisy_points + clean_points)

        value_ax = axes[0, column]
        for point in shown_points:
            trajectory = selected[selected.point == point].sort_values("budget")
            is_noisy = bool(trajectory.noisy.iloc[0])
            color = "tab:red" if is_noisy else "tab:blue"
            label = ("Injected noisy point" if is_noisy else "Clean point")
            show_label = (point == (noisy_points[0] if is_noisy and noisy_points
                                    else clean_points[0] if clean_points else -1))
            value_ax.plot(trajectory.budget, trajectory.value, "o-", alpha=0.8,
                color=color, label=label if show_label else None)
            exact = float(trajectory.exact.iloc[0])
            value_ax.axhline(exact, color=color, linestyle=":", alpha=0.35)
        value_ax.set(xlabel=budget_unit.replace("_", " ").capitalize(),
            ylabel="Estimated point value",
            title=f"{title}: values vs exact ({dataset}, {realized:.2%} realized)")
        value_ax.grid(alpha=0.25)
        value_ax.legend(fontsize=8)

        f1_rows = convergence[(convergence.dataset == dataset)
            & (convergence.target_noise_rate == noise_rate)
            & (convergence.method == method)].copy()
        f1_rows["budget"] = pd.to_numeric(f1_rows.budget)
        summary = f1_rows.groupby("budget").f1.agg(["mean", "std"]).reset_index()
        axes[1, column].errorbar(summary.budget, summary["mean"],
            yerr=summary["std"].fillna(0), marker="o", capsize=3,
            label="Mean ± 1 SD across 3 seeds")
        axes[1, column].set(xlabel=budget_unit.replace("_", " ").capitalize(),
            ylabel="Noisy-label F1",
            title=f"{title}: F1 convergence ({dataset}, {realized:.2%} realized)")
        axes[1, column].grid(alpha=0.25)
        axes[1, column].legend(fontsize=8)

    fig.suptitle("n=12 · point values for seed 0 · dotted lines show exact values", y=1.01)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/dataset_suite")
    parser.add_argument("--output", default=None)
    parser.add_argument("--dataset", default="2dplanes")
    parser.add_argument("--noise-rate", type=float, default=0.20)
    args = parser.parse_args()
    print(plot_convergence(args.input, args.output, args.dataset, args.noise_rate))
