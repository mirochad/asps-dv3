"""Plot test accuracy against removed-data fraction for DV3 results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


RATE_COLORS = {0.0: "0.35", 0.05: "tab:blue", 0.10: "tab:orange",
               0.20: "tab:green"}
ORDER_STYLES = {"high_value_first": "-", "low_value_first": "--"}


def _draw_group(axis, group, color, linestyle, label):
    # No test model exists after all points are removed.
    group = group[group.fraction_removed < 1]
    summary = group.groupby("fraction_removed").test_accuracy.agg(
        ["mean", "std"]).reset_index()
    x = summary.fraction_removed.to_numpy(float)
    mean = summary["mean"].to_numpy(float)
    sd = summary["std"].fillna(0).to_numpy(float)
    axis.plot(x, mean, marker="o", color=color, linestyle=linestyle,
              linewidth=1.5, markersize=3.5, label=label)
    axis.fill_between(x, np.maximum(0, mean - sd), np.minimum(1, mean + sd),
                      color=color, alpha=0.10, linewidth=0)


def plot_n12(input_dir="results/dataset_suite", output=None):
    root = Path(input_dir)
    frame = pd.read_csv(root / "point_removal.csv")
    if output is None:
        output = root / "point_removal.png"
    else:
        output = Path(output)
    datasets = sorted(frame.dataset.unique())
    frame = frame.drop_duplicates(["dataset", "method", "seed", "realized_noise_rate",
                                   "fraction_removed", "removal_order"])
    methods = ("Exact", "TMC", "Stratified")
    fig, axes = plt.subplots(len(datasets), len(methods), figsize=(15, 11),
                             sharex=True, sharey=True)
    for row, dataset in enumerate(datasets):
        for column, method in enumerate(methods):
            axis = axes[row, column]
            subset = frame[(frame.dataset == dataset) & (frame.method == method)]
            for rate in sorted(subset.target_noise_rate.unique()):
                for order in ORDER_STYLES:
                    group = subset[(subset.target_noise_rate == rate)
                                   & (subset.removal_order == order)]
                    if group.empty:
                        continue
                    _draw_group(axis, group, RATE_COLORS[float(rate)],
                        ORDER_STYLES[order],
                        f"{rate:.0%} {order.replace('_', ' ')}")
            axis.set_title(f"{dataset} | {method}")
            axis.grid(alpha=0.25)
            axis.set_xlim(-0.02, .77)
            axis.set_xticks([0., .25, .5, .75])
            axis.set_ylim(0, 1.02)
            if column == 0:
                axis.set_ylabel("Test accuracy")
            if row == len(datasets) - 1:
                axis.set_xlabel("Fraction of training points removed")

    handles = [Line2D([0], [0], color=RATE_COLORS[rate], lw=2,
                      label=f"{realized:.2%} realized noise")
               for rate, realized in frame[["target_noise_rate", "realized_noise_rate"]]
               .drop_duplicates().itertuples(index=False)]
    handles += [Line2D([0], [0], color="black", linestyle=style, lw=2,
                       label=label) for order, style, label in (
        ("high_value_first", "-", "High-value points removed first"),
        ("low_value_first", "--", "Low-value points removed first"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("DV3 n=12 point removal · shaded bands show ±1 SD across estimator seeds",
                 y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_large(input_dir="results/large_tmc_final_corrected", output=None):
    root = Path(input_dir)
    frame = pd.read_csv(root / "point_removal.csv")
    if output is None:
        output = root / "point_removal.png"
    else:
        output = Path(output)
    datasets = sorted(frame.dataset.unique())
    sizes = sorted(frame.n_train.unique())
    fig, axes = plt.subplots(len(datasets), len(sizes), figsize=(13, 12),
                             sharex=True, sharey=True)
    for row, dataset in enumerate(datasets):
        for column, n_train in enumerate(sizes):
            axis = axes[row, column]
            subset = frame[(frame.dataset == dataset)
                           & (frame.n_train == n_train)]
            for rate in sorted(subset.target_noise_rate.unique()):
                for order in ORDER_STYLES:
                    group = subset[(subset.target_noise_rate == rate)
                                   & (subset.removal_order == order)]
                    if group.empty:
                        continue
                    _draw_group(axis, group, RATE_COLORS[float(rate)],
                        ORDER_STYLES[order],
                        f"{rate:.0%} {order.replace('_', ' ')}")
            axis.set_title(f"{dataset} | n={n_train}")
            axis.grid(alpha=0.25)
            axis.set_xlim(-0.02, .77)
            axis.set_xticks([0., .25, .5, .75])
            axis.set_ylim(0, 1.02)
            if column == 0:
                axis.set_ylabel("Test accuracy")
            if row == len(datasets) - 1:
                axis.set_xlabel("Fraction of training points removed")

    handles = [Line2D([0], [0], color=RATE_COLORS[rate], lw=2,
                      label=f"{rate:.0%} label noise")
               for rate in (0.05, 0.10, 0.20)]
    handles += [Line2D([0], [0], color="black", linestyle=style, lw=2,
                       label=label) for order, style, label in (
        ("high_value_first", "-", "High-value points removed first"),
        ("low_value_first", "--", "Low-value points removed first"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Large-n TMC point removal · shaded bands show ±1 SD across five seeds",
                 y=0.99)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("n12", "large"), required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.suite == "n12":
        print(plot_n12(args.input or "results/dataset_suite", args.output))
    else:
        print(plot_large(args.input or "results/large_tmc_final_corrected",
                         args.output))
