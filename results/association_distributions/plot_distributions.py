"""Plot the completed benchmark runs from saved scores and checkpoints."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch

from src.dataset import load_benchmark, load_smd
from src.evaluation import score
from src.experiments import CALIBRATION_QUANTILES
from src.model import AnomalyTransformer


DATASETS = ("MSL", "SMAP", "PSM", "SWaT", "SMD")
PLOT_SCORES = ("negative_D", "score_x150")
COLORS = ("#23658b", "#bb4a31")


def groups(values, mask, labels):
    return [(label, values[mask == index]) for index, label in enumerate(labels)]


def plot_cdf(ax, distributions, threshold, combined, x_limits):
    if combined:
        zero_position = x_limits[0]

        def transform(values):
            with np.errstate(divide="ignore"):
                return np.where(values > 0, np.log10(values), zero_position)

        ticks = np.arange(np.ceil((zero_position + 1) / 50) * 50,
                          np.floor(x_limits[1] / 50) * 50 + 1, 50)
        ticks = ticks[ticks - zero_position >= 15]
        ax.set_xticks(np.r_[zero_position, ticks],
                      ["0", *[rf"$10^{{{int(tick)}}}$" for tick in ticks]])
        threshold_x = transform(threshold)
    else:
        def transform(values):
            return values

        threshold_x = threshold

    for (name, values), color in zip(distributions, COLORS):
        if not len(values):
            ax.plot([], [], color=color, label=f"{name} · n=0")
            continue
        x, counts = np.unique(transform(values), return_counts=True)
        if len(x) > 1600:
            kept = np.unique(np.linspace(0, len(x) - 1, 1600).astype(int))
        else:
            kept = np.arange(len(x))
        fractions = counts.cumsum()[kept] / len(values)
        ax.step(np.r_[x_limits[0], x[kept], x_limits[1]], np.r_[0, fractions, 1],
                where="post", color=color, linewidth=1.5,
                label=f"{name} · n={len(values):,} · mean {values.mean():.3g}")

    ax.axvline(threshold_x, color="#24292f", linestyle="--", linewidth=1.1,
               label=f"Threshold {threshold:.5g}")
    ax.set(xlim=x_limits, ylim=(-0.025, 1.025))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)


def add_page(pdf, dataset, machine, seed, plot_data):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8), layout="constrained")
    fig.suptitle(f"{dataset} · {machine} · seed {seed}" if dataset == "SMD"
                 else f"{dataset} · seed {seed}", fontsize=16)
    column_titles = ("Calibration · model flags", "Test · model flags", "Test · ground truth")
    for row, (key, (threshold, distributions)) in enumerate(plot_data.items()):
        combined = key == "score_x150"
        values = np.concatenate([group for panel in distributions for _, group in panel])
        if combined:
            logs = np.log10(values[values > 0])
            lower, upper = logs.min(), logs.max()
            if threshold > 0:
                lower = min(lower, np.log10(threshold))
                upper = max(upper, np.log10(threshold))
            padding = max((upper - lower) * 0.02, 0.3)
            x_limits = (lower - padding, upper + padding)
        else:
            lower, upper = min(values.min(), threshold), max(values.max(), threshold)
            padding = max((upper - lower) * 0.02, 0.001)
            x_limits = (lower - padding, upper + padding)
        for col, ax in enumerate(axes[row]):
            plot_cdf(ax, distributions[col], threshold, combined, x_limits)
            if row == 0:
                ax.set_title(column_titles[col])
            ax.set_xlabel("Combined anomaly score (×150)" if combined
                          else "Association discrepancy D (lower flags anomalies)")
        axes[row, 0].set_ylabel("Cumulative fraction")
    pdf.savefig(fig)
    plt.close(fig)


def add_statistics(rows, metadata, key, grouping, distributions):
    for group, values in distributions:
        rows.append({
            **metadata, "score": key, "grouping": grouping, "group": group,
            "count": len(values), "mean": values.mean() if len(values) else np.nan,
            "median": np.median(values) if len(values) else np.nan,
        })


def main(device, output):
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    threshold_rows, mean_rows = [], []
    for dataset in DATASETS:
        root = (Path("results/temperature_smd") if dataset == "SMD"
                else Path("results/temperature_benchmarks") / dataset) / "full"
        runs = pd.read_csv(root / "metrics.csv", float_precision="round_trip")
        calibration_by_machine = {}
        with PdfPages(output / f"{dataset}_distributions.pdf") as pdf:
            for (machine, seed), recorded in runs.groupby(["machine", "seed"]):
                print(f"{dataset} {machine} seed {seed}", flush=True)
                metadata = dict(dataset=dataset, machine=machine, seed=seed)
                folder = root / f"{machine}_seed{seed}"
                test = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
                if machine not in calibration_by_machine:
                    splits = load_smd(machine) if dataset == "SMD" else load_benchmark(dataset)
                    calibration_by_machine[machine] = splits[1]
                    np.testing.assert_array_equal(test["label"], splits[3])
                calibration = calibration_by_machine[machine]

                model = AnomalyTransformer(in_channels=calibration.shape[1]).to(device)
                calibration_scores = []
                for method in ("plain", "minimax"):
                    checkpoint = torch.load(folder / f"{method}.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(checkpoint["model"])
                    calibration_scores.append(
                        score(model, calibration, method, batch_size=checkpoint["batch_size"])
                    )
                    del checkpoint
                calibration_scores = pd.concat(calibration_scores, axis=1)
                del model
                labels = test["label"].to_numpy()
                plot_data = {}
                for row in recorded.itertuples(index=False):
                    key, threshold = row.score, row.threshold
                    cal_values = calibration_scores[key].to_numpy()
                    test_values = test[key].to_numpy()
                    cal_flags = cal_values > threshold
                    test_flags = test_values > threshold
                    if test_flags.sum() != row.alerts:
                        raise ValueError(f"{folder} {key}: saved flags disagree with recorded alerts")
                    quantile = CALIBRATION_QUANTILES[dataset]
                    threshold_rows.append({
                        **metadata, "score": key, "threshold_used": threshold,
                        "flag_rule": "score > threshold", "calibration_quantile": quantile,
                        "calibration_quantile_recomputed": np.quantile(cal_values, quantile),
                        "calibration_points": len(cal_values), "calibration_flags": cal_flags.sum(),
                        "test_points": len(test_values), "test_flags": test_flags.sum(),
                    })
                    if key == "negative_D":
                        cal_values, test_values, threshold = -cal_values, -test_values, -threshold
                        threshold_rows[-1].update(
                            discrepancy_threshold=threshold, discrepancy_flag_rule="D < threshold"
                        )
                    partitions = (
                        groups(cal_values, cal_flags, ("Unflagged", "Flagged")),
                        groups(test_values, test_flags, ("Unflagged", "Flagged")),
                        groups(test_values, labels, ("Normal", "Anomaly")),
                    )
                    for grouping, distributions in zip(
                        ("calibration_prediction", "test_prediction", "test_ground_truth"), partitions
                    ):
                        add_statistics(mean_rows, metadata, key, grouping, distributions)
                    add_statistics(
                        mean_rows, metadata, key, "test_ground_truth_and_prediction",
                        groups(test_values, 2 * labels + test_flags,
                               ("True negative", "False positive", "False negative", "True positive")),
                    )
                    if key in PLOT_SCORES:
                        plot_data[key] = (threshold, partitions)
                add_page(pdf, dataset, machine, seed, plot_data)
    thresholds = pd.DataFrame(threshold_rows)
    thresholds.to_csv(output / "thresholds.csv", index=False)
    means = pd.DataFrame(mean_rows)
    means.loc[means.score == "negative_D", "score"] = "D"
    means.to_csv(output / "group_statistics.csv", index=False)
    aggregate = (means.groupby(["dataset", "score", "grouping", "group"], as_index=False)
                 .agg(mean_across_runs=("mean", "mean"), runs_with_group=("mean", "count"),
                      total_points_across_runs=("count", "sum")))
    aggregate.to_csv(output / "dataset_means.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.device, args.output)
