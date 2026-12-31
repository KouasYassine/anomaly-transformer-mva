"""Run from the repository root with: python evaluate_checkpoint.py

Expects src.model, src.dataset and src.losses. Uses the same 80/20 training
split and feature scaling as load_smd. No fitting of model weights.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_fscore_support, f1_score)

from src.dataset import load_smd, windows
from src.losses import association_discrepancy
from src.model import AnomalyTransformer

WINDOW = 100
SCORES = ["MSE", "negative_D", "combined"]


@torch.inference_mode()
def score_split(model, x, batch_size):
    """One row per timestamp. The last window contributes only previously unseen rows."""
    model.eval()
    device = next(model.parameters()).device
    values = []
    for batch in windows(x, size=WINDOW, cover_tail=True).split(batch_size):
        batch = batch.to(device)
        pred, series, priors, _ = model(batch)
        mse = (batch - pred).square().mean(dim=-1)
        d = association_discrepancy(series, priors)
        # Equation 6, Appendix E.1: softmax over time, mean squared error over features.
        combined = mse * torch.softmax(-d, dim=-1)
        values.append(torch.stack([mse, -d, combined], dim=-1).cpu())
    z = torch.cat(values)
    n, tail = divmod(len(x), WINDOW)
    rows = z[:n].flatten(0, 1)
    if tail:
        rows = torch.cat([rows, z[-1, -tail:]])
    if len(rows) != len(x) or not torch.isfinite(rows).all():
        raise ValueError("Invalid scores or timestamp alignment.")
    return pd.DataFrame(rows.numpy(), columns=SCORES)


def measure(cal, test, y):
    if len(test) != len(y) or len(np.unique(y)) != 2:
        raise ValueError("Expected aligned binary test labels with both classes present.")
    intervals = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
    rows = []
    for name in SCORES:
        threshold = cal[name].quantile(0.995)
        score = test[name].to_numpy()
        pred = score > threshold
        test[name + "_alert"] = pred.astype(int)
        adjusted = pred.copy()
        hits = 0
        for start, end in intervals:
            if pred[start:end].any():
                hits += 1
                adjusted[start:end] = True
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        rows.append(dict(score=name, AP=average_precision_score(y, score),
                         AUROC=roc_auc_score(y, score), precision=p, recall=r, F1=f,
                         F1_PA=f1_score(y, adjusted, zero_division=0),
                         events_hit=hits, total_events=len(intervals),
                         alerts=int(pred.sum()), threshold=threshold))
    return pd.DataFrame(rows).set_index("score"), intervals


def figures(test, metrics, intervals, out):
    for col, title in [("MSE", "Reconstruction MSE"), ("D", "Association discrepancy"),
                       ("combined", "Combined anomaly score")]:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for label, colour, word in [(0, "#11588b", "Normal"), (1, "#c74423", "Anomaly")]:
            vals = np.sort(test.loc[test.label == label, col].to_numpy())
            ax.step(vals, np.arange(1, len(vals)+1)/len(vals), color=colour,
                    where="post", label=word, lw=2)
        if col != "D" and test[col].min() > 0:
            ax.set_xscale("log")
        ax.set(xlabel=title, ylabel="Cumulative fraction", ylim=(0, 1.01))
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(out / f"distribution_{col}.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 6), sharex=True, layout="constrained")
    for ax, col, title in zip(axes, ["MSE", "D", "combined"], ["MSE", "Discrepancy", "Score"]):
        ax.plot(test[col], color="#164c74", lw=0.65)
        for start, end in intervals:
            ax.axvspan(start, end, color="#ef9347", alpha=0.28)
        ax.set_ylabel(title)
    cutoff = metrics.loc["combined", "threshold"]
    ids = np.flatnonzero(test.combined_alert)
    axes[2].axhline(cutoff, color="#292929", ls="--", label="Calibration threshold")
    axes[2].scatter(ids, test.combined.iloc[ids], s=3, c="#c74423", label="Raw alerts")
    axes[2].legend(loc="upper right", ncol=2)
    axes[0].set_title("SMD test set   |   Shaded areas denote labelled anomalies")
    axes[2].set_xlabel("Timestamp index")
    fig.savefig(out / "timeline.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/anomaly_transformer.pt"))
    parser.add_argument("--machine", default="machine-1-1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/checkpoint_eval"))
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Cannot find {args.checkpoint}. Run from the project root.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("model", saved.get("model_state_dict", saved))
    model = AnomalyTransformer(in_channels=38, d_model=512, n_heads=8, d_ff=512, n_layers=3)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print("Checkpoint loaded on", device, "|", args.machine, flush=True)
    _, cal, test, y = load_smd(args.machine)
    ref = score_split(model, cal, args.batch_size)
    scores = score_split(model, test, args.batch_size)
    metrics, spans = measure(ref, scores, y)
    scores["D"] = -scores.negative_D
    scores["label"] = y
    stats = scores.groupby("label")[["MSE", "D", "combined"]].agg(["mean", "median"])
    stats.columns = ["_".join(c) for c in stats.columns]
    out = args.output / args.machine
    out.mkdir(exist_ok=True, parents=True)
    scores.to_csv(out / "scores.csv", index=False)
    metrics.to_csv(out / "metrics.csv")
    stats.to_csv(out / "by_class.csv")
    print(f"Calibration: {len(ref)} | Test: {len(scores)} | Anomalies: {y.mean():.2%}")
    print(metrics.round(5).to_string())
    print("\n0 = normal, 1 = anomaly")
    print(stats.round(6).to_string())
    figures(scores, metrics, spans, out)
    print("Saved to", out.resolve())


if __name__ == "__main__":
    main()
