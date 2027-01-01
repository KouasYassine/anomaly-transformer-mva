"""Offline evaluation. The threshold is chosen without any test data."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

from .dataset import windows
from .losses import association_discrepancy


@torch.no_grad()
def score(model, x, method, batch_size=32, size=100):
    model.eval()
    device = next(model.parameters()).device
    batches = []
    for batch in windows(x, size, cover_tail=True).split(batch_size):
        batch = batch.to(device)
        pred, series, priors, _ = model(batch)
        err = (batch - pred).square().mean(-1)
        cols = {method + "_mse": err}
        if method == "minimax":
            d = association_discrepancy(series, priors).double()
            cols["negative_D"] = -d
            # Reuse the same forward pass for all inference ablations.
            for k in (1, 5, 10, 50, 50 * len(series)):
                cols[f"score_x{k}"] = err * torch.softmax(-k * d, dim=-1)
        batches.append(torch.stack(list(cols.values()), -1).cpu())

    z = torch.cat(batches)
    n, tail = divmod(len(x), size)
    rows = z[:n].flatten(0, 1)
    if tail:
        rows = torch.cat([rows, z[-1, -tail:]])
    if len(rows) != len(x) or not torch.isfinite(rows).all():
        raise ValueError("Missing or non-finite anomaly scores")
    return pd.DataFrame(rows.numpy(), columns=list(cols))


def events(y):
    edges = np.diff(np.r_[0, np.asarray(y, dtype=int), 0])
    return np.flatnonzero(edges).reshape(-1, 2)


def evaluate(cal, test, y, quantile=0.995):
    if len(y) != len(test) or not cal.columns.equals(test.columns):
        raise ValueError("Labels or score columns are misaligned")
    spans = events(y)
    rows = []
    for name in test:
        z = test[name].to_numpy()
        threshold = cal[name].quantile(quantile)
        flags = z > threshold
        adjusted = flags.copy()
        hits = 0
        for start, stop in spans:
            if flags[start:stop].any():
                hits += 1
                adjusted[start:stop] = True
        def metrics(pred):
            return precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        precision, recall, f1, _ = metrics(flags)
        rows.append(dict(score=name, threshold=threshold, AP=average_precision_score(y, z),
                         AUROC=roc_auc_score(y, z), precision=precision, recall=recall,
                         F1=f1, F1_PA=metrics(adjusted)[2], events_hit=hits,
                         events_total=len(spans), alerts=int(flags.sum()), prevalence=y.mean()))
    return pd.DataFrame(rows)


def plot_results(folder, table, scores, y, machine, seed, dataset="SMD"):
    """Save reproducible plots without requiring a graphical desktop."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    title = f"{dataset}  /  {machine}" if dataset != machine else dataset
    fig.suptitle(f"{title}  /  seed {seed}", fontsize=15)
    for method, color in [("plain", "#1a739c"), ("minimax", "#cb582d")]:
        hist = pd.read_csv(folder / f"{method}_history.csv")
        axes[0, 0].plot(hist.epoch, hist.mse, "o-", color=color, label=method)
    axes[0, 0].set(xlabel="Epoch", ylabel="Training MSE")
    axes[0, 0].legend()
    axes[0, 1].plot(hist.epoch, hist.discrepancy, "o-", color="#6e52a2")
    axes[0, 1].set(xlabel="Epoch", ylabel="Mean training discrepancy")
    for label, color, name in [(0, "#1a739c", "Normal"), (1, "#cb582d", "Anomaly")]:
        values = np.sort(-scores.loc[y == label, "negative_D"].to_numpy())
        if len(values):
            axes[1, 0].plot(values, np.arange(1, len(values)+1)/len(values), color=color, label=name)
    axes[1, 0].set(xlabel="Association discrepancy", ylabel="Cumulative fraction")
    axes[1, 0].legend()
    table.set_index("score")[["F1", "F1_PA"]].plot.barh(
        ax=axes[1, 1], color=["#1a739c", "#e7a257"], width=0.8)
    axes[1, 1].set(xlim=(0, 1), ylabel="")
    fig.savefig(folder / "diagnostics.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True, layout="constrained")
    for ax, key, label in zip(axes, ["minimax_mse", "negative_D", "score_x1"],
                              ["Reconstruction MSE", "Negative discrepancy", "Combined score"]):
        ax.plot(scores[key].to_numpy(), color="#174768", lw=0.7)
        for start, end in events(y):
            ax.axvspan(start, end, color="#e9945d", alpha=0.32)
        ax.axhline(table.set_index("score").at[key, "threshold"], color="#b63945", ls="--", lw=1)
        ax.set_ylabel(label)
    axes[0].set_title("Orange intervals mark labelled events. Dashed lines show calibration thresholds.")
    axes[-1].set_xlabel("Test timestamp")
    fig.savefig(folder / "timeline.png", dpi=150)
    plt.close(fig)
