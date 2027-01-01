"""Run from the repository root with python -m src.experiments --mode full."""
import argparse
from zipfile import ZIP_DEFLATED, ZipFile
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import load_benchmark, load_smd, windows
from .evaluation import score, evaluate, plot_results
from .losses import minimax_loss
from .model import AnomalyTransformer


# The paper specifies dataset-dependent alert rates on validation scores.
CALIBRATION_QUANTILES = {"SMD": 0.995, "MSL": 0.99, "SMAP": 0.99,
                         "PSM": 0.99, "SWaT": 0.999}


def fit_model(train, method, seed, folder, device, smoke=False, batch_size=32):
    torch.manual_seed(seed)
    config = dict(d_model=64, n_heads=4, d_ff=128, n_layers=2) if smoke else {}
    epochs = 1 if smoke else 10
    model = AnomalyTransformer(in_channels=train.size(1), **config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    data = windows(train)
    path = folder / f"{method}.pt"
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["batch_size"] != batch_size:
            raise ValueError("Use a new output directory when changing the batch size")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        print(f"Restored {method} at epoch {len(history)}", flush=True)

    for epoch in range(len(history), epochs):
        # Both models see exactly the same windows in the same order, even after resume.
        g = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(data, batch_size=batch_size, shuffle=True, generator=g)
        model.train()
        sums = {}
        for x in loader:
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred, series, priors, _ = model(x)
            if method == "plain":
                loss = F.mse_loss(pred, x)
                metrics = {"mse": loss.detach()}
            else:
                loss, metrics = minimax_loss(x, pred, series, priors, lam=3.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {method}, epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0) + len(x) * value.detach()

        row = {k: v.item() / len(data) for k, v in sums.items()}
        history.append(dict(epoch=epoch + 1, **row))
        print(f"{method} {epoch+1}/{epochs} MSE={row['mse']:.5f}", flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, batch_size=batch_size), tmp)
        tmp.replace(path)
    pd.DataFrame(history).to_csv(folder / f"{method}_history.csv", index=False)
    return model


def run(mode="single", output="results", data="data", batch_size=32, device="auto",
        dataset="SMD"):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if mode not in ("smoke", "single", "full"):
        raise ValueError("Use smoke, single or full")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Dataset:", dataset, "Device:", device, "Mode:", mode, flush=True)
    quantile = CALIBRATION_QUANTILES[dataset]
    output = Path(output)
    if dataset == "SMD":
        series_names = (["machine-1-1", "machine-2-1", "machine-3-1"]
                        if mode == "full" else ["machine-1-1"])
    else:
        output = output / dataset
        series_names = [dataset]
        benchmark = load_benchmark(dataset, data)
    root = output / mode
    root.mkdir(exist_ok=True, parents=True)
    seeds = [42, 43, 44] if mode == "full" else [42]
    tables = []
    for seed in seeds:
        for machine in series_names:
            train, cal, test, y = load_smd(machine, data) if dataset == "SMD" else benchmark
            print(machine, seed, flush=True)
            folder = root / f"{machine}_seed{seed}"
            folder.mkdir(exist_ok=True)
            cal_scores, test_scores = [], []
            for method in ("plain", "minimax"):
                model = fit_model(train, method, seed, folder, device, mode == "smoke", batch_size)
                cal_scores.append(score(model, cal, method, batch_size))
                test_scores.append(score(model, test, method, batch_size))
                del model
            ref, z = pd.concat(cal_scores, axis=1), pd.concat(test_scores, axis=1)
            table = evaluate(ref, z, y, quantile=quantile).assign(machine=machine, seed=seed)
            z.assign(label=y).to_csv(folder / "scores.csv", index=False)
            table.to_csv(folder / "metrics.csv", index=False)
            plot_results(folder, table, z, y, machine, seed, dataset=dataset)
            tables.append(table)
            results = pd.concat(tables, ignore_index=True)
            results.to_csv(root / "metrics.csv", index=False)
            print(table[["score", "AP", "AUROC", "F1", "F1_PA"]].round(4).to_string(index=False))
    cols = ["AP", "AUROC", "precision", "recall", "F1", "F1_PA"]
    grouped = results.groupby(["machine", "score"])[cols]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    summary.to_csv(root / "summary.csv")
    ap = results.pivot(index=["machine", "seed"], columns="score", values="AP")
    ap["training_gain"] = ap["minimax_mse"] - ap["plain_mse"]
    ap["scoring_gain"] = ap["score_x1"] - ap["minimax_mse"]
    ap.to_csv(root / "paired_ap.csv")
    archive = output / f"{dataset}_{mode}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if path.suffix in (".csv", ".png"):
                z.write(path, path.relative_to(root))
    print("Results:", archive.resolve(), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CALIBRATION_QUANTILES, default="SMD")
    parser.add_argument("--mode", choices=["smoke", "single", "full"], default="single")
    parser.add_argument("--output", default="results")
    parser.add_argument("--data", default="data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    run(**vars(parser.parse_args()))
