from pathlib import Path
import re
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler


BASE = (
    "https://raw.githubusercontent.com/"
    "NetManAIOps/OmniAnomaly/master/"
    "ServerMachineDataset"
)


# ============================================================
# 1. Load and preprocess SMD
# ============================================================

def load_smd(machine="machine-1-1", root="data"):

    if not re.fullmatch(r"machine-[1-3]-[0-9]+", machine):
        raise ValueError("Invalid machine ID")

    def read(part):

        path = Path(root) / part / f"{machine}.txt"

        # Download automatically if missing
        if not path.exists():

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            tmp = path.with_suffix(".part")

            urlretrieve(
                f"{BASE}/{part}/{path.name}",
                tmp
            )

            tmp.replace(path)

        return np.loadtxt(
            path,
            delimiter=",",
            dtype=np.float32
        )

    # Load original datasets
    train = read("train")
    test = read("test")
    y = read("test_label")

    return split_and_scale(train, test, y)


def load_benchmark(dataset, root="data"):
    """Load a staged THUML benchmark using its official train/test files."""
    folder = Path(root) / dataset
    if dataset in ("MSL", "SMAP"):
        train = np.load(folder / f"{dataset}_train.npy")
        test = np.load(folder / f"{dataset}_test.npy")
        labels = np.load(folder / f"{dataset}_test_label.npy")
    elif dataset == "PSM":
        # Match the released PSM loader's zero fill and omit the timestamp.
        train = pd.read_csv(folder / "train.csv").iloc[:, 1:].fillna(0).to_numpy()
        test = pd.read_csv(folder / "test.csv").iloc[:, 1:].fillna(0).to_numpy()
        labels = pd.read_csv(folder / "test_label.csv").iloc[:, -1].to_numpy()
    elif dataset == "SWaT":
        train_frame = pd.read_csv(folder / "swat_train2.csv")
        test_frame = pd.read_csv(folder / "swat2.csv")
        if not train_frame.columns.equals(test_frame.columns):
            raise ValueError("SWaT training and test columns are misaligned")
        # The published CSVs place the binary label in the final column.
        train = train_frame.iloc[:, :-1].to_numpy()
        test = test_frame.iloc[:, :-1].to_numpy()
        labels = test_frame.iloc[:, -1].to_numpy()
    else:
        raise ValueError(f"Unknown benchmark {dataset}")
    return split_and_scale(train.astype(np.float32), test.astype(np.float32), labels.reshape(-1))


def split_and_scale(train, test, y):
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Inconsistent feature dimensions")

    if y.shape != (len(test),):
        raise ValueError("Inconsistent test labels")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid labels")

    if not all(np.isfinite(a).all() for a in (train, test)):
        raise ValueError("Non-finite data")

    # Chronological split
    cut = int(0.8 * len(train))

    X_train = train[:cut]
    X_val = train[cut:]

    # Fit scaler exclusively on training data
    scaler = StandardScaler()

    scaler.fit(X_train)

    # Standardization
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(test)

    # Convert to PyTorch tensors
    X_train = torch.from_numpy(X_train)
    X_val = torch.from_numpy(X_val)
    X_test = torch.from_numpy(X_test)

    return X_train, X_val, X_test, y.astype(int)


# ============================================================
# 2. Window generation
# ============================================================

def windows(x, size=100, cover_tail=False):

    if not 1 <= size <= len(x):
        raise ValueError("Invalid window size")

    n, tail = divmod(len(x), size)

    # Non-overlapping windows
    w = x[:n * size].reshape(
        n,
        size,
        x.shape[-1]
    )

    # Cover remaining timestamps during evaluation
    if cover_tail and tail:

        last_window = x[-size:].unsqueeze(0)

        w = torch.cat(
            [w, last_window],
            dim=0
        )

    return w


# ============================================================
# 3. Testing
# ============================================================

if __name__ == "__main__":

    X_train, X_val, X_test, y_test = load_smd()

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)
    print("Labels:", y_test.shape)

    train_windows = windows(X_train)

    print("Training windows:", train_windows.shape)

    print("Anomaly ratio:", y_test.mean())
