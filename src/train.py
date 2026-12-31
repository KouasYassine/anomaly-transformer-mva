import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from .dataset import load_smd, windows
from .model import AnomalyTransformer
from .losses import minimax_loss
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AnomalyTransformer(
    in_channels=38,
    d_model=512,
    n_heads=8,
    d_ff=512,
    n_layers=3
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)
X_train, X_val, X_test, y_test = load_smd()

train_windows = windows(X_train, size=100)

train_loader = DataLoader(
    train_windows,
    batch_size=32,
    shuffle=True
)
epochs = 10

epochs = 10

history = {
    "mse": [],
    "discrepancy": [],
    "loss_min": [],
    "loss_max": []
}

for epoch in range(epochs):

    model.train()

    epoch_metrics = {
        "mse": 0.0,
        "discrepancy": 0.0,
        "loss_min": 0.0,
        "loss_max": 0.0
    }

    n_samples = 0

    for x in train_loader:

        x = x.to(device)

        optimizer.zero_grad()

        x_hat, series, priors, sigmas = model(x)

        loss, metrics = minimax_loss(
            x,
            x_hat,
            series,
            priors,
            lam=3.0
        )

        loss.backward()

        optimizer.step()

        batch_size = x.size(0)

        n_samples += batch_size

        for key in epoch_metrics:
            epoch_metrics[key] += metrics[key].item() * batch_size

    # Average over all training windows
    for key in epoch_metrics:
        epoch_metrics[key] /= n_samples
        history[key].append(epoch_metrics[key])

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"MSE: {epoch_metrics['mse']:.4f} | "
        f"Discrepancy: {epoch_metrics['discrepancy']:.4f} | "
        f"Loss Min: {epoch_metrics['loss_min']:.4f} | "
        f"Loss Max: {epoch_metrics['loss_max']:.4f}"
    )
from pathlib import Path

Path("checkpoints").mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    "checkpoints/anomaly_transformer.pt"
)
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

Path("checkpoints").mkdir(exist_ok=True)
Path("results/figures").mkdir(parents=True, exist_ok=True)

# Save model
torch.save(
    model.state_dict(),
    "checkpoints/anomaly_transformer.pt"
)

# Save training history
df = pd.DataFrame(history)

df.to_csv(
    "results/training_history.csv",
    index=False
)

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

epochs_range = range(1, len(history["mse"]) + 1)

axes[0].plot(
    epochs_range,
    history["mse"],
    marker="o",
    color="royalblue"
)

axes[0].set_title("Reconstruction Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].grid(alpha=0.3)

axes[1].plot(
    epochs_range,
    history["discrepancy"],
    marker="o",
    color="darkorange"
)

axes[1].set_title("Association Discrepancy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Symmetrized KL Divergence")
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/figures/training_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()