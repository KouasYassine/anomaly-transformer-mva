from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


folder = Path(__file__).resolve().parent
metrics = pd.read_csv(folder / "full" / "metrics.csv")
machines = sorted(metrics["machine"].unique())
seeds = sorted(metrics["seed"].unique())
runs = metrics.set_index(["seed", "machine", "score"], verify_integrity=True).sort_index()

scores = ["plain_mse", "minimax_mse", "negative_D", "score_x1",
          "score_x5", "score_x10", "score_x50", "score_x150"]
fig, axes = plt.subplots(
    len(seeds), len(machines), figsize=(12.5, 9.5), sharex=True, squeeze=False
)

for row, seed in enumerate(seeds):
    for col, machine in enumerate(machines):
        ax = axes[row, col]
        results = runs.loc[(seed, machine)].loc[scores, ["F1", "F1_PA"]]
        results.plot.barh(ax=ax, color=["#177398", "#e7a257"], width=0.8, legend=False)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .2, .4, .6, .8, 1])
        ax.set_ylabel(f"Seed {seed}" if col == 0 else "")
        ax.tick_params(axis="both", labelsize=9)
        ax.tick_params(axis="y", labelleft=col == 0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        if row == 0:
            ax.set_title(machine)

fig.suptitle("SMD results by machine and seed", fontsize=17, y=0.98)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
           ncol=2, frameon=False)
fig.supxlabel("F1 score", y=0.035)
fig.tight_layout(rect=(0.02, 0.06, 0.99, 0.92))
fig.savefig(folder / "smd_temperature_by_machine_seed.png", dpi=180)
