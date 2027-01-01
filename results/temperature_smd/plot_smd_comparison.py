from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


folder = Path(__file__).resolve().parent
metrics = pd.read_csv(folder / "full" / "metrics.csv")

# Average the point-adjusted F1 over all machine and seed runs.
scores = ["plain_mse", "minimax_mse", "score_x1", "score_x5",
          "score_x10", "score_x50", "score_x150"]
ours = metrics.groupby("score")["F1_PA"].mean().loc[scores] * 100

# The notebook averages 3 layers, so divide its multipliers by 3
# to express them in the authors' summed-discrepancy convention.
temperatures = ["Plain MSE", "0", "0.33", "1.67", "3.33", "16.67", "50"]
paper_f1 = 92.33  # Full-SMD test result from Table 1.

fig, (left, right) = plt.subplots(
    1, 2, figsize=(10, 4.5), sharey=True, width_ratios=[2.5, 1]
)

bars = left.bar(temperatures, ours, color="steelblue")
left.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
left.set_title("Our temperature sweep\n3 SMD machines, 3 seeds each")
left.set_xlabel("Temperature (authors’ code convention)")
left.set_ylabel("Point-adjusted F1 (%)")
left.set_ylim(0, 105)

bar = right.bar(["Published SMD F1"], [paper_f1], width=0.45, color="darkorange")
right.bar_label(bar, fmt="%.2f%%", padding=3)
right.set_title("Authors’ result\nFull SMD test split \n temprature 50")

fig.text(
    0.5, 0.02,
    "The released code uses temperature 50. The paper does not give a temperature sweep.",
    ha="center", fontsize=9,
)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(folder / "smd_ours_vs_authors.png", dpi=180)
