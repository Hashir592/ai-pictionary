"""Figure for the Experiment 2 follow-up: first learning rate against one step higher.

    python tools/plot_lr_check.py      (needs results/results.json and results/lr_check.json)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"

first = json.loads((RESULTS / "results.json").read_text())["optimizers"]
check = json.loads((RESULTS / "lr_check.json").read_text())
chosen = {row["optimizer"]: row["learning_rate"] for row in first["table"]}
higher = {row["optimizer"]: row["learning_rate"] for row in check["rows"] if row["learning_rate"] != chosen[row["optimizer"]]}

figure, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for axis, name in zip(axes, chosen):
    for history, rate, style in [(first["histories"][name], chosen[name], "-"),
                                 (check["histories"][name], higher[name], "--")]:
        axis.plot([r["epoch"] for r in history], [r["val_accuracy"] for r in history], style,
                  marker="o", markersize=3, label=f"learning rate {rate}")
    axis.set(title=name, xlabel="epoch", ylim=(0, 100))
    axis.grid(alpha=0.3)
    axis.legend(loc="lower right")
axes[0].set_ylabel("validation accuracy (%)")
plt.tight_layout()
plt.savefig(RESULTS / "lr_check.png", dpi=140, bbox_inches="tight")
print("saved", RESULTS / "lr_check.png")
