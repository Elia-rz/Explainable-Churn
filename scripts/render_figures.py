"""Render README diagrams and charts from the public aggregate/demo records.

Graphviz's `dot` binary is optional for regenerating the workflow diagram;
the rendered PNG is bundled. Research figures use aggregate records only.
"""

from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["OLA", "MCB", "APriori", "APosteriori", "LCA", "MLA", "Rank", "KNORA-U", "KNORA-E", "DES-P", "KNOP", "DESClustering", "DESKNN", "DESMI", "DESKL", "META-DES"]
POOLS = ["default_bagging", "bagging_tree", "random_forest", "bagging_svm", "bagging_knn", "bagging_logistic", "heterogeneous"]


def main():
    assets = ROOT / "docs/assets"
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=160", str(assets / "workflow.dot"), "-o", str(assets / "workflow.png")], check=True)
        subprocess.run(["dot", "-Tsvg", str(assets / "workflow.dot"), "-o", str(assets / "workflow.svg")], check=True)

    result = pd.read_csv(ROOT / "reports/reference/dynamic_results.csv")
    best = result.sort_values("cv_mean_f1_label_1", ascending=False, kind="stable").drop_duplicates(["pool", "method"])
    matrix = best.pivot(index="method", columns="pool", values="test_f1_label_1").loc[METHODS, POOLS] * 100
    fig, ax = plt.subplots(figsize=(11, 8.7))
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(7), ["Default DT", "Bagged DT", "Random forest", "Bagged SVM", "Bagged KNN", "Bagged LR", "Mixed"], rotation=25, ha="right")
    ax.set_yticks(range(16), METHODS)
    midpoint = (matrix.to_numpy().max() + matrix.to_numpy().min()) / 2
    for i in range(16):
        for j in range(7):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9, color="white" if value > midpoint else "#18344C")
    winner = result.loc[result.selected_by_cv].iloc[0]
    i, j = METHODS.index(winner["method"]), POOLS.index(winner["pool"])
    ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor="#F07866", linewidth=2.7))
    ax.set_title("REFERENCE RESEARCH RESULTS\nExploratory holdout F1; outline marks the CV-selected configuration", fontsize=13, fontweight="bold", pad=17, color="#123048")
    fig.colorbar(image, ax=ax, label="Test F1 (%)", shrink=.8)
    fig.tight_layout()
    fig.savefig(assets / "research-heatmap.png", dpi=160)
    plt.close(fig)

    print("Rendered workflow and reference heatmap.")


if __name__ == "__main__":
    main()
