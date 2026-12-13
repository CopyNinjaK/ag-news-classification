"""Rebuild report figures from the saved tables, with no training or inference."""
import argparse
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from news_models import LABELS

KEYS = ["rule_based", "naive_bayes", "logistic_regression"]
NAMES = ["Keyword rules", "Naive Bayes", "Logistic regression"]
COLORS = ["#596A84", "#08796C", "#BB5016"]
INK = "#152F47"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlepad": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#CAD5DF", "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=210, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def compare(root, folder):
    frame = pd.read_csv(root / "validation/metrics.csv").set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), layout="constrained")
    fig.suptitle("AG News validation  |  11,983 stories", fontsize=15, weight="bold")
    for ax, key, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy (%)", "Macro-F1 (%)"]):
        for y, family, color in [(0, KEYS[2], COLORS[2]), (1, KEYS[1], COLORS[1])]:
            for offset, rep, label, marker in [(.16, "count", "Count", "o"), (-.16, "tfidf", "TF-IDF", "D")]:
                x = 100 * frame.loc[family + "_" + rep, key]
                ax.plot(x, y + offset, marker, color=color, ms=8, mfc=color if rep=="count" else "white", mew=1.6)
                ax.text(x+.065, y+offset, f"{x:.2f}", va="center", fontsize=10, weight="bold")
        ax.axhline(.5, color="#DDE6EC", lw=.5)
        ax.set(xlim=(90.5,92.45), ylim=(-.5,1.5), title=title,
               yticks=[1.16,.84,.16,-.16], yticklabels=["NB · Count","NB · TF-IDF","LR · Count","LR · TF-IDF"],
               xticks=[90.5,91,91.5,92])
        ax.grid(axis="x", color="#E6EBF0")
    save(fig,folder,"validation_features")


def panels(root, folder):
    data = pd.read_csv(root / "test/metrics.csv").set_index("model").loc[KEYS]
    for runtime in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0), layout="constrained")
        fig.suptitle("AG News  |  Training and test runtime" if runtime else
                     "AG News official test  |  7,600 stories", fontsize=15, weight="bold")
        fields = [("fit_seconds","Fit on 119,827 stories (s)"), ("prediction_median_seconds","Predict 7,600 stories (s)")] if runtime else [
                  ("accuracy","Accuracy (%)"), ("macro_f1","Macro-F1 (%)")]
        for ax, (key, title) in zip(axes, fields):
            values = data[key].to_numpy() * (1 if runtime else 100)
            ax.barh([2,1,0],values,color=COLORS,height=.53)
            ceiling = np.nanmax(values)*1.28 if runtime else 112
            for i, v in enumerate(values):
                label = "No learned weights" if np.isnan(v) else (f"{v:.3f}" if runtime else f"{v:.2f}")
                ax.text((0 if np.isnan(v) else v)+ceiling*.02, 2-i, label, va="center",fontsize=10)
            ax.set(yticks=[2,1,0], yticklabels=NAMES, title=title, xlim=(0,ceiling),ylim=(-.6,2.6))
            if not runtime:
                ax.set_xticks([0,25,50,75,100])
            ax.grid(axis="x", color="#E6EBF0")
        save(fig,folder,"test_runtime" if runtime else "test_performance")


def matrices(root, folder):
    fig, axes = plt.subplots(1, 3, figsize=(11.8,4.6),layout="constrained")
    fig.get_layout_engine().set(h_pad=.14)
    fig.suptitle("Official test confusion matrices  |  Rows are true topics, columns are predictions",
                 weight="bold",fontsize=14)
    for ax, key, label in zip(axes,KEYS,NAMES):
        m = pd.read_csv(root / "test" / f"{key}_confusion_matrix.csv",index_col=0).loc[LABELS,LABELS].to_numpy()
        ax.imshow(m,cmap="Blues",vmin=0,vmax=1900)
        ax.set(title=label,xticks=range(4),yticks=range(4),yticklabels=LABELS)
        ax.set_xticklabels(LABELS,rotation=25,ha="right",rotation_mode="anchor")
        ax.tick_params(labelsize=10)
        for i,j in np.ndindex(m.shape):
            ax.text(j,i,str(m[i,j]),ha="center",va="center",color="white" if m[i,j]>1050 else INK,
                    weight="bold" if i==j else "normal")
    save(fig,folder,"test_confusion_matrices")


def class_f1(root, folder):
    table = pd.read_csv(root / "test/per_class_metrics.csv").pivot(index="model",columns="class",values="f1-score")
    values = 100*table.loc[KEYS,LABELS].to_numpy()
    fig, ax = plt.subplots(figsize=(8.4,2.85),layout="constrained")
    ax.imshow(values,cmap="GnBu",aspect="auto",vmin=50,vmax=100)
    ax.set(xticks=range(4),xticklabels=LABELS,yticks=range(3),yticklabels=NAMES,
           title="Official test F1 by topic (%)  |  1,900 stories per topic")
    ax.xaxis.tick_top()
    for i,j in np.ndindex(values.shape):
        ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",weight="bold",
                color="white" if values[i,j]>83 else INK)
    save(fig,folder,"test_per_class_f1")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "final_results")
    root = parser.parse_args().output
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    for plot in [compare, panels, matrices, class_f1]:
        plot(root, folder)
